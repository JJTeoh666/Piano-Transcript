"""Local HTTP server: the built web UI, a JSON API, Server-Sent Events and media files.

Bound to 127.0.0.1 only. API, event and media requests must carry the per-launch token
(header ``X-Studio-Token`` or ``?t=``) and a local Host header, so other web pages cannot use it.
"""

from __future__ import annotations

import json
import mimetypes
import os
import queue
import secrets
import subprocess
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import APP_NAME, VERSION, WEB_DIST
from .dashboard import Dashboard, DashboardError
from .dialogs import Dialogs
from .jobs import EventBus, Jobs
from .prefs import Prefs
from .session import (DEVICES, KIND_LABELS, KINDS, OVERLAP_METHODS, OVERLAP_SECONDS, Session, StudioError,
                      default_model, list_models, model_details, result_payload, sheet_choices)

AUDIO_SUFFIXES = {".wav"}
mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/javascript", ".mjs")


class Studio:
    """Everything the API can do; one instance per app window."""

    def __init__(self, *, prefs: Prefs | None = None, temp_root: Path | None = None,
                 project: Path | None = None) -> None:
        self.token = secrets.token_urlsafe(24)
        self.bus = EventBus()
        self.jobs = Jobs(self.bus)
        self.session = Session(temp_root)
        self.prefs = prefs or Prefs()
        self.dialogs = Dialogs()
        self.dashboard = Dashboard(project) if project else Dashboard()
        self.extra_models: list[str] = []
        self._capabilities: dict | None = None
        self._details: dict[str, dict] = {}
        self._build_seq: dict[str, int] = {}
        self._build_lock = {kind: threading.Lock() for kind in KINDS}
        self._arrival_lock = threading.Lock()

    def close(self) -> None:
        self.jobs.cancel_all()
        self.session.close()

    # ---------------------------------------------------------------- startup

    def api_state(self, _body: dict) -> dict:
        models = list_models(self.extra_models)
        prefs = self.prefs.get()
        chosen = prefs.get("model")
        if not chosen or not Path(chosen).is_file():
            chosen = default_model(models)
        return {"app": APP_NAME, "version": VERSION, "models": models, "model": chosen,
                "choices": {**sheet_choices(), "devices": list(DEVICES),
                            "overlap_seconds": list(OVERLAP_SECONDS),
                            "overlap_methods": [{"value": k, "label": v} for k, v in OVERLAP_METHODS.items()]},
                "prefs": prefs, "session": self.session.state(), "jobs": self.jobs.snapshot(),
                "capabilities": self._capabilities, "dialogs": self.dialogs.available}

    def warm_up(self) -> None:
        """Import the heavy modules and probe optional backends off the UI path."""
        def run() -> None:
            caps = {"cuda": False, "bytedance": False, "beat_this": False, "pm2s": False, "musescore": False}
            try:
                from piano_ml.sheet import neural_beats, pm2s_backend
                from piano_ml.sheet.musescore import find_musescore

                caps["beat_this"] = bool(neural_beats.available())
                caps["pm2s"] = bool(pm2s_backend.available())
                caps["musescore"] = find_musescore() is not None
                from piano_ml.bytedance import MODEL_PATH

                caps["bytedance"] = MODEL_PATH.is_file()
                import torch

                caps["cuda"] = bool(torch.cuda.is_available())
                import piano_ml.inference  # noqa: F401  (first analysis starts faster)
            except Exception as error:  # report what we have
                caps["error"] = str(error)
            self._capabilities = caps
            self.bus.emit("capabilities", capabilities=caps)

        threading.Thread(target=run, name="warm-up", daemon=True).start()

    # ---------------------------------------------------------------- files

    def api_open_dialog(self, body: dict) -> dict:
        kind = body.get("kind", "open")
        prefs = self.prefs.get()
        path = self.dialogs.open(kind, prefs.get("audio_dir"))
        if not path:
            return {"cancelled": True}
        if kind == "model":
            self.extra_models.append(path)
            self.prefs.update({"model": path})
            return {"path": path, "models": list_models(self.extra_models)}
        return self.api_open_path({"path": path})

    def api_open_path(self, body: dict) -> dict:
        path = Path(str(body.get("path") or "")).expanduser()
        if not path.is_file():
            raise StudioError("That file does not exist.")
        if self.jobs.running("analysis"):
            raise StudioError("Wait for the analysis to finish or cancel it first.")
        suffix = path.suffix.lower()
        if suffix == ".json":
            opened = self.session.open_result(path)
            kind = "result"
        elif suffix in AUDIO_SUFFIXES:
            self.session.set_recording(path)
            opened = {}
            kind = "audio"
        else:
            raise StudioError("Open a WAV recording or a result JSON.")
        self.prefs.update({"audio_dir": str(path.parent)})
        self.prefs.add_recent(str(path.resolve()), kind)
        return {"opened": kind, **opened, "session": self.session.state(), "prefs": self.prefs.get()}

    def api_close_file(self, _body: dict) -> dict:
        self.jobs.cancel_all()
        with self.session.lock:
            self.session.clear_results()
            self.session.recording = None
            self.session.envelope = None
        return {"session": self.session.state()}

    def api_forget_recent(self, body: dict) -> dict:
        recent = [item for item in self.prefs.get()["recent"] if item.get("path") != body.get("path")]
        return {"prefs": self.prefs.update({"recent": recent})}

    def api_prefs(self, body: dict) -> dict:
        return {"prefs": self.prefs.update(body.get("values") or {})}

    def api_model_details(self, body: dict) -> dict:
        path = str(body.get("path") or "")
        if not Path(path).is_file():
            raise StudioError("Choose an existing model checkpoint.")
        if path not in self._details:
            try:
                self._details[path] = model_details(path)
            except Exception as error:
                raise StudioError(f"Cannot read model thresholds: {error}") from error
        return {"path": path, "details": self._details[path]}

    def api_reveal(self, body: dict) -> dict:
        path = Path(str(body.get("path") or ""))
        if path.exists() and os.name == "nt":
            subprocess.Popen(["explorer", "/select,", str(path)])
        return {}

    # ---------------------------------------------------------------- analysis

    def api_transcribe(self, body: dict) -> dict:
        from piano_ml.thresholds import Thresholds

        session = self.session
        audio = session.recording
        if audio is None or not audio.is_file():
            raise StudioError("Open a WAV recording first.")
        model = Path(str(body.get("model") or ""))
        if not model.is_file():
            raise StudioError("Choose an existing model checkpoint.")
        overlap = float(body.get("overlap", 2))
        if overlap not in OVERLAP_SECONDS:
            raise StudioError("Choose an analysis overlap from 0 to 4 seconds.")
        blend = str(body.get("overlap_blend", "weighted"))
        if blend not in OVERLAP_METHODS:
            raise StudioError("Choose a valid overlap method.")
        device = str(body.get("device", "auto"))
        if device not in DEVICES:
            raise StudioError("Choose a valid device.")
        thresholds = {} if body.get("use_model_thresholds", True) else Thresholds(
            frame=_unit(body.get("frame")), onset=_unit(body.get("onset")), offset=_unit(body.get("offset"))).to_dict()
        normalize_quiet = bool(body.get("normalize_quiet", False))
        compensate_velocity = bool(body.get("compensate_velocity", True))
        self.prefs.update({"model": str(model)})

        def work(job, progress):
            from piano_ml.inference import transcribe_audio

            started = time.monotonic()
            extra = ({"normalize_quiet": normalize_quiet, "compensate_velocity": compensate_velocity}
                     if normalize_quiet or not compensate_velocity else {})
            result = transcribe_audio(audio, model, device=device,
                                      **{f"{head}_threshold": value for head, value in thresholds.items()},
                                      progress=progress, cancel=job.cancel, context_seconds=overlap / 2,
                                      overlap_blend=blend, **extra)
            result["analysis_seconds"] = time.monotonic() - started
            if job.cancel.is_set():
                raise InterruptedError()
            kind = session.add_result(result)
            return {"kind": kind, "result": result_payload(result, kind)}

        job = self.jobs.start("analysis", "transcribe", f"Analyzing with {model.name}", work)
        return {"job": job.info()}

    def api_bytedance(self, body: dict) -> dict:
        session = self.session
        audio = session.recording
        if audio is None or not audio.is_file():
            raise StudioError("Open a WAV recording first.")
        device = str(body.get("device", "auto"))
        if device not in DEVICES:
            raise StudioError("Choose a valid device.")

        def work(job, progress):
            from piano_ml.bytedance import transcribe_bytedance

            result = transcribe_bytedance(audio, device=device, cancel=job.cancel, progress=progress)
            if job.cancel.is_set():
                raise InterruptedError()
            kind = session.add_result(result)
            return {"kind": kind, "result": result_payload(result, kind)}

        job = self.jobs.start("analysis", "bytedance", "Analyzing with ByteDance", work)
        return {"job": job.info()}

    def api_cancel(self, body: dict) -> dict:
        return {"cancelled": self.jobs.cancel(body.get("id"), body.get("group"))}

    def api_render_audio(self, body: dict) -> dict:
        kind = _kind(body)
        session = self.session
        result = session.result(kind)
        existing = session.rendered.get(kind)
        if existing and existing.is_file():
            return {"ready": True, "kind": kind}

        def work(job, progress):
            from piano_ml.synthesis import render_result_wav

            path = session.render_path(kind)
            render_result_wav(result, path, cancel=job.cancel, progress=progress)
            if job.cancel.is_set():
                path.unlink(missing_ok=True)
                raise InterruptedError()
            if session.results.get(kind) is result:
                session.rendered[kind] = path
            return {"kind": kind}

        job = self.jobs.start(f"render-{kind}", "render", f"Rendering {KIND_LABELS[kind]} notes", work)
        return {"job": job.info()}

    # ---------------------------------------------------------------- sheet

    def api_sheet_suggest(self, body: dict) -> dict:
        kind = _kind(body)
        weight = body.get("constraint_weight", 1.0)
        found = self.session.suggestion(kind, weight)
        beat_this = bool(body.get("beat_this")) and bool((self._capabilities or {}).get("beat_this"))
        pm2s = bool(body.get("pm2s")) and bool((self._capabilities or {}).get("pm2s"))
        job = None
        if beat_this or pm2s:
            job = self._neural_detect(kind, beat_this, pm2s, weight)
        return {"suggestion": found, "job": job.info() if job else None}

    def _neural_detect(self, kind: str, beat_this: bool, pm2s: bool, weight):
        from piano_ml.sheet import neural_beats, pm2s_backend

        session = self.session
        result = session.result(kind)
        sheet = session.sheets[kind]
        audio = neural_beats.audio_path(result) if beat_this else None
        if beat_this and audio is None and not pm2s:
            raise StudioError("Beat This! needs the original recording.")
        label = " + ".join(name for name, used in (("Beat This!", audio is not None), ("PM2S", pm2s)) if used)
        cache = sheet.neural_cache
        pm2s_kind = "pm2s_combined" if audio is not None else "pm2s_full"

        def work(job, _progress):
            audio_tracked = cache.get("beat_this") if audio is not None else None
            pm2s_tracked = cache.get(pm2s_kind) if pm2s else None
            if pm2s_tracked is None and pm2s and audio is not None:
                pm2s_tracked = cache.get("pm2s_full")
            if audio is not None and audio_tracked is None:
                audio_tracked = neural_beats.track(audio)
                cache["beat_this"] = audio_tracked
            if job.cancel.is_set():
                raise InterruptedError()
            if pm2s and pm2s_tracked is None:
                tasks = ("key_signature", "hand_part") if audio is not None else pm2s_backend.ALL_TASKS
                pm2s_tracked = pm2s_backend.track(result.get("notes", []), tasks=tasks)
                cache[pm2s_kind] = pm2s_tracked
            if pm2s:
                found = pm2s_backend.suggest_combined(result, audio, tracked=pm2s_tracked,
                                                      audio_tracked=audio_tracked, constraint_weight=float(weight))
            else:
                found = neural_beats.suggest_from_audio(result, audio, tracked=audio_tracked,
                                                        constraint_weight=float(weight))
            if job.cancel.is_set() or session.results.get(kind) is not result:
                raise InterruptedError()
            return {"kind": kind, "suggestion": session.apply_suggestion(kind, found, source=f"{label} · ")}

        return self.jobs.start(f"beats-{kind}", "beats", f"Refining beats with {label}", work, replace=True)

    def api_sheet_build(self, body: dict) -> dict:
        kind = _kind(body)
        seq = int(body.get("seq", 0))
        with self._arrival_lock:
            self._build_seq[kind] = arrival = self._build_seq.get(kind, 0) + 1
        with self._build_lock[kind]:
            if arrival != self._build_seq[kind]:
                return {"stale": True, "seq": seq}  # a newer edit arrived while waiting; skip this one
            payload = self.session.sheet_payload(kind, body.get("settings") or {})
        return {"seq": seq, "sheet": payload}

    def api_sheet_shift(self, body: dict) -> dict:
        kind = _kind(body)
        return {"offset": self.session.shift_downbeat(kind, body.get("settings") or {}, int(body.get("delta", 0)))}

    # ---------------------------------------------------------------- export

    def api_export(self, body: dict) -> dict:
        kind = _kind(body)
        what = str(body.get("what"))
        extensions = {"musicxml": ".musicxml", "midi": ".mid", "pdf": ".pdf", "json": ".json", "wav": ".wav"}
        if what not in extensions:
            raise StudioError("Unknown export.")
        path = body.get("path")
        if not path:
            prefs = self.prefs.get()
            result = self.session.result(kind)
            stem = Path(result.get("audio") or "transcription").stem
            if what in ("musicxml", "midi", "pdf"):
                stem = self.session.settings(kind, body.get("settings") or {}).title or stem
            suffix = "" if what in ("musicxml", "midi", "pdf") else (
                "-bytedance" if kind == "bytedance" else "-notes")
            path = self.dialogs.save(what, f"{stem}{suffix}{extensions[what]}",
                                     prefs.get("export_dir") or prefs.get("audio_dir"))
            if not path:
                if not self.dialogs.available:
                    raise StudioError("Saving needs the app window (file dialogs are not available in a browser).")
                return {"cancelled": True}
        path = Path(path)
        if not path.suffix:
            path = path.with_suffix(extensions[what])
        try:
            if what == "json":
                self.session.save_result(kind, path)
            elif what == "wav":
                self.session.export_audio(kind, path)
            else:
                self.session.export_score(kind, body.get("settings") or {}, what, path, body.get("options") or {})
        except OSError as error:
            raise StudioError(f"Cannot save {path.name}: {error}") from error
        self.prefs.update({"export_dir": str(path.parent)})
        return {"path": str(path)}

    def api_musescore(self, body: dict) -> dict:
        kind = _kind(body)
        try:
            path = self.session.musescore(kind, body.get("settings") or {})
        except OSError as error:
            raise StudioError(f"Cannot open MuseScore: {error}") from error
        return {"path": str(path)}

    # ---------------------------------------------------------------- media

    def media_path(self, name: str) -> Path | None:
        if name == "recording":
            return self.session.recording
        if name.startswith("render-") and name[7:] in KINDS:
            return self.session.rendered.get(name[7:])
        return None


def _kind(body: dict) -> str:
    kind = body.get("kind", "own")
    if kind not in KINDS:
        raise StudioError("Unknown result.")
    return kind


def _unit(value) -> float:
    number = float(value)
    if not 0.05 <= number <= 0.95:
        raise StudioError("Thresholds must be between 0.05 and 0.95.")
    return number


class Handler(BaseHTTPRequestHandler):
    server_version = "PianoStudio/1"
    protocol_version = "HTTP/1.1"

    @property
    def studio(self) -> Studio:
        return self.server.studio  # type: ignore[attr-defined]

    def log_message(self, format, *args):  # noqa: A002 - quiet console
        if os.environ.get("PIANO_STUDIO_DEBUG"):
            super().log_message(format, *args)

    # ---------------------------------------------------------------- checks

    def _local_host(self) -> bool:
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]").lower()
        return host in ("127.0.0.1", "localhost", "::1")

    def _local_origin(self) -> bool:
        origin = self.headers.get("Origin")
        if not origin:
            return True
        host = urlparse(origin).hostname or ""
        return host in ("127.0.0.1", "localhost", "::1")

    def _authorized(self, query: dict) -> bool:
        token = self.headers.get("X-Studio-Token") or (query.get("t") or [""])[0]
        return self._local_host() and self._local_origin() and secrets.compare_digest(token, self.studio.token)

    # ---------------------------------------------------------------- responses

    def _json(self, payload: dict, status: int = 200) -> None:
        data = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _error(self, status: int, message: str) -> None:
        self._json({"error": message}, status)

    def _file(self, path: Path, *, cache: bool) -> None:
        size = path.stat().st_size
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        start, end = 0, size - 1
        ranged = self.headers.get("Range", "")
        if ranged.startswith("bytes="):
            first, _, last = ranged[6:].split(",")[0].partition("-")
            try:
                if first:
                    start = int(first)
                    end = int(last) if last else size - 1
                else:
                    start = max(0, size - int(last))
                end = min(end, size - 1)
                if start > end:
                    raise ValueError
            except ValueError:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(HTTPStatus.PARTIAL_CONTENT)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "public, max-age=31536000, immutable" if cache else "no-cache")
        self.end_headers()
        with path.open("rb") as handle:
            handle.seek(start)
            remaining = end - start + 1
            while remaining > 0:
                chunk = handle.read(min(1 << 20, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    # ---------------------------------------------------------------- routes

    def do_GET(self) -> None:  # noqa: N802
        url = urlparse(self.path)
        query = parse_qs(url.query)
        try:
            if url.path == "/api/events":
                if not self._authorized(query):
                    return self._error(403, "Forbidden")
                return self._events()
            if url.path.startswith("/media/"):
                if not self._authorized(query):
                    return self._error(403, "Forbidden")
                path = self.studio.media_path(url.path[7:])
                if path is None or not path.is_file():
                    return self._error(404, "Not found")
                return self._file(path, cache=False)
            if url.path.startswith("/api/dash/"):
                if not self._authorized(query):
                    return self._error(403, "Forbidden")
                return self._dashboard(url.path[len("/api/dash/"):])
            if url.path.startswith("/api/"):
                return self._error(405, "Use POST")
            return self._static(url.path)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def _dashboard(self, route: str) -> None:
        """Read-only training dashboard data (GET, token required)."""
        dashboard = self.studio.dashboard
        try:
            if route == "training":
                status, body, tag = dashboard.training(self.headers.get("If-None-Match"))
                self.send_response(status)
                self.send_header("ETag", tag)
                self.send_header("Cache-Control", "no-store")
                if status == 304:
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if route == "architectures":
                return self._json(dashboard.architecture_list())
            if route.startswith("architectures/"):
                from urllib.parse import unquote

                return self._json(dashboard.architecture(unquote(route[len("architectures/"):])))
            if route == "colab-commands":
                return self._json(dashboard.colab_commands())
            return self._error(404, "Not found")
        except DashboardError as error:
            payload = {"error": str(error)}
            if error.retry_after is not None:
                payload["retry_after"] = error.retry_after
            self._json(payload, error.status)
        except OSError as error:
            self._error(500, str(error))

    def do_POST(self) -> None:  # noqa: N802
        url = urlparse(self.path)
        if not url.path.startswith("/api/"):
            return self._error(404, "Not found")
        if not self._authorized(parse_qs(url.query)):
            return self._error(403, "Forbidden")
        length = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(length) or b"{}") if length else {}
        except ValueError:
            return self._error(400, "Bad JSON")
        handler = getattr(self.studio, "api_" + url.path[5:].replace("-", "_"), None)
        if handler is None:
            return self._error(404, "Unknown action")
        try:
            self._json(handler(body if isinstance(body, dict) else {}))
        except StudioError as error:
            self._error(400, str(error))
        except RuntimeError as error:  # e.g. a job already running
            self._error(409, str(error))
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception as error:
            import traceback

            traceback.print_exc()
            self._error(500, f"{error.__class__.__name__}: {error}")

    def _static(self, path: str) -> None:
        root = WEB_DIST.resolve()
        relative = path.lstrip("/") or "index.html"
        target = (root / relative).resolve()
        if root not in target.parents and target != root or not target.is_file():
            target = root / "index.html"  # single-page app
            if not target.is_file():
                return self._error(404, "The web UI is not built. Run: npm run build (in studio/web).")
        self._file(target, cache="/assets/" in path)

    def _events(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        bus = self.studio.bus
        subscriber = bus.subscribe()
        try:
            self.wfile.write(b": connected\n\n")
            self.wfile.flush()
            while not self.server.stopping:  # type: ignore[attr-defined]
                try:
                    event = subscriber.get(timeout=10)
                    data = json.dumps(event, separators=(",", ":"))
                    self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
                except queue.Empty:
                    self.wfile.write(b": ping\n\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass
        finally:
            bus.unsubscribe(subscriber)
            self.close_connection = True


class StudioServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    def __init__(self, studio: Studio, port: int = 0) -> None:
        super().__init__(("127.0.0.1", port), Handler)
        self.studio = studio
        self.stopping = False

    @property
    def port(self) -> int:
        return self.server_address[1]

    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/#t={self.studio.token}"

    def start(self) -> threading.Thread:
        thread = threading.Thread(target=self.serve_forever, kwargs={"poll_interval": 0.2}, name="http",
                                  daemon=True)
        thread.start()
        return thread

    def stop(self) -> None:
        self.stopping = True
        self.shutdown()
        self.server_close()
