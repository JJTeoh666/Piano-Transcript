"""UI-free state of one Piano Notes Studio window: recording, results and the sheet settings.

The Tk app keeps this logic inside ``PianoApp``; here it has no GUI so the web front-end (and
tests) can drive it. Heavy modules (torch) are imported only inside the functions that need them.
"""

from __future__ import annotations

import json
import math
import shutil
import tempfile
import threading
import wave
from pathlib import Path

from . import PROJECT

KINDS = ("own", "bytedance")
KIND_LABELS = {"own": "Your model", "bytedance": "ByteDance"}
OVERLAP_METHODS = {"weighted": "Weighted average", "equal": "50/50 average", "crop": "Keep center"}
OVERLAP_SECONDS = (0, 1, 2, 3, 4)
DEVICES = ("auto", "cpu", "cuda")
# Newest first; the first one present is selected (same order as the Tk app's model picker).
MODEL_PREFERENCE = (
    "piano-v16.1.pt", "piano-v16.1-colab.pt", "piano-v16.pt", "piano-v16-colab.pt", "piano-v15.3-colab.pt",
    "piano-v15.3.pt", "piano-v15.pt", "piano-v14.6.pt", "piano-v14.5.pt", "piano-v14.4.pt", "piano-v14.3.pt",
    "piano-v14.2.pt", "piano-v14.1.pt", "piano-v14.pt", "piano-v13.8.1.pt", "piano-v13.8.pt", "piano-v12.10.pt",
    "piano-v13.7.pt", "piano-v13.6.pt", "piano-v13.5.pt", "piano-v13.4.pt", "piano-v13.3.pt", "piano-v13.2.pt",
    "piano-v13.1.pt", "piano-v13.pt", "piano-v12.9.pt", "piano-v12.8.pt", "piano-v12.7.pt", "piano-v12.6.pt",
    "piano-v12.5.pt", "piano-v12.4.pt", "piano-v12.3.pt", "piano-v12.2.pt", "piano-v12.1.pt", "piano-v12.pt",
    "piano-v11.1.pt", "piano-v11.pt", "piano-v10.1.pt", "piano-v10.pt", "piano-v9.pt", "piano-v8.1.pt",
    "piano-v8.pt", "piano-v7.pt", "piano-v6.pt", "piano-v5.pt", "piano-v2-separate.pt", "piano-v2-tuned.pt",
    "piano-v2.pt", "piano-tuned.pt", "piano.pt", "piano-demo.pt")
# Sheet settings the front-end sends; beat times, hands and key changes stay here (from detection).
SHEET_DEFAULTS = {
    "bpm": 120.0, "key": "C major", "time": "4/4", "offset": 0.0, "grid": "32nd + triplets", "split": 60,
    "min_note_ms": 20.0, "follow_beats": True, "pedal_simplify": True, "constraint_weight": 1.0,
    "refit": "off", "title": "Piano transcription",
}
PDF_PAGE_INCHES = 8.5  # same page size as the Tk Sheet Music window
TICK_STEP = 6  # 16th notes: the seconds->tick table is exact (piecewise linear) at this spacing


class StudioError(ValueError):
    """A problem to show the user as-is."""


def checkpoint_dir() -> Path:
    return PROJECT / "checkpoints"


def list_models(extra: list[str] | tuple[str, ...] = ()) -> list[dict]:
    paths = {path.resolve() for path in checkpoint_dir().glob("*.pt")}
    paths.update(Path(item).resolve() for item in extra if Path(item).is_file())
    rank = {name: index for index, name in enumerate(MODEL_PREFERENCE)}
    models = [{"path": str(path), "name": path.name, "size_mb": round(path.stat().st_size / 1e6, 1),
               "rank": rank.get(path.name, len(rank))} for path in paths]
    models.sort(key=lambda item: (item["rank"], item["name"]))
    return models


def default_model(models: list[dict]) -> str | None:
    return models[0]["path"] if models else None


def model_details(path: str) -> dict:
    """Thresholds saved in a checkpoint (slow: loads the model on the CPU; run off the UI thread)."""
    import torch
    from piano_ml.inference import load_model

    model = load_model(Path(path), torch.device("cpu"))
    thresholds = model.decoding_thresholds
    summary = thresholds.summary()
    details = {"frame": round(summary["frame"], 3), "onset": round(summary["onset"], 3),
               "offset": round(summary["offset"], 3), "pitch_dependent": bool(thresholds.pitch_dependent),
               "version": str(getattr(model, "model_version", "") or ""), "registers": []}
    if thresholds.pitch_dependent:
        details["registers"] = [{"name": row["name"].capitalize(), "frame": round(row["frame"], 2),
                                 "onset": round(row["onset"], 2), "offset": round(row["offset"], 2)}
                                for row in thresholds.registers()]
    release = getattr(model, "release_settings", {}) or {}
    if release:
        details["release"] = {"threshold": release.get("release_threshold"), "ms": release.get("release_ms")}
    return details


def wav_info(path: Path) -> float:
    """Duration of a 16-bit PCM WAV (the format the analysis and waveform preview read)."""
    try:
        with wave.open(str(path), "rb") as audio:
            if audio.getsampwidth() != 2 or audio.getcomptype() != "NONE" or not audio.getnframes():
                raise StudioError("Choose a nonempty, uncompressed 16-bit PCM WAV.")
            return audio.getnframes() / audio.getframerate()
    except (OSError, EOFError, wave.Error) as error:
        raise StudioError(f"Cannot open {path.name}: {error}") from error


def result_kind(result: dict) -> str:
    engine = result.get("engine")
    if engine not in (None, "piano", "bytedance"):
        raise StudioError("This saved comparison engine is no longer supported. Analyze the recording again.")
    return "bytedance" if engine == "bytedance" else "own"


def result_summary(result: dict, kind: str) -> dict:
    from piano_ml.thresholds import saved_thresholds

    config = result.get("inference_config", {}) or {}
    normalization = config.get("quiet_normalization", {})
    normalization = normalization if isinstance(normalization, dict) else {}
    if kind == "bytedance":
        thresholds = "ByteDance frame/onset/offset 0.10/0.30/0.30"
    else:
        saved = saved_thresholds(result)
        summary = saved.summary()
        thresholds = ("pitch-dependent thresholds" if saved.pitch_dependent else
                      f"frame/onset/offset {summary['frame']:.2f}/{summary['onset']:.2f}/{summary['offset']:.2f}")
    return {
        "notes": len(result["notes"]), "chords": len(result["chords"]), "pedals": len(result.get("pedals") or []),
        "duration": float(result["duration"]), "model": Path(result["model"]).name if result.get("model") else
        ("ByteDance" if kind == "bytedance" else "Saved result"),
        "analysis_seconds": result.get("analysis_seconds"), "thresholds": thresholds,
        "overlap": config.get("overlap_seconds"), "overlap_blend": config.get("overlap_blend"),
        "quiet_boost": normalization.get("enabled", False) is True,
        "velocity_correction": normalization.get("compensate_velocity", True) is True,
    }


def result_payload(result: dict, kind: str) -> dict:
    """Compact columns for the piano roll and tables."""
    notes = result["notes"]
    return {
        "kind": kind,
        "summary": result_summary(result, kind),
        "notes": {
            "pitch": [int(note["pitch"]) for note in notes],
            "start": [round(float(note["start"]), 4) for note in notes],
            "end": [round(float(note["end"]), 4) for note in notes],
            "velocity": [int(note.get("velocity", 80)) for note in notes],
            "confidence": [round(float(note.get("confidence", 1.0)), 3) for note in notes],
            "name": [note.get("name", "") for note in notes],
        },
        "chords": [{"name": chord["name"], "start": round(float(chord["start"]), 4),
                    "end": round(float(chord["end"]), 4)} for chord in result["chords"]],
        "pedals": [{"start": round(float(pedal["start"]), 4), "end": round(float(pedal["end"]), 4)}
                   for pedal in result.get("pedals") or []],
        "duration": float(result["duration"]),
    }


def key_choices() -> list[str]:
    from piano_ml.sheet.spelling import KEY_CHOICES, key_name

    return [key_name(fifths, mode) for fifths, mode in KEY_CHOICES]


def sheet_choices() -> dict:
    from piano_ml.decode import pitch_name
    from piano_ml.sheet import BEAT_REFIT_LABELS, GRIDS, TIME_SIGNATURES

    return {
        "keys": key_choices(), "times": [f"{n}/{d}" for n, d in TIME_SIGNATURES], "grids": list(GRIDS),
        "refits": [{"value": value, "label": label} for value, label in BEAT_REFIT_LABELS.items()],
        "splits": [{"value": pitch, "label": pitch_name(pitch)} for pitch in range(48, 73)],
    }


class SheetState:
    """Detection results that the user does not edit directly (one per result kind)."""

    def __init__(self) -> None:
        self.beat_times: tuple[float, ...] = ()
        self.hands: tuple = ()
        self.key_changes: tuple = ()
        self.summary = ""
        self.neural_cache: dict[str, object] = {}


class Session:
    def __init__(self, temp_root: Path | None = None) -> None:
        self.lock = threading.RLock()
        self.recording: Path | None = None
        self.recording_duration = 0.0
        self.results: dict[str, dict] = {}
        self.sheets: dict[str, SheetState] = {kind: SheetState() for kind in KINDS}
        self.rendered: dict[str, Path] = {}
        self.envelope: dict | None = None
        self.scores: dict[str, tuple[str, object]] = {}  # kind -> (settings key, Score)
        self._temp = tempfile.TemporaryDirectory(prefix="piano-studio-", dir=temp_root, ignore_cleanup_errors=True)
        self.temp = Path(self._temp.name)

    def close(self) -> None:
        self._temp.cleanup()

    # ------------------------------------------------------------------ recording and results

    def set_recording(self, path: str | Path, *, keep_results: bool = False) -> dict:
        path = Path(path).resolve()
        if not path.is_file():
            raise StudioError(f"{path.name} does not exist.")
        duration = wav_info(path)
        from piano_ml.viewer import waveform_envelope

        times, peaks = waveform_envelope(path)
        with self.lock:
            if self.recording != path and not keep_results:
                self.clear_results()
            self.recording = path
            self.recording_duration = duration
            self.envelope = {"times": [round(float(t), 4) for t in times], "peaks": [round(float(p), 4) for p in peaks]}
        return self.recording_payload()

    def recording_payload(self) -> dict | None:
        if self.recording is None:
            return None
        return {"path": str(self.recording), "name": self.recording.name, "duration": self.recording_duration,
                "envelope": self.envelope}

    def clear_results(self) -> None:
        with self.lock:
            self.results.clear()
            self.scores.clear()
            self.sheets = {kind: SheetState() for kind in KINDS}
            for path in self.rendered.values():
                path.unlink(missing_ok=True)
            self.rendered.clear()

    def add_result(self, result: dict) -> str:
        kind = result_kind(result)
        with self.lock:
            audio = result.get("audio")
            if audio and Path(audio).is_file() and self.recording != Path(audio).resolve():
                try:
                    self.set_recording(audio)
                except StudioError:
                    pass
            self.results[kind] = result
            self.scores.pop(kind, None)
            self.sheets[kind] = SheetState()
            old = self.rendered.pop(kind, None)
            if old:
                old.unlink(missing_ok=True)
        return kind

    def result(self, kind: str) -> dict:
        if kind not in KINDS:
            raise StudioError("Unknown result.")
        try:
            return self.results[kind]
        except KeyError:
            raise StudioError(f"No {KIND_LABELS[kind]} result yet.") from None

    def open_result(self, path: str | Path) -> dict:
        from piano_ml.viewer import read_prediction

        path = Path(path)
        try:
            result = read_prediction(path)
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise StudioError(f"Cannot open {path.name}: {error}") from error
        kind = result_kind(result)
        with self.lock:
            audio = Path(result.get("audio") or "")
            if not audio.is_absolute():
                audio = (path.parent / audio) if str(audio) else audio
            if str(audio) and audio.is_file():
                result["audio"] = str(audio.resolve())
                try:
                    self.set_recording(audio)
                except StudioError:
                    self.clear_results()
                    self.recording = None
                    self.envelope = None
            else:
                self.clear_results()
                self.recording = None
                self.envelope = None
                self.recording_duration = float(result["duration"])
            self.add_result(result)
        return {"kind": kind}

    def save_result(self, kind: str, path: str | Path) -> Path:
        result = self.result(kind)
        path = Path(path)
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        return path

    def state(self) -> dict:
        with self.lock:
            return {"recording": self.recording_payload(),
                    "results": {kind: result_payload(result, kind) for kind, result in self.results.items()},
                    "rendered": sorted(self.rendered)}

    # ------------------------------------------------------------------ sheet

    def suggestion(self, kind: str, constraint_weight: float = 1.0) -> dict:
        """Onset-based tempo, meter, key and first bar line (fast); stores the tracked beats."""
        from piano_ml.sheet import suggest

        result = self.result(kind)
        try:
            found = suggest(result, constraint_weight=_weight(constraint_weight))
        except (ValueError, KeyError) as error:
            raise StudioError(str(error)) from error
        return self.apply_suggestion(kind, found)

    def apply_suggestion(self, kind: str, found, source: str = "") -> dict:
        sheet = self.sheets[kind]
        sheet.beat_times = tuple(float(t) for t in found.beat_times)
        sheet.hands = tuple(getattr(found, "hands", ()) or ())
        sheet.key_changes = tuple(getattr(found, "key_changes", ()) or ())
        alternatives = ", ".join(f"{guess.name} {guess.probability:.0%}" for guess in found.keys[1:])
        sheet.summary = source + found.summary() + (f" · also: {alternatives}" if alternatives else "")
        self.scores.pop(kind, None)
        return {"bpm": round(float(found.bpm), 1), "offset": round(float(found.offset_seconds), 3),
                "key": found.key.name, "time": f"{found.time_signature[0]}/{found.time_signature[1]}",
                "summary": sheet.summary, "beats": len(sheet.beat_times)}

    def settings(self, kind: str, values: dict):
        from piano_ml.sheet import ScoreSettings
        from piano_ml.sheet.spelling import parse_key_name

        merged = {**SHEET_DEFAULTS, **(values or {})}
        try:
            numerator, denominator = (int(part) for part in str(merged["time"]).split("/"))
            fifths, mode = parse_key_name(str(merged["key"]))
            sheet = self.sheets[kind]
            result = self.results.get(kind) or {}
            title = str(merged.get("title") or "").strip()
            if not title or title == SHEET_DEFAULTS["title"]:
                audio = result.get("audio") or ""
                title = Path(audio).stem.replace("_", " ") if audio else SHEET_DEFAULTS["title"]
            settings = ScoreSettings(
                bpm=float(merged["bpm"]), key_fifths=fifths, mode=mode, time_signature=(numerator, denominator),
                offset_seconds=float(merged["offset"]), grid=str(merged["grid"]), hand_split=int(merged["split"]),
                min_note_ms=float(merged["min_note_ms"]), title=title,
                beat_times=sheet.beat_times if merged["follow_beats"] else (),
                pedal_simplify=bool(merged["pedal_simplify"]), hands=sheet.hands, key_changes=sheet.key_changes,
                constraint_weight=_weight(merged["constraint_weight"]), beat_refit=str(merged["refit"]))
            settings.validate()
        except (KeyError, TypeError) as error:
            raise StudioError(f"Sheet setting missing or invalid: {error}") from error
        except ValueError as error:
            raise StudioError(str(error)) from error
        return settings

    def score(self, kind: str, values: dict):
        from piano_ml.sheet import build_score

        settings = self.settings(kind, values)
        key = repr(settings)
        cached = self.scores.get(kind)
        if cached and cached[0] == key:
            return cached[1]
        try:
            score = build_score(self.result(kind), settings)
        except (ValueError, KeyError) as error:
            raise StudioError(str(error)) from error
        self.scores[kind] = (key, score)
        return score

    def sheet_payload(self, kind: str, values: dict) -> dict:
        from piano_ml.sheet import score_to_musicxml

        score = self.score(kind, values)
        measures = score.measures
        first = measures[0].start if measures else 0
        end = measures[-1].start + measures[-1].length if measures else 0
        ticks = list(range(first - 4 * TICK_STEP, end + 4 * TICK_STEP + 1, TICK_STEP))
        seconds = [round(float(score.tick_seconds(tick)), 4) for tick in ticks]
        return {
            "musicxml": score_to_musicxml(score),
            "first_tick": first, "divisions": 24,
            "measures": [[m.start, m.length] for m in measures],
            "tick_table": {"ticks": ticks, "seconds": seconds},
            "notes": score.note_count,
            "dropped": getattr(score, "dropped_notes", 0),
            "bpm": float(score.settings.bpm), "title": score.settings.title,
            "summary": self.sheets[kind].summary,
            "follows_beats": bool(score.time_map is not None and score.time_map.follows_beats),
        }

    def shift_downbeat(self, kind: str, values: dict, delta_beats: int) -> float:
        from piano_ml.sheet.model import TimeMap

        settings = self.settings(kind, values)
        return round(float(TimeMap(settings).seconds(int(delta_beats) * settings.beat_ticks)), 3)

    # ------------------------------------------------------------------ exports

    def export_score(self, kind: str, values: dict, fmt: str, path: str | Path, options: dict | None = None) -> Path:
        from piano_ml.sheet import write_midi, write_musicxml

        score = self.score(kind, values)
        path = Path(path)
        if fmt == "musicxml":
            write_musicxml(score, path)
        elif fmt == "midi":
            write_midi(score, path)
        elif fmt == "pdf":
            write_pdf(score, path, options or {})
        else:
            raise StudioError(f"Unknown score format {fmt}.")
        return path

    def musescore(self, kind: str, values: dict) -> Path:
        from piano_ml.sheet import write_musicxml
        from piano_ml.sheet.musescore import find_musescore, open_in_musescore, temporary_score_path

        executable = find_musescore()
        if executable is None:
            raise StudioError("MuseScore was not found. Install MuseScore Studio, or export MusicXML and open it.")
        score = self.score(kind, values)
        path = temporary_score_path(score.settings.title)
        write_musicxml(score, path)
        open_in_musescore(path, executable)
        return path

    def render_path(self, kind: str) -> Path:
        return self.temp / f"{kind}.wav"

    def export_audio(self, kind: str, path: str | Path) -> Path:
        rendered = self.rendered.get(kind)
        if not rendered or not rendered.is_file():
            raise StudioError("Render the detected notes first.")
        shutil.copyfile(rendered, path)
        return Path(path)


def write_pdf(score, path: Path, options: dict) -> None:
    """All pages with the original engraver (same output as the Tk Sheet Music window)."""
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure

    from piano_ml.sheet.engrave import SheetOptions, draw_sheet, page_count

    sheet_options = SheetOptions(note_names=bool(options.get("note_names")),
                                 pedal_marks=bool(options.get("pedal_marks", True)),
                                 dynamics=bool(options.get("dynamics")))
    from piano_ml.sheet.engrave import PAGE_WIDTH, SYSTEM_HEIGHT, TOP_MARGIN

    height = TOP_MARGIN + sheet_options.systems_per_page * SYSTEM_HEIGHT
    figure = Figure(figsize=(PDF_PAGE_INCHES, PDF_PAGE_INCHES * height / (PAGE_WIDTH + 3.5)))
    with PdfPages(path) as pdf:
        for page in range(page_count(score, sheet_options)):
            draw_sheet(figure, score, page, sheet_options)
            pdf.savefig(figure)


def _weight(value) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 1.0
    return max(0.0, min(20.0, number)) if math.isfinite(number) else 1.0
