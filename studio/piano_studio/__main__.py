"""Start Piano Notes Studio: python -m piano_studio [FILE]  (from the studio folder).

FILE (optional) is a WAV recording or a result JSON to open right away.

Options:
  --no-window   run only the local server and print its URL (open it in a browser)
  --port N      fixed server port (default: a free one)
  --ui URL      load the UI from another address, e.g. the Vite dev server http://localhost:5173
  --debug       open the WebView developer tools
  --token T     fixed access token (development only; normally random per launch)
"""

from __future__ import annotations

import argparse
import ctypes
import os
import sys
import threading
from pathlib import Path

from . import APP_NAME, STUDIO
from .server import Studio, StudioServer

ICON = STUDIO / "launcher" / "icon.ico"


def _app_id() -> None:
    """Own taskbar button and icon instead of grouping under python.exe."""
    if os.name == "nt":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("JJ.PianoNotesStudio")
        except (AttributeError, OSError):
            pass


def _install_drop(window, studio: Studio) -> None:
    """Dropping a WAV or result JSON anywhere on the window opens it (pywebview gives full paths)."""
    try:
        from webview.dom import DOMEventHandler
    except ImportError:
        return

    def on_drop(event) -> None:
        files = (event.get("dataTransfer") or {}).get("files") or []
        paths = [item.get("pywebviewFullPath") for item in files if item.get("pywebviewFullPath")]
        if paths:
            studio.bus.emit("dropped", path=paths[0])

    def ignore(_event) -> None:
        pass

    try:
        document = window.dom.document
        document.events.dragover += DOMEventHandler(ignore, prevent_default=True)
        document.events.drop += DOMEventHandler(on_drop, prevent_default=True, stop_propagation=True)
    except Exception:
        pass


def _log_when_windowless() -> None:
    """pythonw has no console: keep errors in %LOCALAPPDATA%\\PianoNotesStudio\\app.log."""
    if sys.stderr is not None and sys.stdout is not None:
        return
    from .prefs import home

    try:
        folder = home()
        folder.mkdir(parents=True, exist_ok=True)
        log = open(folder / "app.log", "a", encoding="utf-8", buffering=1)
    except OSError:
        return
    sys.stdout = sys.stdout or log
    sys.stderr = sys.stderr or log


def main(argv: list[str] | None = None) -> None:
    _log_when_windowless()
    parser = argparse.ArgumentParser(prog="piano_studio", description=APP_NAME)
    parser.add_argument("file", nargs="?", help="a WAV recording or result JSON to open")
    parser.add_argument("--no-window", action="store_true")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--ui", default=None)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--token", default=None, help=argparse.SUPPRESS)  # fixed token for development
    args = parser.parse_args(argv)

    studio = Studio()
    if args.token:
        studio.token = args.token
    server = StudioServer(studio, args.port)
    server.start()
    studio.warm_up()
    if args.file:
        try:
            studio.api_open_path({"path": args.file})
        except Exception as error:  # the window still opens; the file can be opened again from there
            print(f"Cannot open {args.file}: {error}", file=sys.stderr)
    url = server.url()
    if args.ui:
        url = f"{args.ui.rstrip('/')}/#t={studio.token}&api={server.port}"

    if args.no_window:
        print(f"{APP_NAME} running at {url}", flush=True)
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            pass
        finally:
            server.stop()
            studio.close()
        return

    import webview

    _app_id()
    prefs = studio.prefs.get().get("window", {})
    window = webview.create_window(
        APP_NAME, url, width=int(prefs.get("width", 1360)), height=int(prefs.get("height", 880)),
        min_size=(1000, 660), background_color="#f5f6f8", maximized=bool(prefs.get("maximized")),
        text_select=False, zoomable=False)
    studio.dialogs.window = window

    size = {"width": int(prefs.get("width", 1360)), "height": int(prefs.get("height", 880)),
            "maximized": bool(prefs.get("maximized"))}

    def on_resized(width, height) -> None:
        if not size["maximized"]:
            size["width"], size["height"] = int(width), int(height)

    def on_maximized() -> None:
        size["maximized"] = True

    def on_restored() -> None:
        size["maximized"] = False

    def on_loaded() -> None:
        _install_drop(window, studio)

    def on_closing() -> None:
        studio.prefs.update({"window": size})

    window.events.resized += on_resized
    window.events.maximized += on_maximized
    window.events.restored += on_restored
    window.events.loaded += on_loaded
    window.events.closing += on_closing
    try:
        # Dashboard exports (CSV, JSON, PNG) are browser downloads; keep page storage (chart choices) between runs.
        webview.settings["ALLOW_DOWNLOADS"] = True
        webview.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = True
        from .prefs import home

        webview.start(debug=args.debug, private_mode=False, storage_path=str(home() / "webview"),
                      icon=str(ICON) if ICON.is_file() else None)
    finally:
        server.stop()
        studio.close()


if __name__ == "__main__":
    sys.exit(main())
