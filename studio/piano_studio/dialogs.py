"""Native file dialogs through the pywebview window (absent when running in a plain browser)."""

from __future__ import annotations

from pathlib import Path

from . import PROJECT

FILTERS = {
    "open": ("Piano recording or result (*.wav;*.json)", "WAV recording (*.wav)", "Result JSON (*.json)"),
    "audio": ("WAV recording (*.wav)",),
    "json": ("Result JSON (*.json)",),
    "model": ("PyTorch checkpoint (*.pt;*.pth)",),
    "musicxml": ("MusicXML (*.musicxml)", "XML (*.xml)"),
    "midi": ("MIDI (*.mid)",),
    "pdf": ("PDF (*.pdf)",),
    "wav": ("WAV audio (*.wav)",),
}


class Dialogs:
    def __init__(self) -> None:
        self.window = None  # set by __main__ once the pywebview window exists

    @property
    def available(self) -> bool:
        return self.window is not None

    def open(self, kind: str, directory: str | None = None) -> str | None:
        if self.window is None:
            return None
        import webview

        default = PROJECT / ("checkpoints" if kind == "model" else "data")
        folder = directory if directory and Path(directory).is_dir() else str(default if default.is_dir() else PROJECT)
        chosen = self.window.create_file_dialog(webview.FileDialog.OPEN, directory=folder,
                                                file_types=FILTERS.get(kind, FILTERS["open"]))
        return str(chosen[0]) if chosen else None

    def save(self, kind: str, filename: str, directory: str | None = None) -> str | None:
        if self.window is None:
            return None
        import webview

        folder = directory if directory and Path(directory).is_dir() else str(Path.home() / "Documents")
        chosen = self.window.create_file_dialog(webview.FileDialog.SAVE, directory=folder, save_filename=filename,
                                                file_types=FILTERS.get(kind, ()))
        if not chosen:
            return None
        return str(chosen[0] if isinstance(chosen, (list, tuple)) else chosen)
