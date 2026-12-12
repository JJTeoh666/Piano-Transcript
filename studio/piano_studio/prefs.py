"""Small per-user preferences file (last model, folders, recent files, layout, theme)."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

DEFAULTS = {
    "model": None,
    "theme": "light",
    "recent": [],
    "audio_dir": None,
    "export_dir": None,
    "analysis": {"use_model_thresholds": True, "frame": 0.5, "onset": 0.5, "offset": 0.5, "overlap": 2,
                 "overlap_blend": "weighted", "normalize_quiet": False, "compensate_velocity": True,
                 "device": "auto"},
    "view": {"note_names": False, "pedal_marks": True, "dynamics": False, "zoom": 100, "panel": True,
             "volume": 70, "gain": 0},
    "sheet": {"beat_this": False, "pm2s": False, "refit": "off", "grid": "32nd + triplets",
              "follow_beats": True, "pedal_simplify": True, "constraint_weight": 1.0, "min_note_ms": 20.0},
    "window": {"width": 1360, "height": 880, "maximized": False},
}
RECENT_LIMIT = 10


def home() -> Path:
    override = os.environ.get("PIANO_STUDIO_HOME")
    if override:
        return Path(override)
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(base) / "PianoNotesStudio"


class Prefs:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or home() / "prefs.json"
        self._lock = threading.Lock()
        self.values = _merge(DEFAULTS, {})
        try:
            self.values = _merge(DEFAULTS, json.loads(self.path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass

    def get(self) -> dict:
        with self._lock:
            return json.loads(json.dumps(self.values))

    def update(self, changes: dict) -> dict:
        with self._lock:
            self.values = _merge(self.values, changes or {})
            self._save()
            return json.loads(json.dumps(self.values))

    def add_recent(self, path: str, kind: str) -> dict:
        with self._lock:
            entries = [item for item in self.values.get("recent", []) if item.get("path") != path]
            entries.insert(0, {"path": path, "kind": kind, "name": Path(path).name})
            self.values["recent"] = entries[:RECENT_LIMIT]
            self._save()
            return json.loads(json.dumps(self.values))

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temp = self.path.with_suffix(".tmp")
            temp.write_text(json.dumps(self.values, indent=2), encoding="utf-8")
            temp.replace(self.path)
        except OSError:
            pass  # preferences are a convenience; never fail an action over them


def _merge(base: dict, extra: dict) -> dict:
    merged = json.loads(json.dumps(base))
    for key, value in (extra or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged
