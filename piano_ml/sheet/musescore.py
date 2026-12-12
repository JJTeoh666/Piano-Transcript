"""Find MuseScore and open an exported score in it."""

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

_CANDIDATES = (
    r"MuseScore 4\bin\MuseScore4.exe",
    r"MuseScore 3\bin\MuseScore3.exe",
)


def find_musescore() -> Path | None:
    """Path of an installed MuseScore executable, or None."""
    override = os.environ.get("PIANO_MUSESCORE")
    if override and Path(override).is_file():
        return Path(override)
    for name in ("MuseScore4", "mscore4portable", "mscore", "musescore", "MuseScore3"):
        found = shutil.which(name)
        if found:
            return Path(found)
    for root in {os.environ.get(variable) for variable in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)")}:
        if not root:
            continue
        for candidate in _CANDIDATES:
            path = Path(root) / candidate
            if path.is_file():
                return path
    mac = Path("/Applications/MuseScore 4.app/Contents/MacOS/mscore")
    return mac if mac.is_file() else None


def temporary_score_path(title: str) -> Path:
    folder = Path(tempfile.gettempdir()) / "piano-notes-studio"
    folder.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^\w\- ]+", "", title).strip() or "score"
    return folder / f"{stem}.musicxml"


def open_in_musescore(path: str | os.PathLike, executable: Path | None = None) -> subprocess.Popen:
    executable = executable or find_musescore()
    if executable is None:
        raise FileNotFoundError("MuseScore was not found. Install MuseScore Studio or set PIANO_MUSESCORE.")
    return subprocess.Popen([str(executable), str(path)], stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
