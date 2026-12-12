"""Local MAESTRO performances as result dicts, cached after the first read."""

import csv
import pickle
import re
from pathlib import Path

from piano_ml.decode import pitch_name
from piano_ml.midi import read_performance

PROJECT = Path(__file__).resolve().parents[2]
MAESTRO = PROJECT / "data" / "maestro"
CACHE = Path(__file__).resolve().parent / ".cache" / "maestro.pkl"
KEY_IN_TITLE = re.compile(r"\b([A-G])(?:[- ]?(flat|sharp))?[- ](major|minor)\b", re.I)
PITCH_CLASS = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)


def title_key(title: str) -> tuple[int, str] | None:
    """(tonic pitch class, mode) named in a title such as 'Sonata in B-flat Minor'."""
    match = KEY_IN_TITLE.search(title)
    if not match:
        return None
    shift = {"flat": -1, "sharp": 1}.get((match.group(2) or "").lower(), 0)
    return (PITCH_CLASS[match.group(1).upper()] + shift) % 12, match.group(3).lower()


def load(rebuild: bool = False) -> list[dict]:
    """Every locally downloaded MAESTRO piece: title, composer, split, file, key (or None), result."""
    if CACHE.is_file() and not rebuild:
        with CACHE.open("rb") as handle:
            return pickle.load(handle)
    rows = list(csv.DictReader((MAESTRO / "maestro-v3.0.0.csv").open(encoding="utf-8")))
    pieces = []
    for row in rows:
        path = MAESTRO / row["midi_filename"]
        if not path.is_file():
            continue
        notes, pedals = read_performance(path)
        result = {"duration": max(note.end for note in notes), "chords": [],
                  "notes": [{"pitch": n.pitch, "name": pitch_name(n.pitch), "start": n.start, "end": n.end,
                             "velocity": n.velocity, "confidence": 1.0} for n in notes],
                  "pedals": [{"start": p.start, "end": p.end} for p in pedals]}
        pieces.append({"title": row["canonical_title"], "composer": row["canonical_composer"],
                       "split": row["split"], "file": row["midi_filename"],
                       "key": title_key(row["canonical_title"]), "result": result})
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with CACHE.open("wb") as handle:
        pickle.dump(pieces, handle)
    return pieces
