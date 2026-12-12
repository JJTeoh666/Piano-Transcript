"""Optional symbolic beat, bar, meter, key and hand tracking from the notes, with PM2S.

PM2S (Liu, Kong, Benetos, ISMIR 2022: "Performance MIDI-to-Score Conversion by Neural
Beat Tracking"; github.com/cheriell/PM2S, MIT; pretrained weights zenodo.org/records/
10520196, CC-BY-4.0) is a set of convolutional-recurrent models trained on aligned piano
performances and scores (ASAP, A-MAPS, CPM). It reads the note list itself
``(pitch, onset, duration, velocity)``, so it needs no recording and has no audio latency.

Setup (not on PyPI): put the repository in ``third_party/PM2S`` (git-ignored) with its
five checkpoints in ``third_party/PM2S/pm2s/_model_state_dicts/<task>/`` and
``pip install pretty_midi``. Without it the NumPy analyzer is used.

Its beats and downbeats go through the same steps as Beat This!
(``neural_beats.suggest_from_beats``); its key-signature model can replace the onset
analyzer's key, and its hand-part model gives a left/right hand per note.
"""

from __future__ import annotations

import importlib.util
import sys
import threading
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import analyze, neural_beats
from .analyze import KeyGuess, Suggestion

ROOT = Path(__file__).resolve().parents[2] / "third_party" / "PM2S"
CHECKPOINTS = ROOT / "pm2s" / "_model_state_dicts"
_processors: dict[str, object] = {}
_lock = threading.Lock()

# Major-key names of the key model (it predicts key signatures, not modes) as fifths.
KEY_FIFTHS = {"C": 0, "Db": -5, "D": 2, "Eb": -3, "E": 4, "F": -1, "F#": 6, "G": 1,
              "Ab": -4, "A": 3, "Bb": -2, "B": 5}
# Use the PM2S key signature instead of the onset analyzer's key (see the ASAP benchmark).
USE_MODEL_KEY = True


def available() -> bool:
    """True when the PM2S code, its checkpoints, PyTorch and pretty_midi are present."""
    return ((ROOT / "pm2s" / "pm2s.py").is_file() and (CHECKPOINTS / "beat" / "RNNJointBeatModel.pth").is_file()
            and importlib.util.find_spec("torch") is not None and importlib.util.find_spec("pretty_midi") is not None)


def _processor(task: str):
    with _lock:
        if task not in _processors:
            if str(ROOT) not in sys.path:
                sys.path.insert(0, str(ROOT))
            if task == "beat":
                from pm2s.features.beat import RNNJointBeatProcessor as Processor
            elif task == "time_signature":
                from pm2s.features.time_signature import CNNTimeSignatureProcessor as Processor
            elif task == "key_signature":
                from pm2s.features.key_signature import RNNKeySignatureProcessor as Processor
            elif task == "hand_part":
                from pm2s.features.hand_part import RNNHandPartProcessor as Processor
            else:
                raise ValueError(task)
            _processors[task] = Processor()
        return _processors[task]


def note_sequence(notes: list[dict]) -> np.ndarray:
    """(n, 4) array of pitch, onset, duration, velocity sorted by onset, as PM2S reads MIDI."""
    rows = sorted(((n["pitch"], n["start"], max(n["end"] - n["start"], 1e-3), n.get("velocity", 64)) for n in notes),
                  key=lambda row: (row[1], row[0]))
    return np.array(rows, dtype=float).reshape(-1, 4)


ALL_TASKS = ("beat", "time_signature", "key_signature", "hand_part")


def track(notes: list[dict], tasks: tuple[str, ...] = ALL_TASKS) -> dict:
    """PM2S outputs for a note list: beats, downbeats (s), time signature ('4/4' or '3/4'),
    key-signature changes [(time, name)] and hand per note (0 right, 1 left, in onset order).

    Pass ``tasks`` (a subset of ``ALL_TASKS``) to skip models whose outputs are not needed.
    """
    import torch

    seq = note_sequence(notes)
    wanted = set(tasks)
    out: dict = {
        "beats": np.zeros(0, dtype=float),
        "downbeats": np.zeros(0, dtype=float),
        "time_signature": None,
        "keys": [],
        "hands": np.zeros(0, dtype=int),
    }
    with torch.no_grad():
        if "beat" in wanted:
            beats, downbeats = _processor("beat").process_note_seq(seq)
            out["beats"] = np.asarray(beats, dtype=float)
            out["downbeats"] = np.asarray(downbeats, dtype=float)
        if "time_signature" in wanted:
            out["time_signature"] = _processor("time_signature").process_note_seq(seq)
        if "key_signature" in wanted:
            keys = _processor("key_signature").process_note_seq(seq)
            out["keys"] = [(float(t), str(k)) for t, k in keys]
        if "hand_part" in wanted:
            hands = _processor("hand_part").process_note_seq(seq)
            out["hands"] = np.asarray(hands, dtype=int)
    return out


def key_signature(changes: list[tuple[float, str]], end: float) -> int | None:
    """The key signature (fifths) in force for the longest time."""
    held: dict[int, float] = {}
    for (start, name), (next_start, _name) in zip(changes, changes[1:] + [(end, "")]):
        fifths = KEY_FIFTHS.get(name.rstrip("m"))
        if fifths is not None:
            held[fifths] = held.get(fifths, 0.0) + max(0.0, next_start - start)
    return max(held, key=held.get) if held else None


def key_changes(found: dict) -> tuple[tuple[float, int], ...]:
    """Time-ordered ``(time_seconds, fifths)`` local key-signature segments from PM2S."""
    out: list[tuple[float, int]] = []
    for start, name in found.get("keys") or ():
        fifths = KEY_FIFTHS.get(str(name).rstrip("m"))
        if fifths is not None:
            t = round(float(start), 3)
            if not out or out[-1][1] != fifths:
                out.append((t, fifths))
    return tuple(out)


def note_hands(notes: list[dict], found: dict) -> tuple[tuple[float, int, int], ...]:
    """Per-note hand assignments ``(start_s, pitch, hand)`` with 0=right, 1=left."""
    hands = found.get("hands")
    if hands is None or len(hands) != len(notes) or not len(notes):
        return ()
    ordered = sorted(((float(n["start"]), int(n["pitch"])) for n in notes), key=lambda row: (row[0], row[1]))
    return tuple((round(start, 4), pitch, int(hand)) for (start, pitch), hand in zip(ordered, hands))


def model_keys(result: dict, found: dict) -> list[KeyGuess] | None:
    """Key guesses led by the PM2S key signature (mode from the onset analyzer), or None."""
    notes = result.get("notes", [])
    if not USE_MODEL_KEY or not notes:
        return None
    fifths = key_signature(found["keys"], float(max(n["end"] for n in notes)))
    if fifths is None:
        return None
    # Keep the analyzer's mode when its best guess with that signature says minor.
    reference = analyze.detect_keys(notes, result.get("pedals"), top=24)
    same = [k for k in reference if k.fifths == fifths]
    lead = replace(same[0], source="PM2S") if same else KeyGuess(fifths, "major", 0.0, 0.0, source="PM2S")
    return [lead] + [k for k in reference if k.fifths != fifths][:2]


def suggest_from_notes(result: dict, time_signature: tuple[int, int] | None = None,
                       tracked: dict | None = None,
                       constraint_weight: float = analyze.DEFAULT_CONSTRAINT_WEIGHT) -> Suggestion:
    """Like ``analyze.suggest`` but with PM2S beats, bar lines, key signature and hand split.

    ``tracked`` may pass a precomputed ``track`` result instead of running the models.
    """
    notes = result.get("notes", [])
    if len(analyze._onsets(notes).times) < 4:
        return analyze.suggest(result, time_signature, constraint_weight=constraint_weight)
    found = tracked if tracked is not None else track(notes)
    return neural_beats.suggest_from_beats(
        result, found["beats"], found["downbeats"], time_signature,
        keys=model_keys(result, found), split_slow=False,
        hands=note_hands(notes, found), key_changes=key_changes(found),
        prefer_four_four=(found.get("time_signature") == "4/4"),
        constraint_weight=constraint_weight,
    )


def suggest_combined(result: dict, audio=None, time_signature: tuple[int, int] | None = None,
                     tracked: dict | None = None, audio_tracked=None,
                     constraint_weight: float = analyze.DEFAULT_CONSTRAINT_WEIGHT) -> Suggestion:
    """Beat This! beats and bar lines from ``audio`` with the PM2S key signature and hand split.

    This was the best mix on the ASAP benchmark (beat F 0.90, downbeat F 0.83, key
    signature 95%). Without ``audio`` (or ``audio_tracked``) it is ``suggest_from_notes``.
    """
    notes = result.get("notes", [])
    if len(analyze._onsets(notes).times) < 4:
        return analyze.suggest(result, time_signature, constraint_weight=constraint_weight)
    if audio is None and audio_tracked is None:
        found = tracked if tracked is not None else track(notes)
        return suggest_from_notes(result, time_signature, tracked=found, constraint_weight=constraint_weight)
    found = tracked if tracked is not None else track(notes, tasks=("key_signature", "hand_part"))
    beats, downbeats = audio_tracked if audio_tracked is not None else neural_beats.track(audio)
    return neural_beats.suggest_from_beats(
        result, np.asarray(beats, dtype=float) - neural_beats.AUDIO_LATENCY,
        np.asarray(downbeats, dtype=float) - neural_beats.AUDIO_LATENCY,
        time_signature, keys=model_keys(result, found),
        hands=note_hands(notes, found), key_changes=key_changes(found),
        constraint_weight=constraint_weight,
    )
