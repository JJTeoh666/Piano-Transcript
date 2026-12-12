"""Staff analysis on the app's own transcriptions vs the clean MAESTRO MIDI, scored against ASAP.

    python -m benchmarks.sheet_analysis.transcribed [--count 40] [--checkpoint checkpoints/piano-v16-colab.pt]

Everything in ``asap.py`` runs on MAESTRO's recorded MIDI. Here the same excerpts are
transcribed from the recording first, so the analyzers see the extra, missing and split
notes and the release times of a real transcription. Pieces in MAESTRO's validation and
test splits (which the transcriber did not train on) come first and are also summarised
alone. Per source (``midi`` or ``transcribed``) and tracker it reports the ASAP
beat/bar/key scores and notation clutter (events, rests and ties per note, onset
residual, share of written notes shorter than a 16th). Transcriptions are cached
in ``.cache/transcribed/``; writes ``diagnostics/sheet-analysis-transcribed.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from piano_ml.sheet import ScoreSettings, analyze, build_score, neural_beats, pm2s_backend
from piano_ml.sheet.model import DIVISIONS

from . import asap
from .__main__ import f_measure, notation
from .neural import Tracked

CACHE = Path(__file__).resolve().parent / ".cache" / "transcribed"
OUTPUT = asap.PROJECT / "diagnostics" / "sheet-analysis-transcribed.json"
DEFAULT_TRANSCRIBER = asap.PROJECT / "checkpoints" / "piano-v16-colab.pt"


def maestro_splits() -> dict[str, str]:
    rows = csv.DictReader((asap.MAESTRO / "maestro-v3.0.0.csv").open(encoding="utf-8"))
    return {Path(row["midi_filename"]).stem: row["split"] for row in rows}


def select(pieces: list[dict], count: int) -> list[dict]:
    """Up to ``count`` pieces spread over composers: MAESTRO validation/test first, then train.

    Only a few ASAP performances are outside MAESTRO's training split, so training pieces
    fill the rest; the transcriber has seen those, so their transcriptions are optimistic
    (``split`` is kept per piece and the held-out ones are also summarised alone).
    """
    splits = maestro_splits()
    for piece in pieces:
        piece["maestro_split"] = splits.get(Path(piece["midi"]).stem, "unknown")
    chosen: list[dict] = []
    seen: set[str] = set()
    for held_out in (True, False):
        by_composer: dict[str, list[dict]] = defaultdict(list)
        for piece in pieces:
            if (piece["maestro_split"] in ("validation", "test")) == held_out and piece["midi"] not in seen:
                by_composer[piece["composer"]].append(piece)
        while len(chosen) < count and any(by_composer.values()):
            for composer in sorted(by_composer):
                group = by_composer[composer]
                while group and group[0]["midi"] in seen:
                    group.pop(0)
                if group and len(chosen) < count:
                    piece = group.pop(0)
                    seen.add(piece["midi"])
                    chosen.append(piece)
    return chosen


def transcribe(piece: dict, checkpoint: Path) -> dict:
    import soundfile

    from piano_ml.inference import transcribe_audio

    name = f"{Path(piece['midi']).stem}-{piece['start']:.1f}-{checkpoint.stem}"
    cached = CACHE / f"{name}.pkl"
    if cached.is_file():
        return pickle.loads(cached.read_bytes())
    CACHE.mkdir(parents=True, exist_ok=True)
    wav = Path(piece["midi"]).with_suffix(".wav")
    info = soundfile.info(str(wav))
    first = int(piece["start"] * info.samplerate)
    count = int((piece["end"] - piece["start"] + 1.0) * info.samplerate)
    signal, rate = soundfile.read(str(wav), dtype="float32", start=first, frames=count)
    excerpt = CACHE / f"{name}.wav"
    soundfile.write(str(excerpt), signal, rate)
    found = transcribe_audio(excerpt, checkpoint)
    excerpt.unlink()
    result = {"duration": found["duration"], "chords": [],
              "notes": [{"pitch": int(n["pitch"]), "start": float(n["start"]), "end": float(n["end"]),
                         "velocity": int(n.get("velocity", 64)), "confidence": float(n.get("confidence", 1.0))}
                        for n in found["notes"]],
              "pedals": [{"start": float(p["start"]), "end": float(p["end"])} for p in found.get("pedals", [])]}
    cached.write_bytes(pickle.dumps(result))
    return result


def note_f1(found: list[dict], truth: list[dict], tolerance: float = 0.05) -> float:
    """Onset-only note F-measure (same pitch, start within 50 ms)."""
    by_pitch: dict[int, list[float]] = defaultdict(list)
    for note in truth:
        by_pitch[note["pitch"]].append(note["start"])
    hits = 0
    for pitch, starts in by_pitch.items():
        guesses = sorted(n["start"] for n in found if n["pitch"] == pitch)
        used = set()
        for start in sorted(starts):
            best = min((i for i, g in enumerate(guesses) if i not in used and abs(g - start) <= tolerance),
                       key=lambda i: abs(guesses[i] - start), default=None)
            if best is not None:
                used.add(best)
                hits += 1
    return 2 * hits / max(1, len(found) + len(truth))


def short_events(result: dict, settings: ScoreSettings) -> float:
    """Share of written note events shorter than a 16th (32nds, 16th triplets and shorter)."""
    score = build_score(result, settings)
    events = [e for m in score.measures for voice in m.voices.values() for e in voice if e.pitches and not e.hidden]
    return float(np.mean([e.duration < DIVISIONS // 4 for e in events])) if events else 0.0


def analyse(piece: dict, result: dict, audio_beats, pm2s_found: dict | None) -> dict:
    found = {"numpy": analyze.suggest(result)}
    if audio_beats is not None:
        found["beat_this"] = neural_beats.suggest_from_audio(result, None, tracked=audio_beats)
    if pm2s_found is not None:
        found["pm2s"] = pm2s_backend.suggest_from_notes(result, tracked=pm2s_found)
        if audio_beats is not None:
            found["beat_this+pm2s"] = pm2s_backend.suggest_combined(result, tracked=pm2s_found,
                                                                    audio_tracked=audio_beats)
    out = {}
    for label, suggestion in found.items():
        row = asap.score(piece, suggestion.bpm, suggestion.beat_times, suggestion.downbeat_times,
                         suggestion.time_signature, suggestion.key.fifths)
        settings = ScoreSettings(bpm=suggestion.bpm, key_fifths=suggestion.key.fifths, mode=suggestion.key.mode,
                                 time_signature=suggestion.time_signature, offset_seconds=suggestion.offset_seconds,
                                 beat_times=tuple(suggestion.beat_times))
        row.update({key: round(value, 4) for key, value in notation(result, settings).items()})
        row["short_notes"] = round(short_events(result, settings), 4)
        out[label] = row
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument("--seconds", type=float, default=90.0)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_TRANSCRIBER)
    args = parser.parse_args()
    pieces = select(asap.load(args.seconds), args.count)
    tracked = Tracked(neural_beats.DEFAULT_CHECKPOINT) if neural_beats.available() else None
    use_pm2s = pm2s_backend.available()
    rows: dict[str, list[dict]] = defaultdict(list)
    per_piece = []
    started = time.time()
    for piece in pieces:
        truth = piece["result"]
        transcribed = transcribe(piece, args.checkpoint)
        audio_beats = None
        if tracked is not None:
            name = f"asap-{Path(piece['midi']).stem}-{piece['start']:.1f}"
            audio = None
            if name not in tracked.data:
                import soundfile
                wav = Path(piece["midi"]).with_suffix(".wav")
                info = soundfile.info(str(wav))
                audio = soundfile.read(str(wav), dtype="float32", start=int(piece["start"] * info.samplerate),
                                       frames=int((piece["end"] - piece["start"] + 1.0) * info.samplerate))
            audio_beats = tracked.get(name, audio)
        held_out = piece["maestro_split"] in ("validation", "test")
        entry = {"composer": piece["composer"], "folder": piece["folder"], "start": round(piece["start"], 2),
                 "maestro_split": piece["maestro_split"],
                 "notes_midi": len(truth["notes"]), "notes_transcribed": len(transcribed["notes"]),
                 "note_f1": round(note_f1(transcribed["notes"], truth["notes"]), 4)}
        for source, result in (("midi", truth), ("transcribed", transcribed)):
            found_pm2s = pm2s_backend.track(result["notes"]) if use_pm2s else None
            scored = analyse(piece, result, audio_beats, found_pm2s)
            entry[source] = scored
            for label, row in scored.items():
                rows[f"{source}/{label}"].append(row)
                if held_out:
                    rows[f"held_out:{source}/{label}"].append(row)
        per_piece.append(entry)
        print(f"{piece['composer'][:12]:12s} {piece['maestro_split']:10s} note F {entry['note_f1']:.3f}", flush=True)
    if tracked is not None:
        tracked.save()
    overall = {}
    for label, items in rows.items():
        summary = asap.summarize(items)
        for key in ("events_per_note", "rests_per_note", "ties_per_note", "residual_ms", "short_notes"):
            summary[key] = round(float(np.mean([r[key] for r in items])), 4)
        overall[label] = summary
    for label, s in sorted(overall.items(), key=lambda kv: (kv[0].startswith("held_out"), kv[0].split("/")[1], kv[0])):
        print(f"{label:37s} n {s['n']:2d} pulse {s['pulse_ok']:.3f} tempo {s['tempo_ok']:.3f} beatF {s['beat_f1']:.3f} "
              f"downF {s.get('downbeat_f1', float('nan')):.3f} meter {s['meter_ok']:.3f} key {s['key_sig']:.3f} "
              f"events {s['events_per_note']:.2f} rests {s['rests_per_note']:.2f} ties {s['ties_per_note']:.2f} "
              f"resid {s['residual_ms']:.1f}ms short {s['short_notes']:.3f}")
    held = [e["note_f1"] for e in per_piece if e["maestro_split"] in ("validation", "test")]
    print(f"{len(pieces)} pieces ({len(held)} held out), mean note F {np.mean([e['note_f1'] for e in per_piece]):.3f} "
          f"(held out {np.mean(held) if held else float('nan'):.3f}), "
          f"{time.time() - started:.0f} s")
    OUTPUT.write_text(json.dumps({"checkpoint": str(args.checkpoint.name), "overall": overall,
                                  "pieces": per_piece}, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
