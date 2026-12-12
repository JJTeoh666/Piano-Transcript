"""Benchmark sheet-music suggestions: previous vs current analyzer.

    python -m benchmarks.sheet_analysis            # print both, write diagnostics JSON
    python -m benchmarks.sheet_analysis --quick    # fewer pieces, no JSON

Synthetic set (known truth): tempo, beat F-measure, downbeats, meter, key.
MAESTRO (local MIDI): key accuracy on titles that name a key, onset distance from the
suggested beat grid, and notation cleanliness after quantization.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from piano_ml.sheet import ScoreSettings, build_score
from piano_ml.sheet import analyze as current
from piano_ml.sheet.spelling import tonic_pc

from . import previous_analyzer as previous
from . import maestro, synth

PROJECT = Path(__file__).resolve().parents[2]
OUTPUT = PROJECT / "diagnostics" / "sheet-analysis-before-after.json"
EQUIVALENT_METERS = ({(2, 4), (4, 4)}, {(6, 8), (12, 8)})


def f_measure(estimated, reference, tolerance=0.07) -> float:
    estimated, reference = np.asarray(estimated), np.asarray(reference)
    if not len(estimated) or not len(reference):
        return 0.0
    used, hits = set(), 0
    for value in reference:
        index = int(np.argmin(np.abs(estimated - value)))
        if abs(estimated[index] - value) <= tolerance and index not in used:
            used.add(index)
            hits += 1
    if not hits:
        return 0.0
    precision, recall = hits / len(estimated), hits / len(reference)
    return 2 * precision * recall / (precision + recall)


def meter_of(suggestion) -> tuple[int, int]:
    return tuple(getattr(suggestion, "time_signature", None) or (4, 4))


def beats_of(suggestion, result) -> np.ndarray:
    if getattr(suggestion, "beat_times", None):
        return np.asarray(suggestion.beat_times)
    numerator, denominator = meter_of(suggestion)
    period = 60.0 / suggestion.bpm * (1.5 if denominator == 8 and numerator % 3 == 0 else 1)
    return np.arange(suggestion.offset_seconds % period, result["duration"], period)


def downbeats_of(suggestion, result) -> np.ndarray:
    if getattr(suggestion, "beat_times", None):
        return np.asarray(suggestion.downbeat_times)
    numerator, denominator = meter_of(suggestion)
    per_bar = numerator // 3 if denominator == 8 else numerator
    period = 60.0 / suggestion.bpm * (1.5 if denominator == 8 else 1)
    return np.arange(suggestion.offset_seconds, result["duration"], period * per_bar)


def grid_error(suggestion, result) -> float:
    beats = beats_of(suggestion, result)
    return current.grid_error(np.array(sorted(note["start"] for note in result["notes"])), beats)


def synthetic(module, count: int) -> tuple[dict, list]:
    stats = {"tempo": [], "tempo_oct": [], "beatf1": [], "down": [], "meter": [], "meter_family": [], "key": []}
    rows = []
    for seed in range(count):
        truth = synth.make(seed)
        result = truth["result"]
        suggestion = module.suggest(result)
        meter = meter_of(suggestion)
        ratio = suggestion.bpm / truth["quarter_bpm"]
        stats["tempo"].append(abs(ratio - 1) < 0.06)
        stats["tempo_oct"].append(min(abs(ratio * k - 1) for k in (0.5, 1, 2, 1 / 1.5, 1.5, 3, 1 / 3)) < 0.06)
        stats["beatf1"].append(f_measure(beats_of(suggestion, result), truth["beats"]))
        stats["down"].append(f_measure(downbeats_of(suggestion, result), truth["downbeats"], 0.1) > 0.5)
        stats["meter"].append(meter == tuple(truth["meter"]) or
                              any({meter, tuple(truth["meter"])} <= group for group in EQUIVALENT_METERS))
        family = lambda m: "duple" if m[0] in (2, 4, 6, 12) else "triple"  # noqa: E731
        stats["meter_family"].append(family(meter) == family(truth["meter"]))
        stats["key"].append((tonic_pc(suggestion.key.fifths, suggestion.key.mode), suggestion.key.mode) == truth["key"])
        rows.append([truth["style"], list(truth["meter"]), round(truth["quarter_bpm"], 1), suggestion.bpm,
                     list(meter), round(stats["beatf1"][-1], 2), bool(stats["down"][-1])])
    return {name: round(float(np.mean(values)), 3) for name, values in stats.items()}, rows


def keys(module, pieces) -> tuple[float, list]:
    hits, rows = [], []
    for piece in pieces:
        notes, pedals = piece["result"]["notes"], piece["result"].get("pedals")
        guess = (module.detect_keys(notes, pedals) if module is current else module.detect_keys(notes))[0]
        ok = (tonic_pc(guess.fifths, guess.mode), guess.mode) == piece["key"]
        hits.append(ok)
        rows.append([piece["title"], ok, guess.name])
    return round(float(np.mean(hits)), 3), rows


def notation(result, settings) -> dict:
    score = build_score(result, settings)
    events = [e for m in score.measures for voice in m.voices.values() for e in voice if not e.hidden]
    struck = max(1, score.note_count)
    rests = [e for e in events if not e.pitches and not e.measure_rest]
    ties = sum(len(e.ties_out) for e in events if e.pitches)
    written = np.array(sorted(score.tick_seconds(m.start + e.offset) for m in score.measures
                              for voice in m.voices.values() for e in voice
                              if e.pitches and not set(e.pitches) <= e.ties_in))
    starts = np.array(sorted(note["start"] for note in result["notes"]))
    index = np.clip(np.searchsorted(written, starts), 1, len(written) - 1)
    residual = np.minimum(np.abs(written[index] - starts), np.abs(written[index - 1] - starts))
    return {"events_per_note": len(events) / struck, "rests_per_note": len(rests) / struck,
            "ties_per_note": ties / struck, "residual_ms": float(np.median(residual) * 1000)}


def maestro_metrics(pieces, step: int) -> dict:
    sample = pieces[::step]
    grid = {"before": [], "after": []}
    rows = {"old_analyzer_constant_tempo": [], "new_constant_tempo": [], "new_follow_tracked_beats": []}
    for piece in sample:
        result = piece["result"]
        old = previous.suggest(result)
        new = current.suggest(result)
        grid["before"].append(grid_error(old, result))
        grid["after"].append(grid_error(new, result))
        rows["old_analyzer_constant_tempo"].append(
            notation(result, ScoreSettings(bpm=old.bpm, offset_seconds=old.offset_seconds)))
        base = dict(bpm=new.bpm, offset_seconds=new.offset_seconds, time_signature=new.time_signature)
        rows["new_constant_tempo"].append(notation(result, ScoreSettings(**base)))
        rows["new_follow_tracked_beats"].append(
            notation(result, ScoreSettings(**base, beat_times=tuple(new.beat_times))))
    summary = {name: {metric: round(float(np.median([row[metric] for row in values])), 3) for metric in values[0]}
               for name, values in rows.items()}
    return {"n": len(sample), "grid_error_median_before": round(float(np.median(grid["before"])), 4),
            "grid_error_median_after": round(float(np.median(grid["after"])), 4), "notation": summary}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="28 synthetic pieces, every 30th MAESTRO piece; no JSON")
    parser.add_argument("--rebuild-cache", action="store_true", help="re-read the MAESTRO MIDI files")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    started = time.time()
    count, step = (28, 30) if args.quick else (84, 6)
    before, _ = synthetic(previous, count)
    after, synthetic_rows = synthetic(current, count)
    pieces = maestro.load(args.rebuild_cache)
    keyed = [piece for piece in pieces if piece["key"]]
    keyed = keyed[::5] if args.quick else keyed
    key_before, _ = keys(previous, keyed)
    key_after, key_rows = keys(current, keyed)
    held_out = keys(current, keyed[1::2])[0]
    report = {
        "date": time.strftime("%Y-%m-%d"),
        "command": "python -m benchmarks.sheet_analysis" + (" --quick" if args.quick else ""),
        "synthetic_set": f"{count} generated pieces (benchmarks/sheet_analysis/synth.py) with known beats/meter/"
                         "downbeat/key: 2/4, 3/4, 4/4, 6/8, 12/8; Alberti, 16th/triplet arpeggios, waltz, chorale, "
                         "melody; 0-12% tempo drift + phrase-end ritardando; 5-25 ms jitter. The previous analyzer "
                         "always assumed 4/4.",
        "synthetic_metrics": "tempo: quarter BPM within 6%; tempo_oct: within 6% allowing x2/x3/x1.5 levels; "
                             "beatf1: beat F-measure +-70 ms; down: downbeat F > 0.5 (+-100 ms); meter: exact "
                             "(2/4~4/4, 6/8~12/8); meter_family: duple vs triple bars",
        "synthetic": {"before": before, "after": after},
        "maestro_keys": {"n": len(keyed), "before": key_before, "after": key_after, "after_held_out_half": held_out,
                         "note": "key named in the MAESTRO title; multi-movement works and Picardy endings make "
                                 "some labels ambiguous. Weights were chosen on the even-indexed half."},
        "maestro_grid_and_notation": maestro_metrics(pieces, step),
        "seconds": round(time.time() - started, 1),
    }
    print(json.dumps(report, indent=1, ensure_ascii=False))
    if not args.quick:
        report["synthetic_rows"] = synthetic_rows
        report["key_rows"] = key_rows
        args.output.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
