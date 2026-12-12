"""Triplet benchmark: does the staff notate triplets as triplets and duple notes as duple?

    python -m benchmarks.sheet_analysis.triplets            # 60 synthetic pieces
    python -m benchmarks.sheet_analysis.triplets --quick    # 20 pieces

Each synthetic piece is 4/4 with tempo drift and timing jitter. Every beat follows a
pattern (quarter, eighths, sixteenths, dotted, eighth triplets, triplet quarter-eighth,
triplet eighth-quarter); triplet beats come in passages of 1-4 bars, as in real music,
plus isolated triplet beats. An off-beat note counts as correct when it is written in
the right beat at the intended position (within 0.04 beats); at a wrong tempo level
(half or double beats) the positions differ and the note counts as wrong.

Variants:
  truth beats      true beats and tempo given, only the rhythm decision is tested
  auto-detect      tempo, meter and beats from ``suggest`` (end to end)
for each rhythm grid setting.
"""

import argparse
import math
import random

import numpy as np

from piano_ml.decode import pitch_name
from piano_ml.sheet import ScoreSettings
from piano_ml.sheet.analyze import suggest
from piano_ml.sheet.quantize import quantize

DUPLE = {"quarter": [0], "eighths": [0, 1 / 2], "sixteenths": [0, 1 / 4, 1 / 2, 3 / 4],
         "dotted": [0, 3 / 4], "eighth+2x16th": [0, 1 / 2, 3 / 4]}
TRIPLE = {"triplets": [0, 1 / 3, 2 / 3], "trip-long-short": [0, 2 / 3], "trip-short-long": [0, 1 / 3]}
TOLERANCE = 0.04
KEYS = ("triplet_ok", "triplet", "isolated_ok", "isolated", "duple_ok", "duple")


def make(seed: int, rush: bool = False) -> dict:
    rng = random.Random(seed)
    bpm = rng.uniform(60, 130)
    bars = rng.randint(12, 24)
    beats_total = bars * 4
    drift = rng.uniform(0.0, 0.08)
    jitter = rng.uniform(0.005, 0.035)
    # Players rarely split a beat in exact thirds: a per-piece lean on the 2nd/3rd note.
    uneven = (rng.uniform(-0.04, 0.04), rng.uniform(-0.04, 0.04))
    t, times = 0.5, []
    phase = rng.uniform(0, 6.28)
    for b in range(beats_total + 1):
        times.append(t)
        t += 60 / (bpm * (1 + drift * math.sin(phase + b / 6)))
    times = np.array(times)
    if rush:
        # Human rushing/dragging: a few short episodes where the beats run 50-150 ms early or
        # late for 2-6 beats and then come back, plus an occasional lasting shift (a breath).
        rush_rng = random.Random(seed * 7919 + 1)
        for _ in range(max(1, bars // 5)):
            centre = rush_rng.randrange(2, beats_total - 2)
            size = rush_rng.choice((-1, 1)) * rush_rng.uniform(0.05, 0.15)
            width = rush_rng.uniform(1.0, 3.0)
            index = np.arange(len(times))
            times = times + size * np.exp(-0.5 * ((index - centre) / width) ** 2)
        if rush_rng.random() < 0.5:
            step_at = rush_rng.randrange(4, beats_total - 2)
            times[step_at:] += rush_rng.uniform(0.08, 0.2)
        times = np.maximum.accumulate(times)
    # Triplet passages of 1-4 bars, plus isolated triplet beats.
    triplet_share = rng.choice([0.0, 0.2, 0.4, 0.7])
    kinds = []
    bar = 0
    while bar < bars:
        length = rng.randint(1, 4)
        triple = rng.random() < triplet_share
        for _ in range(min(length, bars - bar) * 4):
            if triple:
                kinds.append(rng.choice(["triplets", "triplets", "triplets", "trip-long-short", "trip-short-long"]))
            else:
                kinds.append("triplets" if rng.random() < triplet_share * 0.1 else
                             rng.choice(["quarter", "eighths", "eighths", "sixteenths", "dotted", "eighth+2x16th"]))
        bar += length
    tonic = rng.randrange(12)
    notes, truth = [], []
    for b, kind in enumerate(kinds):
        period = times[b + 1] - times[b]
        positions = TRIPLE.get(kind) or DUPLE[kind]
        root = 48 + tonic + [0, 5, 7, 9][(b // 4) % 4]
        for k, position in enumerate(positions):
            intended = times[b] + position * period
            played = position + (uneven[0] if abs(position - 1 / 3) < 1e-6 else uneven[1] if abs(position - 2 / 3) < 1e-6 else 0)
            following = positions[k + 1] if k + 1 < len(positions) else 1.0
            end = times[b] + following * period - 0.02
            start = times[b] + played * period + rng.gauss(0, jitter)
            pitch = root + 12 + [0, 4, 7, 12, 16][k % 5]
            notes.append({"pitch": pitch, "start": max(0.0, start), "end": end, "velocity": 60 + (12 if k == 0 else 0),
                          "confidence": 1.0, "name": pitch_name(pitch)})
            if position:
                isolated = kind in TRIPLE and all(kinds[j] not in TRIPLE for j in (b - 1, b + 1) if 0 <= j < len(kinds))
                truth.append((pitch, intended, period, kind in TRIPLE, isolated))
        if b % 2 == 0:  # left hand: half-note bass
            notes.append({"pitch": root - 12, "start": times[b] + rng.gauss(0, jitter), "end": times[min(b + 2, beats_total)] - 0.03,
                          "velocity": 70, "confidence": 1.0, "name": pitch_name(root - 12)})
    notes.sort(key=lambda n: n["start"])
    result = {"duration": float(times[-1] + 0.5), "notes": notes, "chords": [], "pedals": []}
    return {"result": result, "beats": times, "bpm": bpm, "truth": truth}


def score_piece(piece: dict, settings: ScoreSettings) -> dict:
    """Count off-beat notes written in the right slot of the right beat.

    The written onset (ticks) is mapped to a beat position through the score's own beat
    grid, and the intended note to a position through the true beats. A note is right
    when both name the same beat and the same position (within 0.04 beat), so a correct
    triplet is not marked wrong just because a tracked beat is a few ms off.
    """
    quantized = quantize(piece["result"], settings)
    beat_ticks = settings.beat_ticks
    true_beats = piece["beats"]
    by_pitch: dict[int, list[int]] = {}
    for note in quantized.notes:
        by_pitch.setdefault(note.pitch, []).append(note.start)
    counts = dict.fromkeys(KEYS, 0)
    for pitch, intended, period, triple, isolated in piece["truth"]:
        index = int(np.searchsorted(true_beats, intended, side="right") - 1)
        true_position = index + (intended - true_beats[index]) / period
        best = 1e9
        for tick in by_pitch.get(pitch, []):
            # Written position in tracked beats, aligned to true beats by the beat it starts in.
            written_seconds = float(quantized.time_map.seconds(tick // beat_ticks * beat_ticks))
            beat = int(np.argmin(np.abs(true_beats - written_seconds)))
            position = beat + (tick % beat_ticks) / beat_ticks
            best = min(best, abs(position - true_position))
        for key in (("triplet",) + (("isolated",) if isolated else ())) if triple else ("duple",):
            counts[key] += 1
            counts[key + "_ok"] += best < TOLERANCE
    return counts


def run(count: int, rush: bool = False, refits: tuple[str, ...] = ("off",),
        grids: tuple[str, ...] = ("16th", "16th + triplets"),
        modes: tuple[str, ...] = ("truth beats", "auto-detect")) -> dict:
    variants = {}
    pieces = [make(seed, rush) for seed in range(count)]
    found_cache = {}
    for grid, mode, refit in ((g, m, r) for g in grids for m in modes for r in refits):
        total = dict.fromkeys(KEYS, 0)
        for piece in pieces:
            if mode == "truth beats":
                settings = ScoreSettings(bpm=piece["bpm"], grid=grid, beat_times=tuple(piece["beats"]),
                                         offset_seconds=float(piece["beats"][0]), beat_refit=refit)
            else:
                key = id(piece)
                if key not in found_cache:
                    found_cache[key] = suggest(piece["result"])
                found = found_cache[key]
                settings = ScoreSettings(bpm=found.bpm, key_fifths=found.key.fifths, mode=found.key.mode,
                                         time_signature=found.time_signature, offset_seconds=found.offset_seconds,
                                         grid=grid, beat_times=tuple(found.beat_times), beat_refit=refit)
            for key, value in score_piece(piece, settings).items():
                total[key] += value
        name = f"{grid} / {mode}" + (f" / refit {refit}" if len(refits) > 1 or refit != "off" else "")
        variants[name] = {
            "triplet notes right": total["triplet_ok"] / max(1, total["triplet"]),
            "duple notes right": total["duple_ok"] / max(1, total["duple"]),
            "isolated triplets right": total["isolated_ok"] / max(1, total["isolated"]),
            "triplet notes": total["triplet"], "duple notes": total["duple"]}
    return variants


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--rush", action="store_true", help="add rushing/dragging episodes and a phase shift")
    parser.add_argument("--refit", default="off", help="comma list of beat refit modes: off,iterative,sequential")
    parser.add_argument("--grids", default="16th,16th + triplets")
    args = parser.parse_args()
    rows = run(20 if args.quick else 60, rush=args.rush, refits=tuple(args.refit.split(",")),
               grids=tuple(args.grids.split(",")))
    for name, row in rows.items():
        print(f"{name:52s} triplets right {row['triplet notes right']:6.1%}  (isolated {row['isolated triplets right']:6.1%})"
              f"   duple right {row['duple notes right']:6.1%}"
              f"   ({row['triplet notes']} / {row['duple notes']} off-beat notes)")


if __name__ == "__main__":
    main()
