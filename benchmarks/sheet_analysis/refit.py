"""Beat refit benchmark on real performances: do the refits move beats onto the annotated beats?

    python -m benchmarks.sheet_analysis.refit            # all ASAP excerpts with local MIDI
    python -m benchmarks.sheet_analysis.refit --limit 40

For each ASAP excerpt the NumPy analyzer tracks the beats (``suggest``); each refit mode
(off / iterative / sequential) then moves them using the performed notes. Pieces whose
tracked tempo is at another level than the annotation (half/double) are left out, since
no refit can fix that. Reported per mode, over all tracked beats inside the annotation:

  median error   median distance to the nearest annotated beat, in % of a beat
  within 50 ms   share of beats within 50 ms of an annotated beat
  off > 15%      share of beats more than 15% of a beat away (misplaced beat lines)
  worse pieces   pieces where the refit has more misplaced beats than the tracker
"""

import argparse

import numpy as np

from piano_ml.sheet.analyze import suggest
from piano_ml.sheet.refit import refit_beats

from .asap import load

MODES = ("off", "iterative", "sequential")


def beat_errors(beats: np.ndarray, truth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Seconds and beat fractions from each beat inside the annotation to the nearest annotated beat."""
    inside = beats[(beats >= truth[0]) & (beats <= truth[-1])]
    index = np.clip(np.searchsorted(truth, inside), 1, len(truth) - 1)
    left, right = truth[index - 1], truth[index]
    nearest = np.where(inside - left < right - inside, left, right)
    seconds = np.abs(inside - nearest)
    return seconds, seconds / (right - left)


def run(limit: int | None = None) -> dict:
    pieces = load()
    if limit:
        pieces = pieces[:limit]
    totals = {mode: {"seconds": [], "fractions": [], "worse": 0} for mode in MODES}
    used = 0
    for piece in pieces:
        found = suggest(piece["result"])
        tracked = np.asarray(found.beat_times, dtype=float)
        truth = piece["beats"]
        if len(tracked) < 4 or len(truth) < 4:
            continue
        if abs(np.log(np.median(np.diff(tracked)) / np.median(np.diff(truth)))) > np.log(1.15):
            continue  # another tempo level
        used += 1
        beat_ticks = 36 if found.compound else 24
        baseline = None
        for mode in MODES:
            beats = refit_beats(tracked, piece["result"]["notes"], beat_ticks, mode)
            seconds, fractions = beat_errors(beats, truth)
            totals[mode]["seconds"].append(seconds)
            totals[mode]["fractions"].append(fractions)
            misplaced = float(np.mean(fractions > 0.15)) if len(fractions) else 0.0
            if mode == "off":
                baseline = misplaced
            elif misplaced > baseline + 1e-9:
                totals[mode]["worse"] += 1
    summary = {"pieces": used}
    for mode, values in totals.items():
        seconds = np.concatenate(values["seconds"]) if values["seconds"] else np.zeros(0)
        fractions = np.concatenate(values["fractions"]) if values["fractions"] else np.zeros(0)
        summary[mode] = {"median error": float(np.median(fractions)) if len(fractions) else 0.0,
                         "within 50 ms": float(np.mean(seconds <= 0.05)) if len(seconds) else 0.0,
                         "off > 15%": float(np.mean(fractions > 0.15)) if len(fractions) else 0.0,
                         "worse pieces": values["worse"]}
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    summary = run(args.limit)
    print(f"{summary['pieces']} ASAP excerpts at the right tempo level")
    for mode in MODES:
        row = summary[mode]
        print(f"{mode:11s} median error {row['median error']:6.1%}   within 50 ms {row['within 50 ms']:6.1%}"
              f"   off > 15% {row['off > 15%']:6.2%}   worse pieces {row['worse pieces']}")


if __name__ == "__main__":
    main()
