"""Compare trained V12.2/V12.3 on the same validation audio and MIDI.

Run with ``python -m diagnostics.compare_v122_v123 --help``. Both checkpoints
must have completed training; this tool performs no training or calibration.
Each checkpoint keeps its learned thresholds and saved event decoder policy.
"""

from collections import defaultdict
from types import SimpleNamespace

import numpy as np

from diagnostics import compare_v121_v122 as common
from piano_ml.model import V122_ARCHITECTURE, V123_ARCHITECTURE


ARCHITECTURES = {"12.2": V122_ARCHITECTURE, "12.3": V123_ARCHITECTURE}


def duplicate_event_count(notes, maximum_seconds=.06):
    """Count close same-pitch event pairs, including genuine rapid repetitions."""
    starts = defaultdict(list)
    for note in notes:
        starts[int(note["pitch"])].append(note["start"])
    count = 0
    for times in starts.values():
        times.sort()
        first = 0
        for last, time in enumerate(times):
            while time - times[first] > maximum_seconds + 1e-9:
                first += 1
            count += last - first
    return count


def repeated_reference_notes(notes, maximum_seconds=.12):
    """Return both members of each close consecutive same-pitch reference pair."""
    by_pitch = defaultdict(list)
    for note in notes:
        by_pitch[int(note["pitch"])].append(note)
    repeated = []
    for pitch in sorted(by_pitch):
        sequence = sorted(by_pitch[pitch], key=lambda note: (note["start"], note["end"]))
        selected = set()
        for index in range(1, len(sequence)):
            if sequence[index]["start"] - sequence[index - 1]["start"] <= maximum_seconds + 1e-9:
                selected.update((index - 1, index))
        repeated.extend(note for index, note in enumerate(sequence) if index in selected)
    return repeated


def empty_totals():
    return {**common.empty_totals(), "duplicate_event_count": 0,
            "repeated_note_reference_count": 0, "repeated_note_matched_count": 0,
            "onset_timing_errors": [], "offset_timing_errors": []}


def score_recording(reference_notes, reference_pedals, events, probabilities, duration, clipped=False):
    totals, exclusions = common.score_recording(
        reference_notes, reference_pedals, events, probabilities, duration, clipped)
    truth, guesses, _, _, _ = common.scoring_events(
        reference_notes, reference_pedals, events, duration, clipped)
    pairs = common.onset_pairs(truth, guesses)
    repeated = repeated_reference_notes(truth)
    totals.update(duplicate_event_count=duplicate_event_count(guesses),
                  repeated_note_reference_count=len(repeated),
                  repeated_note_matched_count=len(common.onset_pairs(repeated, guesses)),
                  onset_timing_errors=[predicted["start"] - actual["start"] for actual, predicted in pairs],
                  offset_timing_errors=[predicted["end"] - actual["end"] for actual, predicted in pairs])
    return totals, exclusions


def summarize(totals):
    result = common.summarize(totals)
    reference_count = totals["repeated_note_reference_count"]
    result.update(duplicate_event_count=int(totals["duplicate_event_count"]),
                  repeated_note_reference_count=int(reference_count),
                  repeated_note_matched_count=int(totals["repeated_note_matched_count"]),
                  repeated_note_recall=(totals["repeated_note_matched_count"] / reference_count
                                        if reference_count else None))
    result["note_timing"] = {
        "onset_matched_notes": len(totals["onset_timing_errors"]),
        "onset_mae_seconds": (float(np.mean(np.abs(totals["onset_timing_errors"])))
                              if totals["onset_timing_errors"] else None),
        "offset_mae_seconds": (float(np.mean(np.abs(totals["offset_timing_errors"])))
                               if totals["offset_timing_errors"] else None)}
    return result


METRICS = SimpleNamespace(
    empty_totals=empty_totals, score_recording=score_recording, summarize=summarize,
    metric_definitions={
        "duplicate_event_count": "All predicted same-pitch event pairs with onset separation <= 60 ms, after clip-boundary exclusions. These are duplicate candidates, not confirmed false positives; genuine rapid repetitions also count.",
        "repeated_note_recall": "Reference notes belonging to consecutive same-pitch onset pairs <= 120 ms apart; exact pitch and onset <= 50 ms with maximum-cardinality one-to-one matching. Pooled matched/reference counts; null if no eligible references.",
        "note_timing": "Mean absolute onset and offset errors on the same onset-matched note pairs; offset errors include wrongly estimated durations. Null when no onset-matched notes exist.",
        "event_policy": "Each model uses its saved target/loss policy and decoder profile, with legacy semantics when checkpoint metadata is absent. No common decoder override or threshold recalibration.",
        "undefined": "Undefined F1 is zero; duration/timing statistics and repeated-note recall are null without eligible reference/matched notes."},
    warnings=[
        "V12.2 and V12.3 share sustain-extended references, but their training targets, event losses and decoder policies can differ. Checkpoint comparisons do not isolate any one change.",
        "duplicate_event_count is a count of close same-pitch candidate pairs, not a confirmed duplicate-error count; inspect repeated_note_recall alongside it."])


def compare(args):
    return common.compare(args, architectures=ARCHITECTURES, metrics=METRICS)


def parser():
    return common.parser(architectures=ARCHITECTURES, description=__doc__)


def main(argv=None):
    arguments = parser().parse_args(argv)
    try:
        compare(arguments)
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
