"""Compare trained V12.1/V12.2 checkpoints on identical MAESTRO validation audio.

Run with ``python -m diagnostics.compare_v121_v122 --help``. No checkpoint is
modified and no training or threshold calibration is performed.
"""

import argparse
import hashlib
import json
import math
import tempfile
import time
import wave
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from piano_ml.data import load_records
from piano_ml.decode import decode_outputs, decoder_policy
from piano_ml.inference import get_device, inference_context, load_model, predict_probabilities
from piano_ml.metrics import note_counts, precision_recall_f1, window_note_pairs
from piano_ml.midi import extend_sustain_notes, merge_pedal_intervals, read_performance
from piano_ml.model import HOP_LENGTH, LOW_NOTE, N_NOTES, SAMPLE_RATE, V121_ARCHITECTURE, V122_ARCHITECTURE
from piano_ml.policies import model_event_policy


ARCHITECTURES = {"12.1": V121_ARCHITECTURE, "12.2": V122_ARCHITECTURE}
HEADS = {"frame", "onset", "offset", "velocity", "pedal", "pedal_onset", "pedal_offset"}


def checkpoint_metadata(path, version, architectures=None):
    architectures = ARCHITECTURES if architectures is None else architectures
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing trained V{version} checkpoint: {path}")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if str(saved.get("model_version", "")) != version or saved.get("model_config", {}).get("architecture") != architectures[version]:
        raise ValueError(f"Expected a V{version} checkpoint, received {path}.")
    epoch = saved.get("epoch")
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 1:
        raise ValueError(f"V{version} requires a trained checkpoint with a completed epoch >= 1; {path} has epoch {epoch!r}.")
    if saved.get("note_duration", saved.get("model_config", {}).get("note_duration")) != "sustain_extended":
        raise ValueError(f"V{version} checkpoint must use sustain_extended targets.")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"checkpoint": str(path.resolve()), "sha256": digest,
            "model_version": version, "architecture": architectures[version],
            "completed_epoch": epoch, "model_config": saved["model_config"]}


def matched_pairs(reference, predicted, candidates, errors):
    """Maximum-cardinality matching, then minimum total timing error.

    Inputs are already sorted to make equal-cost cases repeatable. A forbidden
    edge costs more than every possible valid timing error in the assignment.
    """
    if not reference or not predicted:
        return []
    count = min(len(reference), len(predicted))
    maximum = float(errors[candidates].max()) if candidates.any() else 0.0
    penalty = (count + 1) * (maximum + 1)
    rows, columns = linear_sum_assignment(np.where(candidates, errors, penalty))
    return [(int(row), int(column)) for row, column in zip(rows, columns) if candidates[row, column]]


def onset_pairs(reference, predicted):
    pairs = []
    for pitch in sorted({note["pitch"] for note in reference} | {note["pitch"] for note in predicted}):
        truth = sorted((note for note in reference if note["pitch"] == pitch), key=lambda n: (n["start"], n["end"]))
        guess = sorted((note for note in predicted if note["pitch"] == pitch), key=lambda n: (n["start"], n["end"]))
        errors = np.abs(np.array([note["start"] for note in truth])[:, None]
                        - np.array([note["start"] for note in guess])[None, :])
        pairs.extend((truth[row], guess[column]) for row, column in matched_pairs(
            truth, guess, errors <= .05 + 1e-9, errors))
    return pairs


def pedal_offset_counts(reference, predicted):
    errors = np.abs(np.array([event["end"] for event in reference])[:, None]
                    - np.array([event["end"] for event in predicted])[None, :])
    tolerances = np.array([max(.05, .2 * (event["end"] - event["start"])) for event in reference])[:, None]
    count = len(matched_pairs(reference, predicted, errors <= tolerances + 1e-9, errors))
    return count, len(predicted) - count, len(reference) - count


def activity_counts(probabilities, reference, duration):
    probabilities = np.asarray(probabilities)
    if probabilities.ndim != 2 or probabilities.shape[1] != 1:
        raise ValueError("Pedal activity must have shape [frames, 1].")
    timestamps = np.arange(len(probabilities)) * HOP_LENGTH / SAMPLE_RATE
    valid = timestamps < duration
    truth = np.zeros(len(probabilities), dtype=bool)
    for pedal in reference:
        truth |= (timestamps >= pedal["start"]) & (timestamps < pedal["end"])
    guess = probabilities[:, 0] >= .5
    return (int(np.count_nonzero(valid & truth & guess)),
            int(np.count_nonzero(valid & ~truth & guess)),
            int(np.count_nonzero(valid & truth & ~guess)))


def empty_totals():
    return {"onset": np.zeros(3, dtype=np.int64), "note": np.zeros(3, dtype=np.int64),
            "pedal_activity": np.zeros(3, dtype=np.int64),
            "pedal_interval": np.zeros(3, dtype=np.int64),
            "pedal_onset": np.zeros(3, dtype=np.int64),
            "pedal_offset": np.zeros(3, dtype=np.int64),
            "duration_errors": [], "duration_ratios": [],
            "inference_seconds": 0.0, "analysis_seconds": 0.0}


def summarize(totals):
    result = {}
    for name in ("onset", "note", "pedal_activity", "pedal_interval", "pedal_onset", "pedal_offset"):
        counts = totals[name]
        result[name] = {"tp": int(counts[0]), "fp": int(counts[1]), "fn": int(counts[2]),
                        **precision_recall_f1(*counts)}
    errors = totals["duration_errors"]
    ratios = totals["duration_ratios"]
    result["note_duration"] = {
        "onset_matched_notes": len(errors),
        "mae_seconds": float(np.mean(np.abs(errors))) if errors else None,
        "median_signed_seconds": float(np.median(errors)) if errors else None,
        "median_predicted_reference_ratio": float(np.median(ratios)) if ratios else None}
    result.update(inference_seconds=totals["inference_seconds"], analysis_seconds=totals["analysis_seconds"])
    return result


def scoring_events(reference_notes, reference_pedals, events, duration, clipped=False):
    """Prepare the same reference/prediction subsets for all event metrics."""
    truth = [dict(note) for note in reference_notes
             if LOW_NOTE <= int(note["pitch"]) < LOW_NOTE + N_NOTES and note["start"] < duration and note["end"] > 0]
    guesses = list(events["notes"])
    pedals = [{"pitch": 0, **pedal} for pedal in reference_pedals
              if pedal["start"] < duration and pedal["end"] > 0]
    predicted_pedals = [{"pitch": 0, **pedal} for pedal in events.get("pedals", [])]
    before = (len(truth), len(guesses), len(pedals), len(predicted_pedals))
    if clipped:
        truth, guesses = window_note_pairs(truth, guesses, duration)
        pedals, predicted_pedals = window_note_pairs(pedals, predicted_pedals, duration)
    else:
        truth = [{**note, "end": min(note["end"], duration)} for note in truth]
        pedals = [{**pedal, "end": min(pedal["end"], duration)} for pedal in pedals]
    exclusions = dict(zip(("reference_notes", "predicted_notes", "reference_pedals", "predicted_pedals"),
                          (before[0] - len(truth), before[1] - len(guesses),
                           before[2] - len(pedals), before[3] - len(predicted_pedals))))
    return truth, guesses, pedals, predicted_pedals, exclusions


def score_recording(reference_notes, reference_pedals, events, probabilities, duration, clipped=False):
    """Score one performance, retaining artificial-boundary exclusions in output."""
    truth, guesses, pedals, predicted_pedals, exclusions = scoring_events(
        reference_notes, reference_pedals, events, duration, clipped)
    totals = empty_totals()
    totals["onset"] += note_counts(truth, guesses, offsets=False)
    totals["note"] += note_counts(truth, guesses, offsets=True)
    for actual, predicted in onset_pairs(truth, guesses):
        actual_duration = actual["end"] - actual["start"]
        if actual_duration > 0:
            predicted_duration = predicted["end"] - predicted["start"]
            totals["duration_errors"].append(predicted_duration - actual_duration)
            totals["duration_ratios"].append(predicted_duration / actual_duration)
    totals["pedal_activity"] += activity_counts(probabilities["pedal"], reference_pedals, duration)
    totals["pedal_interval"] += note_counts(pedals, predicted_pedals, offsets=True)
    totals["pedal_onset"] += note_counts(pedals, predicted_pedals, offsets=False)
    totals["pedal_offset"] += pedal_offset_counts(pedals, predicted_pedals)
    return totals, exclusions


def _audio_info(path):
    with wave.open(str(path), "rb") as source:
        if source.getsampwidth() != 2 or source.getcomptype() != "NONE":
            raise ValueError(f"Expected uncompressed 16-bit PCM WAV: {path}")
        return source.getnframes() / source.getframerate()


def _first_clip(source_path, destination, seconds):
    with wave.open(str(source_path), "rb") as source, wave.open(str(destination), "wb") as target:
        target.setparams(source.getparams())
        remaining = min(source.getnframes(), int(round(seconds * source.getframerate())))
        if remaining < 1:
            raise ValueError("--seconds is shorter than one source-audio sample.")
        while remaining:
            count = min(remaining, 65536)
            target.writeframesraw(source.readframes(count))
            remaining -= count


def compare(args, *, architectures=None, metrics=None):
    architectures = ARCHITECTURES if architectures is None else architectures
    versions = tuple(architectures)
    if len(versions) != 2:
        raise ValueError("Comparison requires exactly two model versions.")
    totals_factory = empty_totals if metrics is None else metrics.empty_totals
    score_function = score_recording if metrics is None else metrics.score_recording
    summarize_function = summarize if metrics is None else metrics.summarize
    if args.max_files is not None and args.max_files < 1:
        raise ValueError("--max-files must be positive.")
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0):
        raise ValueError("--seconds must be positive and finite.")
    if not math.isfinite(args.min_note_seconds) or args.min_note_seconds < 0:
        raise ValueError("--min-note-seconds must be finite and nonnegative.")
    if not isinstance(args.release_frames, int) or args.release_frames < 2:
        raise ValueError("--release-frames must be at least two.")
    paths = {version: Path(getattr(args, "v" + version.replace(".", ""))) for version in versions}
    if Path(args.output).resolve() in {path.resolve() for path in paths.values()}:
        raise ValueError("Comparison output must not overwrite either checkpoint.")
    # Check both paths before loading either model or reading the dataset.
    for version, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing trained V{version} checkpoint: {path}. Train V{version} before comparing quality.")
    metadata = {version: checkpoint_metadata(path, version, architectures) for version, path in paths.items()}
    root = Path(args.data)
    records = sorted(load_records(root, "validation"), key=lambda row: row["audio_filename"])
    if args.max_files is not None:
        records = records[:args.max_files]
    device = get_device(args.device)
    models = {version: load_model(path, device) for version, path in paths.items()}
    for version, model in models.items():
        if str(model.model_version) != version or model.architecture != architectures[version]:
            raise ValueError(f"Loaded checkpoint does not implement V{version}.")
        metadata[version]["thresholds"] = model.decoding_thresholds.to_dict()
        metadata[version]["event_policy"] = model_event_policy(model)
        metadata[version]["event_decoder"] = decoder_policy(metadata[version]["event_policy"]["decoder_profile"])
        metadata[version]["trainable_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    contexts = {version: inference_context(model, args.context_seconds) for version, model in models.items()}
    totals = {version: totals_factory() for version in models}
    recordings = []

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    with tempfile.TemporaryDirectory(prefix="piano-" + "-".join("v" + version.replace(".", "") for version in versions) + "-") as directory:
        for index, record in enumerate(records):
            audio = root / record["audio_filename"]
            complete_duration = _audio_info(audio)
            clipped = args.seconds is not None and args.seconds < complete_duration
            if clipped:
                excerpt = Path(directory) / f"validation-{index}.wav"
                _first_clip(audio, excerpt, args.seconds)
                audio = excerpt
            duration = _audio_info(audio)
            notes, pedals = read_performance(root / record["midi_filename"])
            # Extend the complete MIDI first, including holds that cross a clip boundary.
            reference_notes = [asdict(note) for note in extend_sustain_notes(notes, pedals)]
            reference_pedals = [asdict(pedal) for pedal in merge_pedal_intervals(pedals)]
            recording = {"audio_filename": record["audio_filename"], "midi_filename": record["midi_filename"],
                         "duration_seconds": duration, "source_duration_seconds": complete_duration,
                         "clipped": clipped, "models": {}}
            # Alternate timing order without changing each model's input sequence.
            order = versions if index % 2 == 0 else tuple(reversed(versions))
            for version in order:
                print(f"Validation {index + 1}/{len(records)}: V{version}, {record['audio_filename']}", flush=True)
                model = models[version]
                thresholds = model.decoding_thresholds
                synchronize()
                started = time.perf_counter()
                predicted_duration, probabilities = predict_probabilities(
                    audio, model, device, context_seconds=contexts[version], overlap_blend=args.overlap_blend)
                synchronize()
                inference_seconds = time.perf_counter() - started
                if abs(predicted_duration - duration) > 1 / SAMPLE_RATE:
                    raise RuntimeError("Inference duration differs from the shared audio input.")
                if set(probabilities) != HEADS:
                    raise ValueError(f"V{version} comparison requires all seven output heads.")
                events = decode_outputs(probabilities, duration, thresholds.summary()["frame"],
                    args.min_note_seconds, include_chords=False,
                    frame_threshold=thresholds.frame, onset_threshold=thresholds.onset,
                    offset_threshold=thresholds.offset, release_frames=args.release_frames,
                    decoder_profile=metadata[version]["event_policy"]["decoder_profile"])
                analysis_seconds = time.perf_counter() - started
                scored, exclusions = score_function(reference_notes, reference_pedals, events,
                                                      probabilities, duration, clipped)
                scored.update(inference_seconds=inference_seconds, analysis_seconds=analysis_seconds)
                for name, value in scored.items():
                    if isinstance(value, list):
                        totals[version][name].extend(value)
                    else:
                        totals[version][name] += value
                recording["models"][version] = {**summarize_function(scored), "boundary_exclusions": exclusions}
            recordings.append(recording)
    result = {"split": "validation", "recording_count": len(recordings),
              "audio_seconds": sum(record["duration_seconds"] for record in recordings),
              "device": str(device), "note_duration_targets": "sustain_extended",
              "configuration": {"context_seconds": contexts[versions[0]], "overlap_seconds": 2 * contexts[versions[0]],
                  "overlap_blend": args.overlap_blend, "min_note_seconds": args.min_note_seconds,
                  "release_frames": args.release_frames, "threshold_policy": "each checkpoint's learned note thresholds",
                  "seconds": args.seconds, "max_files": args.max_files},
              "metric_definitions": {
                  "aggregation": "Micro counts pooled across recordings; duration errors pooled across onset-matched notes.",
                  "onset": "Exact MIDI pitch, onset within 50 ms; one-to-one maximum matching.",
                  "note": "Onset criterion plus offset within max(50 ms, 20% of reference duration).",
                  "note_duration": "Onset-only maximum matching with minimum onset error; signed error is predicted minus reference duration; ratio is predicted/reference.",
                  "pedal_activity": "Raw pedal activity >= 0.5 on the 20 ms grid, scored over the complete shared audio clip.",
                  "pedal_interval": "One-to-one matching with onset <= 50 ms and offset <= max(50 ms, 20% reference interval duration).",
                  "pedal_onset": "One-to-one pedal-start matching within 50 ms, independent of interval end.",
                  "pedal_offset": "One-to-one pedal-end matching within max(50 ms, 20% reference interval duration), independent of start.",
                  "boundary_handling": "Clipped excerpts use existing window_note_pairs with a 100 ms margin for notes and pedal intervals; activity retains boundary frames.",
                  "timing": "Inference includes audio loading and model calculations; analysis additionally includes decoding. Model loading, clip preparation and metric calculations are excluded. No warmup forward pass is added.",
                  "undefined": "Undefined F1 is zero; duration statistics are null when no onset-matched notes exist."},
              "warnings": ["This compares trained checkpoints, not the isolated effect of separating branches: routing, widths, training data and optimization history may differ.",
                           "Learned thresholds may differ between checkpoints; both use the same threshold policy without validation recalibration.",
                           "Timing includes first-use initialization and can be affected by other workloads."],
              "models": {version: {**metadata[version], **summarize_function(totals[version])} for version in models},
              "recordings": recordings}
    if metrics is not None:
        result["metric_definitions"].update(getattr(metrics, "metric_definitions", {}))
        result["warnings"] = list(getattr(metrics, "warnings", [])) + result["warnings"][1:]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Comparison saved to {output}", flush=True)
    return result


def parser(*, architectures=None, description=None):
    architectures = ARCHITECTURES if architectures is None else architectures
    result = argparse.ArgumentParser(description=__doc__ if description is None else description)
    result.add_argument("--data", type=Path, default=Path("data/maestro"))
    for version in architectures:
        result.add_argument("--v" + version.replace(".", ""), type=Path, required=True,
                            help=f"Trained V{version} checkpoint with completed epoch metadata.")
    result.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    result.add_argument("--max-files", type=int, default=None, help="First N available validation recordings sorted by filename.")
    result.add_argument("--seconds", type=float, default=None, help="Evaluate only the first N seconds; default is the complete recording.")
    result.add_argument("--context-seconds", type=float, default=1.0)
    result.add_argument("--overlap-blend", choices=("crop", "weighted", "equal"), default="crop")
    result.add_argument("--min-note-seconds", type=float, default=.04)
    result.add_argument("--release-frames", type=int, default=3)
    label = "-".join("v" + version.replace(".", "") for version in architectures)
    result.add_argument("--output", type=Path, default=Path(f"diagnostics/{label}-comparison.json"))
    return result


def main(argv=None):
    arguments = parser().parse_args(argv)
    try:
        compare(arguments)
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
