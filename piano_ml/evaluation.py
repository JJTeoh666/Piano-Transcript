"""Window and complete-performance evaluation, with validation calibration."""

import json
import csv
import hashlib
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import MaestroWindows, collate_windows, load_records
from .calibration import Calibration
from .inference import get_device, inference_chunk_seconds, inference_context, load_model, predict_probabilities
from .thresholds import requested_grid, threshold_grid, Thresholds, HEADS
from .midi import read_notes, read_performance, extend_sustain_notes
from .model import (HOP_LENGTH, SAMPLE_RATE, LOW_NOTE, N_NOTES, model_config,
                    default_selection_metric, checkpoint_format_version, AVGF_ARCHITECTURES, FIVE_SCORE_ARCHITECTURES, V129_ARCHITECTURE, V13_ARCHITECTURE, V131_ARCHITECTURE, V132_ARCHITECTURE, V133_ARCHITECTURE, V134_ARCHITECTURE, V135_ARCHITECTURE, V136_ARCHITECTURE, V137_ARCHITECTURE, V14_ARCHITECTURE, V141_ARCHITECTURE, V142_ARCHITECTURE, V143_ARCHITECTURE, V144_ARCHITECTURE, V145_ARCHITECTURE, V146_ARCHITECTURE, V15_ARCHITECTURES)
from .training import save_checkpoint, score
from .avgf import avgf_accumulators, event_targets
from .policies import model_event_policy, target_policy_options
from .decode import decoder_policy
from .decoder_settings import normalize_release_settings
from .timing import model_hop_length


DEFAULT_TUNING_VALUES = (.15, .25, .35, .45, .55, .65, .75, .85)


def _tuning_grid(args, model):
    """One global cutoff per note head, selected on held-out decoded notes."""
    if (not hasattr(model, "threshold_module")
            or model.threshold_module.scope != "global"
            or model.decoding_thresholds.pitch_dependent):
        raise ValueError("--tune-thresholds requires a model with three global learned thresholds.")
    values = getattr(args, "calibration_values", None)
    values = list(DEFAULT_TUNING_VALUES if values is None else values)
    if not values or any(not math.isfinite(value) or not .05 < value < .95 for value in values):
        raise ValueError("Calibration values must be finite and inside learned threshold bounds (0.05, 0.95).")
    axes = {head: sorted(set([*values, getattr(model.decoding_thresholds, head)])) for head in HEADS}
    return threshold_grid(model.decoding_thresholds, *(axes[head] for head in HEADS)), axes


def _threshold_metrics(entry):
    """Keep baseline/selected decisions readable without duplicating pitch tables."""
    keys = ("thresholds", "f1", "precision", "recall", "onset_f1", "note_f1", "note_precision", "note_recall")
    return {key: entry[key] for key in keys if key in entry}


def _validate_output_paths(args):
    """Reject output collisions before loading a model or writing any artifact."""
    report = getattr(args, "output", None)
    pitch = getattr(args, "pitch_output", None)
    if pitch is None and report:
        path = Path(report)
        pitch = path.with_name(path.stem + ".pitches.csv")
    seen = {}
    for label, value in (("Source checkpoint", args.checkpoint),
                         ("Calibration output", args.calibrate_output),
                         ("Evaluation report", report), ("Pitch report", pitch)):
        if not value:
            continue
        path = Path(value).resolve()
        if path in seen:
            raise ValueError(f"{label} must use a different path from {seen[path].lower()}; "
                             "checkpoint, calibration, JSON and pitch outputs must be distinct.")
        seen[path] = label


def evaluate(args):
    _validate_output_paths(args)
    if not args.full_recordings and getattr(args, "chunk_seconds", None) is not None:
        raise ValueError("Use --chunk-seconds with --full-recordings or --seconds for clip evaluation.")
    if getattr(args, "volume_stress_db", None) is not None:
        from .volume_stress import evaluate_volume_stress
        return evaluate_volume_stress(args)
    tuning = bool(getattr(args, "tune_thresholds", False))
    if tuning:
        if args.split != "validation":
            raise ValueError("--tune-thresholds requires --split validation; test recordings are for final evaluation.")
        if not args.calibrate_output:
            raise ValueError("--tune-thresholds requires a separate --calibrate-output checkpoint.")
        overrides = ("threshold", "thresholds", *(f"{head}_{suffix}" for head in HEADS
                                                   for suffix in ("threshold", "thresholds")))
        if any(getattr(args, name, None) is not None for name in overrides):
            raise ValueError("Use --calibration-values with --tune-thresholds; omit threshold overrides and grids.")
        if args.selection_metric not in ("auto", "note_f1"):
            raise ValueError("--tune-thresholds selects onset-plus-offset note_f1; omit --selection-metric or use note_f1.")
    elif getattr(args, "calibration_values", None) is not None:
        raise ValueError("Evaluation --calibration-values requires --tune-thresholds.")
    device = get_device(args.device)
    model = load_model(args.checkpoint, device)
    hop_length = model_hop_length(model)
    base_thresholds = model.decoding_thresholds
    release_settings = dict(getattr(model, "release_settings", {}))
    release_settings.update(normalize_release_settings({
        "release_threshold": getattr(args, "release_threshold", None),
        "release_ms": getattr(args, "release_ms", None)}))
    if tuning:
        grid, tuning_axes = _tuning_grid(args, model)
    else:
        grid = requested_grid(args, base_thresholds, model.architecture)
    if "release_threshold" in release_settings:
        grid = [values for values in grid if np.all(values.array("frame") >= release_settings["release_threshold"])]
        if not grid:
            raise ValueError("Release threshold must not exceed the frame threshold; no valid threshold combinations remain.")
    if args.split != "validation" and (len(grid) > 1 or args.calibrate_output):
        raise ValueError("Threshold calibration requires --split validation. Keep test data for final evaluation.")
    metric = args.selection_metric
    if metric == "auto":
        metric = "note_f1" if tuning else default_selection_metric(model.architecture, getattr(model, "model_version", None))
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = saved.get("training_config", {})
    avgf_options = {"temperature": config.get("threshold_temperature", 0.1),
                    "regularization": config.get("threshold_regularization", 0.05)}
    if metric == "avgf_loss" and model.architecture not in AVGF_ARCHITECTURES:
        raise ValueError("AvgF loss selection requires a V8/V8.1, V9, V10, V10.1, V11, V11.1 or V12 model.")
    target_options = ({"note_duration": "sustain_extended", "pedal_events": True}
                      if model.architecture in FIVE_SCORE_ARCHITECTURES else {})
    target_options["hop_length"] = hop_length
    policy = model_event_policy(model)
    if policy["event_target_mode"] != "binary_two_frame":
        target_options.update(target_policy_options(policy))
    minimum = args.min_note_seconds if args.min_note_seconds is not None else model.min_note_seconds
    if args.full_recordings:
        root = Path(args.data)
        records = load_records(root, args.split)
        if args.max_files is not None:
            records = records[:args.max_files]
        calibration = Calibration(grid, minimum, release_frames=model_config(model).get("release_frames", 2),
                                  decoder_profile=policy["decoder_profile"], hop_length=hop_length, **release_settings)
        avgf = {} if tuning else avgf_accumulators(model, grid, **avgf_options)
        frame_error, frame_elements = 0., 0
        context = getattr(args, "context_seconds", None)
        chunk_seconds = inference_chunk_seconds(model, getattr(args, "chunk_seconds", None))
        blend = getattr(args, "overlap_blend", "crop")
        for index, record in enumerate(records, 1):
            print(f"Evaluating recording {index}/{len(records)}: {record['audio_filename']}", flush=True)
            inference_options = {}
            if getattr(args, "chunk_seconds", None) is not None:
                inference_options["chunk_seconds"] = chunk_seconds
            if context is not None:
                inference_options["context_seconds"] = context
            if blend != "crop":
                inference_options["overlap_blend"] = blend
            duration, probabilities = predict_probabilities(root / record["audio_filename"], model, device, **inference_options)
            notes = read_notes(root / record["midi_filename"])
            if model.architecture in FIVE_SCORE_ARCHITECTURES:
                notes, pedals = read_performance(root / record["midi_filename"])
                notes = extend_sustain_notes(notes, pedals)
            reference = [asdict(note) for note in notes
                         if LOW_NOTE <= note.pitch < LOW_NOTE + N_NOTES and note.start < duration]
            event_reference = ([asdict(note) for note in notes
                                if LOW_NOTE <= note.pitch < LOW_NOTE + N_NOTES]
                               if policy["event_target_mode"] == "triangular" else reference)
            for note in reference:
                note["end"] = min(note["end"], duration)
            truth = np.zeros_like(probabilities["frame"], dtype=bool)
            for note in reference:
                first = max(0, int(np.ceil(note["start"] * SAMPLE_RATE / hop_length)))
                last = min(len(truth), int(np.ceil(note["end"] * SAMPLE_RATE / hop_length)))
                truth[first:last, note["pitch"] - LOW_NOTE] = True
            pedal_truth, reference_pedals = None, None
            if model.architecture in FIVE_SCORE_ARCHITECTURES:
                reference_pedals = [asdict(pedal) for pedal in pedals]
                times = np.arange(len(truth)) * hop_length / SAMPLE_RATE
                pedal_truth = np.zeros((len(truth), 1), dtype=bool)
                for pedal in reference_pedals:
                    pedal_truth[:, 0] |= (times >= pedal["start"]) & (times < pedal["end"])
            calibration.add(probabilities, truth, reference, duration, pedal_truth=pedal_truth, reference_pedals=reference_pedals)
            p = np.clip(probabilities["frame"].astype(np.float64), 1e-7, 1 - 1e-7)
            frame_error += float(-(truth * np.log(p) + (~truth) * np.log1p(-p)).sum())
            frame_elements += truth.size
            if avgf:
                targets = event_targets(truth, event_reference, duration, frames_per_second=SAMPLE_RATE / hop_length,
                                        **target_policy_options(policy))
                for accumulator in avgf.values():
                    accumulator.add(probabilities, targets)
        result = {**calibration.results(metric, {values: accumulator.results() for values, accumulator in avgf.items()}),
                  "recordings": len(records), "mode": "full_recordings",
                  "stitched_frame_bce": frame_error / frame_elements if frame_elements else None,
                  "inference_config": {"chunk_seconds": chunk_seconds, "context_seconds": inference_context(model, context),
                                       "overlap_seconds": 2 * inference_context(model, context), "overlap_blend": blend}}
    else:
        data = MaestroWindows(args.data, args.split, seconds=args.seconds, max_files=args.max_files,
                              windows_per_file=args.windows_per_file, multi_target=True, include_reference_pedals=True, **target_options)
        loader = DataLoader(data, batch_size=args.batch_size, num_workers=args.workers, collate_fn=collate_windows)
        result = {**score(model, loader, device, selection_metric=metric,
                         min_note_seconds=minimum, threshold_configs=grid,
                         avgf_temperature=avgf_options["temperature"], avgf_regularization=avgf_options["regularization"],
                         loss_options={key: config[key] for key in ("positive_weight", "event_weight", "offset_loss_weight", "release_loss_weight") if config.get(key) is not None},
                         **({"include_avgf": False} if tuning else {}), **release_settings),
                  "recordings": len(data.records), "windows": len(data), "mode": "interior_windows"}
        records = data.records
    result.update(split=args.split, architecture=model.architecture, selection_metric=metric,
                  event_policy=policy, event_decoder=decoder_policy(policy["decoder_profile"], hop_length=hop_length),
                  selection_mode="min" if metric == "avgf_loss" else "max",
                  min_note_seconds=minimum, onset_tolerance_seconds=0.05,
                  offset_tolerance="max(0.05 seconds, 20% of reference duration)")
    if hop_length != HOP_LENGTH or model.architecture in (V129_ARCHITECTURE, V13_ARCHITECTURE, V131_ARCHITECTURE, V132_ARCHITECTURE, V133_ARCHITECTURE, V134_ARCHITECTURE, V135_ARCHITECTURE, V136_ARCHITECTURE, V137_ARCHITECTURE, V14_ARCHITECTURE, V141_ARCHITECTURE, V142_ARCHITECTURE, V143_ARCHITECTURE, V144_ARCHITECTURE, V145_ARCHITECTURE, V146_ARCHITECTURE, *V15_ARCHITECTURES):
        result.update(sample_rate=SAMPLE_RATE, hop_length=hop_length)
    if release_settings:
        result["release_settings"] = release_settings
        result.setdefault("inference_config", {})["release_settings"] = release_settings
    if hasattr(model, "model_version"):
        result["model_version"] = model.model_version
    if model.architecture in FIVE_SCORE_ARCHITECTURES:
        result["note_duration"] = "sustain_extended"
    chosen = Thresholds(**result["thresholds"])
    if tuning:
        baseline = next(entry for entry in result["threshold_curve"]
                        if Thresholds(**entry["thresholds"]) == base_thresholds)
        metadata_path = Path(args.data) / "maestro-v3.0.0.csv"
        tuning_metadata = {
            "source_checkpoint": str(Path(args.checkpoint).resolve()),
            "source_epoch": saved.get("epoch"), "source_model_version": getattr(model, "model_version", None),
            "split": "validation", "metric": "note_f1", "mode": result["mode"],
            "validation_files": [record["audio_filename"] for record in records],
            "dataset_metadata_sha256": hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
            "candidate_values": tuning_axes, "candidate_count": len(grid),
            "baseline": _threshold_metrics(baseline), "selected": _threshold_metrics(result),
            "sample_rate": SAMPLE_RATE, "hop_length": hop_length,
            "event_policy": policy, "event_decoder": result["event_decoder"],
            "min_note_seconds": minimum, "onset_tolerance_seconds": .05,
            "offset_tolerance": "max(0.05 seconds, 20% of reference duration)",
            "note_duration": result.get("note_duration", "key_release"),
            "threshold_curve": result["threshold_curve"],
        }
        if args.full_recordings:
            context = inference_context(model, getattr(args, "context_seconds", None))
            tuning_metadata["inference_config"] = {
                "chunk_seconds": result["inference_config"]["chunk_seconds"], "context_seconds": context,
                "overlap_seconds": 2 * context, "overlap_blend": getattr(args, "overlap_blend", "crop")}
        else:
            tuning_metadata.update(seconds=args.seconds, windows_per_file=args.windows_per_file)
        result["threshold_tuning"] = {key: value for key, value in tuning_metadata.items()
                                      if key != "threshold_curve"}
        print(f"Validation threshold tuning: {len(grid)} candidates; "
              f"note_f1 {baseline['note_f1']:.6f} -> {result['note_f1']:.6f}; "
              f"selected={chosen.summary()}", flush=True)
    if chosen.pitch_dependent:
        result["register_thresholds"] = chosen.registers()
    if args.calibrate_output:
        payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if hop_length != HOP_LENGTH or model.architecture in (V129_ARCHITECTURE, V13_ARCHITECTURE, V131_ARCHITECTURE, V132_ARCHITECTURE, V133_ARCHITECTURE, V134_ARCHITECTURE, V135_ARCHITECTURE, V136_ARCHITECTURE, V137_ARCHITECTURE, V14_ARCHITECTURE, V141_ARCHITECTURE, V142_ARCHITECTURE, V143_ARCHITECTURE, V144_ARCHITECTURE, V145_ARCHITECTURE, V146_ARCHITECTURE, *V15_ARCHITECTURES):
            payload.update(sample_rate=SAMPLE_RATE, hop_length=hop_length)
        if release_settings:
            payload["release_settings"] = release_settings
        if hasattr(model, "model_version"):
            payload["model_version"] = model.model_version
        if model.architecture in FIVE_SCORE_ARCHITECTURES:
            payload.update(note_duration="sustain_extended", avgf_betas=list(model.threshold_module.betas))
        payload.update(format_version=4, threshold=result["threshold"], thresholds=result["thresholds"], min_note_seconds=minimum,
                       calibration=tuning_metadata if tuning else {
                           "split": args.split, "metric": metric, "mode": result["mode"],
                           "threshold_curve": result["threshold_curve"]})
        if hasattr(model, "threshold_module"):
            if any(np.any((chosen.array(head) <= 0.05) | (chosen.array(head) >= 0.95))
                   for head in ("frame", "onset", "offset")):
                raise ValueError("Saved learned thresholds must be inside the model's bounds (0.05, 0.95).")
            model.threshold_module.initialize(chosen)
            payload.update(format_version=checkpoint_format_version(model.architecture),
                           model=model.cpu().state_dict())
            # New decisions invalidate the old optimizer momentum and comparison.
            for key in ("optimizer", "scheduler", "validation_signature", "best_score", "best_f1", "stale_epochs", "validation"):
                payload.pop(key, None)
        if tuning:
            for key in ("optimizer", "scheduler", "validation_signature", "best_score", "best_f1",
                        "stale_epochs", "validation", "epoch", "rng", "optimizer_steps_total", "training_metrics"):
                payload.pop(key, None)
            payload["checkpoint_purpose"] = "inference_calibrated"
            payload.pop("note_tracking", None)
            payload["checkpoint_role"] = "inference_calibrated"
            payload.update(selection_metric="note_f1", selection_mode="max")
        output = Path(args.calibrate_output)
        output.parent.mkdir(parents=True, exist_ok=True)
        save_checkpoint(payload, output)
        result["calibrated_checkpoint"] = str(output)
    content = json.dumps(result, indent=2)
    print(content)
    if args.output:
        Path(args.output).write_text(content + "\n", encoding="utf-8")
    pitch_output = getattr(args, "pitch_output", None)
    if pitch_output is None and args.output:
        path = Path(args.output)
        pitch_output = path.with_name(path.stem + ".pitches.csv")
    if pitch_output:
        pitch_output = Path(pitch_output)
        pitch_output.parent.mkdir(parents=True, exist_ok=True)
        with pitch_output.open("w", newline="", encoding="utf-8") as handle:
            fields = ["pitch", "name", "reference_count", "predicted_count",
                "tp", "fp", "fn", "precision", "recall", "f0", "f1", "f2", "f3", "f03", "f0123",
                "in_macro_f1", "in_macro_f03", "in_macro_f0123"]
            if result["per_pitch_notes"] and "f12345" in result["per_pitch_notes"][0]:
                fields.extend(("f4", "f5", "f12345", "in_macro_f12345"))
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(result["per_pitch_notes"])
        print(f"Per-pitch note report: {pitch_output}", flush=True)
    return result
