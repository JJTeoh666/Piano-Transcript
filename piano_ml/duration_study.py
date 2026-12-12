"""Explicit, CPU-only decoder experiments using verified saved probabilities.

No model is constructed and no audio is transcribed in this module. Historical
probability manifests remain immutable; changed decoder code only changes scores.
"""

from __future__ import annotations

import copy
import csv
import gc
import hashlib
import json
import math
import shutil
import time
import wave
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from .calibration import Calibration
from .comparison import candidates, fingerprint, pooled_results, write_json
from .data import load_records
from .decode import decode_outputs
from .diagnostics import note_pair_diagnostics, note_breakdowns
from .midi import read_performance, extend_sustain_notes
from .model import FIVE_SCORE_ARCHITECTURES, SAMPLE_RATE
from .thresholds import Thresholds


PROTOCOL = {
    "id": "v14_release_hysteresis_v1", "folds": "filename_sorted_alternating",
    "selection_metric": "note_f1", "release_threshold_deltas": [0., -.1, -.2],
    "release_ms": [60., 100., 160.], "threshold_refinement": [-.05, 0., .05],
    "bootstrap_replicates": 1000, "bootstrap_seed": 42,
}


def checkpoint_identity(path):
    """Hash recognizer tensors, including buffers, but exclude threshold state.

    Loads a checkpoint once on CPU and immediately releases optimizer tensors.
    Metadata-only differences do not prevent identical recognizers sharing arrays.
    """
    path = Path(path)
    source_hash = fingerprint(path)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    digest = hashlib.sha256()
    for name, tensor in sorted(saved["model"].items()):
        if name.startswith("threshold_module."):
            continue
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode() + b"\0")
        digest.update(str((str(value.dtype), tuple(value.shape))).encode() + b"\0")
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    if fingerprint(path) != source_hash:
        raise ValueError("Checkpoint changed while its recognizer identity was being inspected.")
    answer = {"recognizer_state_sha256": digest.hexdigest(), "file_sha256": source_hash,
              "model_config": copy.deepcopy(saved.get("model_config", {})),
              "epoch": saved.get("epoch", saved.get("source_epoch")), "checkpoint_role": saved.get("checkpoint_role"),
              "thresholds": copy.deepcopy(saved.get("thresholds", {"frame": .5, "onset": .5, "offset": .5})),
              "min_note_seconds": saved.get("min_note_seconds", .04)}
    del saved
    gc.collect()
    return answer


def verified_items(comparison, data, run_name, max_files=None, smoke_seconds=None):
    """Locate old arrays by their recorded inputs, not current decoder hashes."""
    comparison, root = Path(comparison).resolve(), Path(data).resolve()
    report = json.loads(comparison.read_text(encoding="utf-8"))
    if report.get("mode") != "full_recordings" or not report.get("completed_at"):
        raise ValueError("Decoder studies require a completed full-recording comparison.")
    selected = [run for run in report["runs"] if run.get("name") == run_name]
    if len(selected) != 1 or selected[0].get("status") != "complete":
        raise ValueError("Select exactly one completed benchmark run.")
    run = selected[0]
    if run.get("model_config", {}).get("architecture") != "onsets-dual-logmel-four-residual-four-gru-sustain":
        raise ValueError("This controlled duration study requires the V14 dual log-mel architecture.")
    if max_files is not None and max_files < 2:
        raise ValueError("A two-fold smoke study requires at least two recordings.")
    if smoke_seconds is not None and (not math.isfinite(smoke_seconds) or smoke_seconds <= .2):
        raise ValueError("Smoke duration must exceed 0.2 seconds.")
    records = sorted(load_records(root, "validation"), key=lambda row: row["audio_filename"])
    if [r["audio_filename"] for r in records] != report["validation_files"]:
        raise ValueError("Validation inventory differs from the frozen comparison.")
    if len(records) < 2:
        raise ValueError("At least two validation recordings are required.")
    records = records[:max_files] if max_files is not None else records
    source = Path(run["source"])
    if not source.is_file() or fingerprint(source) != run["source_sha256"]:
        raise ValueError("The source checkpoint changed or is unavailable; restore the benchmarked checkpoint.")
    identity = checkpoint_identity(source)
    if identity["file_sha256"] != run["source_sha256"]:
        raise ValueError("The source checkpoint changed during study preparation.")
    if identity["model_config"] != run["model_config"]:
        raise ValueError("Checkpoint frontend/model configuration differs from the benchmark.")
    snapshot = Path(run.get("snapshot", ""))
    if not snapshot.is_file():
        raise ValueError("The benchmark's frozen checkpoint snapshot is unavailable.")
    snapshot_identity = checkpoint_identity(snapshot)
    if (snapshot_identity["recognizer_state_sha256"] != identity["recognizer_state_sha256"] or
            snapshot_identity["model_config"] != identity["model_config"]):
        raise ValueError("Frozen snapshot recognizer differs from its source checkpoint.")
    selected_identity = {"path": str(source), **identity}
    selected_is_note = source.stem.endswith(".best-note")
    pair = {"selected": selected_identity,
            "primary": None if selected_is_note else selected_identity,
            "best_note": selected_identity if selected_is_note else None,
            "snapshot": {"path": str(snapshot), **snapshot_identity},
            "identical_recognizer": None, "probabilities_reused_for_identical_weights": False}
    sibling = (source.with_name(source.stem[:-len(".best-note")] + source.suffix) if selected_is_note
               else source.with_name(source.stem + ".best-note" + source.suffix))
    if sibling.is_file():
        other = checkpoint_identity(sibling)
        same = (other["model_config"] == identity["model_config"] and
                other["recognizer_state_sha256"] == identity["recognizer_state_sha256"])
        pair["primary" if selected_is_note else "best_note"] = {"path": str(sibling), **other}
        pair.update(identical_recognizer=same, probabilities_reused_for_identical_weights=same)
    manifests = defaultdict(list)
    directories = [comparison.parent / "cache"]
    for key in ("reused_from", "imported_from"):
        old = run.get(key, {}).get("report")
        if old:
            directories.append(Path(old).parent / "cache")
    for directory in dict.fromkeys(directories):
        for path in sorted(directory.glob("*.json")):
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
                fp = value["fingerprint"]
                if fp.get("checkpoint") == run["source_sha256"]:
                    manifests[fp.get("audio_filename")].append((path, value))
            except (OSError, ValueError, KeyError, TypeError):
                continue
    items, fingerprints = [], {}
    inference = report["inference_config"]
    if inference.get("quiet_normalization") is not False:
        raise ValueError("The V14 baseline must use the original, unnormalized input.")
    hop = run["model_config"].get("hop_length", 320)
    for row in records:
        audio, midi = row["audio_filename"], row["midi_filename"]
        for name in (audio, midi):
            actual = fingerprint(root / name)
            if actual != report["validation_fingerprints"].get(name):
                raise ValueError(f"Frozen validation file changed: {name}")
            fingerprints[name] = actual
        compatible = []
        for path, info in manifests.get(audio, []):
            fp = info["fingerprint"]
            expected = {"audio": fingerprints[audio], "midi": fingerprints[midi],
                        "audio_filename": audio, "midi_filename": midi, "hop_length": hop,
                        "context_seconds": inference["context_seconds"],
                        "overlap_blend": inference["overlap_blend"],
                        "quiet_normalization": False, "smoke_seconds": None}
            if any(fp.get(key) != value for key, value in expected.items()) or fp.get("input_gain_db", 0.) != 0.:
                continue
            saved_policy = {key: value for key, value in fp.get("event_policy", {}).items() if key != "decoder_profile"}
            expected_policy = {key: value for key, value in run.get("event_policy", {}).items() if key != "decoder_profile"}
            if saved_policy != expected_policy:
                continue
            key = hashlib.sha256(json.dumps(fp, sort_keys=True).encode()).hexdigest()
            if path.stem != key:
                raise ValueError("Probability manifest fingerprint/name mismatch.")
            cache = path.with_suffix(".npz")
            if not cache.is_file() or fingerprint(cache) != info["cache_sha256"]:
                raise ValueError(f"Probability array integrity failed: {cache.name}")
            compatible.append((path, info, cache))
        if not compatible:
            raise ValueError(f"Verified probabilities unavailable for {audio}; no model inference was launched.")
        path, info, cache = compatible[-1]
        item = copy.deepcopy(info["record"])
        if item.get("audio") != audio or item.get("midi") != midi:
            raise ValueError("Probability reference metadata names differ.")
        with wave.open(str(root / audio), "rb") as wav:
            source_duration = wav.getnframes() / wav.getframerate()
        if not math.isclose(item["duration"], source_duration, rel_tol=0, abs_tol=1e-7):
            raise ValueError("Cached duration differs from the frozen recording.")
        notes, pedals = read_performance(root / midi)
        if run["model_config"]["architecture"] in FIVE_SCORE_ARCHITECTURES:
            notes = extend_sustain_notes(notes, pedals)
        reference = [asdict(n) for n in notes if 21 <= n.pitch <= 108 and n.start < item["duration"]]
        for note_row in reference:
            note_row["end"] = min(note_row["end"], item["duration"])
        if reference != item["reference"] or [asdict(p) for p in pedals] != item["pedals"]:
            raise ValueError("Cached reference events differ from the frozen MIDI.")
        item.update(cache=str(cache), manifest=str(path), cache_hit=True,
                    cache_sha256=info["cache_sha256"], manifest_sha256=fingerprint(path),
                    probability_provenance=info["fingerprint"])
        if smoke_seconds is not None and smoke_seconds < item["duration"]:
            item.update(duration=float(smoke_seconds), clipped=True)
            item["reference"] = [n for n in item["reference"] if n["start"] < smoke_seconds]
            item["pedals"] = [p for p in item["pedals"] if p["start"] < smoke_seconds]
        items.append(item)
    return report, run, items, pair, fingerprints


def _probabilities(item, hop):
    with np.load(item["cache"], allow_pickle=False) as archive:
        probabilities = {key: archive[key] for key in archive.files}
    if "frame" not in probabilities or "onset" not in probabilities or "offset" not in probabilities:
        raise ValueError("Required probability heads are missing.")
    count = len(probabilities["frame"])
    requested = int(math.ceil(item["duration"] * SAMPLE_RATE / hop - 1e-9))
    if count < requested:
        raise ValueError("Probability timeline is shorter than the recording.")
    for key, value in probabilities.items():
        if value.ndim != 2 or value.shape != (count, 1 if key.startswith("pedal") else 88):
            raise ValueError("Probability heads have incompatible shapes.")
        if not np.isfinite(value).all() or np.any((value < 0) | (value > 1)):
            raise ValueError("Probabilities must be finite and within [0,1].")
        probabilities[key] = value[:requested]
    return probabilities


def _truth(item, probabilities, hop):
    times = np.arange(len(probabilities["frame"])) * hop / SAMPLE_RATE
    truth = np.zeros_like(probabilities["frame"], dtype=bool)
    for note in item["reference"]:
        truth[:, note["pitch"] - 21] |= (times >= note["start"]) & (times < note["end"])
    pedal = np.zeros((len(times), 1), dtype=bool)
    for interval in item["pedals"]:
        pedal[:, 0] |= (times >= interval["start"]) & (times < interval["end"])
    return truth, pedal


def choice(thresholds, release=None):
    return {"thresholds": thresholds.to_dict() if isinstance(thresholds, Thresholds) else thresholds,
            "release_settings": release or {}}


def _choice_key(value):
    return json.dumps(value, sort_keys=True)


def _calibrations(items, choices, config, diagnostics=False):
    """Stream each recording once while evaluating groups of decoder settings."""
    grouped = {}
    for selected in choices:
        release = selected["release_settings"]
        key = json.dumps(release, sort_keys=True)
        if key not in grouped:
            grouped[key] = {"settings": release, "grid": []}
        threshold = Thresholds(**selected["thresholds"])
        if threshold not in grouped[key]["grid"]:
            grouped[key]["grid"].append(threshold)
    for group in grouped.values():
        group["calibration"] = Calibration(group["grid"], config["minimum"], config["release_frames"],
            config["decoder_profile"], config["hop_length"], diagnostics=diagnostics, **group["settings"])
    for item in items:
        probabilities = _probabilities(item, config["hop_length"])
        truth, pedal = _truth(item, probabilities, config["hop_length"])
        for group in grouped.values():
            group["calibration"].add(probabilities, truth, item["reference"], item["duration"],
                window=item["clipped"], pedal_truth=pedal, reference_pedals=item["pedals"])
    return grouped


def _selection_key(row, config):
    t, release = row["thresholds"], row["release_settings"]
    legacy_ms = config["release_frames"] * config["hop_length"] / SAMPLE_RATE * 1000
    legacy = (not release or (abs(release.get("release_threshold", t["frame"]) - t["frame"]) < 1e-9 and
                             abs(release.get("release_ms", legacy_ms) - legacy_ms) < 1e-9))
    deviation = abs(release.get("release_threshold", t["frame"]) - t["frame"]) + abs(release.get("release_ms", legacy_ms) - legacy_ms) / 1000
    return (row["note_f1"], row["onset_f1"], row["f1"],
            -sum(abs(v - .5) for v in t.values()), legacy, -deviation)


def score_candidates(items, choices, config):
    groups = _calibrations(items, choices, config)
    rows = []
    for group in groups.values():
        result = group["calibration"].results("note_f1")
        rows.extend({**row, "release_settings": group["settings"]} for row in result["threshold_curve"])
    return max(rows, key=lambda row: _selection_key(row, config)), rows


def tune_release(items, base, config):
    coarse, first = score_candidates(items, [choice(t) for t in candidates(base)], config)
    refined, second = score_candidates(items, [choice(t) for t in candidates(Thresholds(**coarse["thresholds"]), True)], config)
    legacy = choice(refined["thresholds"])
    release_choices = [legacy]
    frame = refined["thresholds"]["frame"]
    for delta in PROTOCOL["release_threshold_deltas"]:
        cutoff = round(frame + delta, 8)
        if not .05 < cutoff < .95:
            continue
        for ms in PROTOCOL["release_ms"]:
            release_choices.append(choice(refined["thresholds"], {"release_threshold": cutoff, "release_ms": ms}))
    release_choices = list({_choice_key(value): value for value in release_choices}.values())
    release_best, third = score_candidates(items, release_choices, config)
    cutoff = release_best["release_settings"].get("release_threshold")
    final_choices = [choice(t, release_best["release_settings"])
                     for t in candidates(Thresholds(**release_best["thresholds"]), True)
                     if cutoff is None or cutoff <= t.frame]
    final, fourth = score_candidates(items, final_choices, config)
    return legacy, choice(final["thresholds"], final["release_settings"]), {
        "legacy_candidates": len(first) + len(second), "release_candidates": len(third),
        "final_threshold_candidates": len(fourth),
    }


def evaluate_choice(items, selected, config):
    groups = _calibrations(items, [selected], config, diagnostics=True)
    group = next(iter(groups.values()))
    thresholds = Thresholds(**selected["thresholds"])
    pooled = pooled_results([(group["calibration"], thresholds)])
    per_record, per_note = [], []
    for item in items:
        probabilities = _probabilities(item, config["hop_length"])
        truth, pedal = _truth(item, probabilities, config["hop_length"])
        calibration = Calibration([thresholds], config["minimum"], config["release_frames"],
            config["decoder_profile"], config["hop_length"], **selected["release_settings"])
        calibration.add(probabilities, truth, item["reference"], item["duration"], window=item["clipped"],
                        pedal_truth=pedal, reference_pedals=item["pedals"])
        result = pooled_results([(calibration, thresholds)])
        decoded = decode_outputs(probabilities, item["duration"], thresholds.frame, config["minimum"],
            include_chords=False, onset_threshold=thresholds.onset, offset_threshold=thresholds.offset,
            release_frames=config["release_frames"], decoder_profile=config["decoder_profile"],
            hop_length=config["hop_length"], include_details=False, include_termination=True,
            **selected["release_settings"])["notes"]
        notes = note_pair_diagnostics(item["reference"], decoded, item["duration"], window=item["clipped"])
        reasons = dict(sorted({reason: sum(n.get("end_reason") == reason for n in decoded)
                               for reason in {n.get("end_reason", "unrecorded") for n in decoded}}.items()))
        record = {"audio": item["audio"], "duration": item["duration"], **result,
                  "thresholds": selected["thresholds"], "release_settings": selected["release_settings"],
                  "termination_counts": reasons, "breakdowns": note_breakdowns(notes)}
        per_record.append(record)
        per_note.extend({"audio": item["audio"], **row} for row in notes)
    pooled["breakdowns"] = note_breakdowns(per_note)
    pooled["termination_counts"] = dict(sorted({reason: sum(r["termination_counts"].get(reason, 0) for r in per_record)
        for reason in {reason for r in per_record for reason in r["termination_counts"]}}.items()))
    return pooled, per_record, per_note


def paired_bootstrap(baseline, candidate, replicates=1000, seed=42):
    """Paired recording bootstrap of pooled counts, never mean recording F1."""
    a = {row["audio"]: row for row in baseline}
    b = {row["audio"]: row for row in candidate}
    if len(a) != len(baseline) or len(b) != len(candidate):
        raise ValueError("Paired bootstrap cannot collapse duplicate recording IDs.")
    if set(a) != set(b) or not a:
        raise ValueError("Paired bootstrap requires identical nonempty recording sets.")
    names = sorted(a)
    if replicates < 1:
        raise ValueError("Bootstrap replicate count must be positive.")
    arrays = [np.array([values[name]["counts"]["note"] for name in names], dtype=np.int64)
              for values in (a, b)]
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(names), size=(replicates, len(names)))
    scores = []
    for counts in arrays:
        pooled = counts[draws].sum(axis=1)
        denominator = 2 * pooled[:, 0] + pooled[:, 1] + pooled[:, 2]
        scores.append(np.divide(2 * pooled[:, 0], denominator, out=np.zeros(replicates), where=denominator != 0))
    delta = scores[1] - scores[0]
    return {"method": "paired_recording_bootstrap_pooled_counts", "replicates": replicates, "seed": seed,
            "recordings": len(names), "note_f1_difference_mean": float(delta.mean()),
            "note_f1_difference_95_percentile_interval": np.percentile(delta, [2.5, 97.5]).tolist(),
            "conditional_on_selected_folds": True,
            "caution": "Validation-development uncertainty; does not include training-seed or tuning variation."}


def _csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else value
                             for key, value in row.items()})


def _save_calibrated(path, source, selected, report):
    path, source = Path(path).resolve(), Path(source).resolve()
    if path.exists() or path == source:
        raise ValueError("Choose a new calibrated inference checkpoint; existing files are never overwritten.")
    payload = torch.load(source, map_location="cpu", weights_only=True)
    source_epoch = payload.get("source_epoch", payload.get("epoch"))
    for key in ("optimizer", "scheduler", "rng", "training_metrics", "validation_signature",
                "best_score", "best_f1", "stale_epochs", "validation", "note_tracking", "epoch",
                "optimizer_steps_total"):
        payload.pop(key, None)
    thresholds = Thresholds(**selected["thresholds"])
    if "threshold_module.raw" not in payload["model"]:
        raise ValueError("Calibration requires three global threshold parameters.")
    # Update only threshold logits using the module's established parameterization.
    # This does not instantiate a recognizer or perform a forward pass.
    from .learned_thresholds import PitchFiveScoreThresholds
    module = PitchFiveScoreThresholds()
    module.initialize(thresholds)
    payload["model"]["threshold_module.raw"] = module.raw.detach().clone()
    if "threshold_module.prior" in payload["model"]:
        payload["model"]["threshold_module.prior"] = module.prior.detach().clone()
    payload.update(thresholds=thresholds.to_dict(), threshold=thresholds.summary()["frame"],
                   release_settings=selected["release_settings"], checkpoint_role="inference_calibrated",
                   checkpoint_purpose="inference_calibrated", source_epoch=source_epoch,
                   calibration={"protocol": PROTOCOL, "validation_files": report["validation_files"],
                                "source_epoch": source_epoch,
                                "source_checkpoint_sha256": report.get("source_checkpoint_sha256") or fingerprint(source),
                                "selection_scope": "all_validation_after_held_out_study"})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        torch.save(payload, stream)


def run_study(args):
    started = time.perf_counter()
    comparison, source_run, items, pair, fingerprints = verified_items(
        args.comparison, args.data, args.run, getattr(args, "max_files", None), getattr(args, "smoke_seconds", None))
    output = Path(args.output_dir).resolve()
    source_report = Path(args.comparison).resolve()
    if output == source_report.parent:
        raise ValueError("Use a separate output directory; historical comparisons are preserved.")
    smoke = getattr(args, "max_files", None) is not None or getattr(args, "smoke_seconds", None) is not None
    if getattr(args, "calibrate_output", None) and smoke:
        raise ValueError("A smoke study cannot calibrate an inference checkpoint.")
    output.mkdir(parents=True, exist_ok=True)
    snapshot = Path(source_run["snapshot"])
    frozen = output / ("baseline-" + pair["selected"]["recognizer_state_sha256"][:16] + ".pt")
    expected_snapshot = pair["snapshot"]["file_sha256"]
    if frozen.exists() and fingerprint(frozen) != expected_snapshot:
        raise ValueError("Existing frozen baseline differs; use another study directory.")
    if not frozen.exists():
        shutil.copy2(snapshot, frozen)
    if fingerprint(frozen) != expected_snapshot:
        raise ValueError("Snapshot changed during baseline freezing; rerun into a new study directory.")
    config = {"minimum": pair["selected"]["min_note_seconds"],
              "release_frames": source_run["model_config"].get("release_frames", 3),
              "hop_length": source_run["model_config"].get("hop_length", 320),
              "decoder_profile": source_run["event_policy"]["decoder_profile"]}
    base = Thresholds(**pair["selected"]["thresholds"])
    report = {"name": output.name, "mode": "smoke" if smoke else "full_recordings",
        "created_at": datetime.now(timezone.utc).isoformat(), "calibration_protocol": PROTOCOL,
        "inference_config": copy.deepcopy(comparison["inference_config"]),
        "validation_files": [item["audio"] for item in items], "validation_fingerprints": fingerprints,
        "full_validation_files": copy.deepcopy(comparison["validation_files"]),
        "full_validation_fingerprints": copy.deepcopy(comparison["validation_fingerprints"]),
        "scope": {"limited": smoke, "max_files": getattr(args, "max_files", None),
                  "smoke_seconds": getattr(args, "smoke_seconds", None)},
        "source_comparison": {"path": str(source_report), "sha256": fingerprint(source_report)},
        "source_checkpoint_sha256": source_run["source_sha256"], "frozen_checkpoint": str(frozen),
        "checkpoint_identity": pair, "model_config": source_run["model_config"],
        "cache_provenance": [{key: item[key] for key in ("audio", "cache", "cache_sha256", "manifest", "manifest_sha256", "probability_provenance")} for item in items],
        "model_forward_passes": 0, "folds": [], "runs": []}
    all_records = {key: [] for key in ("legacy", "hysteresis")}
    all_notes = []
    stored_summary = evaluate_choice(items, choice(base), config)[0]
    for fold in (0, 1):
        tuning, scoring = items[fold::2], items[1-fold::2]
        print(f"Decoder fold {fold + 1}: tuning {len(tuning)}, scoring {len(scoring)} cached recordings", flush=True)
        legacy, improved, counts = tune_release(tuning, base, config)
        report["folds"].append({"tuning_files": [i["audio"] for i in tuning],
            "scoring_files": [i["audio"] for i in scoring], "legacy": legacy, "hysteresis": improved, **counts})
        for name, selected in (("legacy", legacy), ("hysteresis", improved)):
            summary, records, notes = evaluate_choice(scoring, selected, config)
            all_records[name].extend({**row, "fold": fold} for row in records)
            all_notes.extend({"variant": name, "fold": fold, **row} for row in notes)
    # Pool the held-out record counts/diagnostics, not an average of fold F1s.
    for name in all_records:
        per_record = all_records[name]
        counts = {head: np.sum([row["counts"][head] for row in per_record], axis=0).astype(int).tolist()
                  for head in ("frame", "onset", "note")}
        from .metrics import precision_recall_f1, note_f_scores
        from .diagnostics import error_summary
        notes = [row for row in all_notes if row["variant"] == name]
        metrics = {**precision_recall_f1(*counts["frame"]), **note_f_scores(*counts["note"]),
                   "onset_f1": precision_recall_f1(*counts["onset"])["f1"],
                   "note_precision": precision_recall_f1(*counts["note"])["precision"],
                   "note_recall": precision_recall_f1(*counts["note"])["recall"], "counts": counts,
                   "timing": {head: error_summary([r[head + "_error_ms"] / 1000 for r in notes if r.get(head + "_error_ms") is not None])
                              for head in ("onset", "offset", "duration")},
                   "breakdowns": note_breakdowns(notes)}
        metrics["timing"].update(matched_notes=counts["onset"][0],
            reference_notes=sum((counts["onset"][0], counts["onset"][2])),
            predicted_notes=sum(counts["onset"][:2]),
            matched_reference_fraction=counts["onset"][0] / max(1, counts["onset"][0] + counts["onset"][2]))
        metrics["termination_counts"] = dict(sorted({reason: sum(row["termination_counts"].get(reason, 0) for row in per_record)
            for reason in {reason for row in per_record for reason in row["termination_counts"]}}.items()))
        pedal_counts = {head: np.sum([[row["pedal_metrics"][head][key] for key in ("tp", "fp", "fn")]
                                     for row in per_record], axis=0).astype(int).tolist()
                        for head in ("activity", "down", "up")}
        metrics["pedal_metrics"] = {head: {**precision_recall_f1(*c), **dict(zip(("tp", "fp", "fn"), c))}
                                    for head, c in pedal_counts.items()}
        report["runs"].append({"name": args.run + "-" + name, "status": "complete", "variant": name,
            "decoder_study_variant": "baseline" if name == "legacy" else "release-hysteresis",
            "source": str(frozen) + "#" + name, "source_sha256": source_run["source_sha256"],
            "snapshot": str(frozen),
            "original_source": source_run["source"],
            "model_config": source_run["model_config"], "training_config": source_run.get("training_config", {}),
            "checkpoint_role": source_run.get("checkpoint_role", "primary"),
            "training_completed_epochs": source_run.get("training_completed_epochs", pair["selected"]["epoch"]),
            "calibrated": metrics,
            "baseline": stored_summary, "inference_seconds": source_run["inference_seconds"],
            "runtime_provenance": "historical model inference time; decoder-only study performs no forwards",
            "records": len(per_record), "per_recording": per_record, "folds": report["folds"],
            "calibration_protocol": PROTOCOL, "inference_config": report["inference_config"]})
    report["bootstrap"] = paired_bootstrap(all_records["legacy"], all_records["hysteresis"])
    if getattr(args, "calibrate_output", None):
        _, selected, search = tune_release(items, base, config)
        _save_calibrated(args.calibrate_output, frozen, selected, report)
        report["all_validation_calibration"] = {**selected, **search, "checkpoint": str(Path(args.calibrate_output).resolve())}
    report.update(completed_at=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.perf_counter() - started)
    for row in report["runs"]:
        row.update(decoder_study_seconds=report["elapsed_seconds"], cache_reused=True, model_forward_passes=0)
    write_json(output / "comparison.json", report)
    write_json(output / "study.json", report)
    _csv(output / "per-record.csv", [{"variant": name, **row} for name, rows in all_records.items() for row in rows])
    _csv(output / "per-note.csv", all_notes)
    _csv(output / "summary.csv", [{"run": r["name"], "note_f1": r["calibrated"]["note_f1"],
        "onset_f1": r["calibrated"]["onset_f1"], "offset_mae_ms": r["calibrated"]["timing"]["offset"]["mae_ms"],
        "offset_p90_ms": r["calibrated"]["timing"]["offset"]["p90_absolute_ms"],
        "duration_bias_ms": r["calibrated"]["timing"]["duration"]["bias_ms"]} for r in report["runs"]])
    print(f"Saved cached decoder study: {output / 'study.json'}; model forwards: 0", flush=True)
    return report
