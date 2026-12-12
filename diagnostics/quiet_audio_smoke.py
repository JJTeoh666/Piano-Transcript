"""Short real-audio inference comparison; no training or accuracy claims."""

import copy
import json
import time
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from piano_ml.data import load_records, read_wav_window
from piano_ml.inference import load_model, transcribe_audio


def main(input_gain=1.):
    torch.set_num_threads(2)
    root = Path("data/maestro")
    source = root / sorted(load_records(root, "validation"), key=lambda row: row["audio_filename"])[0]["audio_filename"]
    report_name = "quiet-normalization-smoke" + ("-attenuated" if input_gain != 1 else "")
    output = Path("diagnostics") / report_name
    output.mkdir(exist_ok=True)
    clip = output / "validation-20-28s.wav"
    original = read_wav_window(source, 20, 8) * input_gain
    with wave.open(str(clip), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        wav.writeframes(np.rint(original * 32768).astype("<i2").tobytes())
    checkpoint = Path("checkpoints/piano-v13.3.pt")
    model = load_model(checkpoint, torch.device("cpu"))
    summaries, results = {}, {}
    for name, normalize, correct in (("original", False, True), ("normalized_raw_velocity", True, False),
                                      ("normalized_corrected_velocity", True, True)):
        started = time.perf_counter()
        with patch("piano_ml.inference.load_model", return_value=model):
            result = transcribe_audio(clip, checkpoint, device="cpu", context_seconds=1,
                                      overlap_blend="weighted", normalize_quiet=normalize,
                                      compensate_velocity=correct)
        result["analysis_seconds"] = time.perf_counter() - started
        results[name] = result
        (output / (name + ".json")).write_text(json.dumps(result, indent=2) + "\n")
        velocities = [note["velocity"] for note in result["notes"] if "velocity" in note]
        summaries[name] = {"analysis_seconds_excluding_checkpoint_load": round(result["analysis_seconds"], 3),
                           "notes": len(result["notes"]), "pedals": len(result.get("pedals", [])),
                           "velocity_min_max": [min(velocities), max(velocities)] if velocities else [],
                           "quiet_normalization": result["inference_config"]["quiet_normalization"]}
    raw, corrected = [copy.deepcopy(results[name]) for name in ("normalized_raw_velocity", "normalized_corrected_velocity")]
    for result in (raw, corrected):
        result.pop("analysis_seconds")
        result["inference_config"]["quiet_normalization"].pop("compensate_velocity")
        for note in result["notes"]:
            note.pop("velocity", None)
    assert raw == corrected, "Velocity correction changed a detection or timing"
    changed_velocities = sum(a.get("velocity") != b.get("velocity") for a, b in zip(
        results["normalized_raw_velocity"]["notes"], results["normalized_corrected_velocity"]["notes"]))
    report = {"date": "2026-10-29", "device": "cpu", "checkpoint": str(checkpoint),
              "source": str(source), "clip_start_seconds": 20, "clip_duration_seconds": 8,
              "input_amplitude_scale_for_this_copy": input_gain,
              "overlap_seconds": 2, "overlap_blend": "weighted", "thresholds": model.decoding_thresholds.to_dict(),
              "original_clip_rms_dbfs": float(20 * np.log10(np.sqrt(np.mean(original ** 2)) + 1e-12)),
              "correction_preserves_detections_and_timings": True,
              "notes_with_corrected_velocity": changed_velocities,
              "results": summaries, "limit": "Smoke test only; no reference-MIDI accuracy comparison or GPU benchmark."}
    (Path("diagnostics") / (report_name + ".json")).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
