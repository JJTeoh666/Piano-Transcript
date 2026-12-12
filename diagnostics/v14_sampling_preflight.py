"""Explicit, bounded V14 batch-12 check with a batch-6 accumulation fallback.

Run with ``python -B -m diagnostics.v14_sampling_preflight``. It uses synthetic
four-second clips, never the training dataset, and starts only on an idle GPU.
"""

import argparse
import gc
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from piano_ml.model import DualLogMelIndependentCNNFourGRUSustainPianoNet
from piano_ml.thresholds import Thresholds
from piano_ml.training import train_epoch


def optimizer_trial(batch_size, accumulation_steps):
    """One optimizer update, including both microbatches for the fallback."""
    model = optimizer = parameters = batches = None
    started = time.perf_counter()
    result = {"batch_size": batch_size, "accumulation_steps": accumulation_steps,
              "effective_batch_size": batch_size * accumulation_steps}
    try:
        torch.manual_seed(42)
        device = torch.device("cuda")
        model = DualLogMelIndependentCNNFourGRUSustainPianoNet().to(device).train()
        model.threshold_module.initialize(Thresholds(.5, .5, .5))
        model.threshold_module.requires_grad_(False)
        parameters = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=.0003, weight_decay=1e-4)
        batches = []
        for _ in range(accumulation_steps):
            waves = torch.randn(batch_size, 64000) * .05
            targets = {head: torch.zeros(batch_size, 201, 1 if head.startswith("pedal") else 88)
                       for head in ("frame", "onset", "offset", "velocity", "pedal", "pedal_onset", "pedal_offset")}
            targets["frame"][:, 10:100, 39] = 1
            targets["onset"][:, 9:12, 39] = torch.tensor([.5, 1., .5])
            targets["offset"][:, 99:102, 39] = torch.tensor([.5, 1., .5])
            targets["velocity"][:, 9:12, 39] = .7
            targets["pedal"][:, 15:110] = 1
            targets["pedal_onset"][:, 15:17] = 1
            targets["pedal_offset"][:, 110:112] = 1
            batches.append((waves, targets))
        thresholds = model.threshold_module.raw.detach().clone()
        result.update(total_parameters=sum(p.numel() for p in model.parameters()),
                      trainable_parameters=sum(p.numel() for p in parameters),
                      uses_cudnn_gru=model.frame_temporal.use_cudnn)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        metrics, threshold_loss = train_epoch(model, batches, optimizer, device,
            accumulation_steps=accumulation_steps, offset_loss_weight=1., release_loss_weight=.25,
            train_thresholds=False, event_target_mode="triangular", hop_length=320)
        torch.cuda.synchronize()
        assert metrics["samples"] == 12 and metrics["optimizer_steps"] == 1
        assert threshold_loss == 0 and torch.equal(thresholds, model.threshold_module.raw)
        assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in parameters)
        result.update(status="passed", metrics=metrics)
    except torch.cuda.OutOfMemoryError as error:
        result.update(status="cuda_oom", error=str(error))
    except Exception as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}")
    finally:
        result["elapsed_seconds"] = round(time.perf_counter() - started, 3)
        result["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
        result["peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2 ** 20, 1)
        # Drop every parameter/optimizer reference before the fallback is built.
        model = optimizer = parameters = batches = None
        gc.collect()
        torch.cuda.empty_cache()
    return result


def choose_batch_pair(trial=optimizer_trial):
    """Retry only CUDA OOM; unrelated failures must remain visible."""
    trials = []
    for batch_size, accumulation in ((12, 1), (6, 2)):
        result = trial(batch_size, accumulation)
        trials.append(result)
        if result["status"] == "passed":
            return {"status": "passed", "trials": trials,
                    "selected_batch_size": batch_size, "selected_accumulation_steps": accumulation,
                    "selected_pair": {"batch_size": batch_size, "accumulation_steps": accumulation}}
        if result["status"] != "cuda_oom":
            break
    return {"status": "failed", "trials": trials,
            "reason": "No verified batch pair; inspect the recorded error before preparing training runs."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="diagnostics/v14-sampling-preflight.json")
    args = parser.parse_args()
    report = {"schema": "v14_sampling_preflight_v1", "model_version": "14",
              "created_at": datetime.now(timezone.utc).isoformat(), "run": False,
              "status": "skipped", "effective_batch_size": 12, "seconds_per_window": 4,
              "frames": 201, "dtype": "float32", "fixed_thresholds": [.5, .5, .5],
              "synthetic_inputs": True, "long_training_started": False, "dataset_changed": False}
    try:
        observation = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=10)
        name, utilization, used, total = [v.strip() for v in observation.stdout.strip().splitlines()[0].split(",")]
        report.update(device=name, utilization_before_percent=int(utilization),
                      memory_used_before_mib=int(used), total_memory_mib=int(total))
        idle = int(utilization) <= 5 and int(used) <= 1024
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as error:
        idle = False
        report["reason"] = f"Could not confirm an idle GPU: {type(error).__name__}: {error}"
    if not idle:
        report.setdefault("reason", "GPU was active; no optimizer trial was launched.")
    elif not torch.cuda.is_available():
        report["reason"] = "CUDA is unavailable."
    else:
        torch.set_num_threads(2)
        report.update(run=True, **choose_batch_pair())
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    if report["status"] == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
