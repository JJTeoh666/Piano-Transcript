"""Two bounded V14.6 batch-16 GPU updates, with a CUDA-OOM-only 8x2 then 4x4 fallback.

Run explicitly with ``python -B -m diagnostics.v146_gpu_smoke``. Synthetic
four-second clips exercise the actual training objective without reading data.
The second update verifies gradients behind zero-initialized correction heads.
"""

import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import subprocess
import time
import os
import threading

import torch

from piano_ml.model import NormalizedSkipOrthogonalCoordinatedPianoNet
from piano_ml.thresholds import Thresholds
from piano_ml.training import cosine_epoch_lr, train_epoch


def optimizer_trial(batch_size, accumulation_steps):
    model = optimizer = parameters = batches = thresholds = None
    started = time.perf_counter()
    result = {"batch_size": batch_size, "accumulation_steps": accumulation_steps,
              "effective_batch_size": batch_size * accumulation_steps, "optimizer_updates": 2}
    try:
        torch.manual_seed(42)
        device = torch.device("cuda")
        model = NormalizedSkipOrthogonalCoordinatedPianoNet().to(device).train()
        model.threshold_module.initialize(Thresholds(.5, .5, .5))
        model.threshold_module.requires_grad_(False)
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        decay_params = [parameter for name, parameter in model.named_parameters()
                        if parameter.requires_grad and not name.startswith("threshold_module.") and parameter.ndim >= 2]
        no_decay_params = [parameter for name, parameter in model.named_parameters()
                           if parameter.requires_grad and not name.startswith("threshold_module.") and parameter.ndim < 2]
        lr = cosine_epoch_lr(1, .0003, 1e-5, 5, 100)
        optimizer = torch.optim.AdamW([
            {"params": decay_params, "lr": lr, "weight_decay": 1e-3, "name": "recognizer"},
            {"params": no_decay_params, "lr": lr, "weight_decay": 0.0, "name": "recognizer_no_decay"},
        ], lr=lr)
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
        result.update(total_parameters=sum(parameter.numel() for parameter in model.parameters()),
                      trainable_parameters=sum(parameter.numel() for parameter in parameters),
                      decay_parameters=sum(parameter.numel() for parameter in decay_params),
                      no_decay_parameters=sum(parameter.numel() for parameter in no_decay_params),
                      step_lr=lr, weight_decay=1e-3, weight_decay_policy="decoupled_2d_only",
                      orthogonal_weight=.004,
                      uses_cudnn_gru=model.frame_temporal.use_cudnn,
                      correction_uses_cudnn_gru=model.frame_refine_temporal.use_cudnn)
        assert result["total_parameters"] == 30_761_974
        assert result["trainable_parameters"] == 30_761_971
        assert result["decay_parameters"] + result["no_decay_parameters"] == 30_761_971
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        updates = []
        for step in range(2):
            metrics, threshold_loss = train_epoch(model, batches, optimizer, device,
                accumulation_steps=accumulation_steps, offset_loss_weight=1., release_loss_weight=.25,
                train_thresholds=False, event_target_mode="triangular", hop_length=320, orthogonal_weight=.004)
            assert metrics["samples"] == 16 and metrics["optimizer_steps"] == 1
            assert threshold_loss == 0 and torch.equal(thresholds, model.threshold_module.raw)
            assert all(parameter.grad is not None and bool(torch.isfinite(parameter.grad).all())
                       for parameter in parameters)
            updates.append({"optimizer_step": step + 1, "metrics": metrics,
                            "threshold_loss": threshold_loss})
        torch.cuda.synchronize()
        zero_gradients = [name for name, parameter in model.named_parameters()
                         if parameter.requires_grad and not bool(parameter.grad.abs().sum() > 0)]
        assert not zero_gradients, f"Zero gradients after the second update: {zero_gradients}"
        result.update(status="passed", updates=updates, all_gradients_finite=True,
                      all_trainable_gradients_nonzero_after_second_update=True,
                      thresholds_unchanged=True)
    except torch.cuda.OutOfMemoryError as error:
        result.update(status="cuda_oom", error=str(error))
    except Exception as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}")
    finally:
        result["elapsed_seconds"] = round(time.perf_counter() - started, 3)
        result["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
        result["peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2 ** 20, 1)
        model = optimizer = parameters = batches = thresholds = None
        gc.collect()
        torch.cuda.empty_cache()
    return result


def choose_batch_pair(trial=optimizer_trial):
    trials = []
    for batch, accumulation in ((16, 1), (8, 2), (4, 4)):
        result = trial(batch, accumulation)
        trials.append(result)
        if result["status"] == "passed":
            return {"status": "passed", "trials": trials,
                    "selected_batch_size": batch, "selected_accumulation_steps": accumulation}
        if result["status"] != "cuda_oom":
            break
    return {"status": "failed", "trials": trials,
            "reason": "No verified batch pair; inspect the error before starting training."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="diagnostics/v146-gpu-smoke.json")
    args = parser.parse_args()
    report = {"schema": "v146_gpu_smoke_v1", "model_version": "14.6",
              "client_date": "2026-12-01", "created_at": datetime.now(timezone.utc).isoformat(),
              "run": False, "status": "skipped", "effective_batch_size": 16,
              "seconds_per_window": 4, "frames": 201, "dtype": "float32",
              "fixed_thresholds": [.5, .5, .5], "synthetic_inputs": True,
              "long_training_started": False, "full_benchmark_started": False, "dataset_changed": False}
    try:
        observation = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=10)
        name, utilization, used, total = [value.strip() for value in observation.stdout.strip().splitlines()[0].split(",")]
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
        def timeout_report():
            report.update(run=True, status="timed_out", reason="Bounded GPU check exceeded 90 seconds; no batch setting verified.")
            Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            os._exit(2)
        watchdog = threading.Timer(90, timeout_report)
        watchdog.daemon = True
        watchdog.start()
        try:
            report.update(run=True, **choose_batch_pair())
        finally:
            watchdog.cancel()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    if report["status"] == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
