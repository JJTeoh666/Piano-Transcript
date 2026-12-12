"""One bounded V13.7 fixed-threshold batch-12/accumulation-1 GPU update."""

import json
import subprocess
import time
from pathlib import Path

import torch

from piano_ml.model import SingleSTFTIndependentCNNFourGRUSustainPianoNet
from piano_ml.thresholds import Thresholds
from piano_ml.training import train_epoch


def main():
    report = {"date": "2026-11-03", "model_version": "13.7", "run": False,
              "physical_batch_size": 12, "accumulation_steps": 1, "seconds_per_window": 4,
              "frames": 201, "dtype": "float32", "rnn_backend": "auto",
              "fixed_thresholds": [.5, .5, .5]}
    try:
        observation = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"], capture_output=True, text=True,
            check=True, timeout=10).stdout.strip().splitlines()[0]
        name, utilization, memory_used, memory_total = [value.strip() for value in observation.split(",")]
        report.update(device=name, utilization_before_percent=int(utilization),
                      memory_used_before_mib=int(memory_used), total_memory_mib=int(memory_total))
        idle = int(utilization) <= 5 and int(memory_used) <= 1024
    except (OSError, subprocess.SubprocessError, IndexError, ValueError) as error:
        idle = False
        report["reason"] = f"Could not confirm an idle GPU: {type(error).__name__}: {error}"
    if not idle:
        report.setdefault("reason", "GPU was active; bounded check was not launched.")
    elif not torch.cuda.is_available():
        report["reason"] = "CUDA is unavailable."
    else:
        torch.set_num_threads(2)
        torch.manual_seed(134)
        device = torch.device("cuda")
        model = SingleSTFTIndependentCNNFourGRUSustainPianoNet().to(device).train()
        model.threshold_module.initialize(Thresholds(.5, .5, .5))
        model.threshold_module.requires_grad_(False)
        report["total_parameters"] = sum(parameter.numel() for parameter in model.parameters())
        report["trainable_parameters"] = sum(parameter.numel() for parameter in model.parameters()
                                             if parameter.requires_grad)
        report["uses_cudnn_gru"] = model.frame_temporal.use_cudnn
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=.0003, weight_decay=1e-4)
        batches = []
        for _ in range(1):
            waves = torch.randn(12, 64000) * .05
            targets = {head: torch.zeros(12, 201, 1 if head.startswith("pedal") else 88)
                       for head in ("frame", "onset", "offset", "velocity", "pedal",
                                    "pedal_onset", "pedal_offset")}
            targets["frame"][:, 10:100, 39] = 1
            targets["onset"][:, 9:12, 39] = torch.tensor([.5, 1., .5])
            targets["offset"][:, 99:102, 39] = torch.tensor([.5, 1., .5])
            targets["velocity"][:, 9:12, 39] = .7
            targets["pedal"][:, 15:110] = 1
            targets["pedal_onset"][:, 15:17] = 1
            targets["pedal_offset"][:, 110:112] = 1
            batches.append((waves, targets))
        threshold_before = model.threshold_module.raw.detach().clone()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        try:
            metrics, threshold_loss = train_epoch(
                model, batches, optimizer, device, accumulation_steps=1,
                offset_loss_weight=1., release_loss_weight=.25, train_thresholds=False,
                event_target_mode="triangular", hop_length=320)
            torch.cuda.synchronize()
            assert metrics["samples"] == 12 and metrics["optimizer_steps"] == 1
            assert threshold_loss == 0 and metrics["loss_components"]["threshold"] == 0
            assert torch.equal(threshold_before, model.threshold_module.raw)
            for parameter in parameters:
                assert parameter.grad is not None and bool(torch.isfinite(parameter.grad).all())
                assert bool(parameter.grad.abs().sum() > 0)
            report.update(run=True, status="passed", metrics=metrics, threshold_loss=threshold_loss)
        except Exception as error:
            report.update(run=True, status="failed", error=f"{type(error).__name__}: {error}")
        report.update(elapsed_seconds=round(time.perf_counter() - started, 3),
                      peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2 ** 20, 1),
                      peak_reserved_mib=round(torch.cuda.max_memory_reserved() / 2 ** 20, 1))
    output = Path("diagnostics/v137-gpu-smoke.json")
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    if report.get("status") == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
