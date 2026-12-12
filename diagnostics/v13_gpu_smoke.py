"""One bounded V13 batch-6/accumulation-2 update, without a training run."""

import json
import subprocess
import time
from pathlib import Path

import torch

from piano_ml.model import DualGRUSustainPianoNet
from piano_ml.training import train_epoch


def main():
    output = Path("diagnostics/v13-gpu-smoke.json")
    report = {"date": "2026-10-26", "model_version": "13", "run": False,
              "physical_batch_size": 6, "accumulation_steps": 2, "seconds_per_window": 4,
              "frames": 201, "dtype": "float32", "rnn_backend": "auto"}
    observation = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True, timeout=10).stdout.strip().splitlines()[0]
    device_name, utilization, memory_used, memory_total = [item.strip() for item in observation.split(",")]
    report.update(device=device_name, utilization_before_percent=int(utilization),
                  total_memory_mib=int(memory_total), memory_used_before_mib=int(memory_used))
    if int(utilization) > 5 or int(memory_used) > 1024:
        report["reason"] = "GPU was active; bounded check was not launched."
    elif not torch.cuda.is_available():
        report["reason"] = "CUDA is unavailable."
    else:
        torch.set_num_threads(2)
        torch.manual_seed(13)
        device = torch.device("cuda")
        model = DualGRUSustainPianoNet().to(device).train()
        report["trainable_parameters"] = sum(parameter.numel() for parameter in model.parameters())
        report["uses_cudnn_gru"] = model.frame_temporal.use_cudnn
        groups = [{"params": [parameter for name, parameter in model.named_parameters()
                               if not name.startswith("threshold_module.")], "lr": .0003, "weight_decay": 1e-4},
                  {"params": model.threshold_module.parameters(), "lr": .003, "weight_decay": 0.}]
        optimizer = torch.optim.AdamW(groups)
        batches = []
        for _ in range(2):
            waves = torch.randn(6, 64000) * .05
            targets = {head: torch.zeros(6, 201, 1 if head.startswith("pedal") else 88)
                       for head in ("frame", "onset", "offset", "velocity", "pedal", "pedal_onset", "pedal_offset")}
            targets["frame"][:, 10:100, 39] = 1
            targets["onset"][:, 9:12, 39] = torch.tensor([.5, 1., .5])
            targets["offset"][:, 99:102, 39] = torch.tensor([.5, 1., .5])
            targets["velocity"][:, 9:12, 39] = .7
            targets["pedal"][:, 15:110] = 1
            targets["pedal_onset"][:, 15:17] = 1
            targets["pedal_offset"][:, 110:112] = 1
            batches.append((waves, targets))
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        try:
            metrics, threshold_loss = train_epoch(
                model, batches, optimizer, device, accumulation_steps=2,
                offset_loss_weight=1., release_loss_weight=.25,
                event_target_mode="triangular", hop_length=320)
            torch.cuda.synchronize()
            report.update(run=True, status="passed", metrics=metrics, threshold_loss=threshold_loss)
            assert metrics["samples"] == 12 and metrics["optimizer_steps"] == 1
            for parameter in model.parameters():
                assert parameter.grad is not None and bool(torch.isfinite(parameter.grad).all())
        except Exception as error:
            report.update(run=True, status="failed", error=f"{type(error).__name__}: {error}")
        report.update(elapsed_seconds=round(time.perf_counter() - started, 3),
                      peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2 ** 20, 1),
                      peak_reserved_mib=round(torch.cuda.max_memory_reserved() / 2 ** 20, 1))
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    if report.get("status") == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
