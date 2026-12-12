"""Measure two synthetic V15-family optimizer updates per window size on an idle GPU."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

import torch

from piano_ml.model import (V15_ARCHITECTURE, V15_MODEL_VERSION, V152_ARCHITECTURE,
                            V152_MODEL_VERSION, V153_ARCHITECTURE, V153_MODEL_VERSION, build_model)
from piano_ml.thresholds import Thresholds
from piano_ml.training import cosine_epoch_lr, resolve_amp, train_epoch


MODELS = {V15_ARCHITECTURE: (V15_MODEL_VERSION, 13_957_235),
          V152_ARCHITECTURE: (V152_MODEL_VERSION, 14_268_891),
          V153_ARCHITECTURE: (V153_MODEL_VERSION, 14_219_467)}


def batch_for_window(batch_size, seconds):
    samples = 16000 * seconds
    frames = samples // 320 + 1
    waves = torch.randn(batch_size, samples) * .05
    targets = {head: torch.zeros(batch_size, frames, 1 if head.startswith("pedal") else 88)
               for head in ("frame", "onset", "offset", "velocity", "pedal", "pedal_onset", "pedal_offset")}
    targets["frame"][:, 10:100, 39] = 1.
    targets["onset"][:, 9:12, 39] = torch.tensor([.5, 1., .5])
    targets["offset"][:, 99:102, 39] = torch.tensor([.5, 1., .5])
    targets["velocity"][:, 9:12, 39] = .7
    targets["pedal"][:, 15:110] = 1.
    targets["pedal_onset"][:, 15:17] = 1.
    targets["pedal_offset"][:, 110:112] = 1.
    return waves, targets


def measure(seconds, batch_size, amp, architecture=V15_ARCHITECTURE, effective_batch_size=16):
    if batch_size < 1 or effective_batch_size < 1 or effective_batch_size % batch_size:
        raise ValueError("The physical batch must be a positive divisor of the effective batch.")
    torch.manual_seed(42)
    torch.set_num_threads(2)
    device = torch.device("cuda", 0)
    if sys.platform == "win32":
        # Avoid WDDM silently paging large activation tensors to host memory.
        # Use the free dedicated VRAM observed before allocating model tensors.
        obs = gpu_observation()
        fraction = (obs["total_memory_mib"] - obs["memory_used_mib"]) / obs["total_memory_mib"]
        torch.cuda.set_per_process_memory_fraction(fraction, device)
    precision = resolve_amp(amp, device, architecture)
    scaler = torch.amp.GradScaler("cuda") if precision == "fp16" else None
    accumulation = effective_batch_size // batch_size
    result = dict(seconds=seconds, frames=seconds * 50 + 1, batch_size=batch_size,
                  accumulation_steps=accumulation, precision=precision, step_seconds=[])
    if sys.platform == "win32":
        result["allocator_limit_mib"] = obs["total_memory_mib"] - obs["memory_used_mib"]
    torch.cuda.reset_peak_memory_stats()
    try:
        model = build_model({"architecture": architecture}).to(device).train()
        model.threshold_module.initialize(Thresholds(.5, .5, .5))
        model.threshold_module.requires_grad_(False)
        thresholds = model.threshold_module.raw.detach().clone()
        parameters = [p for p in model.parameters() if p.requires_grad]
        assert sum(p.numel() for p in parameters) == MODELS[architecture][1]
        lr = cosine_epoch_lr(1, .0003, 1e-5, 5, 100)
        optimizer = torch.optim.AdamW([
            {"params": [p for p in parameters if p.ndim >= 2], "weight_decay": 1e-3},
            {"params": [p for p in parameters if p.ndim < 2], "weight_decay": 0.},
        ], lr=lr)
        batches = [batch_for_window(batch_size, seconds) for _ in range(accumulation)]
        is_v153 = architecture == V153_ARCHITECTURE
        for _ in range(2):
            torch.cuda.synchronize()
            start = time.perf_counter()
            metrics, threshold_loss = train_epoch(model, batches, optimizer, device,
                accumulation_steps=accumulation,
                positive_weight=2. if is_v153 else 5.,
                event_weight=4. if is_v153 else 10.,
                offset_loss_weight=1., release_loss_weight=.25,
                train_thresholds=False, event_target_mode="triangular", hop_length=320,
                orthogonal_weight=.002, amp=precision, scaler=scaler,
                pedal_event_target_mode="triangular" if is_v153 else "binary_two_frame")
            torch.cuda.synchronize()
            result["step_seconds"].append(round(time.perf_counter() - start, 3))
            assert metrics["optimizer_steps"] == 1 and metrics["samples"] == effective_batch_size
            assert threshold_loss == 0 and torch.equal(thresholds, model.threshold_module.raw)
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters)
        assert all(p.grad.count_nonzero() for p in parameters)
        result["status"] = "passed"
    except torch.cuda.OutOfMemoryError as exc:
        result.update(status="cuda_oom", error=str(exc))
    result.update(peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1),
                  peak_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20, 1))
    return result


def gpu_observation():
    observation = subprocess.run(["nvidia-smi", "--id=0",
        "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True, timeout=10)
    name, utilization, used, total = [v.strip() for v in observation.stdout.strip().split(",")]
    return dict(device=name, utilization_percent=int(utilization), memory_used_mib=int(used),
                total_memory_mib=int(total))


def windows_compute_utilization():
    # WDDM includes the desktop compositor in NVIDIA's aggregate utilization.
    # Inspect engine counters so a browser or 3D window does not block a trial.
    command = ("$ErrorActionPreference='Stop'; "
               "$samples=(Get-Counter '\\GPU Engine(*)\\Utilization Percentage' "
               "-SampleInterval 1 -MaxSamples 2 -ErrorAction SilentlyContinue).CounterSamples; "
               "if (-not $samples) {throw 'GPU engine counters unavailable'}; "
               "$compute=$samples | Where-Object { $_.InstanceName -match 'engtype_(compute|cuda)' }; "
               "[double](($compute | Measure-Object CookedValue -Maximum).Maximum)")
    observation = subprocess.run(["powershell", "-NoProfile", "-Command", command],
                                 text=True, capture_output=True, timeout=15, check=True)
    return float(observation.stdout.strip())


def run_preflight(amp, architecture=V15_ARCHITECTURE, effective_batch_size=16, seconds=None):
    if effective_batch_size < 1:
        raise ValueError("Effective batch size must be positive.")
    report = {"created_at": datetime.now(timezone.utc).isoformat(), "model_version": MODELS[architecture][0],
              "architecture": architecture, "status": "skipped", "effective_batch_size": effective_batch_size,
              "synthetic_inputs": True, "windows": []}
    try:
        obs = gpu_observation()
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return {**report, "reason": f"Could not confirm an idle GPU: {exc}"}
    report.update(obs)
    if obs["utilization_percent"] > 5 or obs["memory_used_mib"] > 1024:
        if sys.platform != "win32":
            return {**report, "reason": "GPU exceeds the idle guard (5% utilization and 1024 MiB in use)."}
        try:
            report["compute_utilization_percent"] = windows_compute_utilization()
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            return {**report, "reason": f"Could not verify WDDM compute engine activity: {exc}"}
        if report["compute_utilization_percent"] > 5:
            return {**report, "reason": "GPU compute engines are active."}
    if not torch.cuda.is_available():
        return {**report, "reason": "CUDA unavailable"}
    report["successful_configurations"] = []
    batch_sizes = [size for size in range(effective_batch_size, 0, -1) if effective_batch_size % size == 0]
    for window_seconds in (4, 8) if seconds is None else (seconds,):
        window = dict(seconds=window_seconds, experimental=(window_seconds == 8), status="failed", trials=[])
        report["windows"].append(window)
        for batch_size in batch_sizes:
            # A fresh process releases CUDA allocations after an OOM. A deadline
            # also bounds Windows drivers which page into shared host memory.
            try:
                result = subprocess.run([sys.executable, "-B", "-m", "diagnostics.v15_gpu_smoke",
                    "--architecture", architecture, "--effective-batch-size", str(effective_batch_size),
                    "--trial", str(window_seconds), str(batch_size), "--amp", amp],
                    capture_output=True, text=True, timeout=180, check=True)
                trial = json.loads(result.stdout.strip().splitlines()[-1])
            except subprocess.TimeoutExpired:
                trial = dict(status="timed_out", error="Trial exceeded 180 seconds.", batch_size=batch_size)
            except (subprocess.CalledProcessError, ValueError, IndexError) as exc:
                trial = dict(status="failed", error=getattr(exc, "stderr", "") or str(exc), batch_size=batch_size)
            window["trials"].append(trial)
            if trial["status"] != "cuda_oom":
                window["status"] = trial["status"]
                if trial["status"] == "passed":
                    summary = dict(seconds=window_seconds, physical_batch_size=trial["batch_size"],
                                   accumulation_steps=trial["accumulation_steps"],
                                   precision=trial["precision"],
                                   peak_allocated_mib=trial["peak_allocated_mib"],
                                   peak_reserved_mib=trial["peak_reserved_mib"],
                                   step_seconds=trial["step_seconds"])
                    window["selected"] = summary
                    report["successful_configurations"].append(summary)
                break
        else:
            if window["trials"] and all(t["status"] == "cuda_oom" for t in window["trials"]):
                window["status"] = "cuda_oom"
    statuses = {w["seconds"]: w["status"] for w in report["windows"]}
    has_non_oom_error = any(s in ("failed", "timed_out") for s in statuses.values())
    if has_non_oom_error:
        report["status"] = "failed"
    elif statuses.get(seconds or 4) == "passed":
        report["status"] = "passed"
    elif all(s == "cuda_oom" for s in statuses.values()):
        report["status"] = "cuda_oom"
    else:
        report["status"] = "failed"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=tuple(MODELS), default=V15_ARCHITECTURE)
    parser.add_argument("--effective-batch-size", type=int, default=16)
    parser.add_argument("--seconds", type=int, choices=(4, 6, 8), help="Test one clip length; defaults to 4 and 8 seconds.")
    parser.add_argument("--output", type=Path, help="Defaults to diagnostics/v<model version>-gpu-smoke.json.")
    parser.add_argument("--amp", choices=("auto", "none", "bf16", "fp16"), default="auto")
    parser.add_argument("--trial", type=int, nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.effective_batch_size < 1:
        parser.error("--effective-batch-size must be positive.")
    if args.trial:
        print(json.dumps(measure(*args.trial, args.amp, args.architecture, args.effective_batch_size)))
        return
    report = run_preflight(args.amp, args.architecture, args.effective_batch_size, args.seconds)
    output = args.output or Path(f"diagnostics/v{report['model_version']}-gpu-smoke.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["status"] == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
