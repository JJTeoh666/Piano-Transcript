"""Training, validation threshold calibration, and resumable checkpoints."""

import hashlib
import json
import math
import random
import secrets
import time
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import MaestroWindows, collate_windows
from .middle_data import FOCUS_LOW_NOTE, FOCUS_HIGH_NOTE
from .calibration import Calibration
from .avgf import avgf_accumulators
from .inference import get_device
from .thresholds import Thresholds, saved_thresholds, threshold_grid, requested_grid
from .model import (N_NOTES, LOW_NOTE, HIGH_NOTE, SAMPLE_RATE, HOP_LENGTH, build_model,
                    model_config, DEFAULT_ARCHITECTURE, FOURIER_ARCHITECTURE, V9_ARCHITECTURE, V10_ARCHITECTURE, V101_ARCHITECTURE, V11_ARCHITECTURE,
                    AVGF_ARCHITECTURES, V111_ARCHITECTURE, V12_ARCHITECTURE, V121_ARCHITECTURE, V122_ARCHITECTURE, V123_ARCHITECTURE, V124_ARCHITECTURE, V125_ARCHITECTURE, V126_ARCHITECTURE, V127_ARCHITECTURE, V128_ARCHITECTURE, V129_ARCHITECTURE, V1210_ARCHITECTURE, V13_ARCHITECTURE, V131_ARCHITECTURE, V132_ARCHITECTURE, V133_ARCHITECTURE, V134_ARCHITECTURE, V135_ARCHITECTURE, V136_ARCHITECTURE, V137_ARCHITECTURE, V138_ARCHITECTURE, V14_ARCHITECTURE, V141_ARCHITECTURE, V142_ARCHITECTURE, V143_ARCHITECTURE, V144_ARCHITECTURE, V145_ARCHITECTURE, V146_ARCHITECTURE, V15_ARCHITECTURE, FIVE_SCORE_ARCHITECTURES,
                    BALANCED_ARCHITECTURES, RECURRENT_CONV_ARCHITECTURES,
                    V152_ARCHITECTURE, V153_ARCHITECTURE, V15_ARCHITECTURES, V15_CNN_CHANNELS,
                    MULTIRES_ARCHITECTURES, default_selection_metric, checkpoint_format_version,
                    V153_MODEL_VERSION, V153_WINDOW_SECONDS,
                    V16_ARCHITECTURE, V16_MODEL_VERSION, V16_WINDOW_SECONDS, REFINED_ARCHITECTURES,
                    V161_ARCHITECTURE, V161_MODEL_VERSION, V161_WINDOW_SECONDS, KEY_QUERY_ARCHITECTURES,
                    V161_PEDAL_DROPOUT)
from .policies import default_event_policy, normalize_event_policy, model_event_policy, target_policy_options
from .decode import decoder_policy
from .timing import model_hop_length, validate_hop_length, validate_checkpoint_timing, duration_frames

LOSS_COMPONENTS = ("frame", "onset", "offset", "release", "velocity", "pedal", "threshold")
PITCH_EMPHASIS_VERSION = 2
COORDINATED_ARCHITECTURES = (V142_ARCHITECTURE, V143_ARCHITECTURE, V144_ARCHITECTURE, V145_ARCHITECTURE, V146_ARCHITECTURE, *V15_ARCHITECTURES)
SPLIT_FAN_ARCHITECTURES = (V12_ARCHITECTURE, V121_ARCHITECTURE, V122_ARCHITECTURE, V123_ARCHITECTURE, V124_ARCHITECTURE, V125_ARCHITECTURE, V126_ARCHITECTURE)
V12_ARCHITECTURES = (*SPLIT_FAN_ARCHITECTURES, V127_ARCHITECTURE, V128_ARCHITECTURE, V129_ARCHITECTURE, V1210_ARCHITECTURE)
V13_ARCHITECTURES = (V13_ARCHITECTURE, V131_ARCHITECTURE, V132_ARCHITECTURE, V133_ARCHITECTURE, V134_ARCHITECTURE, V135_ARCHITECTURE, V136_ARCHITECTURE, V137_ARCHITECTURE, V138_ARCHITECTURE, V14_ARCHITECTURE, V141_ARCHITECTURE, *COORDINATED_ARCHITECTURES)
SPLIT_SUSTAIN_ARCHITECTURES = (*V12_ARCHITECTURES, *V13_ARCHITECTURES)


NO_DECAY_PARAMETER_NAMES = frozenset({"position", "key_queries", "key_bias_delta"})


def resolve_amp(requested, device, architecture, saved_mode=None):
    """Select recognizer precision and restore the exact mode on resume."""
    mode = requested or "auto"
    if saved_mode is not None:
        if mode not in ("auto", saved_mode):
            raise ValueError("Changing --amp on resume is unsupported; initialize a separate experiment.")
        mode = saved_mode
    if mode == "auto" and (architecture not in V15_ARCHITECTURES or device.type != "cuda"):
        return "none"
    if device.type == "cuda" and mode in ("auto", "bf16"):
        # Check the device actually used for training on mixed-generation hosts.
        with torch.cuda.device(device):
            supports_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
        if mode == "auto":
            return "bf16" if supports_bf16 else "fp16"
        if not supports_bf16:
            raise ValueError("BF16 training requires a supported device.")
    if mode not in ("none", "bf16", "fp16"):
        raise ValueError("Unsupported --amp mode.")
    if mode == "fp16" and device.type != "cuda":
        raise ValueError("FP16 training requires CUDA.")
    if mode == "bf16" and device.type not in ("cpu", "cuda"):
        raise ValueError("BF16 training requires a supported device.")
    return mode


def recognizer_forward(model, waves, amp):
    """Autocast model arithmetic, then return FP32 logits for losses and metrics."""
    if amp == "none":
        return model(waves)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[amp]
    with torch.autocast(device_type=waves.device.type, dtype=dtype):
        output = model(waves)
    if isinstance(output, dict):
        return {head: logits.float() for head, logits in output.items()}
    return output.float()


def cosine_epoch_lr(epoch: int, initial_lr: float, min_lr: float = 1e-5,
                    warmup_epochs: int = 5, horizon_epochs: int = 100) -> float:
    """Deterministic 1-indexed epoch LR: linear warmup then half-cosine decay."""
    if isinstance(warmup_epochs, bool) or not isinstance(warmup_epochs, int) or warmup_epochs < 0:
        raise ValueError("--lr-warmup-epochs must be a nonnegative integer.")
    if isinstance(horizon_epochs, bool) or not isinstance(horizon_epochs, int) or horizon_epochs < 1:
        raise ValueError("--lr-horizon must be a positive integer.")
    if isinstance(min_lr, bool) or not math.isfinite(min_lr) or min_lr < 0 or min_lr > initial_lr:
        raise ValueError("--lr-min must be finite, nonnegative, and at most initial LR.")
    if warmup_epochs > horizon_epochs:
        raise ValueError("--lr-warmup-epochs cannot exceed --lr-horizon.")
    if warmup_epochs and epoch <= warmup_epochs:
        return float(initial_lr * (epoch / warmup_epochs))
    if epoch >= horizon_epochs or horizon_epochs == warmup_epochs:
        return float(min_lr)
    progress = (epoch - warmup_epochs) / (horizon_epochs - warmup_epochs)
    return float(min_lr + 0.5 * (initial_lr - min_lr) * (1.0 + math.cos(math.pi * progress)))


def make_lr_scheduler(optimizer, mode, patience=15, *, exact_epochs=True, min_lr=1e-6):
    """Halve LR after the requested consecutive failures, matching checkpoint tolerance."""
    if not isinstance(patience, int) or isinstance(patience, bool) or patience < 0:
        raise ValueError("--lr-patience must be a nonnegative integer.")
    if isinstance(min_lr, bool) or not math.isfinite(min_lr) or min_lr < 0:
        raise ValueError("--lr-min must be finite and nonnegative.")
    # PyTorch reduces when num_bad_epochs > patience, hence the one-epoch adjustment.
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode=mode, factor=0.5,
        patience=max(0, patience - 1) if exact_epochs else patience,
        threshold=1e-6, threshold_mode="abs", min_lr=min_lr)


class _FrameBCEAccumulator:
    """Unweighted frame BCE, with element and legacy batch mean reductions."""

    def __init__(self):
        self.element_total = None
        self.batch_total = None
        self.elements = 0
        self.batches = 0

    @torch.no_grad()
    def add(self, logits, targets):
        value = nn.functional.binary_cross_entropy_with_logits(logits, targets).to(torch.float64)
        count = targets.numel()
        if self.element_total is None:
            self.element_total = value * count
            self.batch_total = value.clone()
        else:
            self.element_total += value * count
            self.batch_total += value
        self.elements += count
        self.batches += 1

    def mean(self):
        return float(self.element_total / self.elements)

    def batch_mean(self):
        return float(self.batch_total / self.batches)


def save_checkpoint(payload: dict, path: Path) -> None:
    temporary = path.with_name(path.name + ".partial")
    torch.save(payload, temporary)
    for attempt in range(5):
        try:
            temporary.replace(path)
            return
        except PermissionError as error:
            # Windows scanners can briefly lock a completed checkpoint.
            # Keep the old checkpoint intact and bound retries to 0.75 seconds.
            if getattr(error, "winerror", None) not in (5, 32, 33) or attempt == 4:
                raise
            time.sleep(0.05 * 2 ** attempt)


def rng_state() -> dict:
    state = np.random.get_state()
    return {"python": random.getstate(), "torch": torch.get_rng_state(),
            "numpy": (state[0], state[1].tolist(), int(state[2]), int(state[3]), float(state[4])),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state: dict, device: torch.device) -> None:
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    name, keys, position, gaussian, cached = state["numpy"]
    np.random.set_state((name, np.array(keys, dtype=np.uint32), position, gaussian, cached))
    if device.type == "cuda" and len(state["cuda"]) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(state["cuda"])


def score(model: nn.Module, loader: DataLoader, device: torch.device,
          thresholds=(0.5,), selection_metric="f1", min_note_seconds=None,
          threshold_configs=None, avgf_temperature=0.1, avgf_regularization=0.05,
          reference_thresholds=None, include_avgf=True, loss_options=None,
          release_threshold=None, release_ms=None, amp="none") -> dict:
    """Calibrate on fixed validation windows, aggregating micro and pitch metrics."""
    model.eval()
    hop_length = model_hop_length(model)
    release_options = {key: value for key, value in
                       (("release_threshold", release_threshold), ("release_ms", release_ms))
                       if value is not None}
    calibration = Calibration(threshold_configs if threshold_configs is not None else
                              [model.learned_thresholds()] if hasattr(model, "learned_thresholds") else
                              threshold_grid(Thresholds(), shared_values=thresholds), min_note_seconds,
                              release_frames=model_config(model).get("release_frames", 2),
                              decoder_profile=model_event_policy(model)["decoder_profile"],
                              hop_length=hop_length, **release_options)
    avgf = avgf_accumulators(model, calibration.grid, avgf_temperature, avgf_regularization) if include_avgf else {}
    reference_calibration = (Calibration([reference_thresholds], min_note_seconds,
                            release_frames=model_config(model).get("release_frames", 2),
                            decoder_profile=model_event_policy(model)["decoder_profile"], hop_length=hop_length,
                            **release_options)
                 if reference_thresholds is not None and reference_thresholds not in calibration.grid else None)
    reference_avgf = avgf_accumulators(model, [reference_thresholds], avgf_temperature, avgf_regularization) if reference_calibration and include_avgf else {}
    if selection_metric == "avgf_loss" and not avgf:
        raise ValueError("AvgF loss selection requires a V8/V8.1, V9, V10, V10.1, V11, V11.1 or V12 model.")
    frame_loss = _FrameBCEAccumulator()
    diagnostic_losses = _ValidationLosses()
    with torch.inference_mode():
        for waves, labels in loader:
            waves = waves.to(device)
            truth = labels["frame"] if isinstance(labels, dict) else labels
            output = recognizer_forward(model, waves, amp)
            output = output if isinstance(output, dict) else {"frame": output}
            frame_loss.add(output["frame"], truth.to(device))
            model_policy = model_event_policy(model)
            diagnostic_losses.add(output, labels, device, {
                "event_target_mode": model_policy["event_target_mode"],
                "pedal_event_target_mode": model_policy.get("pedal_event_target_mode", "binary_two_frame"),
                "hop_length": hop_length, **(loss_options or {})})
            probabilities = {key: logits.sigmoid().cpu().numpy() for key, logits in output.items()}
            if avgf:
                if not isinstance(labels, dict) or any(head not in labels for head in ("frame", "onset", "offset")):
                    raise ValueError("AvgF validation requires frame, onset and offset targets.")
                for accumulator in avgf.values():
                    accumulator.add(probabilities, {head: labels[head].numpy() for head in ("frame", "onset", "offset")})
                for accumulator in reference_avgf.values():
                    accumulator.add(probabilities, {head: labels[head].numpy() for head in ("frame", "onset", "offset")})
            truth = truth.numpy() >= 0.5
            duration = waves.shape[1] / SAMPLE_RATE
            for index in range(len(waves)):
                reference = labels.get("reference_notes", [None] * len(waves))[index] if isinstance(labels, dict) else None
                calibration.add({key: value[index] for key, value in probabilities.items()},
                                truth[index], reference, duration, window=True,
                                pedal_truth=labels["pedal"][index].numpy() if isinstance(labels, dict) and "pedal" in labels else None,
                                reference_pedals=labels.get("reference_pedals", [None] * len(waves))[index] if isinstance(labels, dict) else None)
                if reference_calibration is not None:
                    reference_calibration.add({key: value[index] for key, value in probabilities.items()},
                                              truth[index], reference, duration, window=True)
    result = {"loss": frame_loss.batch_mean(), "frame_bce": frame_loss.mean(),
            **diagnostic_losses.results(),
            "event_policy": model_event_policy(model),
            "event_decoder": decoder_policy(model_event_policy(model)["decoder_profile"], hop_length=hop_length),
            **({"sample_rate": SAMPLE_RATE, "hop_length": hop_length} if hop_length != HOP_LENGTH or getattr(model, "architecture", None) in (V129_ARCHITECTURE, *V13_ARCHITECTURES) else {}),
            **calibration.results(selection_metric, {values: accumulator.results() for values, accumulator in avgf.items()})}
    if reference_thresholds is not None:
        if reference_calibration is not None:
            reference_result = reference_calibration.results(selection_metric,
                {values: accumulator.results() for values, accumulator in reference_avgf.items()})
            reference_result.pop("threshold_curve", None)
            reference_result.pop("per_pitch_notes", None)
        else:
            reference_result = next(entry.copy() for entry in result["threshold_curve"]
                                    if Thresholds(**entry["thresholds"]) == reference_thresholds)
        result["reference"] = {**reference_result, "frame_bce": result["frame_bce"]}
    return result


class _ValidationLosses:
    """Detached accumulators: element-weighted head errors and sample-weighted components."""

    def __init__(self):
        self.sums, self.counts = {}, {}

    def add_value(self, name, numerator, denominator):
        value = numerator.detach().to(torch.float64)
        self.sums[name] = self.sums.get(name, 0) + value
        self.counts[name] = self.counts.get(name, 0) + denominator

    @torch.no_grad()
    def add(self, output, labels, device, options):
        targets = {key: value.to(device) for key, value in labels.items() if isinstance(value, torch.Tensor)} if isinstance(labels, dict) else {"frame": labels.to(device)}
        for head, logits in output.items():
            if head not in targets:
                continue
            if head == "velocity":
                mask = targets.get("onset", torch.zeros_like(logits))
                if options.get("velocity_loss") == "bce":
                    errors = nn.functional.binary_cross_entropy_with_logits(logits.float(), targets[head].float(), reduction="none")
                else:
                    errors = (logits.sigmoid() - targets[head]) ** 2
                self.add_value("head:velocity", (errors * mask).sum(), mask.sum().detach())
            else:
                error = nn.functional.binary_cross_entropy_with_logits(logits, targets[head], reduction="sum")
                self.add_value("head:" + head, error, targets[head].numel())
        required = {"frame", "onset", "offset", "velocity", "pedal"}
        source = output if required <= output.keys() and required <= targets.keys() else output["frame"]
        components = training_loss_components(source, targets, **options)
        for key, value in components.items():
            self.add_value("component:" + key, value * len(output["frame"]), len(output["frame"]))

    def results(self):
        heads, components = {}, {}
        for key, value in self.sums.items():
            count = self.counts[key]
            denominator = count.clamp_min(1) if isinstance(count, torch.Tensor) else max(1, count)
            (heads if key.startswith("head:") else components)[key.split(":", 1)[1]] = float(value / denominator)
        return {"head_losses": heads, "loss_components": components}


def _explicit_thresholds(values, option):
    """Three global cutoffs representable by the bounded threshold module."""
    if values is None:
        return None
    try:
        values = list(values)
        if len(values) != 3 or any(isinstance(value, bool) or not math.isfinite(value)
                                   or not 0.05 < value < 0.95 for value in values):
            raise ValueError
        return [float(value) for value in values]
    except (TypeError, ValueError):
        raise ValueError(f"{option} needs three finite values strictly between 0.05 and 0.95 (frame onset offset).") from None


def pitch_loss_weights(bass_max_note=47, treble_min_note=84, edge_loss_weight=1.0,
                       device=None, middle_loss_weight=1.0,
                       middle_min_note=FOCUS_LOW_NOTE, middle_max_note=FOCUS_HIGH_NOTE):
    """Weight positive and negative errors; explicit middle emphasis overrides edges."""
    if not LOW_NOTE <= bass_max_note < treble_min_note <= HIGH_NOTE:
        raise ValueError("Focus ranges must be disjoint piano MIDI ranges (21–108).")
    if not math.isfinite(edge_loss_weight) or edge_loss_weight <= 0:
        raise ValueError("Edge loss weight must be finite and positive.")
    if not math.isfinite(middle_loss_weight) or middle_loss_weight <= 0:
        raise ValueError("Middle loss weight must be finite and positive.")
    if not LOW_NOTE <= middle_min_note <= middle_max_note <= HIGH_NOTE:
        raise ValueError("Middle focus must be an inclusive piano MIDI range (21-108).")
    pitches = torch.arange(LOW_NOTE, HIGH_NOTE + 1, device=device)
    weights = torch.where((pitches <= bass_max_note) | (pitches >= treble_min_note),
                          float(edge_loss_weight), 1.0)
    if middle_loss_weight != 1:
        weights = torch.where((pitches >= middle_min_note) & (pitches <= middle_max_note),
                              float(middle_loss_weight), weights)
    return weights


VELOCITY_LOSSES = ("mse", "bce")
NOTE_LOSS_DEFAULTS = {"onset_loss_weight": 1.0, "quiet_onset_weight": 0.0, "velocity_loss": "mse"}


def quiet_onset_weights(targets, quiet_onset_weight):
    """Per-frame onset weights: positives get ``1 + w * (1 - velocity)`` normalised to mean 1
    over the positives; every other frame keeps weight 1. Silent clips return all ones."""
    positive = targets["onset"] > 0
    raw = 1 + quiet_onset_weight * (1 - targets["velocity"].clamp(0, 1))
    count = positive.sum()
    mean = (raw * positive).sum() / count.clamp_min(1)
    return torch.where(positive, raw / mean.clamp_min(1e-6), torch.ones_like(raw))


def training_loss_components(output, targets, positive_weight=5.0, event_weight=10.0,
                             offset_loss_weight=0.5, release_loss_weight=0.0, pitch_weights=None,
                             event_target_mode="binary_two_frame", hop_length=HOP_LENGTH,
                             pedal_event_target_mode="binary_two_frame", onset_loss_weight=1.0,
                             quiet_onset_weight=0.0, velocity_loss="mse"):
    """Return the six weighted contributions to the recognizer objective.

    V16.1 adds ``onset_loss_weight`` (scales the onset term), ``quiet_onset_weight`` (onset
    positives weighted by ``1 + w * (1 - velocity)``, normalised to mean 1 over the positives)
    and ``velocity_loss="bce"``. The defaults reproduce every earlier version exactly."""
    if velocity_loss not in VELOCITY_LOSSES:
        raise ValueError(f"Velocity loss must be one of {VELOCITY_LOSSES}.")
    hop_length = validate_hop_length(hop_length)
    frame = output["frame"] if isinstance(output, dict) else output
    weight = frame.new_full((N_NOTES,), positive_weight)

    def pitch_bce(logits, truth, positive):
        if pitch_weights is None:
            return nn.functional.binary_cross_entropy_with_logits(logits, truth, pos_weight=positive)
        errors = nn.functional.binary_cross_entropy_with_logits(logits, truth, pos_weight=positive, reduction="none")
        return (errors * pitch_weights).sum() / (pitch_weights.sum() * errors.numel() / N_NOTES)

    components = {name: frame.new_zeros(()) for name in LOSS_COMPONENTS[:-1]}
    components["frame"] = pitch_bce(frame, targets["frame"], weight)
    if not isinstance(output, dict):
        return components
    event_positive = frame.new_full((N_NOTES,), event_weight)
    for key, scale in (("onset", onset_loss_weight), ("offset", offset_loss_weight)):
        if event_target_mode == "triangular":
            errors = nn.functional.binary_cross_entropy_with_logits(output[key], targets[key], reduction="none")
            errors = errors * (1 + (event_weight - 1) * targets[key])
            if key == "onset" and quiet_onset_weight:
                errors = errors * quiet_onset_weights(targets, quiet_onset_weight)
            if pitch_weights is None:
                components[key] = scale * errors.mean()
            else:
                components[key] = scale * (errors * pitch_weights).sum() / (pitch_weights.sum() * errors.numel() / N_NOTES)
        elif event_target_mode == "binary_two_frame":
            components[key] = scale * pitch_bce(output[key], targets[key], event_positive)
        else:
            raise ValueError("Unsupported note event target mode.")
    if release_loss_weight:
        # Supervise activity around the target note endings (V11 includes sustain). This
        # penalizes both premature endings and notes held past their reference.
        radius = duration_frames(40, hop_length)
        boundary = nn.functional.max_pool1d(targets["offset"].transpose(1, 2),
                                             2 * radius + 1, stride=1, padding=radius).transpose(1, 2)
        if pitch_weights is not None:
            boundary = boundary * pitch_weights
        frame_errors = nn.functional.binary_cross_entropy_with_logits(
            frame, targets["frame"], pos_weight=weight, reduction="none")
        components["release"] = release_loss_weight * (frame_errors * boundary).sum() / boundary.sum().clamp_min(1)
    mask = targets["onset"]
    if pitch_weights is not None:
        mask = mask * pitch_weights
    if velocity_loss == "bce":
        errors = nn.functional.binary_cross_entropy_with_logits(
            output["velocity"].float(), targets["velocity"].float(), reduction="none")
    else:
        errors = (output["velocity"].sigmoid() - targets["velocity"]) ** 2
    velocity = (errors * mask).sum() / mask.sum().clamp_min(1)
    components["velocity"] = 0.5 * velocity
    components["pedal"] = 0.2 * nn.functional.binary_cross_entropy_with_logits(
        output["pedal"], targets["pedal"], pos_weight=frame.new_tensor([2.0]))
    for head in ("pedal_onset", "pedal_offset"):
        if head in output:
            if pedal_event_target_mode == "triangular":
                pedal_errors = nn.functional.binary_cross_entropy_with_logits(
                    output[head], targets[head], reduction="none")
                pedal_errors = pedal_errors * (1 + (event_weight - 1) * targets[head])
                components["pedal"] = components["pedal"] + 0.2 * pedal_errors.mean()
            elif pedal_event_target_mode == "binary_two_frame":
                components["pedal"] = components["pedal"] + 0.2 * nn.functional.binary_cross_entropy_with_logits(
                    output[head], targets[head], pos_weight=frame.new_tensor([event_weight]))
            else:
                raise ValueError("Unsupported pedal event target mode.")
    return components


def training_loss(output, targets, positive_weight=5.0, event_weight=10.0,
                  offset_loss_weight=0.5, release_loss_weight=0.0, pitch_weights=None,
                  event_target_mode="binary_two_frame", hop_length=HOP_LENGTH,
                  pedal_event_target_mode="binary_two_frame", **note_loss_options):
    """Keep the scalar objective API used by existing training callers."""
    return sum(training_loss_components(output, targets, positive_weight, event_weight,
                                        offset_loss_weight, release_loss_weight, pitch_weights,
                                        event_target_mode, hop_length, pedal_event_target_mode,
                                        **note_loss_options).values())


def train_epoch(model, loader, optimizer, device, *, accumulation_steps=1,
                positive_weight=5.0, event_weight=10.0, offset_loss_weight=0.5,
                release_loss_weight=0.0, pitch_weights=None, train_thresholds=True,
                threshold_loss_weight=1.0, threshold_temperature=0.1,
                threshold_regularization=0.05, event_target_mode="binary_two_frame", hop_length=None,
                orthogonal_weight=0.0, amp="none", scaler=None,
                pedal_event_target_mode="binary_two_frame", note_loss_options=None, ema=None):
    """Train one epoch, retaining only one microbatch's graph on the device."""
    if not isinstance(accumulation_steps, int) or isinstance(accumulation_steps, bool) or accumulation_steps < 1:
        raise ValueError("--accumulation-steps must be a positive integer.")
    hop_length = model_hop_length(model) if hop_length is None else validate_hop_length(hop_length)
    if not math.isfinite(orthogonal_weight) or orthogonal_weight < 0:
        raise ValueError("Orthogonal weight must be finite and nonnegative.")
    if orthogonal_weight and not hasattr(model, "orthogonal_convolutions"):
        raise ValueError("This model does not support orthogonal regularization.")
    if (amp == "fp16") != (scaler is not None):
        raise ValueError("FP16 training requires a persistent CUDA gradient scaler.")
    from .augmentation import GainStats
    gain_stats = GainStats()
    running = torch.zeros(2 + len(LOSS_COMPONENTS), dtype=torch.float64, device=device)
    frame_loss = _FrameBCEAccumulator()
    batches = samples = updates = 0
    orthogonal_sum = running.new_zeros(())
    iterator = iter(loader)
    while group := list(islice(iterator, accumulation_steps)):
        group_samples = sum(len(waves) for waves, _ in group)
        optimizer.zero_grad(set_to_none=True)
        for cpu_waves, cpu_targets in group:
            gain_stats.add(cpu_targets.get("augmentation"))
            batch_samples = len(cpu_waves)
            waves = cpu_waves.to(device)
            targets = {key: value.to(device) for key, value in cpu_targets.items() if isinstance(value, torch.Tensor)}
            predictions = recognizer_forward(model, waves, amp)
            components = training_loss_components(predictions, targets, positive_weight, event_weight,
                                                 offset_loss_weight, release_loss_weight, pitch_weights,
                                                 event_target_mode, hop_length, pedal_event_target_mode,
                                                 **(note_loss_options or {}))
            loss = sum(components.values())
            threshold_loss = loss.new_zeros(())
            components["threshold"] = loss.new_zeros(())
            if train_thresholds and hasattr(model, "threshold_module"):
                threshold_loss = model.threshold_module.loss(predictions, targets,
                    threshold_temperature, threshold_regularization,
                    **({"pitch_weights": pitch_weights} if getattr(model, "architecture", None) in BALANCED_ARCHITECTURES else {}))
                components["threshold"] = threshold_loss_weight * threshold_loss
                loss = loss + components["threshold"]
            loss_to_backward = loss * (batch_samples / group_samples)
            (scaler.scale(loss_to_backward) if scaler is not None else loss_to_backward).backward()
            del loss_to_backward
            running += torch.stack([loss, threshold_loss, *components.values()]).detach().to(torch.float64)
            frame_loss.add(predictions["frame"] if isinstance(predictions, dict) else predictions, targets["frame"])
            batches += 1
            samples += batch_samples
            del predictions, components, loss, threshold_loss, targets, waves
        if orthogonal_weight:
            # Parameters are unchanged across the microbatches: regularize once
            # per optimizer update, independent of accumulation/partial batches.
            from .orthogonal import orthogonal_loss
            regularizer = orthogonal_loss(model)
            weighted = orthogonal_weight * regularizer
            if weighted.requires_grad:
                (scaler.scale(weighted) if scaler is not None else weighted).backward()
            orthogonal_sum += regularizer.detach().to(torch.float64) * len(group)
            running[0] += weighted.detach().to(torch.float64) * len(group)
        if scaler is not None:
            scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if scaler is None:
            optimizer.step()
            updates += 1
            stepped = True
        else:
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            # A backoff means non-finite gradients skipped the entire update.
            stepped = scaler.get_scale() >= previous_scale
            updates += int(stepped)
        if ema is not None and stepped:
            ema.update(model)
    if not batches:
        raise ValueError("Training loader has no batches.")
    averages = (running / batches).cpu().tolist()
    regularizer_average = float((orthogonal_sum / batches).cpu())
    components = dict(zip(LOSS_COMPONENTS, averages[2:]))
    if hasattr(model, "orthogonal_convolutions"):
        components["orthogonal"] = orthogonal_weight * regularizer_average
    return {"total_loss": averages[0], "frame_bce": frame_loss.mean(),
            "loss_components": components,
            **({"orthogonal_loss": regularizer_average,
                "supervised_loss": averages[0] - components["orthogonal"]}
               if hasattr(model, "orthogonal_convolutions") else {}),
            "microbatches": batches, "samples": samples, "optimizer_steps": updates,
            **({"gain_stats": gain_stats.result()} if gain_stats.count else {})}, averages[1]


V161_NOTE_LOSS_DEFAULTS = {"onset_loss_weight": 2.5, "quiet_onset_weight": 1.0, "velocity_loss": "bce"}
V161_EMA_DECAY = 0.999


def resolve_note_loss_options(args, prior, architecture, resume):
    """V16.1 onset weight, quiet-note weight and velocity BCE; other versions keep exact
    earlier losses and reject the options. A resumed run cannot change them."""
    if architecture != V161_ARCHITECTURE:
        for name in NOTE_LOSS_DEFAULTS:
            if getattr(args, name, None) is not None:
                raise ValueError(f"--{name.replace('_', '-')} is specific to V16.1.")
        return {}
    options = {}
    for name, default in V161_NOTE_LOSS_DEFAULTS.items():
        value = getattr(args, name, None)
        saved = prior.get(name, default)
        if resume and value is not None and value != saved:
            raise ValueError(f"Changing --{name.replace('_', '-')} on resume is unsupported; start a separate run.")
        options[name] = saved if value is None else value
    if not 2 <= options["onset_loss_weight"] <= 3:
        raise ValueError("V16.1 onset loss weight must be between 2 and 3.")
    if not math.isfinite(options["quiet_onset_weight"]) or options["quiet_onset_weight"] < 0:
        raise ValueError("Quiet onset weight must be finite and nonnegative.")
    if options["velocity_loss"] not in VELOCITY_LOSSES:
        raise ValueError(f"Velocity loss must be one of {VELOCITY_LOSSES}.")
    return options


def resolve_ema_decay(args, prior, architecture, resume):
    """EMA decay: 0.999 by default for V16.1, off elsewhere; 0 disables it."""
    value = getattr(args, "ema_decay", None)
    default = V161_EMA_DECAY if architecture == V161_ARCHITECTURE else 0.0
    saved = prior.get("ema_decay", default if not resume else 0.0)
    if architecture != V161_ARCHITECTURE and value:
        raise ValueError("--ema-decay is specific to V16.1.")
    if resume and value is not None and value != saved:
        raise ValueError("Changing --ema-decay on resume requires --reset-optimizer.")
    decay = saved if value is None else value
    if not (decay == 0 or 0 < decay < 1):
        raise ValueError("--ema-decay must be 0 (off) or between 0 and 1.")
    return float(decay)


def transfer_weights(model, source):
    """Preserve the whole compatible recognizer when adding threshold parameters."""
    target = model.state_dict()
    optional = ("threshold_module.", "recurrent_blocks.", "long_", "offset_refinement.")
    recognizer_keys = [key for key in target if not key.startswith(optional)]
    complete = all(key in source["model"] and target[key].shape == source["model"][key].shape
                   for key in recognizer_keys)
    transferred = {key: value for key, value in source["model"].items()
                   if key in target and target[key].shape == value.shape
                   and (complete or key.startswith(("features.", "mel.")))}
    if not transferred:
        raise ValueError("The initialization checkpoint has no compatible CNN features.")
    model.load_state_dict(transferred, strict=False)
    if complete and isinstance(getattr(model, "long_scale", None), nn.Parameter) and "long_scale" not in transferred:
        with torch.no_grad():
            model.long_scale.zero_()
    if hasattr(model, "threshold_module") and "threshold_module.raw" not in transferred:
        model.threshold_module.initialize(saved_thresholds(source))
    return complete


def train(args) -> None:
    dataset_manifest = getattr(args, "dataset_manifest", None)
    dataset_manifest_sha256 = None
    if dataset_manifest:
        from .experiments import verify_dataset_manifest
        print("Checking frozen dataset fingerprints before training", flush=True)
        dataset_manifest_sha256 = verify_dataset_manifest(dataset_manifest, args.data)
    if args.epochs < 1 or args.positive_weight is not None and args.positive_weight <= 0:
        raise ValueError("Epoch count and positive weight must be positive.")
    resume = getattr(args, "resume", None)
    init_from = getattr(args, "init_from", None)
    init_v14 = getattr(args, "init_v14", None)
    if sum(bool(value) for value in (resume, init_from, init_v14)) > 1:
        raise ValueError("Choose only one of --resume, --init-from or --init-v14.")
    saved = torch.load(resume, map_location="cpu", weights_only=True) if resume else {}
    requested_version = getattr(args, "model_version", None)
    requested = getattr(args, "architecture", "frame")
    version = str(saved.get("model_version")) if resume else (
        V153_MODEL_VERSION if requested == V153_ARCHITECTURE and requested_version is None else
        V16_MODEL_VERSION if requested == V16_ARCHITECTURE and requested_version is None else
        V161_MODEL_VERSION if requested == V161_ARCHITECTURE and requested_version is None else requested_version)
    if resume and requested_version is not None and requested_version != version:
        raise ValueError("--model-version differs from the resumed checkpoint.")
    if getattr(args, "seconds", None) is None:
        args.seconds = (V161_WINDOW_SECONDS if version == V161_MODEL_VERSION else
                        V16_WINDOW_SECONDS if version == V16_MODEL_VERSION else V153_WINDOW_SECONDS) if (
            version in (V153_MODEL_VERSION, V16_MODEL_VERSION, V161_MODEL_VERSION)
            or saved.get("model_config", {}).get("architecture") in REFINED_ARCHITECTURES) else 4.0
    restored_manifest = saved.get("training_config", {}).get("dataset_manifest")
    if restored_manifest and not dataset_manifest:
        from .experiments import verify_dataset_manifest
        dataset_manifest = restored_manifest
        dataset_manifest_sha256 = verify_dataset_manifest(dataset_manifest, args.data)
    prior_manifest_hash = saved.get("training_config", {}).get("dataset_manifest_sha256")
    if prior_manifest_hash and dataset_manifest_sha256 != prior_manifest_hash:
        raise ValueError("Resuming a controlled run requires its original frozen dataset manifest.")
    if resume and saved.get("checkpoint_purpose") == "inference_calibrated":
        raise ValueError("A calibrated inference checkpoint cannot resume training. Resume the original .last.pt, or use --init-from to start a new experiment.")
    seed = getattr(args, "seed", None)
    if seed is None:
        seed = saved.get("training_config", {}).get("seed", 42) if resume else secrets.randbits(32)
    if not 0 <= seed < 2 ** 32:
        raise ValueError("Seed must be an integer between 0 and 4294967295.")
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    default_arch = (V153_ARCHITECTURE if version == V153_MODEL_VERSION else
                    V16_ARCHITECTURE if version == V16_MODEL_VERSION else
                    V161_ARCHITECTURE if version == V161_MODEL_VERSION else DEFAULT_ARCHITECTURE)
    config = saved.get("model_config", {"architecture": "frame"}) if resume else {
        "architecture": default_arch if requested == "auto" else requested}
    if resume and requested not in ("auto", config["architecture"]):
        raise ValueError("Resume architecture differs from checkpoint. Use --init-from to transfer compatible weights.")
    architecture = config["architecture"]
    if version == V153_MODEL_VERSION:
        widths = getattr(args, "cnn2d_channels", None)
        if architecture != V153_ARCHITECTURE or (widths is not None and tuple(widths) != V15_CNN_CHANNELS[V153_ARCHITECTURE]):
            raise ValueError("V15.3 uses the V15.3 architecture and CNN widths of 32, 48, 64, and 96.")
        if requested_version == V153_MODEL_VERSION and args.seconds != V153_WINDOW_SECONDS:
            raise ValueError("V15.3 uses six-second training windows.")
    if version == V16_MODEL_VERSION:
        if architecture != V16_ARCHITECTURE:
            raise ValueError("V16 uses the V16 frequency-attention key-query architecture.")
        if requested_version == V16_MODEL_VERSION and args.seconds != V16_WINDOW_SECONDS:
            raise ValueError("V16 uses six-second training windows.")
    if version == V161_MODEL_VERSION:
        if architecture != V161_ARCHITECTURE:
            raise ValueError("V16.1 uses the V16.1 transient key-query architecture.")
        if requested_version == V161_MODEL_VERSION and args.seconds != V161_WINDOW_SECONDS:
            raise ValueError("V16.1 uses six-second training windows.")
    # V16.1 shares V16's encoder, so its V16 checks apply; v161 marks its own defaults.
    v161 = architecture == V161_ARCHITECTURE
    v16 = architecture in KEY_QUERY_ARCHITECTURES
    # V16 keeps V15.3's FFTs, loss weights, correction stages and six-second windows.
    v153 = architecture in REFINED_ARCHITECTURES
    logfreq = architecture in V15_ARCHITECTURES
    linear_readout = architecture == V152_ARCHITECTURE
    logfreq_label = "V16.1" if v161 else "V16" if v16 else "V15.3" if v153 else "V15.2" if linear_readout else "V15" if logfreq else ""
    initialization_path = init_from or init_v14
    initialization, initialization_source_hash = None, None
    if initialization_path:
        # Fingerprint the same open file that supplies the weights, even if a
        # running trainer atomically replaces its checkpoint path meanwhile.
        with Path(initialization_path).open("rb") as source_handle:
            if config["architecture"] in COORDINATED_ARCHITECTURES:
                initialization_source_hash = hashlib.file_digest(source_handle, "sha256").hexdigest()
                source_handle.seek(0)
            initialization = torch.load(source_handle, map_location="cpu", weights_only=True)
    source_architecture = (initialization or {}).get("model_config", {}).get("architecture")
    if init_from and source_architecture != architecture:
        if v16 or source_architecture in KEY_QUERY_ARCHITECTURES:
            raise ValueError(f"{logfreq_label or 'V16'} initialization is version-isolated; start fresh or select a compatible "
                             f"{logfreq_label or 'V16'} checkpoint for {logfreq_label or 'V16'} training.")
        if v153 or source_architecture == V153_ARCHITECTURE:
            raise ValueError("V15.3 initialization is version-isolated; start fresh or select a compatible V15.3 checkpoint for V15.3 training.")
        if linear_readout or source_architecture == V152_ARCHITECTURE:
            raise ValueError("V15.2 initialization is version-isolated; start fresh or select a compatible V15.2 checkpoint for V15.2 training.")
        if source_architecture == V15_ARCHITECTURE:
            raise ValueError("V15 initialization is version-isolated; select a compatible V15 checkpoint.")
    if init_v14:
        if config["architecture"] != V142_ARCHITECTURE:
            raise ValueError("--init-v14 is specific to V14.2; select --architecture onsets-dual-logmel-coordinated-four-gru-sustain explicitly.")
        if initialization.get("model_config", {}).get("architecture") != V14_ARCHITECTURE:
            raise ValueError("--init-v14 requires a V14 checkpoint with matching acoustic configuration.")
        if getattr(args, "thresholds_only", False):
            raise ValueError("--init-v14 must train the recognizer and its new correction stages.")
    if not resume and config["architecture"] != "frame":
        source_config = (initialization or {}).get("model_config", {})
        fourier = config["architecture"] == FOURIER_ARCHITECTURE
        avgf_model = config["architecture"] in AVGF_ARCHITECTURES
        if fourier and initialization and source_config.get("architecture") != FOURIER_ARCHITECTURE:
            raise ValueError("Version 8 has a new structure. Start fresh, or use --init-from with another version 8 checkpoint.")
        if config["architecture"] == V9_ARCHITECTURE and initialization and source_config.get("architecture") != V9_ARCHITECTURE:
            raise ValueError("V9 has three branches and residual CNNs; V8.1 weights cannot transfer to this structure. Start fresh or initialize from a compatible V9 checkpoint.")
        if config["architecture"] == V10_ARCHITECTURE and initialization and source_config.get("architecture") != V10_ARCHITECTURE:
            raise ValueError("V10 uses harmonic CQT and long FFT branches; older model weights cannot transfer to this structure. Start fresh or initialize from a compatible V10 checkpoint.")
        if config["architecture"] == V101_ARCHITECTURE and initialization and source_config.get("architecture") != V101_ARCHITECTURE:
            raise ValueError("V10.1 uses short STFT and harmonic CQT branches; older model weights cannot transfer to this structure. Start fresh or initialize from a compatible V10.1 checkpoint.")
        v11 = config["architecture"] in FIVE_SCORE_ARCHITECTURES
        if config["architecture"] == V11_ARCHITECTURE and initialization and source_config.get("architecture") != V11_ARCHITECTURE:
            raise ValueError("V11 uses long-context FAN, four-layer BiGRU and sustain-extended targets; start fresh or initialize from a compatible V11 checkpoint.")
        if config["architecture"] == V111_ARCHITECTURE and initialization and source_config.get("architecture") != V111_ARCHITECTURE:
            raise ValueError("V11.1 replaces FAN with a long STFT/CNN branch; start fresh or initialize from a compatible V11.1 checkpoint.")
        v12 = config["architecture"] in V12_ARCHITECTURES
        v1210 = config["architecture"] == V1210_ARCHITECTURE
        v146 = config["architecture"] == V146_ARCHITECTURE
        v145 = config["architecture"] == V145_ARCHITECTURE
        v144 = config["architecture"] == V144_ARCHITECTURE
        v143 = config["architecture"] == V143_ARCHITECTURE
        v142 = config["architecture"] in COORDINATED_ARCHITECTURES
        v141 = config["architecture"] == V141_ARCHITECTURE
        v14 = config["architecture"] in (V14_ARCHITECTURE, V141_ARCHITECTURE, *COORDINATED_ARCHITECTURES)
        v138 = config["architecture"] == V138_ARCHITECTURE
        v137 = config["architecture"] in (V137_ARCHITECTURE, V138_ARCHITECTURE)
        v136 = config["architecture"] == V136_ARCHITECTURE
        v135 = config["architecture"] == V135_ARCHITECTURE
        v134 = config["architecture"] == V134_ARCHITECTURE
        v133 = config["architecture"] == V133_ARCHITECTURE
        v132 = config["architecture"] == V132_ARCHITECTURE
        v131 = config["architecture"] == V131_ARCHITECTURE
        v13 = config["architecture"] in V13_ARCHITECTURES
        v121 = config["architecture"] == V121_ARCHITECTURE
        v122 = config["architecture"] == V122_ARCHITECTURE
        v123 = config["architecture"] == V123_ARCHITECTURE
        v124 = config["architecture"] == V124_ARCHITECTURE
        v125 = config["architecture"] == V125_ARCHITECTURE
        v126 = config["architecture"] == V126_ARCHITECTURE
        v127 = config["architecture"] == V127_ARCHITECTURE
        v128 = config["architecture"] == V128_ARCHITECTURE
        v129 = config["architecture"] == V129_ARCHITECTURE
        if (v12 or v13) and initialization and not init_v14 and source_config.get("architecture") != config["architecture"]:
            label = logfreq_label if logfreq else "V14.6" if v146 else "V14.5" if v145 else "V14.4" if v144 else "V14.3" if v143 else "V14.2" if v142 else "V14.1" if v141 else "V14" if v14 else "V12.10" if v1210 else "V13.7" if v137 else "V13.6" if v136 else "V13.5" if v135 else "V13.4" if v134 else "V13.3" if v133 else "V13.2" if v132 else "V13.1" if v131 else "V13" if v13 else "V12.9" if v129 else "V12.8" if v128 else "V12.7" if v127 else "V12.6" if v126 else "V12.5" if v125 else "V12.4" if v124 else "V12.3" if v123 else "V12.2" if v122 else "V12.1" if v121 else "V12"
            raise ValueError(f"{label} initialization is version-isolated; start fresh or initialize from a compatible {label} checkpoint.")
        v10 = config["architecture"] in (V10_ARCHITECTURE, V101_ARCHITECTURE)
        for name, default in (("hidden_size", 224 if v14 or v135 or v136 or v137 else 192 if v134 else 224 if v133 else 192 if v131 or v132 else 256 if v13 else 340 if v127 or v128 or v129 else 336 if v126 else 304 if v125 else 288 if v124 else 336 if v123 else 256 if v12 and not (v122 or v1210) else 224 if v11 else 128 if v10 or not avgf_model else 192),
                              ("gru_layers", 4 if v11 and not (v12 or v13) else 2)):
            value = getattr(args, name, None)
            config[name] = source_config.get(name, default) if value is None else value
        config.update(dropout=source_config.get("dropout", 0.2),
                      rnn_backend=getattr(args, "rnn_backend", "auto"))
        if config["architecture"] in RECURRENT_CONV_ARCHITECTURES:
            conv_steps = getattr(args, "conv_steps", None)
            config["conv_steps"] = source_config.get("conv_steps", 3) if conv_steps is None else conv_steps
        if v132 or v135 or v136 or v137 or v141:
            config["fft_size"] = source_config.get("fft_size", 4096)
        if config["architecture"] in MULTIRES_ARCHITECTURES:
            default_long_fft = 8192 if v161 else 4096 if v153 else 8192
            spectral_options = () if v132 or v135 or v136 or v137 or v141 else (("long_fft", 8192),) if v129 else (("short_fft", 2048), ("long_fft", default_long_fft)) if config["architecture"] == V111_ARCHITECTURE or v12 or v13 else (("short_fft", 2048), ("fan_window", 8192)) if v11 else (
                (("short_fft", 2048),) if config["architecture"] == V101_ARCHITECTURE else (("long_fft", 8192),))
            for name, default in (*spectral_options, ("release_frames", 6 if v128 or v161 else 3)):
                value = getattr(args, name, None)
                config[name] = source_config.get(name, default) if value is None else value
            if v11:
                config["note_duration"] = source_config.get("note_duration", "sustain_extended")
                residual_blocks = getattr(args, "residual_blocks", None)
                if not logfreq:
                    config["residual_blocks"] = source_config.get("residual_blocks", 1) if residual_blocks is None else residual_blocks
                if v13:
                    if not linear_readout:
                        head_width = getattr(args, "head_width", None)
                        config["head_width"] = source_config.get("head_width", 288 if v14 or v133 or v134 or v135 or v136 or v137 else 256) if head_width is None else head_width
                elif not v12:
                    config["pedal_hidden_size"] = source_config.get("pedal_hidden_size", 64)
                elif v1210:
                    event_width = getattr(args, "event_width", None)
                    config["event_width"] = source_config.get("event_width", 192) if event_width is None else event_width
                elif config["architecture"] in SPLIT_FAN_ARCHITECTURES:
                    for name, default in (("event_width", 336 if v126 else 304 if v125 else 288 if v123 or v124 else 192 if v122 else 256 if v121 else 768), ("event_fan_layers", 2)):
                        value = getattr(args, name, None)
                        config[name] = source_config.get(name, default) if value is None else value
        if avgf_model:
            dimensions = [("feature_width", 512 if v14 or v131 or v132 or v133 or v134 or v135 or v136 or v137 else 576 if v13 else 680 if v127 or v128 or v129 else 672 if v126 else 608 if v125 else 576 if v123 or v124 else 200 if v10 else 384)]
            if fourier:
                dimensions.extend((("fourier_modes", 9), ("fourier_layers", 2)))
            for name, default in dimensions:
                value = getattr(args, name, None)
                config[name] = source_config.get(name, default) if value is None else value
        if v141:
            config["mel_bands"] = 2 * config["feature_width"]
        if v142:
            refine_options = (("frame_refine_hidden",) if linear_readout else
                              ("onset_refine_hidden", "offset_refine_width", "frame_refine_hidden") if v153 else
                              ("offset_refine_width", "frame_refine_hidden"))
            for name in refine_options:
                value = getattr(args, name, None)
                config[name] = source_config.get(name, 128) if value is None else value
        if v161:
            value = getattr(args, "pedal_dropout", None)
            config["pedal_dropout"] = source_config.get("pedal_dropout", V161_PEDAL_DROPOUT) if value is None else value
        if v143 or v144 or v145 or v146:
            value = getattr(args, "cnn_hidden_width", None)
            config["cnn_hidden_width"] = source_config.get("cnn_hidden_width", 2 * config["feature_width"] if v144 or v145 or v146 else 3 * config["feature_width"] // 2) if value is None else value
    pedal_dropout = getattr(args, "pedal_dropout", None)
    if pedal_dropout is not None and (not v161 or (resume and pedal_dropout != config.get("pedal_dropout"))):
        raise ValueError("--pedal-dropout is specific to fresh V16.1 runs; a resumed run keeps its saved value.")
    if logfreq and getattr(args, "residual_blocks", None) not in (None, 1):
        raise ValueError(f"{logfreq_label} uses a fixed four-stage pyramid; --residual-blocks cannot change its depth.")
    for key, default in (("freq_bins", 256), ("cnn2d_channels", V15_CNN_CHANNELS.get(architecture))):
        value = getattr(args, key, None)
        flag = "--" + key.replace("_", "-")
        if not logfreq:
            if value is not None:
                raise ValueError(f"{flag} is specific to V15 and V15.2.")
            continue
        source = config if resume else (initialization or {}).get("model_config", {})
        expected = source.get(key, default)
        if key == "cnn2d_channels":
            expected = tuple(expected)
            value = tuple(value) if value is not None else None
        if resume and value is not None and value != expected:
            raise ValueError(f"{flag} differs from the resumed {logfreq_label} checkpoint.")
        config[key] = expected if value is None else value
    if linear_readout:
        for option in ("head_width", "offset_refine_width"):
            if getattr(args, option, None) is not None:
                flag = "--" + option.replace("_", "-")
                raise ValueError(f"V15.2 derives its linear readout dimensions from the GRU; {flag} is unsupported.")
    requested_cnn_width = getattr(args, "cnn_hidden_width", None)
    if requested_cnn_width is not None:
        if config["architecture"] not in (V143_ARCHITECTURE, V144_ARCHITECTURE, V145_ARCHITECTURE, V146_ARCHITECTURE):
            raise ValueError("--cnn-hidden-width is specific to V14.3/V14.4/V14.5/V14.6.")
        if resume and requested_cnn_width != config.get("cnn_hidden_width"):
            raise ValueError("--cnn-hidden-width differs from the resumed checkpoint.")
    for option in ("onset_refine_hidden", "offset_refine_width", "frame_refine_hidden"):
        value = getattr(args, option, None)
        if value is not None and option == "onset_refine_hidden" and config["architecture"] not in REFINED_ARCHITECTURES:
            raise ValueError("--onset-refine-hidden is specific to V15.3 and V16.")
        if value is not None and config["architecture"] not in COORDINATED_ARCHITECTURES:
            raise ValueError(f"--{option.replace('_', '-')} is specific to V14.2 and later coordinated architectures.")
        if resume and value is not None and value != config.get(option, 128):
            raise ValueError(f"--{option.replace('_', '-')} differs from the resumed V{saved.get('model_version', '14.2')} checkpoint.")
    if config["architecture"] in (V127_ARCHITECTURE, V128_ARCHITECTURE, V129_ARCHITECTURE, *V13_ARCHITECTURES):
        for option in ("event_width", "event_fan_layers", "fan_window"):
            if getattr(args, option, None) is not None:
                label = logfreq_label if logfreq else "V14.6" if config["architecture"] == V146_ARCHITECTURE else "V14.5" if config["architecture"] == V145_ARCHITECTURE else "V14.4" if config["architecture"] == V144_ARCHITECTURE else "V14.3" if config["architecture"] == V143_ARCHITECTURE else "V14.2" if config["architecture"] == V142_ARCHITECTURE else "V14.1" if config["architecture"] == V141_ARCHITECTURE else "V14" if config["architecture"] == V14_ARCHITECTURE else "V12.10" if config["architecture"] == V1210_ARCHITECTURE else "V13.7" if config["architecture"] == V137_ARCHITECTURE else "V13.6" if config["architecture"] == V136_ARCHITECTURE else "V13.5" if config["architecture"] == V135_ARCHITECTURE else "V13.4" if config["architecture"] == V134_ARCHITECTURE else "V13.3" if config["architecture"] == V133_ARCHITECTURE else "V13.2" if config["architecture"] == V132_ARCHITECTURE else "V13.1" if config["architecture"] == V131_ARCHITECTURE else "V13" if config["architecture"] == V13_ARCHITECTURE else "V12.9" if config["architecture"] == V129_ARCHITECTURE else "V12.8" if config["architecture"] == V128_ARCHITECTURE else "V12.7"
                raise ValueError(f"{label} has no FAN stage; --{option.replace('_', '-')} is not supported.")
    if config["architecture"] in (V132_ARCHITECTURE, V135_ARCHITECTURE, V136_ARCHITECTURE, V137_ARCHITECTURE, V138_ARCHITECTURE, V141_ARCHITECTURE):
        for option in ("short_fft", "long_fft"):
            if getattr(args, option, None) is not None:
                label = logfreq_label if logfreq else "V14.6" if config["architecture"] == V146_ARCHITECTURE else "V14.5" if config["architecture"] == V145_ARCHITECTURE else "V14.4" if config["architecture"] == V144_ARCHITECTURE else "V14.3" if config["architecture"] == V143_ARCHITECTURE else "V14.2" if config["architecture"] == V142_ARCHITECTURE else "V14.1" if config["architecture"] == V141_ARCHITECTURE else "V14" if config["architecture"] == V14_ARCHITECTURE else "V12.10" if config["architecture"] == V1210_ARCHITECTURE else "V13.7" if config["architecture"] == V137_ARCHITECTURE else "V13.6" if config["architecture"] == V136_ARCHITECTURE else "V13.5" if config["architecture"] == V135_ARCHITECTURE else "V13.2"
                raise ValueError(f"{label} uses one fixed 4096-sample FFT; --{option.replace('_', '-')} is not supported.")
    if config["architecture"] == V129_ARCHITECTURE and getattr(args, "short_fft", None) is not None:
        raise ValueError("V12.9 uses only the long FFT; --short-fft is not supported.")
    if resume and config["architecture"] in (V14_ARCHITECTURE, V141_ARCHITECTURE, *COORDINATED_ARCHITECTURES):
        for option in ("short_fft", "long_fft", "feature_width", "hidden_size", "gru_layers", "residual_blocks"):
            requested_value = getattr(args, option, None)
            if requested_value is not None and requested_value != config.get(option, 1 if option == "residual_blocks" else None):
                raise ValueError(f"--{option.replace('_', '-')} differs from the resumed V{saved.get('model_version', '14')} checkpoint; resume restores saved dimensions.")
    if getattr(args, "head_width", None) is not None:
        if config["architecture"] not in V13_ARCHITECTURES:
            raise ValueError("--head-width is specific to the V13 family.")
        if resume and args.head_width != config.get("head_width", 288 if config["architecture"] in (V133_ARCHITECTURE, V134_ARCHITECTURE, V135_ARCHITECTURE, V136_ARCHITECTURE, V137_ARCHITECTURE, V138_ARCHITECTURE, V14_ARCHITECTURE, V141_ARCHITECTURE, *COORDINATED_ARCHITECTURES) else 256):
            raise ValueError("--head-width differs from the resumed V13-family checkpoint; resume restores saved dimensions.")
    if not resume and getattr(args, "conv_steps", None) is not None and config["architecture"] not in RECURRENT_CONV_ARCHITECTURES:
        raise ValueError("--conv-steps requires --architecture onsets-recurrent.")
    if getattr(args, "feature_width", None) is not None and config["architecture"] not in AVGF_ARCHITECTURES:
        raise ValueError("--feature-width requires a V8.1, V9, V10, V10.1, V11, V11.1 or V12 architecture.")
    if getattr(args, "short_fft", None) is not None and config["architecture"] not in (V101_ARCHITECTURE, *FIVE_SCORE_ARCHITECTURES):
        raise ValueError("--short-fft is specific to V10.1, V11, V11.1 and V12.")
    if getattr(args, "long_fft", None) is not None and config["architecture"] == V101_ARCHITECTURE:
        raise ValueError("V10.1 replaces the long FFT with CQT; use --short-fft for its STFT branch.")
    if getattr(args, "long_fft", None) is not None and config["architecture"] == V11_ARCHITECTURE:
        raise ValueError("V11 replaces the long FFT with FAN; use --fan-window (default 8192).")
    if getattr(args, "fan_window", None) is not None and config["architecture"] != V11_ARCHITECTURE:
        raise ValueError("--fan-window is specific to V11.")
    if getattr(args, "event_width", None) is not None and config["architecture"] not in (*SPLIT_FAN_ARCHITECTURES, V1210_ARCHITECTURE):
        raise ValueError("--event-width requires a V12 through V12.6 FAN architecture or V12.10.")
    if getattr(args, "event_fan_layers", None) is not None and config["architecture"] not in SPLIT_FAN_ARCHITECTURES:
        raise ValueError("--event-fan-layers requires a V12 through V12.6 FAN architecture; V12.10 has no FAN stage.")
    if resume and config["architecture"] == V1210_ARCHITECTURE and getattr(args, "event_width", None) not in (None, config.get("event_width", 192)):
        raise ValueError("--event-width differs from the resumed V12.10 checkpoint; resume restores saved dimensions.")
    if getattr(args, "residual_blocks", None) is not None and config["architecture"] not in FIVE_SCORE_ARCHITECTURES:
        raise ValueError("--residual-blocks requires V11, V11.1 or V12.")
    if any(getattr(args, name, None) is not None for name in ("fourier_modes", "fourier_layers")) and config["architecture"] != FOURIER_ARCHITECTURE:
        raise ValueError("--fourier-modes and --fourier-layers are specific to V8.1 (--architecture onsets-fourier-recurrent); V9, V10 and V10.1 use residual CNN blocks.")
    device = get_device(args.device)
    prior = saved.get("training_config", {})
    amp = resolve_amp(getattr(args, "amp", "auto"), device, config["architecture"],
                      prior.get("amp", "none") if resume else None)
    model = build_model(config).to(device)
    hop_length = model_hop_length(model)
    if resume:
        validate_checkpoint_timing(saved, model)
        model.load_state_dict(saved["model"])
    if init_from:
        validate_checkpoint_timing(initialization, model)
        if config["architecture"] in SPLIT_SUSTAIN_ARCHITECTURES:
            expected, source_state = model.state_dict(), initialization["model"]
            if expected.keys() != source_state.keys() or any(expected[key].shape != source_state[key].shape for key in expected):
                label = logfreq_label if logfreq else "V14.6" if config["architecture"] == V146_ARCHITECTURE else "V14.5" if config["architecture"] == V145_ARCHITECTURE else "V14.4" if config["architecture"] == V144_ARCHITECTURE else "V14.3" if config["architecture"] == V143_ARCHITECTURE else "V14.2" if config["architecture"] == V142_ARCHITECTURE else "V14.1" if config["architecture"] == V141_ARCHITECTURE else "V14" if config["architecture"] == V14_ARCHITECTURE else "V12.10" if config["architecture"] == V1210_ARCHITECTURE else "V13.7" if config["architecture"] == V137_ARCHITECTURE else "V13.6" if config["architecture"] == V136_ARCHITECTURE else "V13.5" if config["architecture"] == V135_ARCHITECTURE else "V13.4" if config["architecture"] == V134_ARCHITECTURE else "V13.3" if config["architecture"] == V133_ARCHITECTURE else "V13.2" if config["architecture"] == V132_ARCHITECTURE else "V13.1" if config["architecture"] == V131_ARCHITECTURE else "V13" if config["architecture"] == V13_ARCHITECTURE else "V12.9" if config["architecture"] == V129_ARCHITECTURE else "V12.8" if config["architecture"] == V128_ARCHITECTURE else "V12.7" if config["architecture"] == V127_ARCHITECTURE else "V12.6" if config["architecture"] == V126_ARCHITECTURE else "V12.5" if config["architecture"] == V125_ARCHITECTURE else "V12.4" if config["architecture"] == V124_ARCHITECTURE else "V12.3" if config["architecture"] == V123_ARCHITECTURE else "V12.2" if config["architecture"] == V122_ARCHITECTURE else "V12.1" if config["architecture"] == V121_ARCHITECTURE else "V12"
                raise ValueError(f"{label} initialization requires matching model dimensions. Omit dimension overrides or start fresh.")
        complete_transfer = transfer_weights(model, initialization)
        print(f"Transferred {'complete recognizer' if complete_transfer else 'CNN features'} from {init_from}; "
              "optimizer and epoch start fresh", flush=True)
    if init_v14:
        source_model = build_model(initialization["model_config"])
        validate_checkpoint_timing(initialization, source_model)
        source_model.load_state_dict(initialization["model"])
        model.initialize_from_v14(source_model)
        del source_model
        complete_transfer = True
        print(f"Initialized V14.2 acoustic paths from {init_v14}; corrections are zero; optimizer and epoch start fresh", flush=True)
    initialization_provenance = saved.get("training_config", {}).get("initialization") if resume else None
    if not resume and config["architecture"] in COORDINATED_ARCHITECTURES:
        if initialization_path:
            initialization_provenance = {"mode": "v14_warm_start" if init_v14 else "compatible_checkpoint",
                "source": str(Path(initialization_path).resolve()), "source_sha256": initialization_source_hash,
                "source_epoch": initialization.get("epoch"),
                "source_model_version": "14" if init_v14 else model.model_version}
        else:
            initialization_provenance = {"mode": "random", "seed": seed}
    from .augmentation import resolve_profile, PROFILE
    profile_config = resolve_profile(args, saved, architecture)
    if architecture == V138_ARCHITECTURE:
        model.model_version = (str(saved.get("model_version", "13.8")) if resume else
                               "13.8.1" if profile_config["training_profile"] == PROFILE else "13.8")
    elif version in (V153_MODEL_VERSION, V16_MODEL_VERSION, V161_MODEL_VERSION):
        model.model_version = version
    avgf_model = architecture in AVGF_ARCHITECTURES
    balanced = architecture in BALANCED_ARCHITECTURES
    multires = architecture in MULTIRES_ARCHITECTURES
    learned = hasattr(model, "threshold_module")
    global_thresholds = learned and model.threshold_module.scope == "global"
    suffix = f"-v{model.model_version}" if avgf_model else "-v7" if balanced else "-v6" if multires else "-v5" if global_thresholds else "-v4" if architecture == "onsets-recurrent" else "-v3" if learned else "-v2" if architecture == "onsets" else ""
    output = Path(args.output or f"checkpoints/piano{suffix}.pt")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        existing = torch.load(output, map_location="cpu", weights_only=True)
        if not resume and profile_config["training_profile"] == PROFILE:
            raise ValueError(f"V{model.model_version} output already exists; resume its .last.pt or choose a new output.")
        if existing.get("model_config", {"architecture": "frame"}) != model_config(model):
            raise ValueError("Output contains a different architecture. Choose a new --output filename.")
    latest = output.with_name(output.stem + ".last" + output.suffix)
    augment = getattr(args, "augment", None)
    if augment is None:
        augment = saved.get("training_config", {}).get("augment", architecture != "frame")
    from .orthogonal import resolve_orthogonal
    orthogonal_options = resolve_orthogonal(args, prior, architecture, bool(resume))
    orthogonal_weight = orthogonal_options.get("orthogonal_regularization", {}).get("weight", 0.)
    if profile_config["training_profile"] == PROFILE and not augment:
        raise ValueError("V13.8.1 requires augmentation.")
    requested_fixed = _explicit_thresholds(getattr(args, "fixed_thresholds", None), "--fixed-thresholds")
    requested_initial = _explicit_thresholds(getattr(args, "initial_thresholds", None), "--initial-thresholds")
    requested_reference = _explicit_thresholds(getattr(args, "reference_thresholds", None), "--reference-thresholds")
    # New V12.10 and log-mel runs receive a fixed default. Explicit modes and all
    # resumed checkpoints retain the existing threshold-selection semantics.
    if (not resume and architecture in (V1210_ARCHITECTURE, V138_ARCHITECTURE, V14_ARCHITECTURE, V141_ARCHITECTURE, *COORDINATED_ARCHITECTURES)
            and requested_fixed is None and requested_initial is None
            and getattr(args, "freeze_thresholds", None) is None
            and not getattr(args, "thresholds_only", False)):
        requested_fixed = [0.5, 0.5, 0.5]
    if not resume and any(values is not None for values in (requested_fixed, requested_initial, requested_reference)):
        if output.exists() or latest.exists():
            raise ValueError("Threshold experiment output already exists; choose a separate --output or --resume its .last.pt checkpoint.")
    previous_fixed = _explicit_thresholds(prior.get("fixed_thresholds"), "Saved fixed thresholds")
    fixed_values = requested_fixed if requested_fixed is not None else previous_fixed if resume else None
    if requested_fixed is not None and requested_initial is not None:
        raise ValueError("Choose --fixed-thresholds or --initial-thresholds, not both.")
    if resume and requested_initial is not None:
        raise ValueError("--initial-thresholds is only for fresh or initialized experiments; it cannot be used on resume.")
    if requested_fixed is not None and getattr(args, "freeze_thresholds", None) is False:
        raise ValueError("--fixed-thresholds conflicts with --learn-thresholds.")
    if previous_fixed is not None and getattr(args, "freeze_thresholds", None) is False:
        fixed_values = None
    fixed_mode_changed = bool(resume and (previous_fixed is not None or fixed_values is not None)
                              and previous_fixed != fixed_values)
    if fixed_mode_changed and not getattr(args, "reset_optimizer", False):
        raise ValueError("Changing fixed threshold values or training mode on resume requires explicit --reset-optimizer; use a separate experiment output.")
    if (fixed_values is not None or requested_initial is not None) and not global_thresholds:
        raise ValueError("Explicit fixed/initial thresholds require a model with three global learned thresholds.")
    if fixed_values is not None:
        if resume and not fixed_mode_changed:
            actual = list(model.learned_thresholds().summary().values())
            if not np.allclose(actual, fixed_values, atol=1e-6, rtol=0):
                raise ValueError("Saved fixed-threshold metadata differs from checkpoint threshold parameters.")
        else:
            model.threshold_module.initialize(Thresholds(*fixed_values))
    elif requested_initial is not None:
        model.threshold_module.initialize(Thresholds(*requested_initial))
    reference_values = (requested_reference if requested_reference is not None else
                        prior.get("reference_thresholds") if resume and prior.get("reference_thresholds") is not None else fixed_values)
    reference_values = _explicit_thresholds(reference_values, "--reference-thresholds")
    accumulation_steps = getattr(args, "accumulation_steps", None)
    accumulation_steps = prior.get("accumulation_steps", 1) if accumulation_steps is None else accumulation_steps
    if not isinstance(accumulation_steps, int) or isinstance(accumulation_steps, bool) or accumulation_steps < 1:
        raise ValueError("--accumulation-steps must be a positive integer.")
    if resume:
        event_policy = normalize_event_policy(saved.get("event_policy"))
    elif initialization and "event_policy" in initialization:
        event_policy = normalize_event_policy(initialization["event_policy"])
    else:
        event_policy = default_event_policy(architecture)
    model.event_policy = event_policy
    thresholds_only = getattr(args, "thresholds_only", None)
    thresholds_only = prior.get("thresholds_only", False) if thresholds_only is None else thresholds_only
    if thresholds_only:
        if fixed_values is not None:
            raise ValueError("--fixed-thresholds conflicts with --thresholds-only; train the recognizer in joint mode.")
        if not learned or not (resume or (init_from or init_v14) and complete_transfer):
            raise ValueError("--thresholds-only requires a calibrated model and a complete trained recognizer via --resume or --init-from.")
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name.startswith("threshold_module."))
        if getattr(args, "augment", None) is None:
            augment = prior.get("augment", False)
    freeze_thresholds = getattr(args, "freeze_thresholds", None)
    freeze_thresholds = prior.get("freeze_thresholds", False) if freeze_thresholds is None else freeze_thresholds
    if fixed_values is not None:
        freeze_thresholds = True
    if thresholds_only and getattr(args, "freeze_thresholds", None) is None:
        freeze_thresholds = False
    if freeze_thresholds:
        if not learned or thresholds_only:
            raise ValueError("--freeze-thresholds requires a learned-threshold model in joint training mode.")
        model.threshold_module.requires_grad_(False)
    calibration_mode = getattr(args, "threshold_calibration", None) or prior.get(
        "threshold_calibration", "validation" if multires and not balanced else "training")
    validation_calibration = calibration_mode == "validation"
    if fixed_values is not None and validation_calibration:
        raise ValueError("--fixed-thresholds conflicts with validation threshold calibration.")
    if balanced and validation_calibration:
        raise ValueError("Versions 7/8/9/10/10.1/11/11.1 use gradient threshold learning; use --threshold-calibration training.")
    if validation_calibration:
        if not global_thresholds or thresholds_only or freeze_thresholds:
            raise ValueError("Validation threshold calibration requires three global thresholds in joint training, without --freeze-thresholds.")
        model.threshold_module.requires_grad_(False)
    calibration_values = getattr(args, "calibration_values", None) or prior.get("calibration_values", [0.35, 0.5, 0.65, 0.8])
    if any(not math.isfinite(value) or not 0.05 < value < 0.95 for value in calibration_values):
        raise ValueError("Calibration values must be inside threshold parameter bounds (0.05, 0.95).")
    calibration_every = getattr(args, "calibration_every", None)
    calibration_every = prior.get("calibration_every", 5) if calibration_every is None else calibration_every
    if not isinstance(calibration_every, int) or calibration_every < 1:
        raise ValueError("Calibration interval must be a positive integer.")
    training_options = {}
    reset_pitch_emphasis = prior.get("pitch_emphasis_version", 0) < PITCH_EMPHASIS_VERSION
    pitch_emphasis_defaults = {"bass_sampling": 0.0, "treble_sampling": 0.0, "middle_sampling": 0.0,
                               "edge_loss_weight": 1.0, "middle_loss_weight": 1.0}
    for name, default in (("bass_sampling", 0.0), ("bass_max_note", 47),
                          ("treble_sampling", 0.0), ("treble_min_note", 84),
                          ("middle_sampling", 0.0),
                          ("middle_min_note", FOCUS_LOW_NOTE), ("middle_max_note", FOCUS_HIGH_NOTE),
                          ("edge_loss_weight", 1.0), ("middle_loss_weight", 1.0),
                          ("offset_loss_weight", 1.0 if multires else 0.5),
                          ("release_loss_weight", 0.25 if multires else 0.0)):
        value = getattr(args, name, None)
        # Pre-uniform checkpoints must not silently restore their old pitch emphasis.
        previous = {} if reset_pitch_emphasis and name in pitch_emphasis_defaults else prior
        training_options[name] = previous.get(name, default) if value is None else value
    note_loss_options = resolve_note_loss_options(args, prior, architecture, bool(resume))
    training_options.update(note_loss_options)
    if any(not math.isfinite(training_options[name]) or training_options[name] < 0
           for name in ("offset_loss_weight", "release_loss_weight")):
        raise ValueError("Offset and release loss weights must be finite and nonnegative.")
    pitch_weights = None
    if training_options["edge_loss_weight"] != 1 or training_options["middle_loss_weight"] != 1:
        pitch_weights = pitch_loss_weights(training_options["bass_max_note"],
            training_options["treble_min_note"], training_options["edge_loss_weight"], device,
            middle_loss_weight=training_options["middle_loss_weight"],
            middle_min_note=training_options["middle_min_note"], middle_max_note=training_options["middle_max_note"])
    threshold_options = {name: getattr(args, name, None) if getattr(args, name, None) is not None
                         else prior.get(name, default) for name, default in (
                             ("threshold_lr", 0.003 if balanced else 0.01), ("threshold_loss_weight", 1.0),
                             ("threshold_temperature", 0.1), ("threshold_regularization", 0.05))}
    if any(not math.isfinite(value) or value <= 0 for name, value in threshold_options.items() if name != "threshold_regularization") or not math.isfinite(threshold_options["threshold_regularization"]) or threshold_options["threshold_regularization"] < 0:
        raise ValueError("Threshold learning settings must be finite and positive; regularization can be zero.")
    default_positive_weight = 2.0 if v153 else (5.0 if architecture != "frame" else 20.0)
    positive_weight = args.positive_weight if args.positive_weight is not None else prior.get(
        "positive_weight", default_positive_weight)
    default_event_weight = 4.0 if v153 else 10.0
    event_weight = getattr(args, "event_weight", None)
    event_weight = prior.get("event_weight", default_event_weight) if event_weight is None else event_weight
    from .sampling import resolve_sampling_policy
    sampling_options = resolve_sampling_policy(getattr(args, "window_sampling", None), prior,
                                               resume=bool(resume), seed=seed)
    target_options = ({"note_duration": "sustain_extended", "pedal_events": True}
                      if architecture in FIVE_SCORE_ARCHITECTURES else {})
    if event_policy["event_target_mode"] != "binary_two_frame":
        target_options.update(target_policy_options(event_policy))
    train_set = MaestroWindows(args.data, "train", args.seconds, args.windows_per_file,
                               random_windows=True, max_files=args.max_files,
                               multi_target=True, augment=augment,
                               augmentation_policy=profile_config.get("augmentation_policy"),
                               bass_sampling=training_options["bass_sampling"], bass_max_note=training_options["bass_max_note"],
                               treble_sampling=training_options["treble_sampling"], treble_min_note=training_options["treble_min_note"],
                               middle_sampling=training_options["middle_sampling"],
                               middle_min_note=training_options["middle_min_note"], middle_max_note=training_options["middle_max_note"],
                               hop_length=hop_length, **sampling_options, **target_options)
    val_set = MaestroWindows(args.data, "validation", args.seconds, max(1, args.windows_per_file // 2),
                             max_files=args.max_files, multi_target=True, hop_length=hop_length,
                             include_reference_pedals=True, **target_options)
    batch_size = args.batch_size
    if batch_size is None:
        batch_size = prior.get("batch_size", 16) if logfreq else 4
    loader_options = {"batch_size": batch_size, "num_workers": args.workers, "collate_fn": collate_windows}
    train_loader = DataLoader(train_set, shuffle=True, **loader_options)
    val_loader = DataLoader(val_set, **loader_options)
    metric = getattr(args, "selection_metric", "auto")
    if metric == "auto":
        metric = default_selection_metric(architecture)
        if resume and logfreq:
            metric = saved.get("selection_metric", metric)
    selection_mode = "min" if metric == "avgf_loss" else "max"
    if metric == "avgf_loss" and not avgf_model:
        raise ValueError("AvgF loss selection requires a V8/V8.1, V9, V10, V10.1, V11, V11.1 or V12 model.")
    if learned and any(getattr(args, name, None) is not None for name in (
            "thresholds", "frame_thresholds", "onset_thresholds", "offset_thresholds")):
        raise ValueError("The calibrated architecture learns its thresholds. Omit threshold grids while training.")
    grid = None if learned else requested_grid(args, saved_thresholds(saved), architecture, training=True, prior=prior)
    minimum = getattr(args, "min_note_seconds", None)
    if minimum is None:
        minimum = saved.get("min_note_seconds", 0.02 if architecture in REFINED_ARCHITECTURES else (0.04 if architecture != "frame" else 0.08))
    if not math.isfinite(minimum) or minimum < 0:
        raise ValueError("Minimum note duration must be nonnegative and finite.")
    validation_settings = {"files": [row["audio_filename"] for row in val_set.records],
        "seconds": args.seconds, "windows": val_set.windows_per_file, "metric": metric,
        "threshold_grid": "learned_global" if global_thresholds else "learned_registers" if learned else [values.to_dict() for values in grid],
        "minimum": minimum}
    if multires or validation_calibration:
        validation_settings.update(release_frames=config.get("release_frames", 2),
                                   calibration_values=calibration_values if validation_calibration else [])
    if metric == "avgf_loss":
        validation_settings["avgf"] = {"temperature": threshold_options["threshold_temperature"],
                                       "regularization": threshold_options["threshold_regularization"],
                                       "prior": model.threshold_module.prior.detach().cpu().tolist(),
                                       "aggregation": "all_validation_frames", "pitch_weights": "equal"}
    if architecture in FIVE_SCORE_ARCHITECTURES:
        validation_settings.update(note_duration="sustain_extended", pedal_events=True,
                                   avgf_betas=list(model.threshold_module.betas))
    if event_policy != default_event_policy():
        validation_settings["event_policy"] = event_policy
    if fixed_values is not None:
        validation_settings["fixed_thresholds"] = fixed_values
    if amp != "none":
        validation_settings["amp"] = amp
    if hop_length != HOP_LENGTH or architecture in (V129_ARCHITECTURE, V1210_ARCHITECTURE, *V13_ARCHITECTURES):
        validation_settings.update(sample_rate=SAMPLE_RATE, hop_length=hop_length)
    signature = hashlib.sha256(json.dumps(validation_settings, sort_keys=True).encode()).hexdigest()
    comparable = saved.get("validation_signature") == signature and output.exists()
    if resume and saved.get("selection_metric") != metric:
        print(f"Selection metric changed to {metric}; resetting best-score comparison and non-improvement count", flush=True)
    lr = args.lr if args.lr is not None else (3e-4 if architecture != "frame" else 1e-3)
    if not math.isfinite(lr) or lr <= 0 or not math.isfinite(positive_weight) or positive_weight <= 0 or not math.isfinite(event_weight) or event_weight <= 0:
        raise ValueError("Learning rate and loss positive weights must be positive and finite.")
    reset_optimizer = bool(getattr(args, "reset_optimizer", False))
    requested_wd = getattr(args, "weight_decay", None)
    if requested_wd is not None and (isinstance(requested_wd, bool) or not math.isfinite(requested_wd) or requested_wd < 0):
        raise ValueError("--weight-decay must be finite and nonnegative.")
    saved_wd = prior.get("weight_decay", 1e-4)
    saved_wd_policy = prior.get("weight_decay_policy", "all_recognizer")
    requested_wd_policy = getattr(args, "weight_decay_policy", None)
    if requested_wd_policy in (None, "auto"):
        weight_decay_policy = (saved_wd_policy if resume and not reset_optimizer else
                               ("decoupled_2d_only" if architecture == V146_ARCHITECTURE or logfreq else "all_recognizer"))
    elif requested_wd_policy in ("all_recognizer", "decoupled_2d_only"):
        weight_decay_policy = requested_wd_policy
    else:
        raise ValueError("Unsupported --weight-decay-policy.")
    default_wd = saved_wd if resume and not reset_optimizer else (1e-3 if architecture == V146_ARCHITECTURE or logfreq else 1e-4)
    weight_decay = default_wd if requested_wd is None else float(requested_wd)
    if resume and not reset_optimizer and (weight_decay != saved_wd or weight_decay_policy != saved_wd_policy):
        raise ValueError("Changing --weight-decay or --weight-decay-policy on resume requires --reset-optimizer.")
    if weight_decay_policy == "decoupled_2d_only":
        def decays(name, parameter):
            # Embeddings, learned queries and attention-bias deltas are not weight matrices.
            leaf = name.rsplit(".", 1)[-1]
            return parameter.ndim >= 2 and leaf not in NO_DECAY_PARAMETER_NAMES
        decay_params = [parameter for name, parameter in model.named_parameters()
                        if parameter.requires_grad and not name.startswith("threshold_module.") and decays(name, parameter)]
        no_decay_params = [parameter for name, parameter in model.named_parameters()
                           if parameter.requires_grad and not name.startswith("threshold_module.") and not decays(name, parameter)]
        groups = [{"params": decay_params, "lr": lr, "weight_decay": weight_decay, "name": "recognizer"}]
        if no_decay_params:
            groups.append({"params": no_decay_params, "lr": lr, "weight_decay": 0.0, "name": "recognizer_no_decay"})
    else:
        groups = [{"params": [parameter for name, parameter in model.named_parameters()
                              if parameter.requires_grad and not name.startswith("threshold_module.")],
                   "lr": lr, "weight_decay": weight_decay, "name": "recognizer"}]
    if learned and fixed_values is None:
        groups.append({"params": [parameter for parameter in model.threshold_module.parameters() if parameter.requires_grad],
                       "lr": threshold_options["threshold_lr"],
                       "weight_decay": 0.0, "name": "thresholds"})
    optimizer = torch.optim.AdamW(groups, lr=lr)
    mode_changed = bool(saved) and (prior.get("thresholds_only", False) != thresholds_only
                                   or prior.get("freeze_thresholds", False) != freeze_thresholds
                                   or prior.get("threshold_calibration", "training") != calibration_mode
                                   or fixed_mode_changed)
    restoring_optimizer = "optimizer" in saved and not reset_optimizer and not mode_changed
    if mode_changed:
        comparable = False
        print("Training mode changed; starting fresh optimizer and validation comparison", flush=True)
    scaler = torch.amp.GradScaler("cuda") if amp == "fp16" else None
    if restoring_optimizer:
        if scaler is not None:
            scaler.load_state_dict(saved["scaler"])
        optimizer.load_state_dict(saved["optimizer"])
        if args.lr is not None:
            for group in optimizer.param_groups:
                if str(group.get("name", "recognizer")).startswith("recognizer"):
                    group["lr"] = args.lr
        if learned and getattr(args, "threshold_lr", None) is not None:
            for group in optimizer.param_groups:
                if group.get("name") == "thresholds":
                    group["lr"] = args.threshold_lr
    ema_decay = resolve_ema_decay(args, prior, architecture, bool(resume) and not reset_optimizer)
    ema = None
    if ema_decay:
        from .ema import ModelEMA
        ema_state = saved.get("ema") if restoring_optimizer else None
        ema = ModelEMA(model, ema_decay, state=ema_state)
        if ema_state is None and saved:
            print("EMA starts from the loaded weights (no saved EMA state)", flush=True)
    start_epoch = int(saved.get("epoch", 0))
    requested_schedule = getattr(args, "lr_schedule", None)
    saved_schedule = prior.get("lr_schedule", "plateau")
    if requested_schedule in (None, "auto"):
        lr_schedule = saved_schedule if resume and not reset_optimizer else ("cosine" if architecture == V146_ARCHITECTURE or logfreq else "plateau")
    elif requested_schedule in ("plateau", "cosine"):
        if resume and not reset_optimizer and requested_schedule != saved_schedule:
            raise ValueError("Changing --lr-schedule on resume requires --reset-optimizer; start a separate experiment or keep the saved schedule.")
        lr_schedule = requested_schedule
    else:
        raise ValueError("Unsupported --lr-schedule.")
    requested_min = getattr(args, "lr_min", None)
    requested_warmup = getattr(args, "lr_warmup_epochs", None)
    requested_horizon = getattr(args, "lr_horizon", None)
    if lr_schedule == "plateau":
        if requested_warmup is not None or requested_horizon is not None:
            raise ValueError("--lr-warmup-epochs and --lr-horizon require --lr-schedule cosine.")
        lr_min = float(prior.get("lr_min", 1e-6)) if (resume and not reset_optimizer and requested_min is None) else (1e-6 if requested_min is None else requested_min)
        initial_lr = prior.get("initial_lr") if resume and not reset_optimizer else lr
        lr_warmup_epochs = None
        lr_horizon = None
    else:
        if resume and not reset_optimizer and args.lr is not None and prior.get("initial_lr") is not None and args.lr != prior.get("initial_lr"):
            raise ValueError("Changing peak --lr on a cosine-scheduled resume requires --reset-optimizer.")
        initial_lr = float(prior.get("initial_lr", lr)) if resume and not reset_optimizer else float(lr)
        if resume and not reset_optimizer and requested_min is not None and "lr_min" in prior and requested_min != prior["lr_min"]:
            raise ValueError("Changing --lr-min on a cosine-scheduled resume requires --reset-optimizer.")
        lr_min = float(prior.get("lr_min", 1e-5)) if (resume and not reset_optimizer and requested_min is None) else (1e-5 if requested_min is None else requested_min)
        if requested_horizon is not None:
            if isinstance(requested_horizon, bool) or not isinstance(requested_horizon, int) or requested_horizon < 1:
                raise ValueError("--lr-horizon must be a positive integer.")
            if resume and not reset_optimizer and requested_horizon < start_epoch:
                raise ValueError("--lr-horizon on resume cannot be smaller than already completed epochs.")
            lr_horizon = requested_horizon
        else:
            lr_horizon = int(prior["lr_horizon"]) if (resume and not reset_optimizer and "lr_horizon" in prior) else (start_epoch + args.epochs)
        if requested_warmup is not None:
            if isinstance(requested_warmup, bool) or not isinstance(requested_warmup, int) or requested_warmup < 0:
                raise ValueError("--lr-warmup-epochs must be a nonnegative integer.")
            if resume and not reset_optimizer and "lr_warmup_epochs" in prior and requested_warmup != prior["lr_warmup_epochs"]:
                raise ValueError("Changing --lr-warmup-epochs on resume requires --reset-optimizer.")
            lr_warmup_epochs = requested_warmup
        else:
            lr_warmup_epochs = int(prior["lr_warmup_epochs"]) if (resume and not reset_optimizer and "lr_warmup_epochs" in prior) else min(5, lr_horizon)
        cosine_epoch_lr(1, initial_lr, lr_min, lr_warmup_epochs, lr_horizon)
    requested_patience = getattr(args, "lr_patience", None)
    lr_patience = requested_patience if requested_patience is not None else (15 if architecture == V111_ARCHITECTURE or architecture in SPLIT_SUSTAIN_ARCHITECTURES else 3)
    scheduler = make_lr_scheduler(optimizer, selection_mode, lr_patience, min_lr=lr_min)
    if restoring_optimizer and "scheduler" in saved and lr_schedule == "plateau":
        previous_scheduler = saved["scheduler"]
        if comparable:
            scheduler.load_state_dict(previous_scheduler)
        else:
            # New validation targets reset progress, while retaining the saved LR policy.
            for name in ("factor", "patience", "threshold", "threshold_mode", "cooldown", "min_lrs", "eps"):
                if name in previous_scheduler:
                    setattr(scheduler, name, previous_scheduler[name])
        if requested_patience is None:
            lr_patience = prior.get("lr_patience", scheduler.patience + 1)
        else:
            # Apply explicit overrides after restore, retaining accumulated bad epochs.
            scheduler.patience = max(0, requested_patience - 1)
            scheduler.threshold = 1e-6
            scheduler.threshold_mode = "abs"
    if "rng" in saved:
        restore_rng(saved["rng"], device)
    run_start_epoch = prior.get("run_start_epoch") if resume else 0
    optimizer_steps_total = int(saved.get("optimizer_steps_total", max(
        (int(state.get("step", 0)) for state in optimizer.state.values()), default=0)))
    initial_best = float("inf") if selection_mode == "min" else -1.0
    fallback_best = saved.get("validation", {}).get(metric, initial_best) if selection_mode == "min" else saved.get("best_f1", initial_best)
    best_score = float(saved.get("best_score", fallback_best)) if comparable else initial_best
    best_f1 = float(saved.get("best_f1", -1)) if comparable else -1.0
    stale = int(saved.get("stale_epochs", 0)) if comparable else 0
    note_output = output.with_name(output.stem + ".best-note" + output.suffix)
    note_tracking = saved.get("note_tracking", {}) if comparable else {}
    note_best = float(note_tracking.get("best_note_f1", -1))
    note_best_epoch = note_tracking.get("best_note_epoch")
    note_tracking_started = note_tracking.get("tracking_started_epoch", start_epoch)
    initialize_note = False
    if resume and comparable and not note_tracking and "note_f1" in saved.get("validation", {}):
        note_best = float(saved["validation"]["note_f1"])
        note_best_epoch = start_epoch
        initialize_note = True
    if not (restoring_optimizer and comparable and "scheduler" in saved) or requested_patience is not None:
        scheduler.best = best_score
    if getattr(args, "reset_early_stopping", False):
        stale = 0
        scheduler.num_bad_epochs = 0
        print("Reset non-improvement and scheduler counts; keeping the previous best-score target", flush=True)
    if getattr(args, "patience", 0):
        print("Ignoring legacy --patience; early stopping has been removed", flush=True)

    def checkpoint_payload(epoch, metrics, training_metrics=None):
        chosen = saved_thresholds(metrics)
        payload = {"format_version": checkpoint_format_version(architecture), "model": model.state_dict(), "model_config": model_config(model),
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "epoch": epoch, "validation": metrics, "best_f1": best_f1, "best_score": best_score,
                "event_policy": dict(event_policy), "optimizer_steps_total": optimizer_steps_total,
                "selection_metric": metric, "selection_mode": selection_mode, "stale_epochs": stale, "threshold": metrics["threshold"],
                "thresholds": chosen.to_dict(), "min_note_seconds": minimum, "validation_signature": signature,
                "note_tracking": {"best_note_f1": note_best, "best_note_epoch": note_best_epoch,
                                  "tracking_started_epoch": note_tracking_started},
                "checkpoint_role": "latest",
                "sample_rate": SAMPLE_RATE, "hop_length": hop_length, "rng": rng_state(),
                "training_config": {"augment": augment, **profile_config, **sampling_options, **orthogonal_options, "positive_weight": positive_weight,
                    "initial_lr": initial_lr, "selection_metric": metric, "run_start_epoch": run_start_epoch,
                    "dataset_manifest_sha256": dataset_manifest_sha256 or saved.get("training_config", {}).get("dataset_manifest_sha256"),
                    "dataset_manifest": str(dataset_manifest) if dataset_manifest else saved.get("training_config", {}).get("dataset_manifest"),
                    "event_weight": event_weight, "threshold_grid": [] if learned else [values.to_dict() for values in grid],
                    "thresholds_only": thresholds_only, "freeze_thresholds": freeze_thresholds, **threshold_options,
                    "threshold_objective": "pitch_f12345" if architecture in FIVE_SCORE_ARCHITECTURES else "pitch_f0123" if avgf_model else "pitch_f03" if balanced else "f1",
                    "seconds": args.seconds, "windows_per_file": args.windows_per_file, "seed": seed,
                    "batch_size": batch_size, "accumulation_steps": accumulation_steps,
                    "effective_batch_size": batch_size * accumulation_steps, "event_policy": dict(event_policy),
                    "early_stopping": False, "patience": 0, "threshold_calibration": calibration_mode,
                    "lr_schedule": lr_schedule, "lr_min": lr_min,
                    "weight_decay": weight_decay, "weight_decay_policy": weight_decay_policy,
                    **({"lr_warmup_epochs": lr_warmup_epochs, "lr_horizon": lr_horizon} if lr_schedule == "cosine" else {}),
                    "lr_patience": lr_patience, "lr_patience_semantics": "consecutive_epochs",
                    "lr_min_improvement": scheduler.threshold, "lr_threshold_mode": scheduler.threshold_mode,
                    "calibration_values": calibration_values, "calibration_every": calibration_every,
                    "pitch_emphasis_version": PITCH_EMPHASIS_VERSION, **training_options,
                    **({"ema_decay": ema_decay} if ema_decay or v161 else {})}}
        if ema is not None:
            payload["ema"] = ema.state_dict()
        if amp != "none" or logfreq:
            payload["training_config"]["amp"] = amp
        if scaler is not None:
            payload["scaler"] = scaler.state_dict()
        if initialization_provenance is not None:
            payload["training_config"]["initialization"] = dict(initialization_provenance)
        if training_metrics is not None:
            payload["training_metrics"] = training_metrics
        if fixed_values is not None:
            payload["training_config"]["fixed_thresholds"] = fixed_values
        if requested_initial is not None or prior.get("initial_thresholds") is not None:
            payload["training_config"]["initial_thresholds"] = requested_initial or prior["initial_thresholds"]
        if reference_values is not None:
            payload["training_config"]["reference_thresholds"] = reference_values
        if hop_length != HOP_LENGTH or architecture in (V129_ARCHITECTURE, V1210_ARCHITECTURE, *V13_ARCHITECTURES):
            payload["training_config"].update(sample_rate=SAMPLE_RATE, hop_length=hop_length)
        if avgf_model:
            payload["model_version"] = model.model_version
            payload["training_config"]["model_version"] = model.model_version
        if architecture in FIVE_SCORE_ARCHITECTURES:
            payload["note_duration"] = "sustain_extended"
            payload["avgf_betas"] = list(model.threshold_module.betas)
            payload["training_config"].update(**target_options, avgf_betas=list(model.threshold_module.betas))
        return payload

    def averaged_payload(payload):
        """``.pt`` and ``.best-note.pt`` carry the EMA weights; ``.last.pt`` keeps raw + EMA."""
        if ema is None:
            return payload
        return {**payload, "model": ema.model_state(model), "weights": "ema"}

    def validation_score(epoch=None):
        started = time.perf_counter()
        candidates = [Thresholds(*fixed_values)] if fixed_values is not None else grid
        search = "fixed" if fixed_values is not None else "grid" if grid is not None else "parameters"
        evaluated = ema.averaged_copy(model) if ema is not None else model
        if validation_calibration:
            current = evaluated.learned_thresholds()
            full_search = (epoch is None or epoch == 1 or epoch % calibration_every == 0
                           or epoch == start_epoch + args.epochs)
            search = "full" if full_search else "current"
            candidates = [current]
            if full_search:
                candidates = list(dict.fromkeys([current, *threshold_grid(
                    current, calibration_values, calibration_values, calibration_values)]))
        metrics = score(evaluated, val_loader, device, selection_metric=metric,
                        **({"amp": amp} if amp != "none" else {}),
                        loss_options={"positive_weight": positive_weight, "event_weight": event_weight,
                                      "offset_loss_weight": training_options["offset_loss_weight"],
                                      "release_loss_weight": training_options["release_loss_weight"], "pitch_weights": pitch_weights,
                                      **note_loss_options},
                        min_note_seconds=minimum, threshold_configs=candidates,
                        **({"reference_thresholds": Thresholds(*reference_values)} if reference_values is not None else {}),
                        **({"avgf_temperature": threshold_options["threshold_temperature"],
                            "avgf_regularization": threshold_options["threshold_regularization"]} if avgf_model else {}))
        if validation_calibration and saved_thresholds(metrics) != current:
            model.threshold_module.initialize(saved_thresholds(metrics))
            if ema is not None:
                # Keep the averaged thresholds equal to the calibrated live ones.
                for name, parameter in model.threshold_module.named_parameters():
                    ema.shadow["threshold_module." + name].copy_(parameter.detach().float())
        del evaluated
        metrics.update(calibration_search=search,
                       calibration_candidates=len(candidates) if candidates is not None else 1,
                       validation_seconds=time.perf_counter() - started)
        return metrics

    if resume:
        print(f"Restored {architecture} model at epoch {start_epoch}; optimizer={'restored' if restoring_optimizer else 'fresh'}", flush=True)
    elif not (init_from or init_v14):
        print(f"Fresh random initialization; seed={seed}; starting at epoch 1", flush=True)
    version_label = f"V{model.model_version} " if avgf_model else ""
    print(f"Training {version_label}{architecture} ({sum(p.numel() for p in model.parameters()):,} parameters) on "
          f"{len(train_set.records)} recordings; validating on {len(val_set.records)}; device={device}; "
          f"selection={metric}; epochs={args.epochs}; early_stopping=disabled; augmentation={augment}", flush=True)
    if lr_schedule == "cosine":
        print(f"LR uses linear warmup ({lr_warmup_epochs} epochs) + cosine decay from {initial_lr:g} to {lr_min:g} "
              f"over horizon={lr_horizon} epochs; weight_decay={weight_decay:g} ({weight_decay_policy})", flush=True)
    else:
        print(f"LR halves after {max(1, scheduler.patience + 1)} consecutive non-improving epochs; "
              f"improvement_tolerance={scheduler.threshold:g} ({scheduler.threshold_mode}); minimum_lr={lr_min:g}", flush=True)
    if v161:
        print(f"V16.1 losses: onset_weight={note_loss_options['onset_loss_weight']:g}; "
              f"quiet_onset_weight={note_loss_options['quiet_onset_weight']:g}; velocity={note_loss_options['velocity_loss']}; "
              f"pedal_dropout={model.config['pedal_dropout']:g}; ema_decay={ema_decay:g}", flush=True)
    print(f"Microbatch={batch_size}; accumulation_steps={accumulation_steps}; "
          f"nominal effective batch={batch_size * accumulation_steps}; "
          f"event_targets={event_policy['event_target_mode']}; decoder={event_policy['decoder_profile']}", flush=True)
    if hop_length != HOP_LENGTH or architecture in (V129_ARCHITECTURE, V1210_ARCHITECTURE, *V13_ARCHITECTURES):
        print(f"Prediction grid={1000 * hop_length / SAMPLE_RATE:g} ms; hop={hop_length}; "
              f"frames_per_window={round(args.seconds * SAMPLE_RATE) // hop_length + 1}", flush=True)
    print((f"Calibrating three global threshold parameters on decoded validation {metric} every {calibration_every} epochs; validating current thresholds every epoch" if validation_calibration else
           "Keeping learned threshold parameters fixed for this run" if freeze_thresholds else
           f"Learning {model.threshold_module.raw.numel()} {'global' if global_thresholds else 'register'} thresholds on training targets")
          if learned else f"Calibrating {len(grid)} threshold combinations on validation windows", flush=True)
    if fixed_values is not None:
        print(f"Explicit fixed cutoffs (frame/onset/offset)={fixed_values}; threshold optimization disabled", flush=True)
    if reference_values is not None:
        print(f"Validation reference cutoffs (frame/onset/offset)={reference_values}; predictions are reused", flush=True)
    if training_options["bass_sampling"]:
        print(f"Bass-focused window fraction={training_options['bass_sampling']:.2f}; "
              f"{len(train_set.bass_anchors)} training bass strikes indexed; validation sampling unchanged", flush=True)
    if training_options["treble_sampling"]:
        print(f"Treble-focused window fraction={training_options['treble_sampling']:.2f}; "
              f"{len(train_set.treble_anchors)} training treble strikes indexed; validation sampling unchanged", flush=True)
    if training_options["middle_sampling"]:
        print(f"Middle-focused window fraction={training_options['middle_sampling']:.2f}; "
              f"MIDI {train_set.middle_min_note}-{train_set.middle_max_note}; "
              f"{len(train_set.middle_anchors)} training middle strikes indexed; validation sampling unchanged", flush=True)
    if not any(training_options[name] for name in ("bass_sampling", "treble_sampling", "middle_sampling")):
        if sampling_options:
            print(f"Training windows use {sampling_options['window_sampling']} with independent deterministic "
                  f"window/augmentation streams ({sampling_options['sampling_policy_version']}); "
                  f"{args.windows_per_file} clips per recording", flush=True)
        else:
            print("Training windows use ordinary random sampling across recordings", flush=True)
    if resume and reset_pitch_emphasis and any(prior.get(name, default) != default
                                               for name, default in pitch_emphasis_defaults.items()):
        print("Cleared saved pitch emphasis; explicit CLI pitch controls override the equal-note defaults", flush=True)
    if balanced:
        threshold_scores = ",".join(f"F{beta}" for beta in model.threshold_module.betas)
        weight_summary = ("Equal error weights for all 88 piano keys; " if pitch_weights is None else
                          f"Bass/treble error weight={training_options['edge_loss_weight']:g}; "
                          f"middle error weight={training_options['middle_loss_weight']:g}; ")
        print(weight_summary +
              f"threshold objective=smooth per-pitch mean({threshold_scores}); "
              + ("selection uses validation AvgF loss; decoded note scores reported separately"
                 if metric == "avgf_loss" else "validation uses decoded notes"), flush=True)
    if not comparable and (resume or (init_from or init_v14) and complete_transfer):
        initial_metrics = validation_score()
        best_score, best_f1 = initial_metrics[metric], initial_metrics["f1"]
        scheduler.best = best_score
        scheduler.num_bad_epochs = 0
        save_checkpoint(averaged_payload(checkpoint_payload(start_epoch, initial_metrics)), output)
        print(f"Saved starting model for comparison: {metric}={best_score:.4f}; "
              "best checkpoint will change only on validation improvement", flush=True)
        if "note_f1" in initial_metrics:
            note_best, note_best_epoch = initial_metrics["note_f1"], start_epoch
            initialize_note = True
    if initialize_note:
        baseline = initial_metrics if not comparable else saved["validation"]
        payload = averaged_payload(checkpoint_payload(start_epoch, baseline, saved.get("training_metrics")))
        payload["checkpoint_role"] = "best_note_f1"
        save_checkpoint(payload, note_output)
    for epoch in range(start_epoch + 1, start_epoch + args.epochs + 1):
        epoch_started = time.perf_counter()
        if lr_schedule == "cosine":
            epoch_lr = cosine_epoch_lr(epoch, initial_lr, lr_min, lr_warmup_epochs, lr_horizon)
            scale = epoch_lr / initial_lr if initial_lr > 0 else 1.0
            for group in optimizer.param_groups:
                if str(group.get("name", "recognizer")).startswith("recognizer"):
                    group["lr"] = epoch_lr
                elif group.get("name") == "thresholds":
                    group["lr"] = threshold_options["threshold_lr"] * scale
        if sampling_options:
            train_set.set_epoch(epoch)
        model.train()
        if thresholds_only:
            model.eval()  # Freeze dropout and batch-normalization statistics as well as weights.
        training_metrics, raw_threshold_loss = train_epoch(model, train_loader, optimizer, device,
            accumulation_steps=accumulation_steps, positive_weight=positive_weight, event_weight=event_weight,
            offset_loss_weight=training_options["offset_loss_weight"],
            release_loss_weight=training_options["release_loss_weight"], pitch_weights=pitch_weights,
            train_thresholds=learned and not freeze_thresholds and not validation_calibration,
            threshold_loss_weight=threshold_options["threshold_loss_weight"],
            threshold_temperature=threshold_options["threshold_temperature"],
            threshold_regularization=threshold_options["threshold_regularization"],
            event_target_mode=event_policy["event_target_mode"], hop_length=hop_length,
            orthogonal_weight=orthogonal_weight, amp=amp, scaler=scaler,
            pedal_event_target_mode=event_policy.get("pedal_event_target_mode", "binary_two_frame"),
            note_loss_options=note_loss_options, ema=ema)
        optimizer_steps_total += training_metrics["optimizer_steps"]
        train_seconds = time.perf_counter() - epoch_started
        metrics = validation_score(epoch)
        chosen = saved_thresholds(metrics)
        value = metrics[metric]
        improved = value < best_score - 1e-6 if selection_mode == "min" else value > best_score + 1e-6
        stale = 0 if improved else stale + 1
        if improved:
            best_score = value
        note_improved = "note_f1" in metrics and metrics["note_f1"] > note_best + 1e-6
        if note_improved:
            note_best, note_best_epoch = metrics["note_f1"], epoch
        best_f1 = max(best_f1, metrics["f1"])
        if lr_schedule == "plateau":
            scheduler.step(value)
        log = {"epoch": epoch, "train_loss": training_metrics["total_loss"],
               **profile_config, **sampling_options,
               **({"gain_stats": training_metrics["gain_stats"]} if "gain_stats" in training_metrics else {}),
               "train_frame_bce": training_metrics["frame_bce"],
               "train_loss_components": training_metrics["loss_components"], "validation": metrics,
               "optimizer_steps": training_metrics["optimizer_steps"], "optimizer_steps_total": optimizer_steps_total,
               "microbatches": training_metrics["microbatches"], "train_samples": training_metrics["samples"],
               "batch_size": batch_size, "accumulation_steps": accumulation_steps,
               "effective_batch_size": batch_size * accumulation_steps, "event_policy": dict(event_policy),
               "lr": optimizer.param_groups[0]["lr"], "lr_schedule": lr_schedule,
               "weight_decay": weight_decay, "weight_decay_policy": weight_decay_policy,
               **({"lr_warmup_epochs": lr_warmup_epochs, "lr_horizon": lr_horizon, "lr_min": lr_min} if lr_schedule == "cosine" else {}),
               "selection_metric": metric, "selection_mode": selection_mode, "seed": seed,
               "best_score": best_score, "stale_epochs": stale, "early_stopping": False, "patience": 0,
               "lr_patience": lr_patience, "lr_bad_epochs": scheduler.num_bad_epochs,
               "train_seconds": train_seconds, "validation_seconds": metrics["validation_seconds"],
               "epoch_seconds": time.perf_counter() - epoch_started,
               "calibration_search": metrics["calibration_search"],
               "calibration_candidates": metrics["calibration_candidates"]}
        log.update(best_note_f1=note_best, best_note_epoch=note_best_epoch,
                   note_checkpoint_improved=note_improved, note_tracking_started_epoch=note_tracking_started)
        if amp != "none" or logfreq:
            log["amp"] = amp
        if architecture in (V144_ARCHITECTURE, V145_ARCHITECTURE, V146_ARCHITECTURE, *V15_ARCHITECTURES) and orthogonal_weight:
            from .orthogonal import orthogonal_diagnostics
            log["orthogonal_diagnostics"] = orthogonal_diagnostics(model)
        if orthogonal_options:
            log.update(**orthogonal_options, train_orthogonal_loss=training_metrics["orthogonal_loss"],
                       train_supervised_loss=training_metrics["supervised_loss"])
        if avgf_model:
            log["model_version"] = model.model_version
        if hop_length != HOP_LENGTH or architecture in (V129_ARCHITECTURE, V1210_ARCHITECTURE, *V13_ARCHITECTURES):
            log.update(sample_rate=SAMPLE_RATE, hop_length=hop_length)
        if learned:
            threshold_groups = [g for g in optimizer.param_groups if g.get("name") == "thresholds"]
            log.update(threshold_loss=raw_threshold_loss,
                       threshold_lr=threshold_groups[0]["lr"] if threshold_groups else 0.0)
        if fixed_values is not None:
            log["fixed_thresholds"] = fixed_values
        summary = chosen.summary()
        pitch_summary = (f"note_macro_f1={metrics['note_macro_f1']:.4f} "
                         f"covered_pitches={metrics['note_macro_pitch_count']}/{N_NOTES} ") if "note_macro_f1" in metrics else ""
        if balanced and architecture not in FIVE_SCORE_ARCHITECTURES and "note_macro_f03" in metrics:
            pitch_summary += (f"note_macro_f0={metrics['note_macro_f0']:.4f} "
                              f"note_macro_f3={metrics['note_macro_f3']:.4f} "
                              f"note_macro_f03={metrics['note_macro_f03']:.4f} ")
        if avgf_model and architecture not in FIVE_SCORE_ARCHITECTURES and "note_macro_f0123" in metrics:
            pitch_summary += (f"note_macro_f2={metrics['note_macro_f2']:.4f} "
                              f"note_macro_f0123={metrics['note_macro_f0123']:.4f} ")
        if architecture in FIVE_SCORE_ARCHITECTURES and "note_macro_f12345" in metrics:
            pitch_summary += (f"note_macro_f2={metrics['note_macro_f2']:.4f} "
                              f"note_macro_f3={metrics['note_macro_f3']:.4f} "
                              f"note_macro_f4={metrics['note_macro_f4']:.4f} "
                              f"note_macro_f5={metrics['note_macro_f5']:.4f} "
                              f"note_macro_f12345={metrics['note_macro_f12345']:.4f} ")
        threshold_digits = 6 if balanced else 2
        component_summary = " ".join(f"{name}={value:.4f}" for name, value in log["train_loss_components"].items())
        avgf_summary = f"val_avgf_loss={metrics['avgf_loss']:.6f} " if "avgf_loss" in metrics else ""
        print(f"epoch={epoch} train_total_loss={log['train_loss']:.4f} "
              f"train_frame_bce={log['train_frame_bce']:.4f} val_frame_bce={metrics['frame_bce']:.4f} "
              f"{avgf_summary}val_f1={metrics['f1']:.4f} onset_f1={metrics['onset_f1']:.4f} note_f1={metrics['note_f1']:.4f} "
              f"note_f_avg={metrics['note_f_avg']:.4f} stale_epochs={stale} "
              f"{pitch_summary}"
              f"precision={metrics['precision']:.4f} recall={metrics['recall']:.4f} "
              f"frame={summary['frame']:.{threshold_digits}f} onset={summary['onset']:.{threshold_digits}f} offset={summary['offset']:.{threshold_digits}f} lr={log['lr']:.6g} "
              f"calibration={log['calibration_search']} threshold_sets={log['calibration_candidates']} "
              f"train_s={train_seconds:.1f} val_s={log['validation_seconds']:.1f}", flush=True)
        print(f"  train_loss_components: {component_summary}", flush=True)
        if "gain_stats" in training_metrics:
            stats = training_metrics["gain_stats"]
            wanted, actual = stats["requested_db"], stats["applied_db"]
            print(f"  input_gain_db: requested(min/mean/max)={wanted['min']:.2f}/{wanted['mean']:.2f}/{wanted['max']:.2f}; "
                  f"applied={actual['min']:.2f}/{actual['mean']:.2f}/{actual['max']:.2f}; "
                  f"peak_limited={stats['peak_limited_clips']}/{stats['clips']} ({100 * stats['peak_limited_fraction']:.1f}%)", flush=True)
        if "reference" in metrics:
            reference_metrics = metrics["reference"]
            print(f"  fixed_reference: onset_f1={reference_metrics['onset_f1']:.4f} "
                  f"note_f1={reference_metrics['note_f1']:.4f} "
                  f"frame_bce={metrics['frame_bce']:.4f}", flush=True)
        payload = checkpoint_payload(epoch, metrics, training_metrics)
        save_checkpoint(payload, latest)
        payload = averaged_payload(payload)
        if improved:
            payload["checkpoint_role"] = "primary"
            save_checkpoint(payload, output)
        if note_improved:
            payload["checkpoint_role"] = "best_note_f1"
            save_checkpoint(payload, note_output)
            print(f"Saved best model: {output}", flush=True)
        if initialization_provenance is not None:
            log["initialization"] = dict(initialization_provenance)
        with output.with_suffix(".history.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(log) + "\n")
    print(f"Latest training state: {latest}", flush=True)
