"""Shared inference for the command line and desktop viewer."""

import math
import threading
import wave
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from .data import read_wav_window
from .decode import decode, decode_outputs, decoder_policy
from .model import HOP_LENGTH, SAMPLE_RATE, FOURIER_ARCHITECTURE, V9_ARCHITECTURE, V10_ARCHITECTURE, V101_ARCHITECTURE, V11_ARCHITECTURE, V111_ARCHITECTURE, V12_ARCHITECTURE, V121_ARCHITECTURE, V122_ARCHITECTURE, V123_ARCHITECTURE, V124_ARCHITECTURE, V125_ARCHITECTURE, V126_ARCHITECTURE, V127_ARCHITECTURE, V128_ARCHITECTURE, V129_ARCHITECTURE, V1210_ARCHITECTURE, V13_ARCHITECTURE, V131_ARCHITECTURE, V132_ARCHITECTURE, V133_ARCHITECTURE, V134_ARCHITECTURE, V135_ARCHITECTURE, V136_ARCHITECTURE, V137_ARCHITECTURE, V138_ARCHITECTURE, V14_ARCHITECTURE, V141_ARCHITECTURE, V142_ARCHITECTURE, V143_ARCHITECTURE, V144_ARCHITECTURE, V145_ARCHITECTURE, V146_ARCHITECTURE, V15_ARCHITECTURES, FIVE_SCORE_ARCHITECTURES, build_model, model_config
from .model import V153_MODEL_VERSION, V153_WINDOW_SECONDS, V16_MODEL_VERSION, V161_MODEL_VERSION, REFINED_ARCHITECTURES
from .policies import normalize_event_policy, model_event_policy
from .thresholds import saved_thresholds, Thresholds
from .decoder_settings import normalize_release_settings
from .timing import model_hop_length, validate_checkpoint_timing
from .normalization import (QuietGainProfile, build_quiet_gain_profile,
                            compensate_note_velocities, normalization_metadata)


CHUNK_SECONDS = 4.0
CHUNK_LENGTHS = (CHUNK_SECONDS, V153_WINDOW_SECONDS)
MAX_CONTEXT_SECONDS = 2.0


def inference_chunk_seconds(model, chunk_seconds: float | None = None) -> float:
    if chunk_seconds is None:
        return V153_WINDOW_SECONDS if getattr(model, "model_version", None) in (V153_MODEL_VERSION, V16_MODEL_VERSION, V161_MODEL_VERSION) else CHUNK_SECONDS
    if chunk_seconds not in CHUNK_LENGTHS:
        raise ValueError("Inference chunks must be 4 or 6 seconds.")
    return float(chunk_seconds)


def inference_context(model, context_seconds: float | None = None) -> float:
    """Resolve context on each side, aligned to the selected model's grid."""
    hop_length = model_hop_length(model)
    if context_seconds is None:
        context_seconds = 0.5 if getattr(model, "architecture", "frame") != "frame" else 0.0
    if not math.isfinite(context_seconds) or not 0 <= context_seconds <= MAX_CONTEXT_SECONDS:
        raise ValueError("Analysis context must be between 0 and 2 seconds on each side.")
    return round(round(context_seconds * SAMPLE_RATE / hop_length) * hop_length / SAMPLE_RATE, 6)


def get_device(choice: str = "auto") -> torch.device:
    if choice == "auto":
        choice = "cuda" if torch.cuda.is_available() else "cpu"
    if choice == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Choose Auto or CPU.")
    return torch.device(choice)


def load_model(checkpoint: str | Path, device: torch.device) -> torch.nn.Module:
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = build_model(saved.get("model_config"))
    validate_checkpoint_timing(saved, model)
    model.load_state_dict(saved["model"])
    if model.architecture == FOURIER_ARCHITECTURE:
        # Legacy V8 files have identical tensors but no minor-version metadata.
        model.model_version = str(saved.get("model_version", "8"))
    elif model.architecture == V9_ARCHITECTURE:
        model.model_version = str(saved.get("model_version", "9"))
    elif model.architecture == V10_ARCHITECTURE:
        model.model_version = str(saved.get("model_version", "10"))
    elif model.architecture == V101_ARCHITECTURE:
        model.model_version = str(saved.get("model_version", "10.1"))
    elif model.architecture == V11_ARCHITECTURE:
        model.model_version = str(saved.get("model_version", "11"))
    elif model.architecture == V111_ARCHITECTURE:
        model.model_version = str(saved.get("model_version", "11.1"))
    elif model.architecture == V12_ARCHITECTURE:
        model.model_version = str(saved.get("model_version", "12"))
    elif model.architecture == V121_ARCHITECTURE:
        model.model_version = str(saved.get("model_version", "12.1"))
    elif model.architecture == V122_ARCHITECTURE:
        model.model_version = str(saved.get("model_version", "12.2"))
    elif model.architecture == V123_ARCHITECTURE:
        model.model_version = str(saved.get("model_version", "12.3"))
    elif model.architecture == V124_ARCHITECTURE:
        model.model_version = str(saved.get("model_version", "12.4"))
    elif model.architecture == V125_ARCHITECTURE:
        model.model_version = str(saved.get("model_version", "12.5"))
    elif model.architecture == V126_ARCHITECTURE:
        model.model_version = str(saved.get("model_version", "12.6"))
    elif model.architecture == V127_ARCHITECTURE:
        model.model_version = str(saved.get("model_version", "12.7"))
    elif model.architecture == V128_ARCHITECTURE:
        model.model_version = str(saved.get("model_version", "12.8"))
    elif model.architecture == V129_ARCHITECTURE:
        model.model_version = str(saved.get("model_version", "12.9"))
    elif model.architecture == V1210_ARCHITECTURE:
        model.model_version = str(saved.get("model_version", "12.10"))
    elif model.architecture == V13_ARCHITECTURE:
        model.model_version = str(saved.get("model_version", "13"))
    elif model.architecture == V131_ARCHITECTURE:
        model.model_version = str(saved.get("model_version", "13.1"))
    elif model.architecture == V132_ARCHITECTURE:
        model.model_version = str(saved.get("model_version", "13.2"))
    elif model.architecture == V137_ARCHITECTURE:
        model.model_version = str(saved.get("model_version", "13.7"))
    elif model.architecture == V14_ARCHITECTURE:
        model.model_version = str(saved.get("model_version", "14"))
    elif model.architecture == V141_ARCHITECTURE:
        model.model_version = str(saved.get("model_version", "14.1"))
    elif model.architecture in (V142_ARCHITECTURE, V143_ARCHITECTURE, V144_ARCHITECTURE, V145_ARCHITECTURE, V146_ARCHITECTURE, *V15_ARCHITECTURES):
        model.model_version = str(saved.get("model_version", model.model_version))
    elif model.architecture == V138_ARCHITECTURE:
        model.model_version = str(saved.get("model_version", "13.8"))
    elif model.architecture == V136_ARCHITECTURE:
        model.model_version = str(saved.get("model_version", "13.6"))
    elif model.architecture == V135_ARCHITECTURE:
        model.model_version = str(saved.get("model_version", "13.5"))
    elif model.architecture == V134_ARCHITECTURE:
        model.model_version = str(saved.get("model_version", "13.4"))
    elif model.architecture == V133_ARCHITECTURE:
        model.model_version = str(saved.get("model_version", "13.3"))
    model.release_settings = normalize_release_settings(saved.get("release_settings"))
    model.event_policy = normalize_event_policy(saved.get("event_policy"))
    model.decoding_thresholds = model.learned_thresholds() if hasattr(model, "learned_thresholds") else saved_thresholds(saved)
    model.detection_threshold = model.decoding_thresholds.summary()["frame"]
    model.min_note_seconds = float(saved.get("min_note_seconds", 0.02 if model.architecture in REFINED_ARCHITECTURES else (0.04 if model.architecture != "frame" else 0.08)))
    return model.to(device).eval()


def transcribe_audio(audio: str | Path, checkpoint: str | Path, threshold: float | None = None,
                     device: str = "auto", progress: Callable[[int, int], None] | None = None,
                     cancel: threading.Event | None = None,
                     min_note_seconds: float | None = None,
                     frame_threshold: float | None = None,
                     onset_threshold: float | None = None,
                     offset_threshold: float | None = None,
                     context_seconds: float | None = None,
                     overlap_blend: str = "crop", normalize_quiet: bool = False,
                     compensate_velocity: bool = True,
                     release_threshold: float | None = None, release_ms: float | None = None,
                     chunk_seconds: float | None = None) -> dict:
    if threshold is not None and not 0 < threshold < 1:
        raise ValueError("Threshold must be between 0 and 1.")
    if overlap_blend not in ("crop", "weighted", "equal"):
        raise ValueError("Overlap blend must be 'crop', 'weighted', or 'equal'.")
    if not isinstance(normalize_quiet, bool) or not isinstance(compensate_velocity, bool):
        raise ValueError("Quiet normalization and velocity correction must be boolean switches.")
    selected_device = get_device(device)
    model = load_model(checkpoint, selected_device)
    context = inference_context(model, context_seconds)
    chunk_seconds = inference_chunk_seconds(model, chunk_seconds)
    hop_length = model_hop_length(model)
    timing_metadata = ({"sample_rate": SAMPLE_RATE, "hop_length": hop_length}
                       if hop_length != HOP_LENGTH or getattr(model, "architecture", None) in (V129_ARCHITECTURE, V1210_ARCHITECTURE, V13_ARCHITECTURE, V131_ARCHITECTURE, V132_ARCHITECTURE, V133_ARCHITECTURE, V134_ARCHITECTURE, V135_ARCHITECTURE, V136_ARCHITECTURE, V137_ARCHITECTURE, V138_ARCHITECTURE, V14_ARCHITECTURE, V141_ARCHITECTURE, V142_ARCHITECTURE, V143_ARCHITECTURE, V144_ARCHITECTURE, V145_ARCHITECTURE, V146_ARCHITECTURE, *V15_ARCHITECTURES) else {})
    base = getattr(model, "decoding_thresholds", Thresholds(
        frame=getattr(model, "detection_threshold", 0.5), onset=getattr(model, "detection_threshold", 0.5)))
    values = base.override(shared=threshold, frame=frame_threshold, onset=onset_threshold, offset=offset_threshold)
    threshold = values.summary()["frame"]
    minimum = getattr(model, "min_note_seconds", 0.08) if min_note_seconds is None else min_note_seconds
    release_settings = dict(getattr(model, "release_settings", {}))
    release_settings.update(normalize_release_settings({
        "release_threshold": release_threshold, "release_ms": release_ms}))
    if 'release_threshold' in release_settings and np.any(values.array('frame') < release_settings['release_threshold']):
        raise ValueError('Release threshold must not exceed the frame/start-support threshold.')
    policy = model_event_policy(model)
    profile = build_quiet_gain_profile(audio, cancel) if normalize_quiet else None
    duration, probabilities = predict_probabilities(audio, model, selected_device, progress, cancel,
                                                   chunk_seconds=chunk_seconds, context_seconds=context,
                                                   overlap_blend=overlap_blend,
                                                   **({"normalization_profile": profile} if profile is not None else {}))
    # Preserve the legacy decoding path for existing models.
    events = (decode(probabilities["frame"], duration, threshold=threshold, min_note_seconds=minimum,
                      hop_length=hop_length, **release_settings)
              if len(probabilities) == 1 else decode_outputs(probabilities, duration, threshold, minimum,
                  frame_threshold=values.frame, onset_threshold=values.onset, offset_threshold=values.offset,
                  release_frames=model_config(model).get("release_frames", 2),
                  decoder_profile=policy["decoder_profile"], hop_length=hop_length,
                  interpolate_pedal_events=policy.get("pedal_event_target_mode") == "triangular",
                  **release_settings))
    if profile is not None:
        compensate_note_velocities(events["notes"], profile, compensate_velocity, cancel)
    return {"audio": str(Path(audio).resolve()), "model": str(Path(checkpoint).resolve()),
            "architecture": model_config(model)["architecture"],
            **({"model_version": model.model_version} if hasattr(model, "model_version") else {}),
            "duration": round(duration, 6), "threshold": threshold,
            "thresholds": values.to_dict(),
            "event_policy": policy, "event_decoder": decoder_policy(policy["decoder_profile"], hop_length=hop_length),
            **timing_metadata,
            "inference_config": {"chunk_seconds": chunk_seconds, "context_seconds": context,
                                 "overlap_seconds": round(2 * context, 6), "overlap_blend": overlap_blend,
                                 "quiet_normalization": normalization_metadata(profile, compensate_velocity),
                                 **({"release_settings": release_settings} if release_settings else {}),
                                 **timing_metadata},
            **({"note_duration": "sustain_extended", "avgf_betas": list(model.threshold_module.betas),
                "pedal_decoder": {"frame": .5, "onset": .3, "offset": .2}}
               if getattr(model, "architecture", None) in FIVE_SCORE_ARCHITECTURES else {}),
            **({"register_thresholds": values.registers()} if values.pitch_dependent else {}),
            "min_note_seconds": minimum, **events}


def predict_probabilities(audio: str | Path, model: torch.nn.Module, device: torch.device,
                          progress=None, cancel=None,
                          context_seconds: float | None = None,
                          overlap_blend: str = "crop",
                          normalization_profile: QuietGainProfile | None = None,
                          input_gain_db: float = 0.,
                          chunk_seconds: float | None = None) -> tuple[float, dict[str, np.ndarray]]:
    if not math.isfinite(input_gain_db) or not -120 <= input_gain_db <= 0:
        raise ValueError("Evaluation input gain must be finite and between -120 and 0 dB.")
    if input_gain_db and normalization_profile is not None:
        raise ValueError("Volume stress requires quiet normalization to be disabled.")
    if overlap_blend not in ("crop", "weighted", "equal"):
        raise ValueError("Overlap blend must be 'crop', 'weighted', or 'equal'.")
    context = inference_context(model, context_seconds)
    hop_length = model_hop_length(model)
    with wave.open(str(audio), "rb") as wav:
        if wav.getsampwidth() != 2 or wav.getcomptype() != "NONE":
            raise ValueError("Choose an uncompressed 16-bit PCM WAV recording.")
        duration = wav.getnframes() / wav.getframerate()
    if duration <= 0:
        raise ValueError("Audio file is empty.")
    if normalization_profile is not None:
        if not isinstance(normalization_profile, QuietGainProfile):
            raise ValueError("Choose a prepared quiet-section gain profile.")
        normalization_profile.check_source(audio, duration)
    chunk_seconds = inference_chunk_seconds(model, chunk_seconds)
    chunk_frames = round(chunk_seconds * SAMPLE_RATE / hop_length)
    total = math.ceil(duration / chunk_seconds)
    all_probabilities = {}
    context_frames = round(context * SAMPLE_RATE / hop_length)
    blending = overlap_blend != "crop" and context_frames > 0
    frame_count = math.ceil(duration * SAMPLE_RATE / hop_length - 1e-9)
    weight_sum = np.zeros(frame_count, dtype=np.float32) if blending else None
    with torch.inference_mode():
        for chunk in range(total):
            if cancel is not None and cancel.is_set():
                raise InterruptedError("Analysis cancelled.")
            start = chunk * chunk_seconds
            input_start = max(0, start - context)
            samples = read_wav_window(audio, input_start, chunk_seconds + start - input_start + context)
            if input_gain_db:
                samples = (samples * (10 ** (input_gain_db / 20))).astype(np.float32)
            if normalization_profile is not None:
                samples = normalization_profile.apply(samples, input_start)
            wave_tensor = torch.from_numpy(samples).unsqueeze(0).to(device)
            output = model(wave_tensor)
            output = output if isinstance(output, dict) else {"frame": output}
            if blending:
                start_frame = chunk * chunk_frames
                first = max(0, start_frame - context_frames)
                # Exclude the input's extra STFT endpoint and all silence beyond the WAV.
                last = min(frame_count, start_frame + chunk_frames + context_frames)
                frames = np.arange(first, last)
                # Unit weights make 'equal' the mean of the available section probabilities.
                weights = np.ones(last - first, dtype=np.float32)
                if overlap_blend == "weighted" and chunk > 0:
                    weights *= np.clip((frames - (start_frame - context_frames)) / (2 * context_frames), 0, 1)
                if overlap_blend == "weighted" and chunk < total - 1:
                    weights *= np.clip((start_frame + chunk_frames + context_frames - frames) / (2 * context_frames), 0, 1)
                if chunk and output.keys() != all_probabilities.keys():
                    raise ValueError("Model output heads changed between analysis sections.")
                for key, logits in output.items():
                    probabilities = logits.sigmoid()[0].cpu().numpy()
                    if probabilities.ndim != 2 or len(probabilities) < len(weights):
                        raise ValueError(f"Model output '{key}' does not cover the analysis section.")
                    if key not in all_probabilities:
                        all_probabilities[key] = np.zeros((frame_count, probabilities.shape[1]), dtype=np.float32)
                    all_probabilities[key][first:last] += probabilities[:len(weights)] * weights[:, None]
                weight_sum[first:last] += weights
            else:
                # STFT includes the chunk's endpoint. The next chunk owns that
                # frame; keeping it twice would make note timestamps drift.
                remaining_frames = math.ceil((duration - start) * SAMPLE_RATE / hop_length - 1e-9)
                valid_frames = min(chunk_frames, remaining_frames)
                first = round((start - input_start) * SAMPLE_RATE / hop_length)
                for key, logits in output.items():
                    probabilities = logits.sigmoid()[0].cpu().numpy()
                    all_probabilities.setdefault(key, []).append(probabilities[first:first + valid_frames])
            if progress is not None:
                progress(chunk + 1, total)
    if cancel is not None and cancel.is_set():
        raise InterruptedError("Analysis cancelled.")
    if blending:
        if np.any(weight_sum <= 0):
            raise RuntimeError("Overlapping analysis left uncovered prediction frames.")
        for probabilities in all_probabilities.values():
            probabilities /= weight_sum[:, None]
        return duration, all_probabilities
    return duration, {key: np.concatenate(chunks) for key, chunks in all_probabilities.items()}
