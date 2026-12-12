"""Audio windows and aligned frame labels for MAESTRO."""

import csv
import math
import random
import wave
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
from torch.utils.data import Dataset
from torch.utils.data._utils.collate import default_collate

from .midi import extend_sustain_notes, merge_pedal_intervals, read_performance
from .model import HOP_LENGTH, LOW_NOTE, N_NOTES, SAMPLE_RATE
from .timing import validate_hop_length, duration_frames
from .sampling import SAMPLING_POLICY_VERSION, WINDOW_SAMPLING_POLICIES, stream_seed, window_start
from .middle_data import read_training_exclusions, FOCUS_LOW_NOTE, FOCUS_HIGH_NOTE
from .event_targets import (DEFAULT_EVENT_TARGET_HALF_WIDTH, LEGACY_EVENT_TARGET_MODE,
                            TRIANGULAR_EVENT_TARGET_MODE, build_note_event_targets,
                            build_pedal_event_targets, validate_event_target_policy)


def read_wav_window(path: str | Path, start: float = 0.0, duration: float | None = None) -> np.ndarray:
    """Read 16-bit PCM WAV as mono float32 at 16 kHz."""
    with wave.open(str(path), "rb") as wav:
        if wav.getsampwidth() != 2 or wav.getcomptype() != "NONE":
            raise ValueError(f"Expected uncompressed 16-bit PCM WAV: {path}")
        source_rate = wav.getframerate()
        wav.setpos(min(int(start * source_rate), wav.getnframes()))
        count = wav.getnframes() if duration is None else int(round(duration * source_rate))
        raw = wav.readframes(count)
        channels = wav.getnchannels()
    samples = np.frombuffer(raw, dtype="<i2").reshape(-1, channels).astype(np.float32)
    mono = samples.mean(axis=1) / 32768.0
    if source_rate != SAMPLE_RATE:
        divisor = math.gcd(source_rate, SAMPLE_RATE)
        mono = resample_poly(mono, SAMPLE_RATE // divisor, source_rate // divisor).astype(np.float32)
    if duration is not None:
        target = round(duration * SAMPLE_RATE)
        mono = np.pad(mono[:target], (0, max(0, target - len(mono))))
    return mono


def load_records(root: str | Path, split: str) -> list[dict]:
    root = Path(root)
    csv_path = root / "maestro-v3.0.0.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing {csv_path}; run the download command first")
    with csv_path.open(newline="", encoding="utf-8") as handle:
        records = [row for row in csv.DictReader(handle) if row["split"] == split]
    if split == "train":
        excluded = read_training_exclusions(root)
        records = [row for row in records if row["audio_filename"] not in excluded]
    available = [r for r in records if (root / r["audio_filename"]).exists()
                 and (root / r["midi_filename"]).exists()]
    if not available:
        raise ValueError(f"No complete {split} audio/MIDI pairs found in {root}")
    return available


class MaestroWindows(Dataset):
    def __init__(self, root: str | Path, split: str, seconds: float = 4.0,
                 windows_per_file: int = 8, random_windows: bool = False,
                 max_files: int | None = None, multi_target: bool = False,
                 augment: bool = False, bass_sampling: float = 0.0,
                 bass_max_note: int = 47, treble_sampling: float = 0.0,
                 treble_min_note: int = 84, middle_sampling: float = 0.0,
                 middle_min_note: int = FOCUS_LOW_NOTE, middle_max_note: int = FOCUS_HIGH_NOTE,
                 note_duration: str = "key_release", pedal_events: bool = False,
                 event_target_mode: str = LEGACY_EVENT_TARGET_MODE,
                 event_target_half_width: float = DEFAULT_EVENT_TARGET_HALF_WIDTH,
                 pedal_event_target_mode: str = LEGACY_EVENT_TARGET_MODE,
                 hop_length: int = HOP_LENGTH, include_reference_pedals: bool = False,
                 augmentation_policy: dict | None = None,
                 window_sampling: str | None = None, sampling_seed: int = 0,
                 sampling_policy_version: str | None = None) -> None:
        if seconds <= 0 or windows_per_file < 1:
            raise ValueError("Window duration and windows per file must be positive.")
        self.hop_length = validate_hop_length(hop_length)
        self.root = Path(root)
        self.records = load_records(root, split)
        if max_files is not None:
            self.records = self.records[:max_files]
        self.seconds = seconds
        self.windows_per_file = windows_per_file
        self.random_windows = random_windows
        self.multi_target = multi_target
        self.include_reference_pedals = include_reference_pedals
        self.augment = augment
        self.augmentation_policy = augmentation_policy
        if window_sampling is not None:
            if window_sampling not in WINDOW_SAMPLING_POLICIES:
                raise ValueError("Window sampling must be uniform or stratified-jitter.")
            if split != "train" or not random_windows:
                raise ValueError("Explicit window sampling is only available for random training windows.")
            if bass_sampling or treble_sampling or middle_sampling:
                raise ValueError("Controlled window sampling requires pitch-focused sampling to be disabled.")
            if sampling_policy_version not in (None, SAMPLING_POLICY_VERSION):
                raise ValueError("Unsupported sampling policy version.")
            if isinstance(sampling_seed, bool) or not isinstance(sampling_seed, int) or not 0 <= sampling_seed < 2 ** 32:
                raise ValueError("Sampling seed must be an integer between 0 and 4294967295.")
        elif sampling_policy_version is not None:
            raise ValueError("A sampling policy version requires an explicit window sampling policy.")
        self.window_sampling = window_sampling
        self.sampling_seed = sampling_seed
        self.sampling_policy_version = SAMPLING_POLICY_VERSION if window_sampling is not None else None
        self.epoch = 0
        if note_duration not in ("key_release", "sustain_extended"):
            raise ValueError("Note duration must be 'key_release' or 'sustain_extended'.")
        self.note_duration = note_duration
        self.pedal_events = pedal_events
        validate_event_target_policy(event_target_mode, event_target_half_width)
        validate_event_target_policy(pedal_event_target_mode, event_target_half_width)
        self.event_target_mode = event_target_mode
        self.event_target_half_width = event_target_half_width
        self.pedal_event_target_mode = pedal_event_target_mode
        self._performances: dict[str, tuple] = {}
        self._target_performances: dict[str, tuple] = {}
        if any(not math.isfinite(value) or not 0 <= value <= 1 for value in (bass_sampling, treble_sampling, middle_sampling)):
            raise ValueError("Pitch sampling fractions must be between zero and one.")
        if bass_sampling + treble_sampling + middle_sampling > 1:
            raise ValueError("Pitch sampling fractions must sum to at most one.")
        if not LOW_NOTE <= bass_max_note < LOW_NOTE + N_NOTES:
            raise ValueError("Bass maximum pitch must be a piano MIDI note (21–108).")
        if not LOW_NOTE <= treble_min_note < LOW_NOTE + N_NOTES:
            raise ValueError("Treble minimum pitch must be a piano MIDI note (21–108).")
        if bass_sampling and treble_sampling and bass_max_note >= treble_min_note:
            raise ValueError("Bass and treble sampling ranges must not overlap.")
        if not LOW_NOTE <= middle_min_note <= middle_max_note < LOW_NOTE + N_NOTES:
            raise ValueError("Middle focus must be an inclusive piano MIDI range (21-108).")
        if (bass_sampling or treble_sampling or middle_sampling) and (split != "train" or not random_windows):
            raise ValueError("Pitch-focused sampling is only available for random training windows.")
        self.bass_sampling = bass_sampling
        self.treble_sampling = treble_sampling
        self.middle_sampling = middle_sampling
        self.middle_min_note, self.middle_max_note = middle_min_note, middle_max_note
        self.bass_anchors = []
        self.bass_cumulative = []
        self.treble_anchors = []
        self.treble_cumulative = []
        self.middle_anchors, self.middle_cumulative = [], []
        if bass_sampling or treble_sampling or middle_sampling:
            for row in self.records:
                performance = read_performance(self.root / row["midi_filename"])
                self._performances[row["midi_filename"]] = performance
                for note in performance[0]:
                    if not 0 <= note.start < float(row["duration"]):
                        continue
                    if bass_sampling and LOW_NOTE <= note.pitch <= bass_max_note:
                        self.bass_anchors.append((row, note))
                    if treble_sampling and treble_min_note <= note.pitch < LOW_NOTE + N_NOTES:
                        self.treble_anchors.append((row, note))
                    if middle_sampling and middle_min_note <= note.pitch <= middle_max_note:
                        self.middle_anchors.append((row, note))
            for anchors, cumulative in ((self.bass_anchors, self.bass_cumulative),
                                         (self.treble_anchors, self.treble_cumulative),
                                         (self.middle_anchors, self.middle_cumulative)):
                counts = Counter(note.pitch for _, note in anchors)
                total = 0.0
                for _, note in anchors:
                    total += 1 / math.sqrt(counts[note.pitch])
                    cumulative.append(total)

    def __len__(self) -> int:
        return len(self.records) * self.windows_per_file

    def set_epoch(self, epoch: int):
        """Select the stateless epoch before DataLoader workers are started."""
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError("Sampling epoch must be a nonnegative integer.")
        self.epoch = epoch

    def window_start(self, index: int) -> float:
        """Inspect a controlled start without reading audio or advancing RNGs."""
        if self.window_sampling is None:
            raise ValueError("Start inspection requires an explicit window sampling policy.")
        row = self.records[index // self.windows_per_file]
        return window_start(self.window_sampling, max(0.0, float(row["duration"]) - self.seconds),
                            self.windows_per_file, index % self.windows_per_file,
                            seed=self.sampling_seed, epoch=self.epoch, recording=row["audio_filename"])

    def _target_performance(self, midi_name: str):
        if midi_name not in self._performances:
            self._performances[midi_name] = read_performance(self.root / midi_name)
        if midi_name not in self._target_performances:
            notes, pedals = self._performances[midi_name]
            target_notes = extend_sustain_notes(notes, pedals) if self.note_duration == "sustain_extended" else notes
            target_pedals = merge_pedal_intervals(pedals) if self.pedal_events else pedals
            self._target_performances[midi_name] = target_notes, target_pedals
        return self._target_performances[midi_name]

    def __getitem__(self, index: int):
        row = self.records[index // self.windows_per_file]
        anchor = None
        if self.bass_sampling or self.treble_sampling or self.middle_sampling:
            draw = random.random()
            if draw < self.bass_sampling and self.bass_anchors:
                row, anchor = random.choices(self.bass_anchors, cum_weights=self.bass_cumulative, k=1)[0]
            elif self.bass_sampling <= draw < self.bass_sampling + self.treble_sampling and self.treble_anchors:
                row, anchor = random.choices(self.treble_anchors, cum_weights=self.treble_cumulative, k=1)[0]
            elif self.bass_sampling + self.treble_sampling <= draw < self.bass_sampling + self.treble_sampling + self.middle_sampling and self.middle_anchors:
                row, anchor = random.choices(self.middle_anchors, cum_weights=self.middle_cumulative, k=1)[0]
        duration = float(row["duration"])
        latest_start = max(0.0, duration - self.seconds)
        slot = index % self.windows_per_file
        if self.random_windows:
            if self.window_sampling is not None:
                start = self.window_start(index)
            elif anchor is None:
                start = random.uniform(0, latest_start)
            else:
                # Include the full note when it fits, with context on both sides.
                earliest = max(0.0, min(anchor.end, anchor.start + self.seconds - 0.2) - self.seconds + 0.1)
                latest = min(latest_start, max(0.0, anchor.start - 0.1))
                start = random.uniform(min(earliest, latest), latest)
        else:
            start = latest_start * (slot + 0.5) / self.windows_per_file
        wave_data = read_wav_window(self.root / row["audio_filename"], start, self.seconds)
        gain_metadata = None
        if self.augment:
            streams = {}
            if self.window_sampling is not None:
                seed_options = (self.sampling_seed, self.epoch, row["audio_filename"], slot)
                streams = {"rng": random.Random(stream_seed(*seed_options, "augmentation")),
                           "np_rng": np.random.default_rng(stream_seed(*seed_options, "noise")),
                           "gain_rng": random.Random(stream_seed(*seed_options, "gain"))}
            if self.augmentation_policy is None:
                wave_data = augment_audio(wave_data, **streams)
            else:
                wave_data, gain_metadata = augment_audio(wave_data, policy=self.augmentation_policy,
                                                        return_metadata=True, **streams)
        midi_name = row["midi_filename"]
        notes, pedals = self._target_performance(midi_name)
        n_frames = len(wave_data) // self.hop_length + 1
        event_frames = duration_frames(40, self.hop_length)
        frame_times = start + np.arange(n_frames) * self.hop_length / SAMPLE_RATE
        labels = np.zeros((n_frames, N_NOTES), dtype=np.float32)
        targets = {key: np.zeros_like(labels) for key in ("onset", "offset", "velocity")}
        reference = []
        for note in notes:
            if note.end < start or note.start > start + self.seconds:
                continue
            if LOW_NOTE <= note.pitch < LOW_NOTE + N_NOTES:
                labels[:, note.pitch - LOW_NOTE] = np.maximum(
                    labels[:, note.pitch - LOW_NOTE],
                    (frame_times >= note.start) & (frame_times < note.end),
                )
                column = note.pitch - LOW_NOTE
                if self.event_target_mode == LEGACY_EVENT_TARGET_MODE:
                    for key, time in (("onset", note.start), ("offset", note.end)):
                        if start <= time < start + self.seconds:
                            first = min(n_frames - 1, round((time - start) * SAMPLE_RATE / self.hop_length))
                            targets[key][first:first + event_frames, column] = 1
                            if key == "onset":
                                targets["velocity"][first:first + event_frames, column] = note.velocity / 127
                reference.append({"pitch": note.pitch, "start": note.start - start,
                                  "end": note.end - start})
        if self.event_target_mode == TRIANGULAR_EVENT_TARGET_MODE:
            targets = build_note_event_targets(frame_times, notes,
                event_target_mode=self.event_target_mode,
                event_target_half_width=self.event_target_half_width)
        if not self.multi_target:
            return wave_data, labels
        targets["frame"] = labels
        targets["pedal"] = np.zeros((n_frames, 1), np.float32)
        if self.pedal_events:
            targets["pedal_onset"] = np.zeros((n_frames, 1), np.float32)
            targets["pedal_offset"] = np.zeros((n_frames, 1), np.float32)
        for pedal in pedals:
            targets["pedal"][:, 0] = np.maximum(targets["pedal"][:, 0],
                (frame_times >= pedal.start) & (frame_times < pedal.end))
            if self.pedal_events and self.pedal_event_target_mode == LEGACY_EVENT_TARGET_MODE:
                for key, time in (("pedal_onset", pedal.start), ("pedal_offset", pedal.end)):
                    if start <= time < start + self.seconds:
                        first = min(n_frames - 1, round((time - start) * SAMPLE_RATE / self.hop_length))
                        targets[key][first:first + event_frames, 0] = 1
        if self.pedal_events and self.pedal_event_target_mode == TRIANGULAR_EVENT_TARGET_MODE:
            targets.update(build_pedal_event_targets(frame_times, pedals,
                event_target_mode=self.pedal_event_target_mode,
                event_target_half_width=self.event_target_half_width))
        targets["reference_notes"] = reference
        if gain_metadata is not None:
            targets["augmentation"] = gain_metadata
        if self.include_reference_pedals:
            targets["reference_pedals"] = [{"start": pedal.start - start, "end": pedal.end - start}
                                            for pedal in pedals if pedal.end >= start and pedal.start <= start + self.seconds]
        return wave_data, targets


def collate_windows(batch):
    """Stack targets while retaining variable-length reference note lists."""
    waves, targets = zip(*batch)
    return default_collate(waves), {
        key: [target[key] for target in targets] if key in ("reference_notes", "reference_pedals")
        else default_collate([target[key] for target in targets]) for key in targets[0]}


def augment_audio(audio: np.ndarray, *, policy: dict | None = None,
                  return_metadata: bool = False, rng=None, np_rng=None,
                  gain_rng=None) -> np.ndarray | tuple[np.ndarray, dict | None]:
    """Small gain, noise and delayed room reflections; pitch and timing stay fixed."""
    if policy is not None:
        from .augmentation import GAIN_POLICY, gain_range
        if policy.get("algorithm") != GAIN_POLICY or policy.get("peak_ceiling") != .98:
            raise ValueError("Unsupported augmentation policy.")
        minimum, maximum = gain_range(policy["gain_db"])
        if not np.isfinite(audio).all():
            raise ValueError("Training audio must contain finite samples.")
    rng = random if rng is None else rng
    np_rng = np.random if np_rng is None else np_rng
    gain_rng = rng if gain_rng is None else gain_rng
    output = audio.copy()
    if rng.random() < 0.4:
        delay = rng.randint(round(0.015 * SAMPLE_RATE), round(0.060 * SAMPLE_RATE))
        for multiple, decay in ((1, 0.10), (2, 0.05)):
            shift = delay * multiple
            if shift < len(output):
                output[shift:] += decay * audio[:-shift]
    rms = float(np.sqrt(np.mean(output ** 2)))
    if rms > 1e-6 and rng.random() < 0.5:
        noise = np_rng.normal(0, rms * 10 ** (-rng.uniform(25, 40) / 20), len(output))
        output += noise.astype(np.float32)
    if policy is None:
        output *= 10 ** (gain_rng.uniform(-6, 3) / 20)
        result = np.clip(output, -1, 1).astype(np.float32)
        return (result, None) if return_metadata else result
    requested_db = gain_rng.uniform(minimum, maximum)
    requested = 10 ** (requested_db / 20)
    peak = float(np.max(np.abs(output))) if len(output) else 0.
    applied = min(requested, .98 / peak) if peak else requested
    output = (output * applied).astype(np.float32)
    metadata = {"requested_db": requested_db, "applied_db": 20 * math.log10(applied)}
    return (output, metadata) if return_metadata else output
