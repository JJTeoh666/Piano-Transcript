"""Optional, recording-wide upward gain for inference, never for training."""

import math
import threading
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import convolve1d, maximum_filter1d

from .data import read_wav_window
from .timing import SAMPLE_RATE


CONTROL_HOP = 160
RMS_HALF_WINDOW = SAMPLE_RATE // 4
SMOOTHING_POINTS = 25
TARGET_DBFS = -24.0
MAX_GAIN_DB = 12.0
NOISE_FLOOR_DBFS = -60.0
NOISE_FULL_DBFS = -50.0
PEAK_CEILING = 0.98
PROFILE_VERSION = "quiet_gain_v1"


def _cancelled(cancel):
    if cancel is not None and cancel.is_set():
        raise InterruptedError("Analysis cancelled.")


@dataclass(frozen=True)
class QuietGainProfile:
    source: Path
    source_size: int
    source_mtime_ns: int
    duration: float
    sample_count: int
    gains: np.ndarray

    def __post_init__(self):
        gains = np.array(self.gains, dtype=np.float32, copy=True)
        expected = math.ceil(self.sample_count / CONTROL_HOP) + 1
        if (self.sample_count < 1 or not math.isfinite(self.duration) or self.duration <= 0
                or gains.shape != (expected,) or not np.isfinite(gains).all()
                or np.any(gains < 1) or np.any(gains > 10 ** (MAX_GAIN_DB / 20) + 1e-6)):
            raise ValueError("Invalid quiet-section gain profile.")
        gains.setflags(write=False)
        object.__setattr__(self, "source", Path(self.source).resolve())
        object.__setattr__(self, "gains", gains)

    def check_source(self, audio, duration):
        path = Path(audio).resolve()
        stat = path.stat()
        if (path != self.source or stat.st_size != self.source_size
                or stat.st_mtime_ns != self.source_mtime_ns
                or abs(duration - self.duration) > 1e-9):
            raise ValueError("The normalization profile does not match this recording. Analyze it again.")

    def _at_samples(self, positions):
        positions = np.asarray(positions, dtype=np.float64)
        if not np.isfinite(positions).all():
            raise ValueError("Gain lookup requires finite recording times.")
        units = np.clip(positions / CONTROL_HOP, 0, len(self.gains) - 1)
        left = np.floor(units).astype(np.int64)
        right = np.minimum(left + 1, len(self.gains) - 1)
        result = self.gains[left] + (self.gains[right] - self.gains[left]) * (units - left)
        return np.where((positions >= 0) & (positions < self.sample_count), result, 1.)

    def gain_at(self, seconds):
        values = self._at_samples(np.asarray(seconds) * SAMPLE_RATE)
        return float(values) if values.ndim == 0 else values

    def apply(self, samples, start_seconds):
        positions = round(start_seconds * SAMPLE_RATE) + np.arange(len(samples))
        gains = self._at_samples(positions).astype(np.float32)
        return (samples * gains).astype(np.float32)

    def metadata(self, compensate_velocity=True):
        return normalization_metadata(self, compensate_velocity)


def build_quiet_gain_profile(audio, cancel: threading.Event | None = None, *, block_seconds=30.):
    """Stream audio statistics, retaining only a compact 100 Hz gain curve.

    Working audio buffers are bounded by block_seconds plus a resampling halo.
    RMS windows at the recording edges count real samples, excluding padding.
    """
    if not math.isfinite(block_seconds) or block_seconds < .01:
        raise ValueError("Normalization block size must be at least 10 ms.")
    _cancelled(cancel)
    path = Path(audio).resolve()
    stat = path.stat()
    with wave.open(str(path), "rb") as wav:
        if wav.getsampwidth() != 2 or wav.getcomptype() != "NONE":
            raise ValueError("Choose an uncompressed 16-bit PCM WAV recording.")
        source_frames, source_rate = wav.getnframes(), wav.getframerate()
    if source_frames <= 0:
        raise ValueError("Audio file is empty.")
    duration = source_frames / source_rate
    sample_count = (source_frames * SAMPLE_RATE + source_rate - 1) // source_rate
    control_count = math.ceil(sample_count / CONTROL_HOP) + 1
    rms, peaks = np.empty(control_count), np.empty(control_count)
    block_controls = max(1, round(block_seconds * SAMPLE_RATE / CONTROL_HOP))
    resample_halo = SAMPLE_RATE // 10
    # Anchor every resampling block to the same source/16 kHz phase. Otherwise
    # block sizes could change the fractional phase (e.g. at 22.05 kHz).
    phase_step = SAMPLE_RATE // math.gcd(source_rate, SAMPLE_RATE)
    for first in range(0, control_count, block_controls):
        _cancelled(cancel)
        last = min(control_count, first + block_controls)
        positions = np.arange(first, last, dtype=np.int64) * CONTROL_HOP
        start = max(0, int(positions[0]) - RMS_HALF_WINDOW - resample_halo)
        start = (start // phase_step) * phase_step
        stop = min(sample_count, int(positions[-1]) + RMS_HALF_WINDOW + 1 + resample_halo)
        # read_wav_window converts seconds with int(); avoid a one-sample loss
        # when a mathematically integral source position rounds down in float.
        start_seconds = math.nextafter(start / SAMPLE_RATE, math.inf)
        samples = read_wav_window(path, start_seconds, (stop - start) / SAMPLE_RATE)
        _cancelled(cancel)
        low = np.maximum(0, positions - RMS_HALF_WINDOW) - start
        high = np.minimum(sample_count, positions + RMS_HALF_WINDOW + 1) - start
        sums = np.concatenate(([0.], np.cumsum(np.square(samples, dtype=np.float64))))
        rms[first:last] = np.sqrt(np.maximum(0, sums[high] - sums[low]) / (high - low))
        # The last control knot can fall just beyond EOF; zero padding does not
        # change its neighborhood's peak, while RMS above excludes that padding.
        absolute = np.abs(samples)
        extra = max(0, int(positions[-1]) - start + 1 - len(absolute))
        if extra:
            absolute = np.pad(absolute, (0, extra))
        peak_window = maximum_filter1d(absolute, size=2 * RMS_HALF_WINDOW + 1,
                                       mode="constant", cval=0.)
        peaks[first:last] = peak_window[positions - start]
    _cancelled(cancel)
    rms_db = 20 * np.log10(np.maximum(rms, 1e-12))
    requested = np.clip(TARGET_DBFS - rms_db, 0., MAX_GAIN_DB)
    kernel = np.hanning(SMOOTHING_POINTS)
    kernel /= kernel.sum()
    smoothed = np.minimum(requested, convolve1d(requested, kernel, mode="nearest"))
    gate = np.clip((rms_db - NOISE_FLOOR_DBFS) / (NOISE_FULL_DBFS - NOISE_FLOOR_DBFS), 0., 1.)
    gate = gate * gate * (3 - 2 * gate)
    gains = 10 ** (smoothed * gate / 20)
    peak_limit = np.maximum(1., PEAK_CEILING / np.maximum(peaks, 1e-12))
    gains = np.minimum(gains, peak_limit)
    _cancelled(cancel)
    profile = QuietGainProfile(path, stat.st_size, stat.st_mtime_ns, duration, sample_count, gains)
    profile.check_source(path, duration)
    return profile


def normalization_metadata(profile=None, compensate_velocity=True):
    gains = profile.gains if profile is not None else np.ones(1, dtype=np.float32)
    return {"enabled": profile is not None, "algorithm": PROFILE_VERSION,
            "compensate_velocity": bool(compensate_velocity),
            "sample_rate": SAMPLE_RATE, "control_hop_samples": CONTROL_HOP,
            "rms_window_seconds": .5, "gain_smoothing_seconds": .25,
            "target_rms_dbfs": TARGET_DBFS, "max_gain_db": MAX_GAIN_DB,
            "noise_floor_dbfs": NOISE_FLOOR_DBFS, "noise_full_dbfs": NOISE_FULL_DBFS,
            "peak_ceiling": PEAK_CEILING, "min_applied_gain": float(gains.min()),
            "max_applied_gain": float(gains.max()),
            "boosted_control_fraction": float(np.mean(gains > 1.000001))}


def compensate_note_velocities(notes, profile, enabled=True, cancel=None):
    """Apply the experimental inverse gain once, after decoding MIDI velocity."""
    for index, note in enumerate(notes):
        if index % 256 == 0:
            _cancelled(cancel)
        if "velocity" not in note:
            continue
        gain = profile.gain_at(float(note["start"]))
        original = int(note.get("velocity_uncompensated", note["velocity"]))
        note["input_gain_ratio"] = gain
        note["velocity_uncompensated"] = original
        note["velocity"] = int(np.clip(round(original / gain), 1, 127)) if enabled else original
    _cancelled(cancel)
