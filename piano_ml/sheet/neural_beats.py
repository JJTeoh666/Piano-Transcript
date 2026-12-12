"""Optional neural beat and downbeat tracking from the recording, with Beat This!

Beat This! (Foscarin, Schlüter, Widmer, ISMIR 2024; github.com/CPJKU/beat_this, MIT) is a
convolution + transformer model that predicts beats *and downbeats* from audio. It is
an optional extra: install it with

    pip install https://github.com/CPJKU/beat_this/archive/main.zip einops soxr rotary-embedding-torch soundfile

and the checkpoint (``final0`` about 77 MB, ``small0`` about 8 MB) downloads into the
PyTorch hub cache on first use. Without it the NumPy analyzer in ``analyze.py`` is used.

The model's beats are used as the notated beats and its downbeats as bar lines: on 267
human-annotated MAESTRO performances (ASAP, ``benchmarks/sheet_analysis/asap.py``) its
pulse matched the score's in 93% of pieces, against 29% for the onset analyzer, which
often doubles slow pieces. The notes decide only simple vs compound notation, the bar
re-sync of ``analyze.realign_bars`` keeps every bar the same length with the model's
downbeats as its strongest evidence, and key detection and the first-bar-line rule are
shared with ``analyze.py``.
"""

from __future__ import annotations

import importlib.util
import threading
from pathlib import Path

import numpy as np

from . import analyze
from .analyze import Suggestion

DEFAULT_CHECKPOINT = "final0"
_models: dict[tuple[str, str], object] = {}
_lock = threading.Lock()


def available() -> bool:
    """True when the ``beat_this`` package (and PyTorch) can be imported."""
    return importlib.util.find_spec("beat_this") is not None and importlib.util.find_spec("torch") is not None


def _device(device: str | None) -> str:
    if device:
        return device
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def _tracker(checkpoint: str, device: str):
    from beat_this.inference import Audio2Beats
    key = (checkpoint, device)
    with _lock:
        if key not in _models:
            _models[key] = Audio2Beats(checkpoint_path=checkpoint, device=device)
        return _models[key]


def _load_audio(audio) -> tuple[np.ndarray, int]:
    if isinstance(audio, tuple):
        signal, rate = audio
        return np.asarray(signal, dtype=np.float32), int(rate)
    import soundfile
    signal, rate = soundfile.read(str(audio), dtype="float32", always_2d=False)
    return signal, int(rate)


def track(audio, checkpoint: str = DEFAULT_CHECKPOINT, device: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(beat times, downbeat times) in seconds from a file path or (signal, sample rate)."""
    signal, rate = _load_audio(audio)
    if signal.ndim == 2:
        signal = signal.mean(axis=1)
    beats, downbeats = _tracker(checkpoint, _device(device))(signal, rate)
    return np.asarray(beats, dtype=float), np.asarray(downbeats, dtype=float)


def beats_per_bar(beats: np.ndarray, downbeats: np.ndarray) -> int:
    """Most common number of beats between consecutive downbeats (2, 3 or 4)."""
    counts = [count for count in _bar_counts(beats, downbeats) if 2 <= count <= 4]
    if not counts:
        return 4
    values, frequency = np.unique(counts, return_counts=True)
    return int(values[np.argmax(frequency)])


def _bar_counts(beats: np.ndarray, downbeats: np.ndarray) -> list[int]:
    return [int(np.sum((beats >= a - 0.03) & (beats < b - 0.03))) for a, b in zip(downbeats[:-1], downbeats[1:])]


def single_beat_bars(beats: np.ndarray, downbeats: np.ndarray) -> bool:
    """True when most of the model's bars hold one beat (a downbeat on every beat)."""
    counts = _bar_counts(beats, downbeats)
    return bool(counts) and float(np.mean(np.asarray(counts) == 1)) > 0.5


def choose_downbeats(beats: np.ndarray, downbeats: np.ndarray, per_bar: int,
                     reference: list[float]) -> np.ndarray:
    """Model downbeats thinned to bars of ``per_bar`` beats when its bars are shorter.

    If the model's bars hold a fraction of ``per_bar`` (2 beats in a 4/4 piece), every
    2nd (or 3rd...) downbeat is kept, using the subset closest to the analyzer's downbeats.
    """
    counts = _bar_counts(beats, downbeats)
    if not counts:
        return downbeats
    typical = int(np.median(counts))
    if typical <= 0 or typical >= per_bar or per_bar % typical:
        return downbeats
    step = per_bar // typical
    if not len(reference):
        return downbeats[::step]
    reference = np.asarray(reference)
    best = min(range(step), key=lambda j: float(np.mean([np.min(np.abs(reference - d)) for d in downbeats[j::step]])))
    return downbeats[best::step]


# Beat This! beats trail the transcribed note starts by about 15 ms on rendered synthetic
# pieces (median +14.7 ms on 1,483 beats) and 6 ms on real MAESTRO recordings (38,681 ASAP
# beats); 15 or 6 ms made no measurable difference on ASAP.
AUDIO_LATENCY = 0.015
# On mechanical rendered audio the model often pulses at half the notated beat (a
# triplet-eighth piece at 100 BPM tracked at 50). Slow beats crowded with notes are split
# in two: on 267 real ASAP performances this changed the right pulse 95.5% -> 94.4%, on
# 60 synthetic triplet pieces 32% -> 65%.
SPLIT_BELOW_BPM = 55.0
SPLIT_MIN_ONSETS = 5
# Weight of a model downbeat in the bar re-sync, next to the onset accents (about 0..2).
# 3 gave downbeat F 0.80 on ASAP, 10-100 gave 0.83.
DOWNBEAT_WEIGHT = 10.0


def split_slow_beats(beats: np.ndarray, onset_times: np.ndarray) -> np.ndarray:
    """Beats with midpoints added when they are slow and hold many note starts each."""
    if len(beats) < 3:
        return beats
    bpm = 60.0 / float(np.median(np.diff(beats)))
    per_beat = float(np.median(np.histogram(onset_times, beats)[0]))
    if bpm >= SPLIT_BELOW_BPM or per_beat < SPLIT_MIN_ONSETS:
        return beats
    return np.sort(np.concatenate([beats, (beats[:-1] + beats[1:]) / 2]))


def suggest_from_audio(result: dict, audio, time_signature: tuple[int, int] | None = None,
                       checkpoint: str = DEFAULT_CHECKPOINT, device: str | None = None,
                       tracked: tuple[np.ndarray, np.ndarray] | None = None,
                       constraint_weight: float = analyze.DEFAULT_CONSTRAINT_WEIGHT) -> Suggestion:
    """Like ``analyze.suggest`` but with the beats and bar lines of Beat This!.

    Beats per bar come from the model's bars (from the onset analyzer's bar length when
    the model marks every beat as a downbeat); off-beat notes on thirds of the beat make
    the meter compound (6/8, 9/8, 12/8). ``time_signature`` fixes the meter. ``tracked``
    may pass precomputed (beats, downbeats) instead of running the model. Too few model
    beats or downbeats return the onset analyzer's suggestion.
    """
    notes = result.get("notes", [])
    if len(analyze._onsets(notes).times) < 4:
        return analyze.suggest(result, time_signature, constraint_weight=constraint_weight)
    beats, downbeats = tracked if tracked is not None else track(audio, checkpoint, device)
    return suggest_from_beats(result, np.asarray(beats, dtype=float) - AUDIO_LATENCY,
                              np.asarray(downbeats, dtype=float) - AUDIO_LATENCY, time_signature,
                              constraint_weight=constraint_weight)


def suggest_from_beats(result: dict, beats, downbeats, time_signature: tuple[int, int] | None = None,
                       keys: list | None = None, split_slow: bool = True,
                       hands: tuple[tuple[float, int, int], ...] = (),
                       key_changes: tuple[tuple[float, int], ...] = (),
                       prefer_four_four: bool = False,
                       constraint_weight: float = analyze.DEFAULT_CONSTRAINT_WEIGHT) -> Suggestion:
    """Staff suggestion from a tracker's beats and downbeats (seconds, on the note clock).

    Shared by Beat This! (audio) and PM2S (notes). ``keys`` replaces the onset analyzer's
    key guesses; ``split_slow`` splits slow crowded beats (see ``split_slow_beats``).
    """
    notes = result.get("notes", [])
    onsets = analyze._onsets(notes)
    if len(onsets.times) < 4:
        return analyze.suggest(result, time_signature, constraint_weight=constraint_weight)
    beats = np.unique(np.asarray(beats, dtype=float))
    downbeats = np.unique(np.asarray(downbeats, dtype=float))
    if len(beats) < 8 or len(downbeats) < 2:
        return analyze.suggest(result, time_signature, constraint_weight=constraint_weight)

    ref_box: list[Suggestion | None] = [None]

    def get_reference() -> Suggestion:
        if ref_box[0] is None:
            ref_box[0] = analyze.suggest(result, time_signature, constraint_weight=constraint_weight)
        return ref_box[0]

    keys = keys or analyze.detect_keys(notes, result.get("pedals"))
    if time_signature is not None:
        numerator, denominator = time_signature
        compound = denominator == 8 and numerator % 3 == 0
        per_bar = numerator // 3 if compound else max(1, numerator * 4 // denominator)
        signature = tuple(time_signature)
    else:
        if split_slow:
            beats = split_slow_beats(beats, onsets.times)
        per_bar = beats_per_bar(beats, downbeats)
        if single_beat_bars(beats, downbeats):
            # The model heard the bar but not its beats: bars as long as the analyzer's.
            reference = get_reference()
            bar = float(np.median(np.diff(reference.downbeat_times))) if len(reference.downbeat_times) > 2 else 0.0
            period = float(np.median(np.diff(beats)))
            per_bar = int(np.clip(round(bar / period), 2, 4)) if bar > 0 else 2
        compound = analyze.subdivision(onsets, beats) > analyze.COMPOUND_SHARE
        if prefer_four_four and not compound and per_bar == 2:
            per_bar = 4
        signature = (per_bar * 3, 8) if compound else (per_bar, 4)
    counts = _bar_counts(beats, downbeats)
    typical = int(np.median(counts)) if counts else 0
    if typical > 0 and typical < per_bar and per_bar % typical == 0:
        if prefer_four_four and per_bar == 4 and typical == 2 and len(downbeats) >= 2:
            # Choose the stronger half-bar subset (beat 1 vs beat 3) using beat accents,
            # with a mild preference for the opening downbeat when accents are close.
            acc = analyze.beat_accents(onsets, beats, notes)
            if len(acc):
                indices = [int(np.argmin(np.abs(beats[:-1] - d))) for d in downbeats]
                step = per_bar // typical
                best = max(range(step), key=lambda j: (
                    float(np.mean([acc[i] for i in indices[j::step]])) + (0.15 if j == 0 else 0.0)
                ))
                downbeats = downbeats[best::step]
            else:
                downbeats = choose_downbeats(beats, downbeats, per_bar, get_reference().downbeat_times)
        else:
            downbeats = choose_downbeats(beats, downbeats, per_bar, get_reference().downbeat_times)
    beats = analyze._extend(beats, float(onsets.times[0]) - 0.02, float(onsets.times[-1]) + 0.02)
    on_downbeat = np.min(np.abs(beats[:, None] - downbeats[None, :]), axis=1) < 0.07
    meter_conf = ref_box[0].meter_confidence if ref_box[0] is not None else 0.0
    suggestion = analyze.finish_suggestion(onsets, notes, beats, keys, signature,
                                           meter_conf, extra_accents=DOWNBEAT_WEIGHT * on_downbeat,
                                           constraint_weight=constraint_weight)
    suggestion.hands = hands
    suggestion.key_changes = key_changes
    return suggestion


def audio_path(result: dict) -> Path | None:
    """The recording a result was transcribed from, if it is still on disk."""
    audio = result.get("audio")
    if not audio:
        return None
    path = Path(audio)
    return path if path.is_file() else None
