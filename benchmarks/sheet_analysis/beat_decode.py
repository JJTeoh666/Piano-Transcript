"""Joint beat and downbeat decoding from frame-wise probabilities (a bar-pointer HMM).

Beat This! gives a beat and a downbeat probability per frame (50 fps). Its default
post-processing picks peaks, so a missed or doubled beat has to be patched afterwards.
This decoder instead finds the most likely sequence of beats and bars, one Viterbi pass
per meter (2, 3 or 4 beats per bar), in the state space of Böck, Krebs and Widmer's
DBN (ISMIR 2016; madmom ``DBNDownBeatTrackingProcessor``, which Beat This! uses with
``dbn=True``):

* a state is (beat in bar, beat interval in frames, frames since the beat);
* each frame moves one step along the beat; at the end of a beat the next beat starts
  with an interval close to the last one (``exp(-lambda * |new / old - 1|)``), so the
  tempo can drift but not jump;
* the first frames of a beat emit the beat (or downbeat) probability, the rest the
  probability of no beat.

Written in NumPy so no madmom build is needed. A benchmark experiment, not used by the
app: on ASAP it lost to peak picking (see ``frames.py``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FPS = 50
MIN_BPM = 30.0
MAX_BPM = 220.0
TRANSITION_LAMBDA = 100.0
OBSERVATION_LAMBDA = 16
NUM_TEMPI = 60


@dataclass
class Decoded:
    beats: np.ndarray       # seconds
    downbeats: np.ndarray   # seconds
    beats_per_bar: int
    log_probability: float


def intervals(fps: int = FPS, min_bpm: float = MIN_BPM, max_bpm: float = MAX_BPM,
              num_tempi: int | None = NUM_TEMPI) -> np.ndarray:
    """Beat intervals (frames), log-spaced between the fastest and slowest tempo."""
    shortest, longest = int(np.floor(60.0 * fps / max_bpm)), int(np.ceil(60.0 * fps / min_bpm))
    if num_tempi is None or num_tempi >= longest - shortest + 1:
        return np.arange(shortest, longest + 1)
    spaced = np.unique(np.round(np.exp(np.linspace(np.log(shortest), np.log(longest), num_tempi))).astype(int))
    return spaced


def transition_log(taus: np.ndarray, lam: float) -> np.ndarray:
    """log P(next interval | interval), rows normalised."""
    ratio = taus[None, :] / taus[:, None]
    prob = np.exp(-lam * np.abs(ratio - 1.0))
    prob /= prob.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore"):
        return np.log(prob)


def observations(beat_prob: np.ndarray, downbeat_prob: np.ndarray,
                 obs_lambda: int = OBSERVATION_LAMBDA) -> np.ndarray:
    """(frames, 3) log densities for 'no beat', 'beat (not downbeat)', 'downbeat' states."""
    eps = 1e-5
    down = np.clip(np.asarray(downbeat_prob, float), eps, 1 - eps)
    beat = np.clip(np.maximum(np.asarray(beat_prob, float) - down, eps / 2), eps / 2, 1 - eps)
    total = np.clip(beat + down, None, 1 - eps)
    none = (1.0 - total) / (obs_lambda - 1)
    return np.log(np.stack([none, beat, down], axis=1))


def _decode_meter(obs: np.ndarray, per_bar: int, taus: np.ndarray, log_trans: np.ndarray,
                  obs_lambda: int) -> tuple[np.ndarray, np.ndarray, float]:
    frames = len(obs)
    k = len(taus)
    sizes = np.tile(taus, per_bar)                       # block (b, k) has taus[k] positions
    offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    total = int(sizes.sum())
    block = np.repeat(np.arange(per_bar * k), sizes)
    phi = np.arange(total) - offsets[block]
    bar_pos = block // k
    start = offsets.reshape(per_bar, k)                  # phi == 0
    end = (offsets + sizes - 1).reshape(per_bar, k)      # phi == tau - 1
    moving = phi > 0
    previous = np.arange(total)[moving] - 1
    beat_region = phi < np.maximum(1, taus[block % k] // obs_lambda)
    state_class = np.where(beat_region, np.where(bar_pos == 0, 2, 1), 0)

    delta = np.full(total, -np.log(total)) + obs[0][state_class]
    pointers = np.zeros((frames, per_bar, k), dtype=np.int16)
    for t in range(1, frames):
        ends = delta[end]                                 # (per_bar, k)
        came_from = np.roll(ends, 1, axis=0)              # bar position b' continues from b' - 1
        candidates = came_from[:, :, None] + log_trans[None, :, :]
        best_prev = np.argmax(candidates, axis=1)         # (per_bar, k')
        new = np.empty(total)
        new[moving] = delta[previous]
        new[start.ravel()] = np.take_along_axis(candidates, best_prev[:, None, :], axis=1)[:, 0, :].ravel()
        pointers[t] = best_prev
        delta = new + obs[t][state_class]

    state = int(np.argmax(delta))
    log_prob = float(delta[state])
    beat_frames, downbeat_frames = [], []
    for t in range(frames - 1, -1, -1):
        if phi[state] == 0:
            b, j = divmod(int(block[state]), k)
            beat_frames.append(t)
            if b == 0:
                downbeat_frames.append(t)
            if t == 0:
                break
            j_prev = int(pointers[t][b, j])
            state = int(end[(b - 1) % per_bar, j_prev])
        else:
            state -= 1
    return np.array(beat_frames[::-1]), np.array(downbeat_frames[::-1]), log_prob


def decode(beat_prob: np.ndarray, downbeat_prob: np.ndarray, fps: int = FPS,
           meters: tuple[int, ...] = (2, 3, 4), min_bpm: float = MIN_BPM, max_bpm: float = MAX_BPM,
           transition_lambda: float = TRANSITION_LAMBDA, obs_lambda: int = OBSERVATION_LAMBDA,
           num_tempi: int | None = NUM_TEMPI) -> Decoded:
    """Most likely beats and downbeats (seconds) over the given meters."""
    obs = observations(beat_prob, downbeat_prob, obs_lambda)
    taus = intervals(fps, min_bpm, max_bpm, num_tempi)
    log_trans = transition_log(taus, transition_lambda)
    best: Decoded | None = None
    for per_bar in meters:
        beats, downbeats, log_prob = _decode_meter(obs, per_bar, taus, log_trans, obs_lambda)
        if best is None or log_prob > best.log_probability:
            best = Decoded(beats / fps, downbeats / fps, per_bar, log_prob)
    return best


def peaks(beat_prob: np.ndarray, downbeat_prob: np.ndarray, fps: int = FPS) -> tuple[np.ndarray, np.ndarray]:
    """Beat This!'s minimal post-processing: local maxima (7 frames) above 0.5, downbeats snapped to beats."""
    def pick(prob: np.ndarray) -> np.ndarray:
        prob = np.asarray(prob, float)
        padded = np.pad(prob, 3, constant_values=-1)
        window = np.lib.stride_tricks.sliding_window_view(padded, 7).max(axis=1)
        frames = np.flatnonzero((prob == window) & (prob > 0.5))
        if len(frames) < 2:
            return frames.astype(float)
        groups = np.split(frames, np.flatnonzero(np.diff(frames) > 1) + 1)
        return np.array([g.mean() for g in groups])
    beats = pick(beat_prob) / fps
    downbeats = pick(downbeat_prob) / fps
    if len(beats):
        downbeats = np.unique(beats[np.argmin(np.abs(beats[None, :] - downbeats[:, None]), axis=1)]) if len(downbeats) else downbeats
    return beats, downbeats
