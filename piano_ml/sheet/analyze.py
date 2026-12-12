"""Suggest key, tempo, beats, time signature and first downbeat from timed note detections.

Tempo and beats
    Onsets become a weighted impulse envelope (100 frames/s). A *local* autocorrelation
    tempogram (8 s windows) is summed over the piece, so tempo drift never cancels the
    evidence the way one global phase sum does, and the autocorrelation is non-negative,
    so steady 8ths/16ths/triplets reinforce the beat instead of cancelling it. The beat
    level is chosen with a log-Gaussian tempo prior, and a dynamic-programming beat
    tracker (Ellis 2007) follows a local tempo curve to place every beat.

Meter and downbeat
    Onsets between beats vote for duple or triple subdivision (simple vs compound).
    Each beat gets an accent from onset weight, bass, note length and harmonic change;
    the bar length (2, 3 or 4 beats) and phase with the clearest accent pattern give the
    time signature and the downbeats.

Key
    Pitch-class weights use pedal-extended durations, bass and the opening/closing
    sections, correlated with corpus key profiles. Confidence is a softmax over the 24
    correlations, so a close call between two keys shows as such.
"""

import math
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .spelling import fifths_for_tonic, key_name

# Corpus-derived key profiles (Temperley 2007, Kostka-Payne corpus) — trained on real tonal
# music, unlike the probe-tone Krumhansl-Kessler profiles which over-weight the dominant and
# blur minor keys with their relatives.
MAJOR_PROFILE = np.array([0.748, 0.060, 0.488, 0.082, 0.670, 0.460, 0.096, 0.715, 0.104, 0.366, 0.057, 0.400])
MINOR_PROFILE = np.array([0.712, 0.084, 0.474, 0.618, 0.049, 0.460, 0.105, 0.747, 0.404, 0.067, 0.133, 0.330])
# Krumhansl-Kessler (1982) probe-tone profiles, kept as a second opinion in the ensemble.
KK_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KK_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

FS = 100.0  # onset-envelope frames per second
TRIPLE_GROUPING_BIAS = 1.0
SIX_EIGHT_MARGIN = 0.25
KEY_TEMPERATURE = 0.08  # fitted on MAESTRO titles: top-key probability ≈ accuracy
KEY_BASS_WEIGHT = 1.3
KEY_OPENING_WEIGHT = 2.0
KEY_ENDING_WEIGHT = 2.5
KEY_PROFILE_MIX = 0.75  # corpus profile share; the rest is Krumhansl-Kessler


@dataclass
class KeyGuess:
    fifths: int
    mode: str
    score: float  # correlation with the key profile
    probability: float = 0.0  # softmax share among the 24 keys
    source: str = ""  # set when a model, not the key profiles, chose this key (e.g. "PM2S")

    @property
    def name(self) -> str:
        return key_name(self.fifths, self.mode)


@dataclass
class Suggestion:
    bpm: float  # quarter-note BPM (median of the tracked beats)
    offset_seconds: float  # first bar line, at or before the first note
    tempo_confidence: float  # how well onsets fit the 16th/triplet grid of the tracked beats
    keys: list[KeyGuess]
    time_signature: tuple[int, int] = (4, 4)
    beat_times: list[float] = field(default_factory=list)  # tracked beats (meter's beat unit)
    tempo_range: tuple[float, float] = (0.0, 0.0)  # 10th-90th percentile quarter BPM
    meter_confidence: float = 0.0
    hands: tuple[tuple[float, int, int], ...] = ()  # optional (start_s, pitch, hand: 0=RH, 1=LH)
    key_changes: tuple[tuple[float, int], ...] = ()  # optional (start_s, fifths) local key changes

    @property
    def key(self) -> KeyGuess:
        return self.keys[0]

    @property
    def compound(self) -> bool:
        return self.time_signature[1] == 8 and self.time_signature[0] % 3 == 0

    @property
    def downbeat_times(self) -> list[float]:
        if not self.beat_times:
            return []
        per_bar = self.time_signature[0] // 3 if self.compound else self.time_signature[0] * 4 // self.time_signature[1]
        start = int(np.argmin(np.abs(np.asarray(self.beat_times) - self.offset_seconds)))
        return list(self.beat_times[start % max(1, per_bar)::max(1, per_bar)])

    def summary(self) -> str:
        low, high = self.tempo_range
        drift = f", {low:.0f}–{high:.0f}" if high - low >= 6 else ""
        key = f"{self.key.name} ({self.key.source or f'{self.key.probability:.0%}'})"
        meter = f"{self.time_signature[0]}/{self.time_signature[1]}"
        return (f"Suggested: {self.bpm:g} BPM{drift} ({self.tempo_confidence:.0%} beat fit) · {meter} · "
                f"{key} · first downbeat {self.offset_seconds:.2f} s")


# ---------------------------------------------------------------- key

def _sustained_ends(notes: list[dict], pedals: list[dict] | None) -> list[float]:
    """Key-up times extended through the sustain pedal (until the same key is struck again)."""
    ends = [note["end"] for note in notes]
    if not pedals:
        return ends
    intervals = sorted((p["start"], p["end"]) for p in pedals if p["end"] > p["start"])
    merged: list[list[float]] = []
    for start, end in intervals:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    starts = [interval[0] for interval in merged]
    by_pitch: dict[int, list[float]] = defaultdict(list)
    for note in notes:
        by_pitch[note["pitch"]].append(note["start"])
    for values in by_pitch.values():
        values.sort()
    for index, note in enumerate(notes):
        end = note["end"]
        position = bisect_right(starts, end) - 1
        if position >= 0 and end < merged[position][1]:
            end = merged[position][1]
        following = by_pitch[note["pitch"]]
        after = bisect_right(following, note["start"])
        if after < len(following):
            end = min(end, following[after])
        ends[index] = max(note["end"], end)
    return ends


def pitch_class_weights(notes: list[dict], pedals: list[dict] | None = None) -> np.ndarray:
    histogram = np.zeros(12)
    if not notes:
        return histogram
    ends = _sustained_ends(notes, pedals)
    first = min(note["start"] for note in notes)
    last = max(note["start"] for note in notes)
    span = max(last - first, 1e-6)
    edge = min(30.0, 0.12 * span)
    order = sorted(range(len(notes)), key=lambda i: notes[i]["start"])
    lowest: dict[int, bool] = {}
    cluster: list[int] = []
    for index in order + [None]:
        if index is not None and cluster and notes[index]["start"] - notes[cluster[0]]["start"] < 0.05:
            cluster.append(index)
            continue
        if cluster:
            low = min(cluster, key=lambda i: notes[i]["pitch"])
            lowest[low] = True
        cluster = [index] if index is not None else []
    for index, note in enumerate(notes):
        duration = min(4.0, max(0.05, ends[index] - note["start"]))
        weight = duration ** 0.7 * (0.4 + note.get("velocity", 80) / 127)
        if lowest.get(index) and note["pitch"] < 60:
            weight *= KEY_BASS_WEIGHT  # bass notes anchor the harmony
        if note["start"] - first < edge:
            weight *= KEY_OPENING_WEIGHT  # openings state the home key (and its mode)
        elif last - note["start"] < edge:
            weight *= KEY_ENDING_WEIGHT  # endings cadence there, but may turn major (Picardy third)
        histogram[note["pitch"] % 12] += weight
    # The final bass note is usually the tonic.
    final = [i for i in order if last - notes[i]["start"] < 0.05]
    if final:
        bass = min(final, key=lambda i: notes[i]["pitch"])
        histogram[notes[bass]["pitch"] % 12] += 0.08 * histogram.sum()
    return histogram


def detect_keys(notes: list[dict], pedals: list[dict] | None = None, top: int = 3) -> list[KeyGuess]:
    histogram = pitch_class_weights(notes, pedals)
    if not histogram.any():
        return [KeyGuess(0, "major", 0.0, 1.0)]
    scores = []
    for mode, profile, second in (("major", MAJOR_PROFILE, KK_MAJOR), ("minor", MINOR_PROFILE, KK_MINOR)):
        for tonic in range(12):
            correlation = KEY_PROFILE_MIX * np.corrcoef(histogram, np.roll(profile, tonic))[0, 1] + \
                (1 - KEY_PROFILE_MIX) * np.corrcoef(histogram, np.roll(second, tonic))[0, 1]
            scores.append((float(correlation) if math.isfinite(correlation) else -1.0, tonic, mode))
    values = np.array([score for score, _tonic, _mode in scores])
    probabilities = np.exp((values - values.max()) / KEY_TEMPERATURE)
    probabilities /= probabilities.sum()
    guesses = [KeyGuess(fifths_for_tonic(tonic, mode), mode, score, float(probability))
               for (score, tonic, mode), probability in zip(scores, probabilities)]
    guesses.sort(key=lambda guess: -guess.score)
    return guesses[:top]


# ---------------------------------------------------------------- onsets

@dataclass
class Onsets:
    times: np.ndarray
    weights: np.ndarray
    lows: np.ndarray  # lowest pitch of each onset cluster
    lengths: np.ndarray  # longest note starting in the cluster (s)
    pitches: list[list[int]]


def _onsets(notes: list[dict]) -> Onsets:
    """Merge near-simultaneous note starts into weighted onset clusters (whole piece)."""
    events = sorted((note["start"], note.get("velocity", 80), note["pitch"], note["end"] - note["start"])
                    for note in notes)
    times, weights, lows, lengths, pitches = [], [], [], [], []
    loudness: list[float] = []
    for start, velocity, pitch, length in events:
        if times and start - times[-1] < 0.03:
            loudness[-1] += 0.3 + velocity / 127
            lows[-1] = min(lows[-1], pitch)
            lengths[-1] = max(lengths[-1], length)
            pitches[-1].append(pitch)
            continue
        times.append(start)
        loudness.append(0.3 + velocity / 127)
        lows.append(pitch)
        lengths.append(length)
        pitches.append([pitch])
    weights = [value ** 0.7 for value in loudness]  # chords count more, but not linearly
    return Onsets(np.array(times, dtype=float), np.array(weights, dtype=float), np.array(lows, dtype=float),
                  np.array(lengths, dtype=float), pitches)


def _envelope(onsets: Onsets, frames: int) -> np.ndarray:
    envelope = np.zeros(frames)
    index = np.clip(np.round(onsets.times * FS).astype(int), 0, frames - 1)
    bass = 1 + 0.5 * np.clip((60 - onsets.lows) / 24, 0, 1)
    np.add.at(envelope, index, onsets.weights * bass)
    kernel = np.exp(-0.5 * (np.arange(-6, 7) / 2.0) ** 2)
    return np.convolve(envelope, kernel / kernel.sum(), mode="same")


# ---------------------------------------------------------------- tempo

MIN_LAG, MAX_LAG = int(FS * 60 / 240), int(FS * 60 / 35)
WINDOW, HOP = int(8 * FS), int(2 * FS)


def _acf(segment: np.ndarray) -> np.ndarray:
    size = 1 << int(math.ceil(math.log2(2 * len(segment))))
    spectrum = np.fft.rfft(segment, size)
    acf = np.fft.irfft(spectrum * np.conj(spectrum), size)[:MAX_LAG * 4 + 2]
    return acf / acf[0] if acf[0] > 0 else acf


def _salience(acf: np.ndarray, lags: np.ndarray) -> np.ndarray:
    """Periodicity strength of each lag, with its 2nd-4th multiples (beat-level stability)."""
    total = np.zeros(len(lags))
    for multiple, weight in ((1, 1.0), (2, 0.5), (3, 0.33), (4, 0.25)):
        positions = lags * multiple
        valid = positions < len(acf) - 1
        total[valid] += weight * np.interp(positions[valid], np.arange(len(acf)), acf)
    return total


def tempogram(envelope: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(lags in frames, window centres in frames, salience[window, lag], mean ACF over windows)."""
    lags = np.arange(MIN_LAG, MAX_LAG + 1, 0.5)
    starts = list(range(0, max(1, len(envelope) - WINDOW + 1), HOP)) or [0]
    rows, centres, acfs = [], [], []
    taper = np.hanning(WINDOW + 2)[1:-1]
    for start in starts:
        segment = envelope[start:start + WINDOW]
        if segment.sum() <= 0:
            continue
        segment = segment * taper[:len(segment)]
        acf = _acf(segment)
        acf = np.pad(acf, (0, max(0, MAX_LAG * 4 + 2 - len(acf))))
        rows.append(_salience(acf, lags))
        acfs.append(acf)
        centres.append(start + len(segment) / 2)
    if not rows:
        return lags, np.zeros(0), np.zeros((0, len(lags))), np.zeros(MAX_LAG * 4 + 2)
    return lags, np.array(centres), np.array(rows), np.mean(acfs, axis=0)


def tatum(acf: np.ndarray) -> float | None:
    """Fastest regular pulse (frames): the shortest strong ACF peak between 90 and 450 ms."""
    lo, hi = int(0.09 * FS), int(0.45 * FS)
    region = acf[lo:int(1.5 * FS)]
    if not len(region) or region.max() <= 0:
        return None
    floor = 0.45 * region.max()
    for lag in range(lo + 1, hi):
        if acf[lag] >= floor and acf[lag] >= acf[lag - 1] and acf[lag] >= acf[lag + 1]:
            # Parabolic peak refinement.
            a, b, c = acf[lag - 1], acf[lag], acf[lag + 1]
            shift = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) else 0.0
            return lag + float(np.clip(shift, -0.5, 0.5))
    return None


def choose_beat_lag(lags: np.ndarray, totals: np.ndarray, acf: np.ndarray) -> float:
    """Beat period (frames): a whole number of tatums with the best periodicity under the tempo prior."""
    bpm = 60 * FS / lags
    score = totals * _tempo_prior(bpm)
    unit = tatum(acf)
    if unit is None:
        return float(lags[int(np.argmax(score))])
    best = None
    for multiple in range(1, 9):
        target = unit * multiple
        if not (MIN_LAG <= target <= MAX_LAG):
            continue
        window = np.abs(np.log2(lags / target)) < 0.05  # allow slight drift of the multiple
        if not window.any():
            continue
        index = np.flatnonzero(window)[int(np.argmax(score[window]))]
        # Duple groupings are the default; groups of three need clearly stronger evidence.
        value = score[index] * (1.0 if multiple in (1, 2, 4, 8) else TRIPLE_GROUPING_BIAS)
        if best is None or value > best[0]:
            best = (value, float(lags[index]))
    return best[1] if best else float(lags[int(np.argmax(score))])


# Centre of the beat-tempo preference. Lower centres (90-98) read fewer slow pieces at
# double tempo on the triplet set, but lost meter accuracy on the main synthetic set
# (meter family 94% -> 89%), so 105 stays.
TEMPO_PRIOR_CENTRE = 105.0


def _tempo_prior(bpm: np.ndarray, centre: float = TEMPO_PRIOR_CENTRE, octaves: float = 0.9) -> np.ndarray:
    return np.exp(-0.5 * (np.log2(bpm / centre) / octaves) ** 2)


# Local beat period allowed relative to the piece's main beat (lag ratio), and how
# strongly it prefers to stay near it (octaves). Was 0.8-1.25 / 0.12: a section 40%
# faster or slower then kept the old beat (synthetic tempo change: beat F1 0.61 -> 0.72,
# plain pieces 0.857 -> 0.850).
LOCAL_TEMPO_RANGE = (0.6, 1.7)
LOCAL_TEMPO_SIGMA = 0.45


def _local_period(lags, centres, grid, global_lag: float, frames: int) -> np.ndarray:
    """Per-frame beat period that follows tempo drift near the global choice."""
    if not len(centres):
        return np.full(frames, global_lag)
    near = (lags > global_lag * LOCAL_TEMPO_RANGE[0]) & (lags < global_lag * LOCAL_TEMPO_RANGE[1])
    local = []
    for row in grid:
        weights = row * np.exp(-0.5 * (np.log2(lags / global_lag) / LOCAL_TEMPO_SIGMA) ** 2)
        local.append(lags[near][int(np.argmax(weights[near]))] if near.any() else global_lag)
    local = np.array(local)
    if len(local) >= 3:  # median filter against single-window glitches
        padded = np.pad(local, 1, mode="edge")
        local = np.median(np.stack([padded[:-2], padded[1:-1], padded[2:]]), axis=0)
    return np.interp(np.arange(frames), centres, local)


# Beats averaged with this many neighbours on each side (0 = off). Smoothing helped
# synthetic triplets slightly (+1.4 points) but moved beats away from the notes on real
# MAESTRO playing (grid error 0.026 -> 0.034 beats), where beat-to-beat timing is real.
BEAT_SMOOTHING = 0


def smooth_beats(beats: np.ndarray, radius: int | None = None) -> np.ndarray:
    radius = BEAT_SMOOTHING if radius is None else radius
    if radius <= 0 or len(beats) < 2 * radius + 3:
        return beats
    smoothed = beats.astype(float).copy()
    for index in range(1, len(beats) - 1):
        reach = min(radius, index, len(beats) - 1 - index)
        smoothed[index] = beats[index - reach:index + reach + 1].mean()
    return smoothed


def track_beats(envelope: np.ndarray, period: np.ndarray, tightness: float = 60.0) -> np.ndarray:
    """Dynamic-programming beat tracker; returns beat frames."""
    frames = len(envelope)
    if frames < 3:
        return np.zeros(0, dtype=int)
    scale = envelope.std() or 1.0
    strength = envelope / scale
    score = strength.copy()
    back = np.full(frames, -1)
    for t in range(frames):
        p = period[t]
        lo, hi = int(t - round(1.35 * p)), int(t - round(0.7 * p))
        if hi < 0:
            continue
        lo = max(lo, 0)
        candidates = np.arange(lo, hi + 1)
        penalty = -tightness * np.log((t - candidates) / p) ** 2
        totals = score[lo:hi + 1] + penalty
        best = int(np.argmax(totals))
        if totals[best] > 0:
            score[t] = strength[t] + totals[best]
            back[t] = candidates[best]
    tail = int(round(period[-1]))
    end = frames - 1 - int(np.argmax(score[::-1][:max(1, tail)]))
    beats = [end]
    while back[beats[-1]] >= 0:
        beats.append(int(back[beats[-1]]))
    return np.array(beats[::-1])


def _extend(beats: np.ndarray, start: float, end: float) -> np.ndarray:
    """Extrapolate the beat list to cover [start, end] with the edge periods."""
    beats = list(beats)
    if len(beats) < 2:
        return np.array(beats)
    first = beats[1] - beats[0]
    while beats[0] > start:
        beats.insert(0, beats[0] - first)
    last = beats[-1] - beats[-2]
    while beats[-1] < end:
        beats.append(beats[-1] + last)
    return np.array(beats)


# ---------------------------------------------------------------- meter

def _positions(onsets: Onsets, beats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    index = np.searchsorted(beats, onsets.times, side="right") - 1
    valid = (index >= 0) & (index < len(beats) - 1)
    position = np.full(len(onsets.times), np.nan)
    position[valid] = (onsets.times[valid] - beats[index[valid]]) / (beats[index[valid] + 1] - beats[index[valid]])
    return index, position


# Off-beat notes that must sit on thirds of the beat before the meter is read as compound
# (6/8, 12/8). Below this, triplet passages are written as triplets in simple meter,
# which can also write the duple notes.
COMPOUND_SHARE = 0.75


def subdivision(onsets: Onsets, beats: np.ndarray) -> float:
    """Share of off-beat onsets that sit on a triplet (rather than duple) subdivision."""
    _index, position = _positions(onsets, beats)
    inside = (position > 0.12) & (position < 0.88)
    p = position[inside]
    w = onsets.weights[inside]
    if not len(p):
        return 0.0
    duple = np.min(np.abs(p[:, None] - np.array([0.25, 0.5, 0.75])[None, :]), axis=1)
    triple = np.min(np.abs(p[:, None] - np.array([1 / 3, 2 / 3])[None, :]), axis=1)
    clear = np.abs(duple - triple) > 0.03
    if not clear.any():
        return 0.0
    return float(w[clear & (triple < duple)].sum() / w[clear].sum())


def beat_accents(onsets: Onsets, beats: np.ndarray, notes: list[dict]) -> np.ndarray:
    """Per-beat downbeat evidence: onset weight, bass, note length and harmonic change."""
    count = len(beats) - 1
    if count < 2:
        return np.zeros(max(count, 0))
    index, position = _positions(onsets, beats)
    near = np.zeros(len(onsets.times), dtype=bool)
    target = index.copy()
    late = position > 0.88  # slightly early hits belong to the next beat
    target[late] += 1
    near[(position < 0.12) | late] = True
    near &= (target >= 0) & (target < count)
    weight, bass, length = np.zeros(count), np.zeros(count), np.zeros(count)
    period = np.diff(beats)
    for k in np.flatnonzero(near):
        b = target[k]
        weight[b] += onsets.weights[k]
        bass[b] = max(bass[b], np.clip((64 - onsets.lows[k]) / 28, 0, 1) * onsets.weights[k])
        length[b] = max(length[b], min(4.0, onsets.lengths[k] / period[b]))
    chroma = np.zeros((count, 12))
    note_index = np.searchsorted(beats, [note["start"] for note in notes], side="right") - 1
    for note, b in zip(notes, note_index):
        if 0 <= b < count:
            chroma[b, note["pitch"] % 12] += min(1.0, note["end"] - note["start"]) * (1.3 if note["pitch"] < 55 else 1)
    norms = np.linalg.norm(chroma, axis=1, keepdims=True)
    chroma = np.divide(chroma, norms, out=np.zeros_like(chroma), where=norms > 0)
    change = np.zeros(count)
    change[1:] = 1 - np.sum(chroma[1:] * chroma[:-1], axis=1)
    change[1:][norms[1:, 0] == 0] = 0

    def z(values):
        spread = values.std()
        return (values - values.mean()) / spread if spread > 0 else values * 0
    return z(weight) + 1.2 * z(bass) + 0.8 * z(length) + 1.0 * z(change)


def bar_pattern(accents: np.ndarray, per_bar: int) -> tuple[float, int]:
    """(contrast, phase) of the clearest every-``per_bar`` accent pattern."""
    if len(accents) < 2 * per_bar:
        return 0.0, 0
    best = (-math.inf, 0)
    for phase in range(per_bar):
        mask = np.arange(len(accents)) % per_bar == phase
        contrast = accents[mask].mean() - accents[~mask].mean()
        best = max(best, (float(contrast), phase))
    return best


# Bar re-synchronisation: a beat the tracker invented (typically inside a fermata or a
# long pause) or missed would otherwise shift every later bar line.
REALIGN_DELETE_COST = 6.0      # drop an extra beat
REALIGN_EMPTY_DELETE_COST = 3.0  # ... that has no note on it
REALIGN_INSERT_COST = 6.0      # add a missing beat in a gap 1.55x the local beat or longer

# Local tempo-range constraint: prevent sudden single-beat or single-bar tempo drops/spikes
# when the bar before and the bar after have similar tempo, without flattening gradual
# rubato or genuine section tempo changes.
TEMPO_NEIGHBOR_TOLERANCE = 1.25  # max(prev, next) / min(prev, next) for similar surrounding bars
TEMPO_MAX_BEAT_RATIO = 1.20      # allowed beat-period ratio relative to similar surrounding bars
DEFAULT_CONSTRAINT_WEIGHT = 1.0  # 0.0 = off, 1.0 = default (+-20%), 2.0 = strict (+-10%)


def constraint_params(weight: float = DEFAULT_CONSTRAINT_WEIGHT) -> dict[str, float | bool]:
    """Map a user-facing constraint weight (0 = off, 1 = default, 2+ = strict, up to 10+) to thresholds."""
    w = max(0.0, float(weight))
    if w <= 0.0:
        return {
            "enabled": False,
            "weight": 0.0,
            "max_ratio": 10.0,
            "neighbor_tol": 1.0,
            "empty_penalty": 0.0,
            "forbid_playing_delete": False,
            "playing_penalty": 0.0,
            "missed_beat_ratio": 10.0,
            "double_bar_ratio": 10.0,
            "dp_tightness": 30.0,
            "smooth_accel": 0.0,
            "smooth_period": 0.0,
        }
    max_ratio = max(1.01, min(1.80, 1.0 + (TEMPO_MAX_BEAT_RATIO - 1.0) / w))
    neighbor_tol = max(1.10, min(3.0, 1.0 + (TEMPO_NEIGHBOR_TOLERANCE - 1.0) * w))
    excess = max(0.0, w - 1.0)
    return {
        "enabled": True,
        "weight": w,
        "max_ratio": max_ratio,
        "neighbor_tol": neighbor_tol,
        "empty_penalty": 4.0 * w,
        "forbid_playing_delete": w >= 0.5,
        "playing_penalty": 0.0 if w >= 0.5 else 12.0 * w,
        "missed_beat_ratio": max(1.25, min(1.75, 1.50 - 0.10 * (w - 1.0))),
        "double_bar_ratio": max(1.35, min(1.90, 1.65 - 0.15 * (w - 1.0))),
        "dp_tightness": 60.0 * (0.5 + 0.5 * w),
        "smooth_accel": 4.0 * (excess ** 2),
        "smooth_period": 1.5 * (excess ** 2),
    }


def _regularize_tempo(beats: np.ndarray, smooth_accel: float, smooth_period: float) -> np.ndarray:
    """Anchor-preserving L2 beat/bar tempo smoothing for ``constraint_weight > 1``.

    Minimizes sum (b_hat - b)^2 + lam1 * sum (D2 b_hat)^2 + lam2 * sum (D1 b_hat - p_bar)^2,
    which pulls beat-to-beat and bar-to-bar tempo variations smoothly toward steady spacing
    without drifting away from the recording's timeline.
    """
    b = np.asarray(beats, dtype=float)
    n = len(b)
    if n < 4 or (smooth_accel <= 0.0 and smooth_period <= 0.0):
        return b
    p_bar = float(np.median(np.diff(b)))
    if p_bar <= 0:
        return b
    lam1 = float(smooth_accel)
    lam2 = float(smooth_period)
    rhs = b.copy()
    if lam2 > 0.0:
        rhs[0] -= lam2 * p_bar
        rhs[-1] += lam2 * p_bar

    # Upper-banded symmetric positive definite matrix A = I + lam1 * D2^T D2 + lam2 * D1^T D1.
    d0 = np.ones(n, dtype=float)
    d1 = np.zeros(n - 1, dtype=float)
    d2 = np.zeros(n - 2, dtype=float)
    if lam2 > 0.0:
        d0[0] += lam2
        d0[-1] += lam2
        if n > 2:
            d0[1:-1] += 2.0 * lam2
        d1 -= lam2
    if lam1 > 0.0:
        d0[0] += lam1
        d0[-1] += lam1
        d0[1] += 5.0 * lam1
        d0[-2] += 5.0 * lam1
        if n > 4:
            d0[2:-2] += 6.0 * lam1
        d1[0] -= 2.0 * lam1
        d1[-1] -= 2.0 * lam1
        if n > 3:
            d1[1:-1] -= 4.0 * lam1
        d2 += lam1

    try:
        from scipy.linalg import solveh_banded
        ab = np.zeros((3, n), dtype=float)
        ab[0, 2:] = d2
        ab[1, 1:] = d1
        ab[2, :] = d0
        solved = solveh_banded(ab, rhs, lower=False)
    except Exception:
        mat = np.diag(d0) + np.diag(d1, 1) + np.diag(d1, -1) + np.diag(d2, 2) + np.diag(d2, -2)
        solved = np.linalg.solve(mat, rhs)

    if np.all(np.diff(solved) > 1e-3):
        return solved
    return b


def _local_beat_periods(dt: np.ndarray, radius: int) -> tuple[np.ndarray, np.ndarray]:
    """Median beat period from the ``radius`` beats immediately before and after each interval."""
    count = len(dt)
    left = np.empty(count, dtype=float)
    right = np.empty(count, dtype=float)
    for index in range(count):
        before = dt[max(0, index - radius):index]
        after = dt[index + 1:min(count, index + 1 + radius)]
        left[index] = float(np.median(before)) if len(before) else (float(np.median(after)) if len(after) else float(dt[index]))
        right[index] = float(np.median(after)) if len(after) else left[index]
    return left, right


def constrain_beats(beats: np.ndarray, onset_times: np.ndarray, per_bar: int = 4,
                    downbeats: np.ndarray | None = None,
                    max_ratio: float = TEMPO_MAX_BEAT_RATIO,
                    neighbor_tol: float = TEMPO_NEIGHBOR_TOLERANCE,
                    missed_beat_ratio: float = 1.50) -> np.ndarray:
    """Keep beat intervals within a local tempo range when surrounding bars have similar tempo.

    Repairs three tracker artefacts without distorting genuine tempo changes (where the
    bars before and after disagree beyond ``neighbor_tol``):
      1. Spurious split beats (two short intervals summing near the local beat period).
      2. Asymmetric short+long jitter pairs summing near two local beats.
      3. Missed beats (a sudden tempo drop >= 1.6x the local beat period while notes play).
    When ``downbeats`` are supplied, edits avoid breaking bars that already hold a multiple
    of ``per_bar`` beats.
    """
    beats = np.asarray(beats, dtype=float)
    if len(beats) < 6:
        return beats
    radius = max(2, per_bar)
    db = np.asarray(downbeats, dtype=float) if downbeats is not None and len(downbeats) >= 2 else None

    def is_downbeat(t: float) -> bool:
        return db is not None and bool(np.min(np.abs(db - t)) < 0.05)

    def span_beats(start_t: float, end_t: float, current: np.ndarray) -> int | None:
        if db is None:
            return None
        pos = int(np.searchsorted(db, start_t + 0.05, side="right")) - 1
        if pos < 0 or pos + 1 >= len(db) or end_t > db[pos + 1] + 0.05:
            return None
        return int(np.sum((current >= db[pos] - 0.05) & (current < db[pos + 1] - 0.05)))

    # Pass 1: merge spurious split beats and recenter asymmetric short+long jitter pairs.
    # Never delete or shift a supplied model downbeat.
    for _ in range(2):
        dt = np.diff(beats)
        if len(dt) < 4:
            break
        left, right = _local_beat_periods(dt, radius)
        out = [float(beats[0])]
        index = 0
        changed = False
        while index < len(dt):
            if left[index] > 0 and right[index] > 0 and max(left[index], right[index]) / min(left[index], right[index]) <= neighbor_tol:
                ref = math.sqrt(left[index] * right[index])
                if index + 1 < len(dt) and not is_downbeat(beats[index + 1]):
                    pair = dt[index] + dt[index + 1]
                    if min(dt[index], dt[index + 1]) < ref / max_ratio and abs(pair / ref - 1.0) <= max_ratio - 1.0:
                        count = span_beats(beats[index], beats[index + 2], beats)
                        ok_merge = (db is None) or (count is not None and count % per_bar != 0 and count > per_bar)
                        if ok_merge:
                            out.append(float(beats[index + 2]))
                            index += 2
                            changed = True
                            continue
                    if ((dt[index] < ref / max_ratio and dt[index + 1] > ref * max_ratio) or
                            (dt[index] > ref * max_ratio and dt[index + 1] < ref / max_ratio)):
                        if 2.0 * ref / max_ratio <= pair <= 2.0 * ref * max_ratio:
                            out.append(float(0.5 * (beats[index] + beats[index + 2])))
                            out.append(float(beats[index + 2]))
                            index += 2
                            changed = True
                            continue
            out.append(float(beats[index + 1]))
            index += 1
        beats = np.array(out, dtype=float)
        if not changed:
            break

    # Pass 2: subdivide sudden single-beat tempo drops (missed beats) when surrounding bars agree.
    dt = np.diff(beats)
    if len(dt) >= 4:
        left, right = _local_beat_periods(dt, radius)
        out = [float(beats[0])]
        for index in range(len(dt)):
            start_t, end_t = float(beats[index]), float(beats[index + 1])
            gap = end_t - start_t
            if left[index] > 0 and right[index] > 0 and max(left[index], right[index]) / min(left[index], right[index]) <= neighbor_tol:
                ref = math.sqrt(left[index] * right[index])
                if gap >= missed_beat_ratio * ref:
                    lo_in, hi_in = start_t + 0.25 * ref, end_t - 0.25 * ref
                    pos = int(np.searchsorted(onset_times, lo_in))
                    has_onset = pos < len(onset_times) and onset_times[pos] < hi_in
                    steps = max(2, int(round(gap / ref)))
                    count = span_beats(start_t, end_t, beats)
                    if db is not None:
                        ok_bar = count is not None and ((count + steps - 1) % per_bar == 0)
                    else:
                        ok_bar = True
                    if (has_onset or abs(gap / (steps * ref) - 1.0) < 0.15) and ok_bar:
                        for step in range(1, steps):
                            out.append(start_t + gap * step / steps)
            out.append(end_t)
        beats = np.array(out, dtype=float)
    return beats


def _split_double_bars(beats: np.ndarray, phase: int, per_bar: int, onset_times: np.ndarray,
                       neighbor_tol: float = TEMPO_NEIGHBOR_TOLERANCE,
                       double_bar_ratio: float = 1.65) -> tuple[np.ndarray, int]:
    """Subdivide an isolated bar that is >= 1.65x its similar neighbours while notes play.

    Inserting whole bars preserves every surrounding bar line and downbeat phase.
    """
    beats = np.asarray(beats, dtype=float)
    if per_bar < 1 or len(beats) < 3 * per_bar + 1:
        return beats, phase
    start = phase % per_bar
    n_bars = (len(beats) - 1 - start) // per_bar
    if n_bars < 3:
        return beats, phase
    bounds = [float(beats[start + m * per_bar]) for m in range(n_bars + 1)]
    durs = np.diff(bounds)
    out = list(beats[:start])
    changed = False
    for m in range(n_bars):
        bar_beats = beats[start + m * per_bar:start + (m + 1) * per_bar + 1]
        a_t, b_t = float(bar_beats[0]), float(bar_beats[-1])
        dur = b_t - a_t
        if 0 < m < n_bars - 1:
            prev_d, next_d = float(durs[m - 1]), float(durs[m + 1])
            if prev_d > 0 and next_d > 0 and max(prev_d, next_d) / min(prev_d, next_d) <= neighbor_tol:
                ref = math.sqrt(prev_d * next_d)
                if dur >= double_bar_ratio * ref:
                    pos = int(np.searchsorted(onset_times, a_t + 0.15 * ref))
                    if pos < len(onset_times) and onset_times[pos] < b_t - 0.15 * ref:
                        bars = max(2, int(round(dur / ref)))
                        for step in range(bars * per_bar):
                            out.append(a_t + dur * step / (bars * per_bar))
                        changed = True
                        continue
        out.extend(bar_beats[:-1].tolist())
    if not changed:
        return beats, phase
    out.extend(beats[start + n_bars * per_bar:].tolist())
    return np.array(out, dtype=float), start


def _clamp_steady_bars(beats: np.ndarray, phase: int, per_bar: int,
                       max_ratio: float = TEMPO_MAX_BEAT_RATIO,
                       neighbor_tol: float = TEMPO_NEIGHBOR_TOLERANCE,
                       require_steady_cur: bool = True) -> np.ndarray:
    """Clamp stray interior beat drops/spikes inside steady bars without moving bar lines.

    When ``require_steady_cur`` is True (default ``weight <= 1``), applies only to bars
    whose own length is within ``max_ratio`` of their similar neighbours so rubato bars
    stay untouched. For stronger weights (``weight > 1``), clamps interior beats of any
    bar whose neighbours agree within ``neighbor_tol``.
    """
    beats = np.asarray(beats, dtype=float).copy()
    if per_bar < 2 or len(beats) < 3 * per_bar + 1:
        return beats
    start = phase % per_bar
    n_bars = (len(beats) - 1 - start) // per_bar
    if n_bars < 3:
        return beats
    durs = np.diff([float(beats[start + m * per_bar]) for m in range(n_bars + 1)])
    for m in range(1, n_bars - 1):
        prev_d, cur_d, next_d = float(durs[m - 1]), float(durs[m]), float(durs[m + 1])
        if prev_d <= 0 or next_d <= 0 or cur_d <= 0:
            continue
        if max(prev_d, next_d) / min(prev_d, next_d) > neighbor_tol:
            continue
        ref = math.sqrt(prev_d * next_d)
        if require_steady_cur and not (ref / max_ratio <= cur_d <= ref * max_ratio):
            continue
        i0, i1 = start + m * per_bar, start + (m + 1) * per_bar
        dts = np.diff(beats[i0:i1 + 1])
        p_bar = cur_d / per_bar
        lo_b, hi_b = p_bar / max_ratio, p_bar * max_ratio
        if np.any(dts < lo_b) or np.any(dts > hi_b):
            clamped = np.clip(dts, lo_b, hi_b)
            for _ in range(8):
                err = cur_d - float(clamped.sum())
                if abs(err) < 1e-9:
                    break
                free = (clamped < hi_b - 1e-9) if err > 0 else (clamped > lo_b + 1e-9)
                if not free.any():
                    break
                clamped[free] = np.clip(clamped[free] + err / int(free.sum()), lo_b, hi_b)
            beats[i0 + 1:i1] = beats[i0] + np.cumsum(clamped)[:-1]
    return beats


def realign_bars(beats: np.ndarray, accents: np.ndarray, per_bar: int, phase: int,
                 onset_times: np.ndarray,
                 constraint_weight: float = DEFAULT_CONSTRAINT_WEIGHT) -> tuple[np.ndarray, int]:
    """Beats with spurious ones removed and missing ones added so that bars stay aligned.

    A Viterbi pass follows each beat's position in the bar. Normally the position advances
    by one; dropping a beat or inserting one shifts later bar lines by a beat and costs
    REALIGN_*, so it happens only where downbeat accents clearly moved. Deleting a beat
    that carries a note onset is forbidden when the bars before and after have similar
    tempo and removing it would create a sudden tempo drop (> max_ratio), scaled by
    ``constraint_weight`` (0 disables the tempo constraint).
    Returns the new beat list and its phase (index of the first downbeat).
    """
    count = len(accents)
    if per_bar < 2 or count < 4 * per_bar:
        return beats, phase
    params = constraint_params(constraint_weight)
    max_ratio = float(params["max_ratio"])
    neighbor_tol = float(params["neighbor_tol"])
    empty_penalty = float(params["empty_penalty"])
    forbid_playing = bool(params["forbid_playing_delete"])
    playing_penalty = float(params["playing_penalty"])
    enabled = bool(params["enabled"])
    dt = np.diff(beats)
    left, right = _local_beat_periods(dt, max(2, per_bar))
    local_period = np.sqrt(np.maximum(left, 1e-3) * np.maximum(right, 1e-3))
    similar = (left > 0) & (right > 0) & (np.maximum(left, right) / np.minimum(left, right) <= neighbor_tol)
    period = float(np.median(dt))
    near = np.searchsorted(onset_times, beats[:count] - 0.12 * period)
    empty = [near[i] >= len(onset_times) or onset_times[near[i]] > beats[i] + 0.12 * period for i in range(count)]
    gaps = dt[:count]

    def emission(i, position):
        return -accents[i] if position == 0 else accents[i] / (per_bar - 1)

    infinite = math.inf
    # cost[position], back[i][position] = (previous position, op) with op 0 normal, 1 delete, 2 insert.
    cost = [emission(0, position) + (0 if position == (-phase) % per_bar else 0.5) for position in range(per_bar)]
    back = [[None] * per_bar]
    for i in range(1, count):
        new, pointer = [infinite] * per_bar, [None] * per_bar
        idx = min(i, len(local_period) - 1)
        lp = float(local_period[idx])
        merged = float(gaps[i - 1] + gaps[i]) if i < len(gaps) else 2.0 * lp
        # Deleting a playing beat when surrounding bars have similar tempo would create a
        # sudden tempo drop (merged > max_ratio * local_period).
        violates = enabled and bool(similar[idx]) and merged > max_ratio * lp
        can_delete = (not violates) or empty[i] or (not forbid_playing)
        del_cost = REALIGN_EMPTY_DELETE_COST if empty[i] else REALIGN_DELETE_COST
        if violates:
            slope = empty_penalty if empty[i] else playing_penalty
            del_cost += slope * (merged / lp - max_ratio)
        for previous in range(per_bar):
            if cost[previous] == infinite:
                continue
            options = [((previous + 1) % per_bar, emission(i, (previous + 1) % per_bar), 0)]
            if can_delete:
                options.append((previous, del_cost, 1))
            if gaps[i - 1] > 1.55 * lp:
                options.append(((previous + 2) % per_bar, REALIGN_INSERT_COST + emission(i, (previous + 2) % per_bar), 2))
            for position, extra, op in options:
                value = cost[previous] + extra
                if value < new[position]:
                    new[position], pointer[position] = value, (previous, op)
        cost = new
        back.append(pointer)
    position = int(np.argmin(cost))
    ops = [0] * count
    positions = [0] * count
    for i in range(count - 1, 0, -1):
        positions[i] = position
        position, ops[i] = back[i][position]
    positions[0] = position
    if not any(ops):
        return beats, phase
    out = [float(beats[0])]
    for i in range(1, len(beats)):
        op = ops[i] if i < count else 0
        if op == 1:
            continue
        if op == 2:
            out.append(float((out[-1] + beats[i]) / 2))
        out.append(float(beats[i]))
    return np.array(out), (-positions[0]) % per_bar


def _resample(beats: np.ndarray, factor: float, phase: int = 0) -> np.ndarray:
    """Merge (factor < 1) or subdivide (factor > 1) a beat list."""
    if factor >= 1:
        steps = int(round(factor))
        out = []
        for a, b in zip(beats[:-1], beats[1:]):
            out.extend(a + (b - a) * k / steps for k in range(steps))
        out.append(beats[-1])
        return np.array(out)
    step = int(round(1 / factor))
    return beats[phase::step]


def _six_eight_or_three_four(onsets: Onsets, beats: np.ndarray, notes: list[dict], compound: bool,
                             per_bar: int, phase: int) -> tuple[np.ndarray, bool, int]:
    """Six eighths per bar: 3/4 accents eighths 0/2/4, 6/8 accents eighths 0/3. Re-beat if needed."""
    if not ((not compound and per_bar == 3) or (compound and per_bar == 2)) or len(beats) < 12:
        return beats, compound, per_bar
    per_beat = 3 if compound else 2
    eighths = _resample(beats, per_beat)
    accents = beat_accents(onsets, eighths, notes)
    start = phase * per_beat
    position = (np.arange(len(accents)) - start) % 6
    mean = [float(accents[position == k].mean()) if (position == k).any() else 0.0 for k in range(6)]
    dotted = mean[3] - max(mean[2], mean[4])
    if not compound and dotted > SIX_EIGHT_MARGIN:
        return eighths[start % 3::3], True, 2
    if compound and -dotted > SIX_EIGHT_MARGIN:
        return eighths[start % 2::2], False, 3
    return beats, compound, per_bar


# ---------------------------------------------------------------- grid fit

def grid_error(times: np.ndarray, beats: np.ndarray) -> float:
    """Median distance (in beats) from onsets to the nearest 16th or 8th-triplet position."""
    if len(beats) < 2 or not len(times):
        return 0.125
    index = np.searchsorted(beats, times, side="right") - 1
    valid = (index >= 0) & (index < len(beats) - 1)
    if not valid.any():
        return 0.125
    position = (times[valid] - beats[index[valid]]) / np.diff(beats)[index[valid]]
    duple = np.abs(position * 4 - np.round(position * 4)) / 4
    triple = np.abs(position * 3 - np.round(position * 3)) / 3
    return float(np.median(np.minimum(duple, triple)))


RANDOM_GRID_ERROR = 0.042  # median for onsets at random positions


# ---------------------------------------------------------------- suggestion

def _constant(bpm: float, offset: float, times: np.ndarray, beat_seconds: float) -> list[float]:
    start = offset - beat_seconds * math.ceil(max(0.0, offset - (times[0] if len(times) else 0)) / beat_seconds + 1)
    end = (times[-1] if len(times) else 0) + 2 * beat_seconds
    return list(np.arange(start, end + 1e-9, beat_seconds))


def suggest(result: dict, time_signature: tuple[int, int] | None = None,
            constraint_weight: float = DEFAULT_CONSTRAINT_WEIGHT) -> Suggestion:
    """Suggest tempo, beats, meter, first downbeat and key.

    ``time_signature`` fixes the meter (the beats and downbeat are still tracked);
    ``None`` lets the meter be detected too. ``constraint_weight`` scales how tightly
    sudden single-beat / single-bar tempo jumps are constrained (0 = off, 1 = default,
    2 = strict).
    """
    notes = result.get("notes", [])
    keys = detect_keys(notes, result.get("pedals"))
    onsets = _onsets(notes)
    if len(onsets.times) < 4:
        signature = time_signature or (4, 4)
        return Suggestion(120.0, round(float(onsets.times[0]) if len(onsets.times) else 0.0, 3), 0.0, keys,
                          signature, [], (120.0, 120.0), 0.0)
    frames = int(math.ceil((onsets.times[-1] + 2.0) * FS))
    envelope = _envelope(onsets, frames)
    lags, centres, grid, mean_acf = tempogram(envelope)
    totals = grid.sum(axis=0) if len(grid) else np.ones(len(lags))
    global_lag = choose_beat_lag(lags, totals, mean_acf)
    period = _local_period(lags, centres, grid, global_lag, frames)
    params = constraint_params(constraint_weight)
    beats = track_beats(envelope, period, tightness=float(params["dp_tightness"])) / FS
    if len(beats) < 4:
        beat_seconds = global_lag / FS
        beats = np.arange(onsets.times[0], onsets.times[-1] + beat_seconds, beat_seconds)
    beats = _extend(beats, float(onsets.times[0]) - 0.02, float(onsets.times[-1]) + 0.02)
    beats = smooth_beats(beats)

    # Beat level and meter.
    def beat_bpm(values):
        return 60.0 / float(np.median(np.diff(values)))

    triple = subdivision(onsets, beats)
    if time_signature is not None:
        numerator, denominator = time_signature
        compound = denominator == 8 and numerator % 3 == 0
        per_bar = numerator // 3 if compound else max(1, numerator * 4 // denominator)
        # Match the tracked pulse to the requested beat unit.
        target = (60.0, 120.0) if compound else (50.0, 190.0)
        while beat_bpm(beats) > target[1] * 1.15 and len(beats) > 8:
            beats = _resample(beats, 1 / 3 if compound and triple < 0.5 else 0.5,
                              bar_pattern(beat_accents(onsets, beats, notes), 3 if compound else 2)[1])
        while beat_bpm(beats) < target[0] * 0.85:
            beats = _resample(beats, 2)
        meter_confidence = 0.0
    else:
        compound = triple > COMPOUND_SHARE
        if not compound and beat_bpm(beats) > 200:
            beats = _resample(beats, 0.5, bar_pattern(beat_accents(onsets, beats, notes), 2)[1])
        if beat_bpm(beats) < 42:
            beats = _resample(beats, 2)
        accents = beat_accents(onsets, beats, notes)
        patterns = {m: bar_pattern(accents, m) for m in (2, 3, 4)}
        if not compound and patterns[3][0] > 1.15 * max(patterns[2][0], patterns[4][0]) and beat_bpm(beats) > 165:
            # Fast groups of three are eighths of a compound meter: merge to dotted-quarter beats.
            beats = _resample(beats, 1 / 3, patterns[3][1])
            compound = True
            accents = beat_accents(onsets, beats, notes)
            patterns = {m: bar_pattern(accents, m) for m in (2, 3, 4)}
        if patterns[3][0] > 1.1 * max(patterns[2][0], patterns[4][0]):
            per_bar = 3
        elif patterns[4][0] >= 0.7 * patterns[2][0]:
            per_bar = 4
        else:
            per_bar = 2
        beats, compound, per_bar = _six_eight_or_three_four(onsets, beats, notes, compound, per_bar,
                                                             patterns[per_bar][1])
        if compound:
            numerator, denominator = per_bar * 3, 8
        else:
            numerator, denominator = per_bar, 4
        ranked = sorted((value for value, _phase in patterns.values()), reverse=True)
        meter_confidence = float(np.clip((ranked[0] - ranked[1]) / max(abs(ranked[0]), 1e-6), 0, 1))
    return finish_suggestion(onsets, notes, beats, keys, (numerator, denominator), meter_confidence,
                             constraint_weight=constraint_weight)


def finish_suggestion(onsets: Onsets, notes: list[dict], beats: np.ndarray, keys: list[KeyGuess],
                      time_signature: tuple[int, int], meter_confidence: float,
                      extra_accents: np.ndarray | None = None, phase: int | None = None,
                      constraint_weight: float = DEFAULT_CONSTRAINT_WEIGHT) -> Suggestion:
    """Bar phase, bar re-sync, first bar line and tempo for a beat list at the meter's beat level.

    ``extra_accents`` (one value per beat interval) adds outside downbeat evidence, such
    as a neural model's downbeat predictions; ``phase`` (index of a downbeat in
    ``beats``) skips the bar-phase search and re-sync when the bars are already known.
    ``constraint_weight`` controls tempo-range constraint strength (0 = off, 1 = default).
    """
    numerator, denominator = time_signature
    compound = denominator == 8 and numerator % 3 == 0
    per_bar = numerator // 3 if compound else max(1, numerator * 4 // denominator)
    params = constraint_params(constraint_weight)
    enabled = bool(params["enabled"])
    if phase is None and enabled:
        raw_beats = np.asarray(beats, dtype=float)
        extra = np.asarray(extra_accents, dtype=float) if extra_accents is not None else None
        model_downbeats = raw_beats[:len(extra)][extra > 0] if extra is not None and len(extra) else None
        beats = constrain_beats(
            raw_beats, onsets.times, per_bar=per_bar, downbeats=model_downbeats,
            max_ratio=float(params["max_ratio"]),
            neighbor_tol=float(params["neighbor_tol"]),
            missed_beat_ratio=float(params["missed_beat_ratio"]),
        )
        if extra is not None and len(beats) != len(raw_beats):
            if model_downbeats is not None and len(model_downbeats):
                weight = float(np.max(extra))
                on_db = np.min(np.abs(beats[:, None] - model_downbeats[None, :]), axis=1) < 0.07
                extra_accents = weight * on_db
            else:
                extra_accents = np.zeros(len(beats), dtype=float)
    accents = beat_accents(onsets, beats, notes)
    if extra_accents is not None and len(accents):
        accents = accents + np.asarray(extra_accents, dtype=float)[:len(accents)]
    if phase is None:  # otherwise the bars are given (e.g. by a model's downbeats)
        _contrast, phase = bar_pattern(accents, per_bar)
        beats, phase = realign_bars(beats, accents, per_bar, phase, onsets.times,
                                    constraint_weight=constraint_weight)
    if enabled:
        beats, phase = _split_double_bars(
            beats, phase, per_bar, onsets.times,
            neighbor_tol=float(params["neighbor_tol"]),
            double_bar_ratio=float(params["double_bar_ratio"]),
        )
        if float(params["smooth_accel"]) > 0.0 or float(params["smooth_period"]) > 0.0:
            beats = _regularize_tempo(beats, float(params["smooth_accel"]), float(params["smooth_period"]))
        beats = _clamp_steady_bars(
            beats, phase, per_bar,
            max_ratio=float(params["max_ratio"]),
            neighbor_tol=float(params["neighbor_tol"]),
            require_steady_cur=float(params["weight"]) <= 1.0,
        )

    # First bar line at or before the first note; earlier notes make a pickup.
    first = float(onsets.times[0])
    period_first = float(beats[1] - beats[0])
    downbeat_index = phase
    while downbeat_index - per_bar >= 0 and beats[downbeat_index - per_bar] >= first - period_first / 8:
        downbeat_index -= per_bar
    while beats[downbeat_index] > first + period_first / 8:
        if downbeat_index - per_bar >= 0:
            downbeat_index -= per_bar
        else:
            beats = np.concatenate([beats[0] - period_first * np.arange(per_bar, 0, -1), beats])
            # (the same index now points one bar earlier)
    offset = float(beats[downbeat_index])

    quarter = 1.5 if compound else 1.0
    local = 60.0 / np.diff(beats) * quarter
    bpm = round(float(np.median(local)), 1)
    low, high = (float(value) for value in np.percentile(local, [10, 90]))
    fit = float(np.clip(1 - grid_error(onsets.times, beats) / RANDOM_GRID_ERROR, 0, 1))
    return Suggestion(bpm, round(offset, 3), fit, keys, (numerator, denominator),
                      [round(float(t), 4) for t in beats], (round(low, 1), round(high, 1)), meter_confidence)
