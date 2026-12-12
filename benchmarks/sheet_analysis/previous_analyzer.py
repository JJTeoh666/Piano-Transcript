"""The analyzer before the 2026-12-05 rewrite (global phase tempo, Krumhansl-Kessler key, fixed 4/4).

Kept only as the "before" side of the benchmark; the app uses piano_ml/sheet/analyze.py.
"""
import math
from dataclasses import dataclass
import numpy as np
from piano_ml.sheet.spelling import fifths_for_tonic, key_name
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
@dataclass
class KeyGuess:
    fifths: int
    mode: str
    score: float
    @property
    def name(self): return key_name(self.fifths, self.mode)
@dataclass
class Suggestion:
    bpm: float
    offset_seconds: float
    tempo_confidence: float
    keys: list
    @property
    def key(self): return self.keys[0]
def detect_keys(notes):
    histogram = np.zeros(12)
    for note in notes:
        weight = min(2.0, max(0.05, note["end"] - note["start"])) * (note.get("velocity", 80) / 127)
        histogram[note["pitch"] % 12] += weight
    if not histogram.any(): return [KeyGuess(0, "major", 0.0)]
    guesses = []
    for mode, profile in (("major", MAJOR_PROFILE), ("minor", MINOR_PROFILE)):
        for tonic in range(12):
            c = float(np.corrcoef(histogram, np.roll(profile, tonic))[0, 1])
            if math.isfinite(c): guesses.append(KeyGuess(fifths_for_tonic(tonic, mode), mode, c))
    guesses.sort(key=lambda g: -g.score)
    return guesses[:3] or [KeyGuess(0, "major", 0.0)]
def _onsets(notes, limit=4000):
    events = sorted((n["start"], n.get("velocity", 80), n["pitch"]) for n in notes)
    times, weights, lows = [], [], []
    for start, velocity, pitch in events[:limit]:
        if times and start - times[-1] < 0.035:
            weights[-1] += 0.35 * velocity / 127; lows[-1] = min(lows[-1], pitch); continue
        times.append(start); weights.append(0.5 + velocity / 127); lows.append(pitch)
    return np.array(times), np.array(weights), np.array(lows)
def _resultant(times, weights, periods):
    phases = np.exp(2j * np.pi * times[None, :] / periods[:, None])
    return np.abs(phases @ weights) / weights.sum()
def detect_tempo(times, weights):
    if len(times) < 4: return 120.0, 0.0
    c = np.arange(40.0, 220.01, 0.25); p = 60.0 / c
    score = (_resultant(times, weights, p) + 0.35 * _resultant(times, weights, p * 2)) * np.exp(-0.5 * (np.log2(c / 100.0) / 0.75) ** 2)
    best = float(c[int(np.argmax(score))]); fine = np.arange(best - 0.3, best + 0.301, 0.02)
    bpm = round(float(fine[int(np.argmax(_resultant(times, weights, 60.0 / fine)))]), 1)
    return bpm, float(_resultant(times, weights, np.array([60.0 / bpm]))[0])
def detect_downbeat(times, weights, lows, bpm, beats_per_bar):
    if not len(times): return 0.0
    period = 60.0 / bpm
    phase = np.angle(np.exp(2j * np.pi * times / period) @ weights)
    first_beat = (phase / (2 * np.pi) * period) % period
    bi = np.round((times - first_beat) / period).astype(int)
    on = np.abs(times - first_beat - bi * period) < period / 8
    bb = max(1, round(beats_per_bar)); accent = weights * (1 + np.clip((60 - lows) / 24, 0, 1))
    scores = [float(accent[on & (bi % bb == s)].sum()) for s in range(bb)]
    d = first_beat + int(np.argmax(scores)) * period; bar = bb * period; first = float(times[0])
    while d > first + period / 8: d -= bar
    while d + bar <= first + period / 8: d += bar
    return round(max(d, -bar), 3)
def suggest(result, time_signature=(4, 4)):
    notes = result.get("notes", []); times, weights, lows = _onsets(notes)
    bpm, conf = detect_tempo(times, weights)
    offset = detect_downbeat(times, weights, lows, bpm, 4)
    return Suggestion(bpm, offset, conf, detect_keys(notes))
