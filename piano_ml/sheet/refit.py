"""Refine tracked beats from the played notes before they are snapped to the grid.

A beat tracker places each beat from the audio or the onset envelope. When the player
rushes or drags for a few beats, the tracked beats often lag behind (or run ahead of)
the notes, so every note of that passage lands a few ticks off its slot. That small
offset is enough to turn sixteenths into triplets and, after a missed beat, to shift
every bar that follows.

Both refits here snap the *reliable* notes (on the beat, or on the half beat; the thirds
in compound meter) to their nearest slot and move the beats so those notes land on their
slots. Inner notes whose rhythm is ambiguous (sixteenths vs triplets) never move the
grid. The number of beats is kept, so bar lines and the beat count do not change.

``iterative``
    Whole-piece snap-and-refit: snap, solve one smooth least-squares fit of all beat
    times to the snapped notes (a second-difference penalty keeps the tempo smooth),
    snap again with the new beats, and repeat until the snaps stop changing. Every beat
    sees the notes before and after it, so one bad note cannot push the rest.

``sequential``
    Snap-and-update from the start (a Kalman filter on beat time and period): each
    reliable note, in playing order, nudges the current beat time a little and the
    tempo a lot less. It reacts to rushing as it happens but only knows the past.
"""

import math

import numpy as np

try:
    from scipy.linalg import solveh_banded
except ImportError:  # pragma: no cover - SciPy is optional
    solveh_banded = None

CHORD_SECONDS = 0.035      # onsets closer than this are one attack (chord, both hands)
ON_BEAT_TOLERANCE = 0.18   # beats: a note this close to a beat is snapped to it
OFF_BEAT_TOLERANCE = 0.08  # beats: tighter for the half beat / thirds (keeps 16ths & triplets out)
OFF_BEAT_WEIGHT = 0.5      # half-beat notes count half as much as notes on the beat

# Iterative refit.
ITERATIONS = 5
SMOOTHNESS = 1.0           # second-difference (tempo change) penalty per beat, in anchor units
PRIOR = 0.02               # weak pull toward the tracked beats (keeps empty stretches in place)
ROBUST_SCALE = 0.07        # beats: residuals beyond this count less (ornaments, rolled chords)

# Sequential refit (state: beat time, beat period).
PHASE_NOISE = 0.015        # s: how far a beat may move on its own from one beat to the next
TEMPO_NOISE = 0.03         # fraction of the period the tempo may change per beat
NOTE_NOISE = 0.025         # s: timing spread of a note on the beat
TRACKED_NOISE = 0.05       # beats: pull toward the tracked beat (keeps the beat count with the tracker)
GATE = 3.0                 # innovations beyond this many sigmas are ignored
RELOCK = 0.2               # beats: further than this from the tracked beat means the lock is lost


def anchor_slots(beat_ticks: int) -> tuple[tuple[float, float, float], ...]:
    """(fraction of a beat, snap tolerance in beats, weight) of the unambiguous slots."""
    if beat_ticks % 3 == 0 and beat_ticks != 24:  # compound beat: three eighths
        return ((0.0, ON_BEAT_TOLERANCE, 1.0), (1 / 3, OFF_BEAT_TOLERANCE, OFF_BEAT_WEIGHT),
                (2 / 3, OFF_BEAT_TOLERANCE, OFF_BEAT_WEIGHT))
    return ((0.0, ON_BEAT_TOLERANCE, 1.0), (0.5, OFF_BEAT_TOLERANCE, OFF_BEAT_WEIGHT))


ATTACK_TIME = "mean"        # chord time: "mean" (velocity-weighted), "first" or "bass"


def attacks(notes: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Merge near-simultaneous onsets into attacks: (time, weight) sorted by time.

    A chord or a note with a bass counts more than a lone note.
    """
    ordered = sorted(notes, key=lambda note: note["start"])
    times, weights = [], []
    group: list[dict] = []

    def close() -> None:
        if not group:
            return
        loudness = np.array([float(note.get("velocity", 80)) for note in group])
        starts = np.array([float(note["start"]) for note in group])
        if ATTACK_TIME == "first":
            times.append(float(starts.min()))
        elif ATTACK_TIME == "bass":
            times.append(float(starts[int(np.argmin([note["pitch"] for note in group]))]))
        else:
            times.append(float(np.average(starts, weights=loudness + 1.0)))
        bass = any(note["pitch"] < 55 for note in group)
        weights.append(min(2.5, 1.0 + 0.4 * (len(group) - 1) + (0.5 if bass else 0.0)))

    for note in ordered:
        if group and note["start"] - group[0]["start"] > CHORD_SECONDS:
            close()
            group = []
        group.append(note)
    close()
    return np.asarray(times, dtype=float), np.asarray(weights, dtype=float)


def _positions(beats: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Fractional beat index of each time (extrapolated past the ends)."""
    index = np.interp(times, beats, np.arange(len(beats), dtype=float))
    first, last = beats[1] - beats[0], beats[-1] - beats[-2]
    index = np.where(times < beats[0], (times - beats[0]) / first, index)
    return np.where(times > beats[-1], len(beats) - 1 + (times - beats[-1]) / last, index)


def snap_anchors(beats: np.ndarray, times: np.ndarray, weights: np.ndarray,
                 slots) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Attacks close to an unambiguous slot: (slot position in beats, time, weight)."""
    positions = _positions(beats, times)
    whole = np.floor(positions)
    frac = positions - whole
    best = np.full(len(times), np.inf)
    target = np.zeros(len(times))
    weight = np.zeros(len(times))
    for fraction, tolerance, slot_weight in slots:
        for base in (0.0, 1.0) if fraction == 0.0 else (0.0,):
            distance = np.abs(frac - (fraction + base))
            take = (distance < tolerance) & (distance < best)
            best[take] = distance[take]
            target[take] = whole[take] + fraction + base
            weight[take] = slot_weight
    keep = np.isfinite(best) & (target >= 0) & (target <= len(beats) - 1)
    return target[keep], times[keep], weights[keep] * weight[keep]


def _solve(matrix_bands: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve a symmetric positive-definite pentadiagonal system given in upper band form."""
    n = len(rhs)
    if solveh_banded is not None:
        return solveh_banded(matrix_bands, rhs)
    dense = np.zeros((n, n))
    for offset in range(3):
        values = matrix_bands[2 - offset, offset:]
        dense[np.arange(n - offset), np.arange(offset, n)] = values
        dense[np.arange(offset, n), np.arange(n - offset)] = values
    return np.linalg.solve(dense, rhs)


def refit_iterative(beats, times, weights, slots, iterations: int | None = None,
                    smoothness: float | None = None, prior: float | None = None) -> np.ndarray:
    iterations = ITERATIONS if iterations is None else iterations
    smoothness = SMOOTHNESS if smoothness is None else smoothness
    prior = PRIOR if prior is None else prior
    tracked = np.asarray(beats, dtype=float)
    n = len(tracked)
    if n < 4 or len(times) == 0:
        return tracked
    period = float(np.median(np.diff(tracked)))
    current = tracked.copy()
    previous_targets = None
    for _ in range(iterations):
        target, when, weight = snap_anchors(current, times, weights, slots)
        if len(target) == 0:
            break
        left = np.minimum(np.floor(target).astype(int), n - 2)
        alpha = target - left
        # Robust (Cauchy) weights: a note far from its slot moves the beats less.
        predicted = (1 - alpha) * current[left] + alpha * current[left + 1]
        residual = (when - predicted) / period
        weight = weight / (1.0 + (residual / ROBUST_SCALE) ** 2)
        bands = np.zeros((3, n))
        rhs = np.zeros(n)
        np.add.at(bands[2], left, weight * (1 - alpha) ** 2)
        np.add.at(bands[2], left + 1, weight * alpha ** 2)
        np.add.at(bands[1], left + 1, weight * alpha * (1 - alpha))  # entry (left, left + 1)
        np.add.at(rhs, left, weight * (1 - alpha) * when)
        np.add.at(rhs, left + 1, weight * alpha * when)
        # Second-difference penalty: D2^T D2 has bands (1, -4, 6, -4, 1) inside.
        d2 = np.zeros((3, n))
        for k in range(n - 2):
            for (i, a) in ((k, 1.0), (k + 1, -2.0), (k + 2, 1.0)):
                d2[2, i] += a * a
            d2[1, k + 1] += 1.0 * -2.0
            d2[1, k + 2] += -2.0 * 1.0
            d2[0, k + 2] += 1.0 * 1.0
        bands += smoothness * d2
        bands[2] += prior
        rhs += prior * tracked
        fitted = _solve(bands, rhs)
        steps = np.diff(fitted)
        if not np.all(steps > 0.3 * period) or not np.all(np.isfinite(fitted)):
            break  # a fold or a collapsed beat: keep the last good grid
        current = fitted
        if previous_targets is not None and len(previous_targets) == len(target) and \
                np.array_equal(previous_targets, target):
            break
        previous_targets = target
    return current


def refit_sequential(beats, times, weights, slots) -> np.ndarray:
    tracked = np.asarray(beats, dtype=float)
    n = len(tracked)
    if n < 4 or len(times) == 0:
        return tracked
    order = np.argsort(times)
    times, weights = times[order], weights[order]
    period = float(np.median(np.diff(tracked[: min(n, 9)])))
    state = np.array([tracked[0], period])
    cov = np.diag([(0.04) ** 2, (0.05 * period) ** 2])
    out = np.empty(n)
    cursor = 0

    def update(fraction: float, observed: float, noise: float) -> None:
        nonlocal state, cov
        h = np.array([1.0, fraction])
        innovation = observed - float(h @ state)
        spread = float(h @ cov @ h) + noise ** 2
        if innovation ** 2 > GATE ** 2 * spread:
            return
        gain = cov @ h / spread
        state = state + gain * innovation
        cov = cov - np.outer(gain, h @ cov)

    for i in range(n):
        if i:
            transition = np.array([[1.0, 1.0], [0.0, 1.0]])
            state = transition @ state
            cov = transition @ cov @ transition.T + np.diag(
                [PHASE_NOISE ** 2, (TEMPO_NOISE * state[1]) ** 2])
            # Keep the beat count with the tracker: a weak pull to the tracked beat.
            update(0.0, tracked[i], TRACKED_NOISE * state[1])
        # Notes of this beat, in playing order: snap, then update the beat with each one.
        while cursor < len(times):
            position = (times[cursor] - state[0]) / state[1]
            if position < -ON_BEAT_TOLERANCE:
                cursor += 1  # before this beat and not used by the last one
                continue
            if position >= 1.0 - ON_BEAT_TOLERANCE and i < n - 1:
                break  # belongs to the next beat
            for fraction, tolerance, slot_weight in slots:
                if abs(position - fraction) < tolerance:
                    noise = NOTE_NOISE / math.sqrt(weights[cursor] * slot_weight)
                    update(fraction, times[cursor], noise)
                    break
            cursor += 1
        state[1] = float(np.clip(state[1], 0.6 * period, 1.6 * period))
        if abs(state[0] - tracked[i]) > RELOCK * state[1]:
            # Lost the beat (it slid toward the off-beat): lock back onto the tracker.
            local = tracked[min(i + 1, n - 1)] - tracked[max(i - 1, 0)]
            state = np.array([tracked[i], local / (min(i + 1, n - 1) - max(i - 1, 0))])
            cov = np.diag([(0.04) ** 2, (0.05 * period) ** 2])
        out[i] = state[0]
    # A beat may not move past its neighbour: fall back to the tracked beats if it does.
    if not np.all(np.diff(out) > 0.3 * period):
        return tracked
    return out


def refit_beats(beats, notes: list[dict], beat_ticks: int, mode: str) -> np.ndarray:
    """Beats moved so the reliable notes sit on their slots; ``mode`` is off/iterative/sequential."""
    beats = np.asarray(beats, dtype=float)
    if mode == "off" or len(beats) < 4 or not notes:
        return beats
    times, weights = attacks(notes)
    slots = anchor_slots(beat_ticks)
    if mode == "iterative":
        return refit_iterative(beats, times, weights, slots)
    if mode == "sequential":
        return refit_sequential(beats, times, weights, slots)
    raise ValueError(f"Unknown beat refit mode: {mode}")
