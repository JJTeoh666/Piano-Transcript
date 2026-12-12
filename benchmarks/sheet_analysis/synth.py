"""Synthetic piano performances with known beats, meter, downbeats and key."""
import math, random
import numpy as np

from piano_ml.decode import pitch_name

MAJOR = [0, 2, 4, 5, 7, 9, 11]
MINOR = [0, 2, 3, 5, 7, 8, 11]
METERS = [(2, 4), (3, 4), (4, 4), (6, 8), (12, 8), (3, 4), (4, 4)]
STYLES = ["alberti", "arpeggio16", "triplets", "waltz", "chorale", "melody", "mixed"]


def make(seed):
    rng = random.Random(seed)
    meter = METERS[seed % len(METERS)]
    compound = meter[1] == 8
    beats_per_bar = meter[0] // 3 if compound else meter[0]
    style = STYLES[(seed // 7) % len(STYLES)]
    if compound and style in ("alberti", "arpeggio16", "triplets", "waltz"):
        style = rng.choice(["compound_arp", "melody", "chorale"])
    if meter[0] == 3 and not compound and style == "alberti":
        style = "waltz"
    tonic = rng.randrange(12)
    mode = rng.choice(["major", "major", "minor"])
    scale = MAJOR if mode == "major" else MINOR
    beat_bpm = rng.uniform(55, 165) if not compound else rng.uniform(40, 100)
    bars = rng.randint(16, 40)
    total_beats = bars * beats_per_bar
    pickup = rng.choice([0, 0, 0, 1, 2]) if beats_per_bar > 1 else 0
    pickup = min(pickup, beats_per_bar - 1)
    # tempo curve: drift + phrase-end ritardando
    drift = rng.uniform(0.0, 0.12)
    beats_times = []
    t = rng.uniform(0.2, 1.5)
    phase = rng.uniform(0, 6.28)
    n_beats = total_beats + pickup + 1
    for b in range(n_beats):
        beats_times.append(t)
        local = beat_bpm * (1 + drift * math.sin(phase + 2 * math.pi * b / max(8, total_beats / 2)))
        bar_pos = (b - pickup) % (beats_per_bar * 4)
        if bar_pos >= beats_per_bar * 4 - 2:
            local *= rng.uniform(0.85, 0.97)
        t += 60.0 / local
    beats_times = np.array(beats_times)
    sub = 3 if compound else 2
    jitter = rng.uniform(0.005, 0.025)
    notes = []

    def deg(d, octave):
        o, i = divmod(d, 7)
        return 12 * (octave + o) + tonic + scale[i]

    def time_at(beat_float):
        i = int(math.floor(beat_float)); f = beat_float - i
        i = min(i, len(beats_times) - 2)
        return beats_times[i] + f * (beats_times[i + 1] - beats_times[i])

    def add(pitch, b0, dur, vel):
        s = time_at(b0) + rng.gauss(0, jitter)
        e = time_at(min(b0 + dur, n_beats - 1.01)) - 0.03
        if pitch < 21 or pitch > 108 or e <= s + 0.03:
            return
        notes.append({"pitch": int(pitch), "start": max(0.0, s), "end": e,
                      "velocity": int(max(15, min(127, vel + rng.gauss(0, 8)))), "confidence": 1.0})

    chords = [0, 3, 4, 0, 5, 1, 4, 0]
    for b in range(n_beats - 1):
        bar_index = (b - pickup) // beats_per_bar
        pos = (b - pickup) % beats_per_bar
        down = pos == 0 and b >= pickup
        root = chords[bar_index % len(chords)]
        acc = 14 if down else 0
        if b < pickup:
            add(deg(rng.choice([0, 2, 4]), 5), b, 1, 70)
            continue
        s = style if style != "mixed" else STYLES[bar_index % 6]
        if s == "alberti":
            for k, d in enumerate([0, 4, 2, 4]):
                # Eighth-note Alberti figure; it starts on every beat, so consecutive figures overlap.
                add(deg(root + d, 4), b + k / 2, 0.5, 55 + (acc if k == 0 else 0))
            if pos % 2 == 0:
                add(deg(root + rng.choice([7, 9, 11]), 5), b, 2 if pos + 2 <= beats_per_bar else 1, 80 + acc)
        elif s == "arpeggio16":
            for k in range(4):
                add(deg(root + [0, 2, 4, 7][k], 4 if k < 3 else 5), b + k / 4, 0.25, 50 + (acc if k == 0 else 0))
            if pos == 0:
                add(deg(root, 3), b, beats_per_bar, 75 + acc)
        elif s == "triplets":
            for k in range(3):
                add(deg(root + [0, 2, 4][k], 4), b + k / 3, 1 / 3, 50 + (acc if k == 0 else 0))
            add(deg(root + rng.choice([7, 9, 11, 14]), 5), b, 1, 78 + acc)
        elif s == "waltz":
            if pos == 0:
                add(deg(root, 2), b, 1, 85 + acc)
            else:
                for d in (2, 4):
                    add(deg(root + d, 3), b, 0.9, 55)
            if rng.random() < 0.7:
                add(deg(root + rng.choice([7, 9, 11]), 5), b, 1, 75 + acc)
        elif s == "chorale":
            for d, o in ((0, 3), (4, 4), (7, 4), (9, 5)):
                add(deg(root + d + (rng.choice([0, 2]) if o == 5 else 0), o), b, 1, 62 + acc)
        elif s == "melody":
            n = rng.choice([1, 1, 2]) if not compound else rng.choice([1, 3])
            for k in range(n):
                add(deg(root + rng.choice([7, 8, 9, 11, 14]), 5), b + k / n, 1 / n, 75 + (acc if k == 0 else 0))
            if pos == 0:
                add(deg(root, 3), b, beats_per_bar * 0.9, 70 + acc)
                add(deg(root + 4, 3), b, beats_per_bar * 0.9, 60)
        elif s == "compound_arp":
            for k in range(3):
                add(deg(root + [0, 4, 7][k], 3 if k == 0 else 4), b + k / 3, 1 / 3, 55 + (acc if k == 0 else 0))
            add(deg(root + rng.choice([9, 11, 14]), 5), b, 1, 78 + acc)
    notes.sort(key=lambda n: n["start"])
    duration = max(n["end"] for n in notes) + 0.5
    beats_out = beats_times[:n_beats - 1]
    downbeats = beats_out[pickup::beats_per_bar]
    quarter_bpm = 60.0 / float(np.median(np.diff(beats_out))) * (1.5 if compound else 1.0)
    for n in notes:
        n["name"] = pitch_name(n["pitch"])
    return {"result": {"duration": duration, "notes": notes, "chords": [], "pedals": []},
            "meter": meter, "beats": beats_out, "downbeats": downbeats, "quarter_bpm": quarter_bpm,
            "key": (tonic, mode), "style": style, "drift": drift, "seed": seed}
