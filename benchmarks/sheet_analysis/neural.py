"""Benchmark Beat This! (neural, from audio) and PM2S (neural, from notes; when set up in
third_party/PM2S) against the NumPy analyzer (from notes).

    python -m benchmarks.sheet_analysis.neural            # 84 synthetic + extra sets + MAESTRO
    python -m benchmarks.sheet_analysis.neural --quick    # fewer pieces

Needs the optional ``beat_this`` package (see piano_ml/sheet/neural_beats.py). Synthetic
pieces are rendered to audio with the app's Salamander piano so both trackers see the
same performance; rendered audio and tracked beats are cached in
benchmarks/sheet_analysis/.cache/ (git-ignored).

Sets (known beats, downbeats, meter):
  synthetic     the 84 pieces of the main benchmark (2/4 ... 12/8, drift, ritardando)
  fermata       30 of them with a held pause of 1-2.2 beats in the middle
  tempo change  30 of them whose second half is 30% faster or 40% slower
  triplets      the 60-piece triplet set: off-beat notes written in the right slot
MAESTRO (real recordings, no beat truth): notation fit of the score built from each
tracker's beats (timing residual, ties, rests).
"""

import argparse
import copy
import json
import pickle
import random
import time
from pathlib import Path

import numpy as np

from piano_ml.sheet import ScoreSettings, analyze, neural_beats, pm2s_backend
from piano_ml.synthesis import render_result_wav

from . import maestro, synth, triplets
from .__main__ import f_measure, notation

CACHE = Path(__file__).resolve().parent / ".cache"
AUDIO = CACHE / "audio"
PROJECT = Path(__file__).resolve().parents[2]
OUTPUT = PROJECT / "diagnostics" / "sheet-analysis-neural.json"
EQUIVALENT = ({(2, 4), (4, 4)}, {(6, 8), (12, 8)})


def fermata(piece: dict, seed: int) -> dict:
    rng = random.Random(seed)
    piece = copy.deepcopy(piece)
    beats = np.asarray(piece["beats"], float)
    k = len(beats) // 2 + rng.randint(0, 3)
    extra = rng.uniform(1.0, 2.2) * (beats[k] - beats[k - 1])
    cut = beats[k] - 0.02
    for note in piece["result"]["notes"]:
        if note["start"] >= cut:
            note["start"] += extra
            note["end"] += extra
        elif note["end"] > cut:
            note["end"] += extra
    piece["beats"] = np.where(beats >= cut, beats + extra, beats)
    downbeats = np.asarray(piece["downbeats"], float)
    piece["downbeats"] = np.where(downbeats >= cut, downbeats + extra, downbeats)
    piece["result"]["duration"] += extra
    return piece


def tempo_change(piece: dict, seed: int) -> dict:
    rng = random.Random(seed)
    piece = copy.deepcopy(piece)
    beats = np.asarray(piece["beats"], float)
    pivot = beats[len(beats) // 2]
    factor = rng.choice([0.7, 1.4])

    def warp(t):
        t = np.asarray(t, float)
        return np.where(t > pivot, pivot + (t - pivot) * factor, t)

    for note in piece["result"]["notes"]:
        note["start"], note["end"] = float(warp(note["start"])), float(warp(note["end"]))
    piece["beats"], piece["downbeats"] = warp(beats), warp(piece["downbeats"])
    piece["result"]["duration"] = float(warp(piece["result"]["duration"]))
    piece["quarter_bpm"] = piece["quarter_bpm"]  # first half tempo; exact tempo is not scored here
    return piece


def audio_for(name: str, result: dict) -> Path:
    path = AUDIO / f"{name}.wav"
    if not path.is_file():
        render_result_wav(result, path)
    return path


class Tracked:
    """Beat This! output per audio file, cached on disk per checkpoint."""

    def __init__(self, checkpoint: str):
        self.checkpoint = checkpoint
        self.path = CACHE / f"beat_this-{checkpoint}.pkl"
        self.data = pickle.loads(self.path.read_bytes()) if self.path.is_file() else {}
        self.seconds = 0.0
        self.audio_seconds = 0.0

    def get(self, name: str, audio) -> tuple[np.ndarray, np.ndarray]:
        if name not in self.data:
            started = time.time()
            self.data[name] = neural_beats.track(audio, self.checkpoint)
            self.seconds += time.time() - started
            if isinstance(audio, tuple):
                self.audio_seconds += len(audio[0]) / audio[1]
            else:
                import soundfile
                self.audio_seconds += soundfile.info(str(audio)).duration
        return self.data[name]

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_bytes(pickle.dumps(self.data))


class Symbolic:
    """PM2S output per synthetic piece, cached on disk (None when PM2S is not set up)."""

    def __init__(self):
        self.path = CACHE / "pm2s-synthetic.pkl"
        self.enabled = pm2s_backend.available()
        self.data = pickle.loads(self.path.read_bytes()) if self.enabled and self.path.is_file() else {}

    def suggest(self, name: str, result: dict):
        if name not in self.data:
            self.data[name] = pm2s_backend.track(result["notes"])
        return pm2s_backend.suggest_from_notes(result, tracked=self.data[name])

    def save(self) -> None:
        if self.enabled:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_bytes(pickle.dumps(self.data))


SYMBOLIC: Symbolic | None = None


def _labels() -> tuple[str, ...]:
    return ("numpy", "beat_this", "pm2s") if SYMBOLIC is not None and SYMBOLIC.enabled else ("numpy", "beat_this")


def _meter(suggestion) -> tuple[int, int]:
    return tuple(suggestion.time_signature)


def score_set(pieces: list[tuple[str, dict]], tracked: Tracked) -> dict:
    stats = {name: {"tempo": [], "beatf1": [], "down": [], "meter": []} for name in _labels()}
    for name, piece in pieces:
        result = piece["result"]
        audio = audio_for(name, result)
        found = {"numpy": analyze.suggest(result),
                 "beat_this": neural_beats.suggest_from_audio(result, audio, tracked=tracked.get(name, audio))}
        if "pm2s" in stats:
            found["pm2s"] = SYMBOLIC.suggest(name, result)
        for label, suggestion in found.items():
            row = stats[label]
            row["tempo"].append(abs(suggestion.bpm / piece["quarter_bpm"] - 1) < 0.06)
            row["beatf1"].append(f_measure(suggestion.beat_times, piece["beats"]))
            row["down"].append(f_measure(suggestion.downbeat_times, piece["downbeats"], 0.1) > 0.5)
            meter, true = _meter(suggestion), tuple(piece["meter"])
            row["meter"].append(meter == true or any({meter, true} <= group for group in EQUIVALENT))
    return {label: {key: round(float(np.mean(values)), 3) for key, values in row.items()} for label, row in stats.items()}


def score_triplets(count: int, tracked: Tracked) -> dict:
    out = {}
    pieces = [(f"triplet-{seed}", triplets.make(seed)) for seed in range(count)]
    for label in _labels():
        total = dict.fromkeys(triplets.KEYS, 0)
        for name, piece in pieces:
            audio = audio_for(name, piece["result"])
            if label == "numpy":
                found = analyze.suggest(piece["result"])
            elif label == "pm2s":
                found = SYMBOLIC.suggest(name, piece["result"])
            else:
                found = neural_beats.suggest_from_audio(piece["result"], audio, tracked=tracked.get(name, audio))
            settings = ScoreSettings(bpm=found.bpm, time_signature=found.time_signature,
                                     offset_seconds=found.offset_seconds, beat_times=tuple(found.beat_times))
            for key, value in triplets.score_piece(piece, settings).items():
                total[key] += value
        out[label] = {"triplets_right": round(total["triplet_ok"] / max(1, total["triplet"]), 3),
                      "duple_right": round(total["duple_ok"] / max(1, total["duple"]), 3)}
    return out


def score_maestro(count: int, tracked: Tracked, seconds: float = 90.0) -> dict:
    import soundfile
    pieces = [p for p in maestro.load()][::max(1, 300 // count)][:count]
    rows = {label: [] for label in _labels()}
    for piece in pieces:
        wav = maestro.MAESTRO / piece["file"].replace(".midi", ".wav")
        if not wav.is_file():
            continue
        result = copy.deepcopy(piece["result"])
        result["notes"] = [n for n in result["notes"] if n["start"] < seconds]
        result["pedals"] = [p for p in result["pedals"] if p["start"] < seconds]
        result["duration"] = seconds + 1
        signal, rate = soundfile.read(str(wav), dtype="float32", frames=int((seconds + 1) * soundfile.info(str(wav)).samplerate))
        name = "maestro-" + Path(piece["file"]).stem
        found = {"numpy": analyze.suggest(result),
                 "beat_this": neural_beats.suggest_from_audio(result, None, tracked=tracked.get(name, (signal, rate)))}
        if "pm2s" in rows:
            found["pm2s"] = SYMBOLIC.suggest(name, result)
        for label, suggestion in found.items():
            settings = ScoreSettings(bpm=suggestion.bpm, key_fifths=suggestion.key.fifths, mode=suggestion.key.mode,
                                     time_signature=suggestion.time_signature, offset_seconds=suggestion.offset_seconds,
                                     beat_times=tuple(suggestion.beat_times))
            rows[label].append(notation(result, settings))
    return {label: {key: round(float(np.mean([row[key] for row in values])), 3) for key in values[0]}
            for label, values in rows.items() if values} | {"n": len(rows["numpy"])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--checkpoint", default=neural_beats.DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if not neural_beats.available():
        raise SystemExit("beat_this is not installed; see piano_ml/sheet/neural_beats.py.")
    started = time.time()
    tracked = Tracked(args.checkpoint)
    global SYMBOLIC
    SYMBOLIC = Symbolic()
    n_synth, n_extra, n_trip, n_maestro = (20, 10, 15, 6) if args.quick else (84, 30, 60, 30)
    base = [(f"synth-{seed}", synth.make(seed)) for seed in range(n_synth)]
    report = {"checkpoint": args.checkpoint,
              "synthetic": score_set(base, tracked),
              "fermata": score_set([(f"fermata-{s}", fermata(p, s)) for s, (_, p) in enumerate(base[:n_extra])], tracked),
              "tempo_change": score_set([(f"tempo-{s}", tempo_change(p, s)) for s, (_, p) in enumerate(base[:n_extra])], tracked),
              "triplets": score_triplets(n_trip, tracked),
              "maestro_notation": score_maestro(n_maestro, tracked)}
    tracked.save()
    SYMBOLIC.save()
    if tracked.audio_seconds:
        report["beat_this_speed"] = f"{tracked.audio_seconds / max(tracked.seconds, 1e-6):.0f}x real time (uncached runs)"
    report["seconds"] = round(time.time() - started, 1)
    print(json.dumps(report, indent=1))
    if not args.quick:
        args.output.write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
