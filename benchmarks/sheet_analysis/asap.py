"""Real-score benchmark: staff analysis against human ASAP annotations on local MAESTRO.

    python -m benchmarks.sheet_analysis.asap               # every matched piece, numpy + Beat This!
    python -m benchmarks.sheet_analysis.asap --quick       # 30 pieces
    python -m benchmarks.sheet_analysis.asap --no-neural   # NumPy analyzer only

Needs data/asap/metadata.csv and data/asap/asap_annotations.json from
github.com/fosfrancesco/asap-dataset (git-ignored). ASAP gives human-checked beats,
downbeats, time signatures and key signatures for performances that are also in MAESTRO;
their times are on the MAESTRO MIDI clock. Each piece is scored on an excerpt (default the
first 90 s of the annotated span) so long sonatas do not dominate.

Trackers:
  numpy            analyze.suggest on the performed notes
  beat_this        neural_beats.suggest_from_audio (the app's Beat This! option)
  beat_this_raw    the model's own beats and downbeats, no analyzer constraints
  pm2s             pm2s_backend.suggest_from_notes (symbolic, from the notes; needs third_party/PM2S)
  pm2s_raw         PM2S beats, downbeats, 3/4-or-4/4 model and key-signature model as is
PM2S was trained on ASAP: "pm2s_valid_split" repeats the summary on the performances in its
validation split (not trained on), the fairest subset for it.

Metrics (means over pieces; F-measures at 70 ms):
  pulse_ok         beat period within 8% of the annotated beat period (the human's pulse)
  pulse_double / pulse_half / pulse_other   tracker beats twice / half as fast, or neither
  tempo_ok         written quarter-note BPM within 8% of the annotated one (not for
                   beat_this_raw, which has no notation level); tempo_double etc. as above
  beat_f1          beats at the annotated beat level (dotted quarter in 6/8, half in 2/2)
  beat_f1_any      best of annotated level, double and half (the right pulse, wrong level)
  downbeat_f1      bar lines
  meter_exact      same time signature; meter_ok also counts 2/4~4/4~2/2 and 6/8~12/8
  key_sig          same key signature (sharps/flats; enharmonic C# = Db counts)
"""

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from piano_ml.midi import read_performance
from piano_ml.sheet import analyze, neural_beats, pm2s_backend

from .__main__ import f_measure

PROJECT = Path(__file__).resolve().parents[2]
ASAP = PROJECT / "data" / "asap"
MAESTRO = PROJECT / "data" / "maestro"
OUTPUT = PROJECT / "diagnostics" / "sheet-analysis-asap.json"
EQUIVALENT = ({(2, 4), (4, 4), (2, 2)}, {(6, 8), (12, 8)}, {(3, 4), (3, 8)})
TEMPO_TOLERANCE = 0.08


def quarters_per_beat(signature: str, beats_per_bar: int) -> float:
    numerator, denominator = (int(part) for part in signature.split("/"))
    return numerator * 4 / denominator / beats_per_bar


MIN_ALIGNMENT = 0.7  # share of annotated beats within 30 ms of a performed onset


def alignment(onsets: np.ndarray, beats: np.ndarray, guess: float, radius: float = 5.0) -> tuple[float, float]:
    """Offset (s) to add to ASAP beat times so they land on MAESTRO onsets, and the share that do.

    ASAP times are on its own cut of the performance; metadata's ``start`` is where that cut
    begins in the MAESTRO file, but only roughly, so the best offset near it is searched.
    """
    def gaps(offsets: np.ndarray) -> np.ndarray:
        shifted = beats[None, :] + offsets[:, None]
        index = np.clip(np.searchsorted(onsets, shifted), 1, len(onsets) - 1)
        return np.minimum(np.abs(onsets[index] - shifted), np.abs(onsets[index - 1] - shifted))

    coarse = np.arange(guess - radius, guess + radius, 0.01)
    best = float(coarse[np.argmax((gaps(coarse) < 0.03).mean(axis=1))])
    fine = np.arange(best - 0.04, best + 0.04, 0.001)
    # Soft score peaks where beats sit on the onsets, not anywhere inside the 30 ms window.
    soft = np.clip(1 - gaps(fine) / 0.03, 0, None).mean(axis=1)
    pick = int(np.argmax(soft))
    return float(fine[pick]), float((gaps(fine[pick:pick + 1]) < 0.03).mean())


def load(seconds: float = 90.0, lead: float = 2.0) -> list[dict]:
    """ASAP performances with a local MAESTRO MIDI, cut to an excerpt starting just before the first beat."""
    rows = list(csv.DictReader((ASAP / "metadata.csv").open(encoding="utf-8")))
    annotations = json.loads((ASAP / "asap_annotations.json").read_text(encoding="utf-8"))
    pieces, seen = [], set()
    for row in rows:
        midi = row["maestro_midi_performance"].replace("{maestro}", str(MAESTRO))
        if not row["maestro_midi_performance"] or not Path(midi).is_file():
            continue
        note = annotations.get(row["midi_performance"])
        if not note or not note.get("score_and_performance_aligned", True):
            continue
        beats = np.asarray(note["performance_beats"], float)
        if len(beats) < 8:
            continue
        notes, pedals = read_performance(Path(midi))
        onsets = np.array(sorted(n.start for n in notes))
        shift, fit = alignment(onsets, beats, float(row["start"] or 0.0))
        if fit < MIN_ALIGNMENT:
            continue
        beats = beats + shift
        start = max(0.0, float(beats[0]) - lead)
        end = start + seconds
        if row["end"]:
            end = min(end, float(row["end"]) + shift - float(row["start"] or 0.0))
        key = (midi, round(start, 1))
        if key in seen:
            continue
        seen.add(key)
        excerpt = [n for n in notes if start <= n.start < end]
        if len(excerpt) < 20:
            continue
        last = max(n.start for n in excerpt) + 0.1
        signatures = sorted((float(t) + shift, value) for t, value in note["perf_time_signatures"].items())
        keys = sorted((float(t) + shift, value) for t, value in note["perf_key_signatures"].items())
        # Signature in force at the start of the excerpt (or the first one).
        sig, per_bar = next((v for t, v in reversed(signatures) if t <= start + lead + 0.01), signatures[0][1])
        fifths = next((v for t, v in reversed(keys) if t <= start + lead + 0.01), keys[0][1])[1]
        window = (beats >= start) & (beats <= last)
        true_beats = beats[window] - start
        downbeats = np.asarray(note["performance_downbeats"], float) + shift
        true_downbeats = downbeats[(downbeats >= start) & (downbeats <= last)] - start
        period = float(np.median(np.diff(true_beats))) if len(true_beats) > 2 else float(np.median(np.diff(beats)))
        result = {"duration": last - start + 1.0, "chords": [],
                  "notes": [{"pitch": n.pitch, "start": n.start - start, "end": min(n.end, end + 5) - start,
                             "velocity": n.velocity, "confidence": 1.0} for n in excerpt],
                  "pedals": [{"start": p.start - start, "end": p.end - start} for p in pedals
                             if start <= p.start < end]}
        pieces.append({"composer": row["composer"], "title": row["title"], "folder": row["folder"],
                       "performance": row["midi_performance"],
                       "midi": midi, "start": start, "alignment": round(fit, 3), "end": last, "result": result,
                       "beats": true_beats, "downbeats": true_downbeats,
                       "signature": tuple(int(x) for x in sig.split("/")), "per_bar": int(per_bar),
                       "fifths": int(fifths),
                       "quarter_bpm": 60.0 / period * quarters_per_beat(sig, int(per_bar))})
    return pieces


def tempo_class(estimated_bpm: float, true_bpm: float) -> str:
    ratio = estimated_bpm / true_bpm
    for name, level in (("ok", 1.0), ("double", 2.0), ("half", 0.5), ("triple", 3.0), ("third", 1 / 3)):
        if abs(ratio / level - 1) < TEMPO_TOLERANCE:
            return name
    return "other"


def levels(beats: np.ndarray) -> list[np.ndarray]:
    """Annotated beats, every other beat (both phases) and beats with midpoints."""
    if len(beats) < 2:
        return [beats]
    middles = (beats[:-1] + beats[1:]) / 2
    return [beats, beats[::2], beats[1::2], np.sort(np.concatenate([beats, middles]))]


def meter_ok(found: tuple[int, int], true: tuple[int, int]) -> bool:
    return found == true or any({found, true} <= group for group in EQUIVALENT)


def score(piece: dict, bpm: float, beats, downbeats, signature, fifths: int | None, notated: bool = True) -> dict:
    beats = np.asarray(beats, float)
    beats = beats[beats <= piece["end"] - piece["start"] + 0.1]
    downbeats = np.asarray(downbeats, float)
    downbeats = downbeats[downbeats <= piece["end"] - piece["start"] + 0.1]
    tempo = tempo_class(bpm, piece["quarter_bpm"]) if notated else "n/a"
    period = float(np.median(np.diff(beats))) if len(beats) > 1 else 1.0
    true_period = float(np.median(np.diff(piece["beats"])))
    row = {"bpm": round(float(bpm), 1), "tempo": tempo, "pulse": tempo_class(true_period, period),
           "beat_f1": f_measure(beats, piece["beats"]),
           "beat_f1_any": max(f_measure(beats, level) for level in levels(piece["beats"])),
           "downbeat_f1": f_measure(downbeats, piece["downbeats"]) if len(piece["downbeats"]) else float("nan"),
           "signature": f"{signature[0]}/{signature[1]}",
           "meter_exact": tuple(signature) == piece["signature"],
           "meter_ok": meter_ok(tuple(signature), piece["signature"])}
    if fifths is not None:
        row["key_sig"] = (fifths - piece["fifths"]) % 12 == 0  # C# major == Db major
    return row


def raw_bpm(beats: np.ndarray, downbeats: np.ndarray) -> tuple[float, tuple[int, int]]:
    """Beat This! has no notation level: treat its beat as a quarter and its bar as n/4."""
    period = float(np.median(np.diff(beats))) if len(beats) > 1 else 1.0
    return 60.0 / period, (neural_beats.beats_per_bar(beats, downbeats), 4)


def summarize(rows: list[dict]) -> dict:
    out = {"n": len(rows)}
    for name in ("ok", "double", "half", "other"):
        out[f"pulse_{name}"] = round(float(np.mean([r["pulse"] == name for r in rows])), 3)
    if all(r["tempo"] != "n/a" for r in rows):
        for name in ("ok", "double", "half", "other"):
            out[f"tempo_{name}"] = round(float(np.mean([r["tempo"] == name for r in rows])), 3)
    for key in ("beat_f1", "beat_f1_any", "downbeat_f1", "meter_exact", "meter_ok", "key_sig"):
        values = [float(r[key]) for r in rows if key in r and not np.isnan(float(r[key]))]
        if values:
            out[key] = round(float(np.mean(values)), 3)
    return out


LABELS = ("numpy", "beat_this", "beat_this_raw", "pm2s", "pm2s_raw")
PM2S_CACHE = Path(__file__).resolve().parent / ".cache" / "pm2s-asap.pkl"


def pm2s_splits() -> dict[str, str]:
    """ASAP performance -> PM2S training split ('train' or 'valid'; ASAP has no 'test')."""
    path = PROJECT / "third_party" / "PM2S" / "dev" / "metadata" / "metadata.csv"
    if not path.is_file():
        return {}
    rows = csv.DictReader(path.open(encoding="utf-8"))
    return {row["performance_MIDI_external"].replace("{ASAP}/", ""): row["split"]
            for row in rows if row["source"] == "ASAP"}


def run(pieces: list[dict], neural: bool, checkpoint: str, use_pm2s: bool = False) -> dict:
    import pickle
    pm2s_cache = pickle.loads(PM2S_CACHE.read_bytes()) if use_pm2s and PM2S_CACHE.is_file() else {}
    splits = pm2s_splits()
    tracked = None
    if neural:
        import soundfile

        from .neural import Tracked
        tracked = Tracked(checkpoint)
    rows: dict[str, list[dict]] = defaultdict(list)
    per_piece = []
    for index, piece in enumerate(pieces):
        result = piece["result"]
        found = analyze.suggest(result)
        entry = {"composer": piece["composer"], "folder": piece["folder"], "start": round(piece["start"], 2),
                 "true_bpm": round(piece["quarter_bpm"], 1),
                 "true_signature": "{}/{}".format(*piece["signature"]), "true_fifths": piece["fifths"],
                 "pm2s_split": splits.get(piece["performance"], "unseen"),
                 "numpy": score(piece, found.bpm, found.beat_times, found.downbeat_times,
                                found.time_signature, found.key.fifths)}
        if tracked is not None:
            wav = Path(piece["midi"]).with_suffix(".wav")
            if wav.is_file():
                info = soundfile.info(str(wav))
                first = int(piece["start"] * info.samplerate)
                frames = int((piece["end"] - piece["start"] + 1.0) * info.samplerate)
                name = f"asap-{Path(piece['midi']).stem}-{piece['start']:.1f}"
                if name not in tracked.data:
                    signal, rate = soundfile.read(str(wav), dtype="float32", start=first, frames=frames)
                    audio = (signal, rate)
                else:
                    audio = None
                model_beats, model_downbeats = tracked.get(name, audio)
                neural_found = neural_beats.suggest_from_audio(result, None, tracked=(model_beats, model_downbeats))
                entry["beat_this"] = score(piece, neural_found.bpm, neural_found.beat_times,
                                           neural_found.downbeat_times, neural_found.time_signature,
                                           neural_found.key.fifths)
                bpm, signature = raw_bpm(np.asarray(model_beats), np.asarray(model_downbeats))
                entry["beat_this_raw"] = score(piece, bpm, np.asarray(model_beats) - neural_beats.AUDIO_LATENCY,
                                               np.asarray(model_downbeats) - neural_beats.AUDIO_LATENCY,
                                               signature, None, notated=False)
                if index % 20 == 19:
                    tracked.save()
        if use_pm2s:
            name = f"{piece['performance']}-{piece['start']:.1f}"
            if name not in pm2s_cache:
                pm2s_cache[name] = pm2s_backend.track(result["notes"])
            found_pm2s = pm2s_cache[name]
            symbolic = pm2s_backend.suggest_from_notes(result, tracked=found_pm2s)
            entry["pm2s"] = score(piece, symbolic.bpm, symbolic.beat_times, symbolic.downbeat_times,
                                  symbolic.time_signature, symbolic.key.fifths)
            bpm, _signature = raw_bpm(found_pm2s["beats"], found_pm2s["downbeats"])
            numerator = int(found_pm2s["time_signature"].split("/")[0])
            fifths = pm2s_backend.key_signature(found_pm2s["keys"], piece["end"] - piece["start"])
            entry["pm2s_raw"] = score(piece, bpm, found_pm2s["beats"], found_pm2s["downbeats"], (numerator, 4),
                                      fifths, notated=False)
            if index % 20 == 19:
                PM2S_CACHE.parent.mkdir(parents=True, exist_ok=True)
                PM2S_CACHE.write_bytes(pickle.dumps(pm2s_cache))
        for label in LABELS:
            if label in entry:
                rows[label].append(entry[label])
        per_piece.append(entry)
        print(f"{index + 1}/{len(pieces)} {piece['folder']}: true {piece['quarter_bpm']:.0f} "
              + " ".join(f"{label} {entry[label]['bpm']:.0f}/{entry[label]['pulse']}"
                         for label in LABELS if label in entry), flush=True)
    if tracked is not None:
        tracked.save()
    if use_pm2s:
        PM2S_CACHE.parent.mkdir(parents=True, exist_ok=True)
        PM2S_CACHE.write_bytes(pickle.dumps(pm2s_cache))
    labels = [label for label in LABELS if rows[label]]
    # Compare trackers on the same pieces only.
    both = [e for e in per_piece if all(label in e for label in labels)]
    report = {"overall": {label: summarize([e[label] for e in both]) for label in labels}, "by_composer": {}}
    for composer in sorted({e["composer"] for e in both}):
        subset = [e for e in both if e["composer"] == composer]
        if len(subset) >= 5:
            report["by_composer"][composer] = {label: summarize([e[label] for e in subset]) for label in labels}
    valid = [e for e in both if e["pm2s_split"] == "valid"]
    if valid:
        # PM2S trained on the other ASAP performances; its validation pieces were only used
        # to pick checkpoints, so this subset is the fairest for it.
        report["pm2s_valid_split"] = {label: summarize([e[label] for e in valid]) for label in labels}
    report["pieces"] = per_piece
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="30 pieces")
    parser.add_argument("--no-neural", action="store_true", help="skip Beat This!")
    parser.add_argument("--no-pm2s", action="store_true", help="skip PM2S")
    parser.add_argument("--seconds", type=float, default=90.0)
    parser.add_argument("--checkpoint", default=neural_beats.DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if not (ASAP / "asap_annotations.json").is_file():
        raise SystemExit("Missing data/asap/asap_annotations.json and metadata.csv (github.com/fosfrancesco/asap-dataset).")
    neural = not args.no_neural and neural_beats.available()
    started = time.time()
    pieces = load(args.seconds)
    if args.quick:
        pieces = pieces[:: max(1, len(pieces) // 30)][:30]
    report = run(pieces, neural, args.checkpoint, use_pm2s=not args.no_pm2s and pm2s_backend.available())
    report = {"excerpt_seconds": args.seconds, "seconds": round(time.time() - started, 1)} | report
    print(json.dumps({k: v for k, v in report.items() if k != "pieces"}, indent=1))
    if not args.quick:
        args.output.write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
