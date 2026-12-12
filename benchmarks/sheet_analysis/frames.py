"""Beat This! decoders on ASAP: peak picking vs a joint beat/downbeat HMM, single vs averaged checkpoints.

    python -m benchmarks.sheet_analysis.frames [--quick] [--checkpoints final0 small0]

Frame-wise beat/downbeat probabilities (50 fps) are cached per checkpoint in
``.cache/beat_this-frames-<checkpoint>.pkl``; each decoder is then scored on the model's
own beats ("raw") and through the app's staff suggestion (``suggest_from_audio`` with
the decoded beats), with the metrics of ``asap.py``. Writes
``diagnostics/sheet-analysis-asap-decoders.json``.
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np

from piano_ml.sheet import neural_beats

from . import asap, beat_decode

CACHE = Path(__file__).resolve().parent / ".cache"
OUTPUT = asap.PROJECT / "diagnostics" / "sheet-analysis-asap-decoders.json"


def frames_for(pieces: list[dict], checkpoint: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    import soundfile
    import torch
    from beat_this.inference import Audio2Frames

    path = CACHE / f"beat_this-frames-{checkpoint}.pkl"
    data = pickle.loads(path.read_bytes()) if path.is_file() else {}
    model = None
    for piece in pieces:
        name = piece_name(piece)
        if name in data:
            continue
        wav = Path(piece["midi"]).with_suffix(".wav")
        if not wav.is_file():
            continue
        if model is None:
            model = Audio2Frames(checkpoint, device="cuda" if torch.cuda.is_available() else "cpu")
        info = soundfile.info(str(wav))
        first = int(piece["start"] * info.samplerate)
        count = int((piece["end"] - piece["start"] + 1.0) * info.samplerate)
        signal, rate = soundfile.read(str(wav), dtype="float32", start=first, frames=count)
        beat, down = model(signal, rate)
        data[name] = (torch.sigmoid(beat).cpu().numpy().astype(np.float16),
                      torch.sigmoid(down).cpu().numpy().astype(np.float16))
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(data))
    return data


def piece_name(piece: dict) -> str:
    return f"asap-{Path(piece['midi']).stem}-{piece['start']:.1f}"


def evaluate(piece: dict, beats: np.ndarray, downbeats: np.ndarray) -> dict:
    found = neural_beats.suggest_from_audio(piece["result"], None, tracked=(beats, downbeats))
    app = asap.score(piece, found.bpm, found.beat_times, found.downbeat_times, found.time_signature, None)
    bpm, signature = asap.raw_bpm(beats, downbeats)
    raw = asap.score(piece, bpm, beats - neural_beats.AUDIO_LATENCY, downbeats - neural_beats.AUDIO_LATENCY,
                     signature, None, notated=False)
    return {"app": app, "raw": raw}


def decoders(frames: dict[str, dict], piece: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    name = piece_name(piece)
    single = [frames[c][name] for c in frames if name in frames[c]]
    beat0, down0 = (np.asarray(x, float) for x in single[0])
    out = {"peaks": beat_decode.peaks(beat0, down0)}
    for lam in (10.0, 30.0, 100.0):
        decoded = beat_decode.decode(beat0, down0, transition_lambda=lam)
        out[f"hmm_l{lam:g}"] = (decoded.beats, decoded.downbeats)
    # Beat This!'s own dbn=True settings (madmom DBNDownBeatTrackingProcessor).
    decoded = beat_decode.decode(beat0, down0, meters=(3, 4), min_bpm=55, max_bpm=215)
    out["hmm_madmom_like"] = (decoded.beats, decoded.downbeats)
    if len(single) > 1:
        beat = np.mean([np.asarray(b, float) for b, _d in single], axis=0)
        down = np.mean([np.asarray(d, float) for _b, d in single], axis=0)
        out["peaks_ensemble"] = beat_decode.peaks(beat, down)
        decoded = beat_decode.decode(beat, down, transition_lambda=30.0)
        out["hmm_ensemble"] = (decoded.beats, decoded.downbeats)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="30 pieces")
    parser.add_argument("--checkpoints", nargs="+", default=["final0", "small0"])
    parser.add_argument("--seconds", type=float, default=90.0)
    args = parser.parse_args()
    pieces = asap.load(args.seconds)
    if args.quick:
        pieces = pieces[::max(1, len(pieces) // 30)][:30]
    frames = {c: frames_for(pieces, c) for c in args.checkpoints}
    pieces = [p for p in pieces if all(piece_name(p) in frames[c] for c in frames)]
    rows: dict[str, dict[str, list]] = {}
    per_piece = []
    started = time.time()
    for piece in pieces:
        entry = {"composer": piece["composer"], "folder": piece["folder"], "start": round(piece["start"], 2)}
        for label, (beats, downbeats) in decoders(frames, piece).items():
            scored = evaluate(piece, np.asarray(beats, float), np.asarray(downbeats, float))
            entry[label] = scored
            for kind, row in scored.items():
                rows.setdefault(f"{label}/{kind}", {}).setdefault("rows", []).append(row)
        per_piece.append(entry)
    overall = {label: asap.summarize(value["rows"]) for label, value in rows.items()}
    for label, summary in overall.items():
        print(f"{label:28s} pulse {summary['pulse_ok']:.3f}  beatF {summary['beat_f1']:.3f}  "
              f"downF {summary.get('downbeat_f1', float('nan')):.3f}  meter {summary['meter_ok']:.3f}"
              + (f"  tempo {summary['tempo_ok']:.3f}" if "tempo_ok" in summary else ""))
    print(f"{len(pieces)} pieces, {time.time() - started:.0f} s")
    if not args.quick:
        OUTPUT.write_text(json.dumps({"checkpoints": args.checkpoints, "overall": overall, "pieces": per_piece},
                                     indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
