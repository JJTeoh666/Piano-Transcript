"""CLI: download, train, evaluate and transcribe piano audio."""

import argparse
import json
from pathlib import Path

from .download import download_additional, download_subset, download_validation
from .inference import CHUNK_LENGTHS, transcribe_audio
from .training import train, score
from .model import V15_ARCHITECTURES, V153_MODEL_VERSION, V16_MODEL_VERSION, V161_MODEL_VERSION
from .evaluation import evaluate
from .piano_assets import install_piano
from .bass_data import download_bass
from .middle_data import refresh_middle_training, refresh_high_training


def threshold_list(value: str) -> list[float]:
    try:
        values = sorted(set(float(item) for item in value.split(",")))
        if not values or any(not 0 < item < 1 for item in values):
            raise ValueError
        return values
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use comma-separated thresholds between 0 and 1") from error


def predict(args: argparse.Namespace) -> None:
    result = transcribe_audio(args.audio, args.checkpoint, args.threshold, args.device,
                              min_note_seconds=getattr(args, "min_note_seconds", None),
                              frame_threshold=getattr(args, "frame_threshold", None),
                              onset_threshold=getattr(args, "onset_threshold", None),
                              offset_threshold=getattr(args, "offset_threshold", None),
                              **{key: getattr(args, key) for key in ("release_threshold", "release_ms", "chunk_seconds")
                                 if getattr(args, key, None) is not None})
    content = json.dumps(result, indent=2)
    if args.output:
        Path(args.output).write_text(content + "\n", encoding="utf-8")
        print(f"Wrote {args.output} ({len(result['notes'])} notes, {len(result['chords'])} chord spans)")
    else:
        print(content)


def download(args):
    replace_middle_gb = getattr(args, "replace_middle_gb", None)
    replace_high_gb = getattr(args, "replace_high_gb", None)
    selection_path = getattr(args, "additional_plan", None)
    if selection_path:
        if any(value is not None for value in (replace_middle_gb, replace_high_gb, args.bass_gb,
                                               args.additional_gb, args.validation_total)) or args.train_only or args.dry_run:
            raise ValueError("Use --additional-plan separately from other download modes.")
        return download_additional(args.data, selection_path=selection_path)
    if replace_high_gb is not None:
        if replace_middle_gb is not None or args.bass_gb is not None or args.additional_gb is not None or args.validation_total is not None or args.train_only:
            raise ValueError("Use --replace-high-gb separately from other download modes.")
        return refresh_high_training(args.data, replace_high_gb, dry_run=args.dry_run)
    if replace_middle_gb is not None:
        if args.bass_gb is not None or args.additional_gb is not None or args.validation_total is not None or args.train_only:
            raise ValueError("Use --replace-middle-gb separately from other download modes.")
        return refresh_middle_training(args.data, replace_middle_gb, dry_run=args.dry_run)
    if args.train_only and (args.additional_gb is None or args.bass_gb is not None
                            or args.validation_total is not None):
        raise ValueError("Use --train-only with --additional-gb.")
    if args.bass_gb is not None:
        if args.additional_gb is not None or args.validation_total is not None:
            raise ValueError("Choose only one of --bass-gb, --additional-gb or --validation-total.")
        return download_bass(args.data, args.bass_gb, dry_run=args.dry_run)
    if args.validation_total is not None:
        if args.additional_gb is not None:
            raise ValueError("Choose --validation-total or --additional-gb.")
        return download_validation(args.data, args.validation_total, args.validation_budget_gb, args.seed)
    if args.additional_gb is not None:
        return download_additional(args.data, args.additional_gb, seed=args.seed,
                                   dry_run=args.dry_run, train_only=args.train_only)
    return download_subset(args.data, {"train": args.train, "validation": args.validation, "test": args.test})


def main() -> None:
    parser = argparse.ArgumentParser(description="Identify active piano notes and recognizable chords")
    sub = parser.add_subparsers(dest="command", required=True)
    piano = sub.add_parser("download-piano", help="Install Salamander grand piano samples and a portable playback runtime")
    piano.set_defaults(func=lambda args: install_piano())
    dl = sub.add_parser("download", help="Fetch a small MAESTRO v3 subset")
    dl.add_argument("--data", default="data/maestro")
    dl.add_argument("--train", type=int, default=8)
    dl.add_argument("--validation", type=int, default=2)
    dl.add_argument("--test", type=int, default=2)
    dl.add_argument("--additional-gb", type=float, help="Add this many GB of usable files using a random, size-limited selection")
    dl.add_argument("--additional-plan", help="Fetch exactly the archive members in a saved additional download plan")
    dl.add_argument("--train-only", action="store_true", help="With --additional-gb, spend the entire budget on official training pairs")
    dl.add_argument("--bass-gb", type=float, help="Add this many GB of official training pairs ranked by rare bass-note coverage")
    dl.add_argument("--replace-middle-gb", type=float, help="Replace this many GB of active training recordings with new pairs rich in MIDI 30-68; keep old files as inactive backups")
    dl.add_argument("--replace-high-gb", type=float, help="Replace this many GB of active training recordings with new pairs rich in notes above G4 (MIDI 68-108); retain inactive backups")
    dl.add_argument("--dry-run", action="store_true", help="With budgeted download modes, save a plan without downloading audio files")
    dl.add_argument("--validation-total", type=int, help="Expand only the official validation split to this many local recordings")
    dl.add_argument("--validation-budget-gb", type=float, default=1.0, help="Additional validation download limit; default 1 GB")
    dl.add_argument("--seed", type=int, default=42)
    dl.set_defaults(func=download)
    tr = sub.add_parser("train", help="Train a PyTorch piano note model")
    tr.add_argument("--data", default="data/maestro")
    tr.add_argument("--dataset-manifest", help="Verify frozen dataset inventory and SHA256 fingerprints before training")
    tr.add_argument("--output", help="Defaults to piano-v15.pt for fresh auto training; older architectures retain their versioned names")
    tr.add_argument("--architecture", choices=("auto", "frame", "onsets", "onsets-calibrated", "onsets-recurrent", "onsets-recurrent-global", "onsets-multires-global", "onsets-multires-balanced", "onsets-fourier-recurrent", "onsets-triple-residual-recurrent", "onsets-cqt-harmonic-recurrent", "onsets-stft-cqt-harmonic-recurrent", "onsets-stft-fan-sustain-recurrent", "onsets-dual-stft-sustain-recurrent", "onsets-dual-stft-split-fan-sustain", "onsets-dual-stft-parallel-fan-sustain", "onsets-dual-stft-separate-fan-sustain", "onsets-dual-stft-separate-fan-sustain-large", "onsets-dual-stft-pregru-residual-fan-sustain", "onsets-dual-stft-linear-pregru-residual-fan-sustain", "onsets-dual-stft-linear-heads-fan-sustain", "onsets-dual-stft-linear-heads-sustain", "onsets-dual-stft-linear-heads-sustain-10ms", "onsets-long-stft-linear-heads-sustain", "onsets-dual-stft-dual-gru-sustain", "onsets-dual-stft-triple-gru-sustain", "onsets-single-stft-triple-gru-sustain", "onsets-dual-stft-triple-gru-no-bypass-sustain", "onsets-dual-stft-four-gru-no-bypass-sustain", "onsets-single-stft-four-gru-no-bypass-sustain", "onsets-single-stft-four-gru-plain-cnn-sustain", "onsets-single-stft-four-residual-four-gru-sustain", "onsets-single-logmel-four-residual-four-gru-sustain", "onsets-dual-logmel-four-residual-four-gru-sustain", "onsets-single-logmel-projected-four-residual-four-gru-sustain", "onsets-dual-stft-separate-cnn-sustain", "onsets-dual-logmel-coordinated-four-gru-sustain", "onsets-dual-logmel-narrow-orthogonal-coordinated-four-gru-sustain", "onsets-dual-logmel-orthogonal-coordinated-four-gru-sustain", "onsets-dual-logmel-identity-orthogonal-coordinated-four-gru-sustain", "onsets-dual-logmel-normalized-skip-orthogonal-coordinated-four-gru-sustain", *V15_ARCHITECTURES), default="auto",
                    help="Auto resumes the saved architecture, or creates V15 (dual log-frequency, four-stage 2D residual CNNs, coordinated offset/frame corrections, fixed 0.5 thresholds, warmup+cosine LR, decoupled weight decay, 20 ms) for a fresh run; V8 resumes continue as V8.1")
    tr.add_argument("--init-from", help="Transfer the compatible recognizer (or CNN features); optimizer and epoch start fresh")
    tr.add_argument("--init-v14", help="V14.2 only: copy matching V14 acoustic weights and initialize zero corrections with a fresh optimizer; mutually exclusive with --resume/--init-from")
    tr.add_argument("--freq-bins", type=int, help="V15/V15.2/V15.3/V16 log-frequency bins per FFT, default 256; positive multiple of 16")
    tr.add_argument("--cnn2d-channels", type=int, nargs=4, metavar=("C1", "C2", "C3", "C4"),
                    help="Stage channels: V15 defaults to 32 48 64 96, V15.2 to 32 64 96 128; V16 reads them as stem 1, stem 2, attention width and per-key readout width, default 32 64 96 16; each a positive multiple of eight")
    tr.add_argument("--amp", choices=("auto", "none", "bf16", "fp16"), default="auto",
                    help="V15/V15.2 auto enables BF16 or FP16 on CUDA and FP32 on CPU. Earlier models default to FP32. Resume restores saved precision.")
    tr.add_argument("--cnn-hidden-width", type=int, help="V14.3/V14.4/V14.5/V14.6 first task-CNN intermediate width; defaults 1.5x/2x/2x/2x feature width (768/1024/1024/1024)")
    tr.add_argument("--orthogonal-weight", type=float, help="Soft filter-orthogonality multiplier for V14.3/V14.4/V14.5/V14.6/V15 (not V16), defaults 0.001/0.003/0.006/0.004/0.002; zero disables; restored on resume")
    tr.add_argument("--offset-refine-width", type=int, help="V14.2/V14.3/V14.4/V14.5/V14.6/V15/V15.3/V16 offset correction CNN width, default 128; at least 16 and divisible by eight")
    tr.add_argument("--onset-refine-hidden", type=int, help="V15.3/V16 single-layer onset-velocity correction GRU hidden units per direction, default 128; at least four and divisible by four")
    tr.add_argument("--frame-refine-hidden", type=int, help="V14.2+ single-layer correction GRU hidden units per direction, default 128; at least four and divisible by four")
    tr.add_argument("--hidden-size", type=int, help="Fresh GRU width per direction: V14.2/V14.1/V14/V13.8 224 (four GRUs); V12.10 224; V13.5/V13.6/V13.7 224 (four GRUs); V13.4 192 (four GRUs); V13.3 224 (three paths); V13.1/V13.2 192 (three paths); V13 256 (both paths); V12.9/V12.8/V12.7 340; V12.6 336; V12.5 304; V12.4 288; V12.3 336; V12.2/V11/V11.1 224; V12/V12.1 256; V10/V10.1 128; V8.1/V9 192; initialization restores compatible source dimensions")
    tr.add_argument("--gru-layers", type=int, help="Fresh GRU layers: V14.2/V14.1/V14/V13.8/V13.4/V13.5/V13.6/V13.7 (four GRUs), V13.1/V13.2/V13.3 (three paths), V13 (both paths), V12 family and older models default 2; V11/V11.1 4; initialization restores source layers")
    tr.add_argument("--conv-steps", type=int, help="Shared convolution refinement steps; default 3 for recurrent architectures")
    tr.add_argument("--feature-width", type=int, help="Acoustic feature width: V15/V15.2 projection and GRU input 512; V14.6/V14.4/V14.3/V14.2/V14 512 per mel branch and CNN output; V14.5 512 per mel branch with 1024-wide identity CNNs; V14.1 512 CNN output with twice as many mel bands; V12.10 384; V13.1/V13.2/V13.3/V13.4/V13.5/V13.6/V13.7 512; V13 576; V12.9/V12.8/V12.7 680; V12.6 672; V12.5 608; V12.3/V12.4 576; V12.2/V12.1/V12/V11/V11.1/V8.1/V9 384; V10/V10.1 200; V9+ require at least 16 and a multiple of eight")
    tr.add_argument("--residual-blocks", type=int, help="V14.2/V14.1/V14/V13.8/V13.7 residual count in each of four independent CNN stacks; V13.6 plain CNN block count (legacy option name); V13.4/V13.5 residual count in each of three independent CNN stacks; V13/V13.1/V13.2/V13.3 count in each independent path; V12.4/V12.5/V12.6/V12.7/V12.8/V12.9 pre-GRU residual count; earlier V12 frame-path count; V11/V11.1 main residual count; default 1")
    tr.add_argument("--head-width", type=int, help="V14.2/V14.1/V14/V13/V13.1/V13.2/V13.3/V13.4/V13.5/V13.6/V13.7 output CNN width for frame, onset, offset and pedal; V14.2/V14.1/V14/V13.8/V13.3/V13.4/V13.5/V13.6/V13.7 default 288, earlier V13 models 256; at least 16 and divisible by eight")
    tr.add_argument("--event-width", type=int, help="Event width: V12.10 direct event CNN output 192 (at least 16, divisible by eight); V12 768 (at least 4); V12.1 256, V12.2 192, V12.3/V12.4 288, V12.5 304, V12.6 FAN/skip width 336 (at least 16, divisible by eight); unsupported for V12.7/V12.8/V12.9 and all V13-family models")
    tr.add_argument("--event-fan-layers", type=int, help="V12 through V12.6 stacked event FAN projections, default 2; unsupported for V12.10/V12.7/V12.8/V12.9 and all V13-family models")
    tr.add_argument("--fourier-modes", type=int, help="V8.1 retained temporal Fourier modes including DC, default 9; specific to onsets-fourier-recurrent")
    tr.add_argument("--fourier-layers", type=int, help="V8.1 trainable Fourier mixing blocks, default 2; specific to onsets-fourier-recurrent")
    tr.add_argument("--long-fft", type=int, help="Long FFT size: V15.3/V16 default 4096; V6–V10, V11.1, V12+ and V15/V15.2 default 8192; unsupported for single-FFT V14.1/V13.8/V13.2/V13.5/V13.6/V13.7; V11 uses --fan-window")
    tr.add_argument("--short-fft", type=int, help="V10.1/V11/V11.1/V12 through V12.8/V13/V13.1/V13.3/V13.4 short STFT size, default 2048; unsupported for V12.9 and single-FFT V14.1/V13.8/V13.2/V13.5/V13.6/V13.7")
    tr.add_argument("--fan-window", type=int, help="Fresh V11 centered raw FAN context in samples, default 8192 (512 ms at 16 kHz)")
    tr.add_argument("--release-frames", type=int, help="Consecutive inactive frames needed to end a note; default 6 for V12.8 (10 ms), 3 for V13.4/V13.3/V13.2/V13.1/V13/V12.9 and earlier multiresolution models (20 ms)")
    tr.add_argument("--bass-sampling", type=float, help="Optional fraction of windows anchored on bass notes; default 0 for all versions")
    tr.add_argument("--bass-max-note", type=int, help="Highest MIDI pitch for bass sampling, default 47 (B2)")
    tr.add_argument("--treble-sampling", type=float, help="Optional fraction anchored on treble notes; default 0; bass + middle + treble must be <= 1")
    tr.add_argument("--middle-sampling", type=float, help="Optional fraction anchored in the middle focus range; default 0 for all versions")
    tr.add_argument("--middle-min-note", type=int, help="Inclusive lower MIDI pitch for middle focus (default 30)")
    tr.add_argument("--middle-max-note", type=int, help="Inclusive upper MIDI pitch for middle focus (default 68)")
    tr.add_argument("--treble-min-note", type=int, help="Lowest MIDI pitch for treble sampling, default 84 (C6)")
    tr.add_argument("--edge-loss-weight", type=float, help="Optional error multiplier on bass/treble keys; default 1 for equal pitch weighting")
    tr.add_argument("--middle-loss-weight", type=float, help="Optional error multiplier on middle keys; default 1 for equal pitch weighting")
    tr.add_argument("--offset-loss-weight", type=float, help="Offset loss scale: v6–v12 default 1; older models 0.5")
    tr.add_argument("--release-loss-weight", type=float, help="Additional frame loss around releases: v6–v12 default 0.25; older models 0")
    tr.add_argument("--threshold-calibration", choices=("training", "validation"),
                    help="V7–V12 use gradient training calibration; v6 defaults to decoded validation calibration; older models use smooth training calibration")
    tr.add_argument("--calibration-values", type=threshold_list,
                    help="Global validation candidates for each head, default 0.35,0.5,0.65,0.8; also includes current parameters")
    tr.add_argument("--calibration-every", type=int,
                    help="Full validation threshold search every N epochs, default 5; 1 searches every epoch. Current thresholds are evaluated every epoch")
    threshold_mode = tr.add_mutually_exclusive_group()
    threshold_mode.add_argument("--thresholds-only", dest="thresholds_only", action="store_true",
                               help="Train learned thresholds while freezing the pretrained recognizer")
    threshold_mode.add_argument("--joint-training", dest="thresholds_only", action="store_false",
                               help="Train the recognizer and learned thresholds together")
    tr.set_defaults(thresholds_only=None)
    threshold_learning = tr.add_mutually_exclusive_group()
    threshold_learning.add_argument("--freeze-thresholds", dest="freeze_thresholds", action="store_true",
                                   help="Hold current/saved cutoffs fixed (random on a fresh model); use --fixed-thresholds for explicit values")
    threshold_learning.add_argument("--learn-thresholds", dest="freeze_thresholds", action="store_false",
                                   help="Learn threshold parameters alongside the recognizer")
    tr.set_defaults(freeze_thresholds=None)
    tr.add_argument("--fixed-thresholds", nargs=3, type=float, metavar=("FRAME", "ONSET", "OFFSET"),
                    help="Initialize and freeze three global cutoffs, each strictly between 0.05 and 0.95; restored on resume; fresh V15/V14.6/V14.5/V14.4/V14.3/V14.2/V14.1/V14/V13.8/V12.10 defaults to 0.5/0.5/0.5 unless an explicit threshold mode is given")
    tr.add_argument("--initial-thresholds", nargs=3, type=float, metavar=("FRAME", "ONSET", "OFFSET"),
                    help="Explicit initial learnable cutoffs for a fresh or initialized experiment; cannot be used on resume")
    tr.add_argument("--reference-thresholds", nargs=3, type=float, metavar=("FRAME", "ONSET", "OFFSET"),
                    help="Also report validation note scores at these fixed cutoffs using the same predictions; fixed runs default to their own cutoffs")
    tr.add_argument("--threshold-lr", type=float, help="Threshold parameter LR; fresh V7–V12 default 0.003, older models 0.01")
    tr.add_argument("--threshold-loss-weight", type=float, help="Smooth threshold loss multiplier (V11–V12 pitch F1–F5, V8.1–V10.1 F0–F3, V7 F0/F3); default 1")
    tr.add_argument("--threshold-temperature", type=float, help="Smooth decision temperature; default 0.1")
    tr.add_argument("--threshold-regularization", type=float, help="Pull thresholds toward initial values; default 0.05")
    tr.add_argument("--rnn-backend", choices=("auto", "native", "cudnn"), default="auto",
                    help="Auto uses native GPU recurrence on Windows nightly PyTorch builds")
    tr.add_argument("--epochs", type=int, default=10)
    tr.add_argument("--resume", help="Checkpoint to continue; --epochs is the number of additional epochs")
    tr.add_argument("--model-version", choices=(V153_MODEL_VERSION, V16_MODEL_VERSION, V161_MODEL_VERSION),
                    help="V15.3 uses reflect-padded 2048/4096 log-freq frontend, per-band norm, onset-velocity coordination, and six-second training/inference. V16 keeps that frontend, decoder and coordination but replaces the four 2D CNN pyramids with one shared frequency-attention encoder and 88 learned key queries. V16.1 runs V16 on a 10 ms grid with an 8192 long FFT, an onset/velocity transient stem, weighted onset/velocity losses, pedal dropout and EMA weights.")
    tr.add_argument("--onset-loss-weight", type=float, help="V16.1 onset loss multiplier, 2-3; default 2.5")
    tr.add_argument("--quiet-onset-weight", type=float, help="V16.1 extra onset weight for quiet notes: 1 + w*(1 - velocity), normalised; default 1")
    tr.add_argument("--velocity-loss", choices=("mse", "bce"), help="V16.1 velocity objective; default bce")
    tr.add_argument("--pedal-dropout", type=float, help="V16.1 pedal-branch dropout, 0.35-0.4; default 0.35")
    tr.add_argument("--ema-decay", type=float, help="V16.1 EMA weight decay; default 0.999, 0 disables. Validation and .pt use EMA weights")
    tr.add_argument("--reset-optimizer", action="store_true", help="Resume weights with a fresh optimizer")
    tr.add_argument("--reset-early-stopping", action="store_true", help="Legacy option: reset non-improvement and scheduler counts while preserving the best-score target")
    tr.add_argument("--batch-size", type=int, help="Physical training batch size; fresh V15/V15.2 default 16, earlier versions 4")
    tr.add_argument("--accumulation-steps", type=int,
                    help="Microbatches per optimizer update; fresh default 1, restored on resume. V13.4/V13.3/V13.2/V13.1 commands use batch-size 12 and accumulation-steps 1; V13/V12.8/V12.9 commands retain batch-size 6 and accumulation-steps 2; both give effective batch 12")
    tr.add_argument("--seconds", type=float, help="Training window duration. Defaults to 6 for V15.3/V16/V16.1 and 4 otherwise.")
    tr.add_argument("--window-sampling", choices=("uniform", "stratified-jitter"),
                    help="Opt-in deterministic clip sampling; stratified-jitter draws one start from each time bin. Resume restores the saved policy; omission preserves legacy sampling.")
    tr.add_argument("--windows-per-file", type=int, default=32)
    tr.add_argument("--max-files", type=int)
    tr.add_argument("--positive-weight", type=float, help="Frame loss positive weight; default 2 for V15.3/V16, 5 for other onsets models, 20 for frame")
    tr.add_argument("--event-weight", type=float, help="Onset/offset positive weight; default 4 for V15.3/V16, 10 otherwise")
    tr.add_argument("--lr", type=float, help="Default 0.0003 for onsets; resume preserves saved LR unless specified")
    tr.add_argument("--lr-schedule", choices=("auto", "plateau", "cosine"), default="auto",
                    help="Auto selects warmup+cosine decay for fresh V15/V15.2/V14.6 and validation plateau halving for earlier models; restored on resume")
    tr.add_argument("--lr-warmup-epochs", type=int, default=None,
                    help="Linear LR warmup epochs for --lr-schedule cosine; fresh V15/V14.6 default min(5, lr_horizon); restored on resume")
    tr.add_argument("--lr-min", type=float, default=None,
                    help="Minimum LR floor; fresh cosine default 1e-5, plateau default 1e-6; restored on resume")
    tr.add_argument("--lr-horizon", type=int, default=None,
                    help="Total epoch horizon for cosine decay; defaults to --epochs on fresh start (use 100 for 1-epoch Colab preflights); restored on resume")
    tr.add_argument("--weight-decay", type=float, default=None,
                    help="AdamW weight decay; fresh V15/V14.6 default 0.001, earlier models 0.0001; restored on resume")
    tr.add_argument("--weight-decay-policy", choices=("auto", "all_recognizer", "decoupled_2d_only"), default="auto",
                    help="Auto applies weight decay only to 2D+ recognizer weights (0 on biases/norms) for fresh V15/V14.6, and all recognizer params for earlier models; restored on resume")
    tr.add_argument("--patience", type=int, default=0, help="Legacy compatibility option; ignored. Training runs all requested epochs")
    tr.add_argument("--lr-patience", type=int, default=None,
                    help="Consecutive non-improving epochs before halving LR under plateau scheduling; fresh V12+/V11.1 default 15, older versions 3; omitted on resume restores saved scheduler")
    tr.add_argument("--selection-metric", choices=("auto", "avgf_loss", "f1", "onset_f1", "note_f1", "note_f_avg", "note_macro_f03", "note_macro_f0123"), default="auto",
                    help="Auto selects decoded note_f_avg for V15/V15.2/V14.6, minimum validation AvgF loss for V8.1–V14.5, macro F0/F3 for V7, mean note F0..F4 for older onset models, or frame F1")
    tr.add_argument("--thresholds", type=threshold_list, help="Legacy shared frame/onset sweep")
    for head in ("frame", "onset", "offset"):
        tr.add_argument(f"--{head}-thresholds", type=threshold_list,
                        help=f"Independent {head} threshold candidates, comma-separated")
    tr.add_argument("--min-note-seconds", type=float)
    augmentation = tr.add_mutually_exclusive_group()
    augmentation.add_argument("--augment", dest="augment", action="store_true")
    augmentation.add_argument("--no-augment", dest="augment", action="store_false")
    tr.set_defaults(augment=None)
    tr.add_argument("--training-profile", choices=("legacy", "v13.8.1"),
                    help="v13.8.1 gain policy for V13.8 and V14 through V15: peak-protected per-clip random gain; fresh V15/V14.6/V14.5/V14.4/V14.3/V14.2/V14.1/V14 defaults to this profile, resume restores saved profile")
    tr.add_argument("--gain-db", nargs=2, type=float, metavar=("MIN", "MAX"),
                    help="v13.8.1/V14/V14.1 gain range in dB, default -12 6; cannot change on resume")
    tr.add_argument("--seed", type=int, help="Fresh runs choose a random seed; supply an integer to repeat initialization")
    tr.add_argument("--workers", type=int, default=0)
    tr.add_argument("--device", default="auto")
    tr.set_defaults(func=train)
    ev = sub.add_parser("evaluate", help="Frame and note metrics; calibrate thresholds on validation data")
    ev.add_argument("--data", default="data/maestro")
    ev.add_argument("--checkpoint", required=True)
    ev.add_argument("--split", choices=("validation", "test"), default="test")
    ev.add_argument("--max-files", type=int)
    ev.add_argument("--windows-per-file", type=int, default=16)
    ev.add_argument("--batch-size", type=int, default=4)
    ev.add_argument("--workers", type=int, default=0)
    ev.add_argument("--device", default="auto")
    ev.add_argument("--seconds", type=float, default=4.0)
    ev.add_argument("--threshold", type=float, help="Legacy shared frame/onset override")
    ev.add_argument("--thresholds", type=threshold_list, help="Legacy shared frame/onset sweep; validation only")
    for head in ("frame", "onset", "offset"):
        ev.add_argument(f"--{head}-threshold", type=float, help=f"Override just the {head} threshold")
        ev.add_argument(f"--{head}-thresholds", type=threshold_list,
                        help=f"Sweep independent {head} values; validation only")
    ev.add_argument("--selection-metric", choices=("auto", "avgf_loss", "f1", "onset_f1", "note_f1", "note_f_avg", "note_macro_f03", "note_macro_f0123"), default="auto",
                    help="Auto selects minimum validation AvgF loss for V8.1–V12, macro F0123 for legacy V8, macro F0/F3 for V7, or older models' note/frame scores")
    ev.add_argument("--min-note-seconds", type=float)
    ev.add_argument("--release-threshold", type=float, help="Separate activity cutoff for ending notes; defaults to checkpoint or frame threshold")
    ev.add_argument("--release-ms", type=float, help="Inactive-frame persistence in milliseconds; defaults to checkpoint or legacy persistence")
    ev.add_argument("--full-recordings", action="store_true", help="Evaluate complete recordings without clip boundaries")
    ev.add_argument("--volume-stress-db", nargs="+", type=float,
                    help="Separate validation-only full-recording attenuation diagnostics, e.g. 0 -6 -12 -18; stored thresholds only")
    ev.add_argument("--context-seconds", type=float, help="Inference context per side; existing model default when omitted")
    ev.add_argument("--chunk-seconds", type=float, choices=CHUNK_LENGTHS, help="Full-recording inference chunk length; defaults to the checkpoint's length")
    ev.add_argument("--overlap-blend", choices=("crop", "weighted", "equal"), default="crop")
    ev.add_argument("--calibrate-output", help="Save a checkpoint with the chosen validation threshold")
    ev.add_argument("--tune-thresholds", action="store_true",
                    help="Tune three global cutoffs on validation decoded note F1 including offsets; requires a separate --calibrate-output")
    ev.add_argument("--calibration-values", type=threshold_list,
                    help="With --tune-thresholds, independent candidates for each head; defaults to 0.15,0.25,...,0.85 plus current values")
    ev.add_argument("--output", help="Save evaluation report JSON")
    ev.add_argument("--pitch-output", help="Save per-pitch metrics as CSV; --output also creates a .pitches.csv report automatically")
    ev.set_defaults(func=evaluate)
    comparison = sub.add_parser("compare", help="Explicit cached full-recording validation comparison; V12.2 onward by default")
    comparison.add_argument("--data", default="data/maestro")
    comparison.add_argument("--checkpoints", nargs="+", default=[], help="Evaluate only these checkpoints and update the all-models report; omitted means discover all models")
    comparison.add_argument("--extend-report", help="Reuse results from this completed comparison JSON and evaluate only explicit --checkpoints")
    comparison.add_argument("--output-dir", default="diagnostics/comparisons/all-models",
                            help="Full results update all-models by default; smoke checks use smoke-latest. Supply another directory for a separate report.")
    comparison.add_argument("--device", default="auto")
    comparison.add_argument("--chunk-seconds", type=float, choices=CHUNK_LENGTHS,
                            help="Inference chunk length for all checkpoints; defaults to 4 for comparison with historical results")
    comparison.add_argument("--context-seconds", type=float,
                            help="Inference context per side in seconds; defaults to 1.0 for comparison with historical results")
    comparison.add_argument("--overlap-blend", choices=("crop", "weighted", "equal"),
                            help="Inference overlap stitching mode; defaults to weighted for comparison with historical results")
    comparison.add_argument("--min-note-seconds", type=float,
                            help="Override minimum decoded note duration in seconds for a separate comparison report")
    comparison.add_argument("--cache-dir",
                            help="Optional shared directory for verified probability caches")
    comparison.add_argument("--max-files", type=int, help="Limit recordings for smoke checks; results cannot select experiments")
    comparison.add_argument("--smoke-seconds", type=float, help="Use only the start of each recording; results are labelled smoke")
    from .comparison import compare
    comparison.add_argument("--release-threshold", type=float, help="Override note-release activity cutoff for selected checkpoints")
    comparison.add_argument("--release-ms", type=float, help="Override note-release persistence in milliseconds")
    comparison.set_defaults(func=compare)
    experiment = sub.add_parser("experiments", help="Prepare frozen-data training commands without executing them")
    experiment.add_argument("--comparison", required=True)
    experiment.add_argument("--data", default="data/maestro")
    experiment.add_argument("--output-dir", default="checkpoints/controlled")
    experiment.add_argument("--experiment", choices=("positive-weight", "window-sampling"), default="positive-weight")
    experiment.add_argument("--batch-size", type=int, default=12, help="Shared physical batch for both prepared runs; use 6 with accumulation 2 if preflight fails")
    experiment.add_argument("--accumulation-steps", type=int, default=1)
    experiment.add_argument("--run", help="Select a particular completed run; window-sampling defaults to piano-v14")
    from .experiments import prepare, assess
    experiment.set_defaults(func=prepare)
    assessment = sub.add_parser("assess-experiments", help="Assess the seed-42 and three-seed improvement gates")
    assessment.add_argument("--reports", required=True, nargs="+")
    assessment.add_argument("--experiment", choices=("positive-weight", "window-sampling"), default="positive-weight")
    assessment.set_defaults(func=assess)
    study = sub.add_parser("decoder-study", help="Study V14 endings using verified cached probabilities; never runs model inference")
    study.add_argument("--comparison", default="diagnostics/comparisons/all-models/comparison.json")
    study.add_argument("--data", default="data/maestro")
    study.add_argument("--run", default="piano-v14")
    study.add_argument("--output-dir", default="diagnostics/comparisons/v14-duration")
    study.add_argument("--max-files", type=int, help="Limit to a bounded smoke study; at least two")
    study.add_argument("--smoke-seconds", type=float, help="Limit cached timelines for smoke checks")
    study.add_argument("--calibrate-output", help="Separate inference checkpoint after full-validation calibration; existing files are protected")
    from .duration_study import run_study
    study.set_defaults(func=run_study)
    pr = sub.add_parser("predict", help="Output timed note events and chord spans as JSON")
    pr.add_argument("audio", help="16-bit PCM WAV recording of a solo piano")
    pr.add_argument("--checkpoint", required=True)
    pr.add_argument("--output")
    pr.add_argument("--threshold", type=float, help="Legacy shortcut overriding both frame and onset")
    for head in ("frame", "onset", "offset"):
        pr.add_argument(f"--{head}-threshold", type=float, help=f"Override just the {head} threshold; default from checkpoint")
    pr.add_argument("--min-note-seconds", type=float)
    pr.add_argument("--chunk-seconds", type=float, choices=CHUNK_LENGTHS, help="Override the checkpoint's inference chunk length")
    pr.add_argument("--release-threshold", type=float, help="Separate activity cutoff for ending notes; defaults to checkpoint or frame threshold")
    pr.add_argument("--release-ms", type=float, help="Inactive-frame persistence in milliseconds; defaults to checkpoint or legacy persistence")
    pr.add_argument("--device", default="auto")
    pr.set_defaults(func=predict)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
