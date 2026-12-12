# V16.1 model reference

[Back to the README](../README.md#v161-10-ms-grid-and-onset-transient-branch) · [V16 reference](model-v16.md) · [Older versions](model-versions.md) · [Plan](../v16.1_plan.md)

V16.1 keeps V16's shared frequency-attention encoder (256 log-frequency bands, 128 frequency tokens, two self-attention layers and 88 key queries with the per-head harmonic prior), its four BiGRUs, V15.3's onset-velocity, offset and frame coordination, and the triangular-peak decoder. The architecture identifier is `onsets-dual-logfreq-freq-attention-key-query-transient-10ms-coordinated-four-gru-sustain`. It has **14,029,630 parameters** and checkpoint format **46**.

## Why

On the 16-recording MAESTRO validation benchmark (4 s chunks, 20 ms minimum note), V16 reached 83.32% held-out note F1 against V15.3's 82.69% and ByteDance's 85.17%. Most of the remaining gap to ByteDance is onset F1 (94.06% against 96.45%; 58.5% of missed onsets have velocity ≤ 55) and pedal F1. V16 also lost 0.48 points of onset F1 against V15.3, octave substitutions rose, validation velocity loss rose, and the validation pedal loss began overfitting after epoch 47. V16.1 targets those findings.

## Changes from V16

| Area | V16 | V16.1 |
|---|---|---|
| Prediction grid | hop 320 (20 ms), 301 frames per 6 s | **hop 160 (10 ms)**, 601 frames per 6 s |
| Event targets | ±40 ms triangles | **±50 ms triangles** (11 frames at 10 ms) for onsets, offsets and pedal events |
| Release persistence | 3 frames (60 ms) | **6 frames (60 ms)** |
| Long STFT | 4096 (3.91 Hz bins) | **8192 (1.95 Hz bins)**, same 256 bands (`LogFrequencyScale(8192, 256)`, 4097 × 256) |
| Onset branch input | key readout | key readout **+ transient stem** |
| Onset loss | weight 1 | **weight 2.5**, quiet onsets weighted `1 + (1 − v)` normalised to mean 1 over onset frames |
| Velocity loss | masked MSE on sigmoid | **masked BCE on logits** (same 0.5 scale and onset mask) |
| Pedal branch dropout | 0.2 | **0.35** (readout, GRU and CNN) |
| Weights saved to `.pt` | live | **EMA, decay 0.999** |

## Transient stem

`V161TransientStem` reads the short (2048) log spectrum and its frame-to-frame difference (`Δshort[t] = short[t] − short[t−1]`, frame 0 is 0) as two channels at 256 bands:

1. `FrequencyBandNorm(2, 256)`
2. `NormalizedResidual2DBlock(2 → 16)` with frequency pooling → 128 bands
3. `NormalizedResidual2DBlock(16 → 32)` with frequency pooling → 64 bands
4. 1 × 1 convolution to 16 channels, flattened to 1,024 values per frame
5. `LayerNorm(1024)` → GELU → dropout → `Linear(1024 → 512)`

The final Linear is zero-initialised, so a fresh V16.1 starts with the same onset path as V16 while the LayerNorm still receives gradients. The output is added to the onset branch's key readout before the onset BiGRU. Only the onset branch uses it; velocity is read from the onset branch, so it benefits too. Frame, offset and pedal never see it, which keeps sustain-heavy gradients from swamping the attack evidence.

## EMA

`piano_ml/ema.py` keeps a float32 exponential moving average of every floating-point parameter, including the three threshold parameters. The decay warms up as `min(0.999, (1 + n) / (10 + n))` after `n` optimizer updates, so early epochs are not dragged toward the random initialisation. Buffers are copied from the live model instead of averaged: this keeps the `int64` `num_batches_tracked` counters intact and avoids double-smoothing `FrequencyBandNorm` running statistics.

Validation runs on the EMA weights. `.pt` and `.best-note.pt` store the EMA weights (`"weights": "ema"`); `.last.pt` stores the raw weights, the optimizer and the EMA state with its update count, so resume is exact. Inference and the desktop app load `.pt` unchanged. `--ema-decay 0` turns it off.

## Parameter budget

| Component | Parameters |
|---|---:|
| Shared frequency-attention encoder (unchanged from V16) | 365,376 |
| Transient stem (band norm, two residual blocks, 1 × 1 conv) | 18,800 |
| Transient fusion (LayerNorm 1024 + Linear 1024 → 512) | 526,848 |
| Readouts, BiGRUs, CNNs, heads, coordination, thresholds (unchanged) | 13,118,606 |
| **Total** | **14,029,630** |

The 10 ms grid, 8192 FFT, losses, pedal dropout and EMA add no trainable parameters.

## Memory and runtime

Measured on an RTX 4050 Laptop GPU with cuDNN GRUs, bf16, one optimizer step on six-second windows (slope between batch 1 and 3):

| Model | GB per sample | Projected batch 12 | Projected batch 24 | Step time |
|---|---:|---:|---:|---:|
| V16 (20 ms, 4096) | 0.58 | 7.3 GB | 14.2 GB | 1.0× |
| V16.1 on a 20 ms grid (8192) | 0.66 | 8.2 GB | 16.0 GB | ≈1.1× |
| **V16.1 (10 ms, 8192)** | **1.31** | **≈16.0 GB** | **≈31.8 GB** | **≈2.3×** |

The 8192 FFT costs almost nothing; the 10 ms grid doubles activations. The Colab recipe therefore uses `--batch-size 12 --accumulation-steps 2` (effective batch 24, about 16 GB on a 22 GB L4). That also keeps the band-norm batch close to V16's: `12 × 601 = 7,212` frames against `24 × 301 = 7,224`. Expect about twice V16's epoch time.

## Options

| Option | Default | Range |
|---|---:|---|
| `--onset-loss-weight` | 2.5 | 2–3 |
| `--quiet-onset-weight` | 1.0 | ≥ 0 |
| `--velocity-loss` | `bce` | `mse`, `bce` |
| `--pedal-dropout` | 0.35 | 0.35–0.4 (fresh runs only) |
| `--ema-decay` | 0.999 | 0 (off) or (0, 1) |

All five are V16.1-only, recorded in the checkpoint's `training_config` and history, and fixed for a resumed run.

## Data

V16.1 uses V16's frozen manifest `checkpoints/datasets/maestro-v16-2026-12-04.json` (517 training, 16 validation and 4 test recordings) and the same Colab data archive, `maestro-data-v16.tar`.
