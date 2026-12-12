# V16 frequency-attention key-query recognizer

The follow-up [V16.1](model-v161.md) moves to a 10 ms grid, an 8192 long FFT and a dedicated onset/velocity transient stem.

V16 keeps everything around V15.3's acoustic encoder: the 2,048 / 4,096 reflect-padded STFTs, 256 log-frequency bands, `FrequencyBandNorm`, the four BiGRUs, onset-velocity / offset / frame coordination, triangular pedal events, loss weights, the 20 ms grid and the decoder. It replaces V15.3's four 2D CNN pyramids, which pool 256 bands down to 16 before flattening, with **one shared encoder that keeps frequency detail until each piano key reads the spectrum**. The architecture identifier is `onsets-dual-logfreq-freq-attention-key-query-coordinated-four-gru-sustain`. It has **13,483,982 parameters** and checkpoint format **45**.

The change tests one idea: each key should be able to collect evidence from its fundamental and its partials before the time model runs. Hop, labels, decoder and training recipe stay fixed, so a comparison with V15.3 on the same data measures the encoder change.

## From samples to notes

| Shared encoder stage | Output for six seconds, excluding batch |
|---|---|
| Short + long log spectra (as V15.3) | 2 × 256 bands × 301 frames |
| Per-band normalization | 2 × 256 × 301 |
| Stem 1: two 3×3 residual convolutions, no pooling | 32 × 256 × 301 |
| Stem 2: two 3×3 residual convolutions, pool frequency once | 64 × 128 × 301 |
| Frequency tokens: linear 64 → 96, plus learned band positions | 301 frames × 128 tokens × 96 |
| Two pre-norm frequency self-attention layers (4 heads, FFN 192) | 301 × 128 × 96 |
| 88 learned key queries, cross-attention over the 128 tokens | 301 × 88 keys × 96 |
| Per-key residual feed-forward | 301 × 88 × 96 |

After one frequency pooling there are 128 tokens across 8.2 octaves, about 1.3 per semitone. V15.3 had 16 positions, about two per octave, when it flattened.

Each key query's attention logits get an additive, per-head **harmonic bias** (4 × 88 × 128): a fixed prior plus a learnable, zero-initialised delta. In the three harmonic-guided heads the prior is 0 on the key's fundamental and falls by a Gaussian in semitones (σ = 1); partials 2–8 start at −0.3 per partial step (−0.3 … −2.1), so bass keys can reach harmonics 5–8 where their energy is strongest. Partials above 8 kHz are left out, and everything else starts at a soft −3.5 floor so gradients still reach those bins. The fourth head is open (all 0) for broadband hammer attacks and resonance. The delta, the frequency positions and the key queries are excluded from AdamW weight decay, so decay cannot erode the prior.

Each task (frame, pedal, offset, onset) has its own readout. A per-key linear layer maps each 96-wide key token to 16 values. The 88 × 16 values are flattened, joined with the mean frequency token (96), and projected 1,504 → 512 with LayerNorm, GELU and dropout. That 512-wide vector per frame goes into the task's BiGRU exactly as in V15.3. Pedal reads the same key tokens, and the mean-token summary carries broadband evidence for it.

## Parameter budget

| Component | Parameters |
|---|---:|
| Shared frequency-attention encoder | 365,376 |
| Four key readouts and projections | 3,092,544 |
| Four main BiGRUs and LayerNorms | 7,594,496 |
| Four output CNNs | 1,551,744 |
| Seven acoustic heads | 102,595 |
| Onset-velocity, offset and frame corrections | 777,224 |
| Three thresholds | 3 |
| **Total** | **13,483,982** |

V15.3 has 14,219,470 parameters. In a measured training step (RTX 4050 Laptop, batch 8, six-second windows, bf16), V16 peaked at **10.24 GB** and took **11.9 s** per step, against **11.76 GB** and **17.8 s** for V15.3. Both exceed the 6 GB card and spill into shared memory, so these numbers are only a relative comparison. Use Colab for full runs.

## Training

`--model-version 16` selects V16 and its V15.3-equivalent defaults: six-second windows and inference chunks, `--positive-weight 2 --event-weight 4`, 2,048 / 4,096 STFTs, fixed 0.5 thresholds, cosine schedule, `note_f_avg` selection and decoupled 2D weight decay. `--cnn2d-channels` here means **stem 1, stem 2, attention width, per-key readout width** (default `32 64 96 16`). Each value must be divisible by eight. The four attention heads and two attention layers are fixed and saved with the checkpoint.

V16 has no orthogonal-filter penalty, because there are no per-task kernels to decorrelate. `--orthogonal-weight` other than zero is rejected. Initialization is version-isolated: start fresh or resume a V16 checkpoint.

The dataset manifest is `checkpoints/datasets/maestro-v16-2026-12-04.json`, with **517 training recordings** (53.7% of MAESTRO v3's 962), plus the same 16 validation and 4 test recordings as V15.3. It contains V15.3's 455 training recordings plus 62 new ones from the 2026-12-04 download (seed `1604`). On Colab, extract `maestro-data-v16.tar` (all 537 pairs, 29.7 GB).

Commands are in the README: [V16 Colab cells](../README.md#v16-frequency-attention-key-queries) and [local training commands](../README.md#training-commands).

## How to judge it

Compare V16 against V15.3 **retrained on the same 517-recording manifest**. Otherwise the data change and the architecture change are confounded. Score both with the same note-end policy (minimum note 20 ms) and six-second chunks. Track register recall and octave substitutions (the 42 of 1,378 missed bass and treble strikes seen in V15.3) alongside held-out note F1. Treat the 16 validation recordings as development evidence. Use a larger slice of the official test split for the final decision.
