# Version 13 model reference

[README](../README.md) · [Training commands](../README.md#training-commands) · [V12.9 reference](model-v129.md)

V13 is `onsets-dual-stft-dual-gru-sustain`, the default for fresh automatic training. Its default configuration has **19,958,182 trainable parameters**, model version **13** and checkpoint format **25**. It follows the selected concatenation routing around two independent BiGRUs, with a fixed **320-sample / 20 ms hop**.

## Architecture

```mermaid
flowchart TD
    A[16 kHz audio] --> B[Short STFT 2048 / Linear 1025 to 576]
    A --> C[Long STFT 8192 / Linear 4097 to 576]
    B --> D[Concatenate 1152 / project to 576]
    C --> D
    D --> E[Left residual CNN / 576 to 1152 to 576]
    D --> F[Right residual CNN / 576 to 1152 to 576]
    E --> G[Frame BiGRU / 2 layers / 256 per direction]
    F --> H[Event BiGRU / 2 layers / 256 per direction]
    G --> I[LayerNorm 512]
    H --> J[LayerNorm 512]
    I --> K[Concatenate GRU 512 plus left CNN 576]
    E --> K
    J --> L[Concatenate GRU 512 plus right CNN 576]
    F --> L
    K --> M[Frame CNN / 1088 to 256]
    M --> N[Linear frame and velocity heads]
    L --> O[Onset CNN / 1088 to 256]
    L --> P[Offset CNN / 1088 to 256]
    L --> Q[Pedal CNN / 1088 to 256]
    O --> R[Linear 256 to 88 / onset]
    P --> S[Linear 256 to 88 / offset]
    Q --> T[Three Linear 256 to 1 / pedal activity, onset, offset]
```

Both acoustic encoders use the existing full-spectrum per-frame linear projection, LayerNorm, GELU and dropout. Their outputs concatenate before a shared `1152→576` linear projection, LayerNorm, GELU and dropout. No convolution or pooling is added inside the FFT encoders.

Both residual paths receive the identical fused acoustic tensor. Each default path contains one independent residual block with temporal convolutions `576→1152→576`, kernel 3, padding 1, eight-group GroupNorm and dropout. The existing block adds its input to the convolution result and applies GELU. The two residual stacks and two GRUs have independent weights.

Each two-layer bidirectional GRU has **256 hidden units per direction**, with a separate LayerNorm on its 512-feature output. Each branch concatenates its normalized GRU output first and its own raw 576-feature residual-CNN output second. No additional processing is inserted on the bypass before concatenation. Both concatenations contain **1088 features**; custom dimensions use `2 × hidden_size + feature_width`.

The frame output CNN reads only left-path context. Onset, offset and pedal each have an independent CNN reading only right-path context. Each output CNN is a single temporal `1088→256` convolution, kernel 3, padding 1, GroupNorm with eight groups, GELU and dropout. Default dropout is **0.2** in retained blocks and between GRU layers.

Frame and velocity each have a `256→88` linear head after the shared frame CNN. Onset and offset each have their own `256→88` linear. The pedal CNN feeds separate `256→1` activity, onset and offset linears. Outputs remain logits; shared inference applies sigmoid and decodes the completed timeline. Joint note construction happens in decoding. FAN layers are absent.

## Parameter budget and options

| Component | Trainable parameters |
| --- | ---: |
| Short FFT linear encoder | 592,128 |
| Long FFT linear encoder | 2,361,600 |
| Acoustic fusion | 665,280 |
| Two residual CNN paths | 7,972,992 |
| Two BiGRUs and output normalization | 4,929,536 |
| Four output CNNs | 3,345,408 |
| Seven linear heads | 91,235 |
| Learned global thresholds | 3 |
| **Total** | **19,958,182** |

The default is about **0.21% below 20 million**. Feature width is 576, hidden size 256 per direction and head width 256. `--feature-width`, `--hidden-size`, `--short-fft`, `--long-fft` and `--rnn-backend` retain their existing roles.

For V13, `--gru-layers` and `--residual-blocks` set the depth of **both independent paths**. Defaults are two GRU layers and one residual block per path. These options retain their version-specific behavior on older architectures.

The new **`--head-width`** sets all four output-CNN widths, default 256, and is specific to V13. Feature/head widths must be at least 16 and divisible by eight; hidden size must be at least four and divisible by four. All dimensions are saved in checkpoint configuration. Resume restores saved head width; an explicit different width is rejected. `--event-width`, `--event-fan-layers` and `--fan-window` are rejected for V13.

## Timing, targets and training

Both transforms retain centered periodic Hann windows, constant zero padding, full magnitude spectra, fixed scaling by `n_fft/2` and `log1p(10*magnitude)`. FFT computation stays float32 under autocast. Waveform windows are not amplitude-normalized. FFT contexts remain **128 ms / 512 ms**, with **20 ms predictions**.

Each head produces `floor(samples/320)+1` frames, including the endpoint: **201 frames per four-second window**. Inference removes duplicate endpoints and predictions beyond the recording. Loading V13 leaves older models’ timebases unchanged, including V12.8’s 10 ms grid.

The V12.7/V12.9 decoder policy continues: 40 ms triangular note-event half-width, two-frame note-onset/pedal peak separation, three-frame default note-release persistence, two-frame binary pedal-event labels, support offsets −1 through +2, median kernel 3, release-loss dilation kernel 5 and 100 ms pedal-release fallback. Duplicate consolidation keeps its 60 ms radius, 75% valley criterion and strongest-first selection. Local triangular interpolation is bounded to ±0.5 frame / ±10 ms. Minimum durations, note matching, plateaus and recording-boundary behavior remain unchanged.

Sustain targets extend physical key releases through pedal holds, capped at the next strike of the same pitch, before selecting windows. Velocity prediction and all three pedal heads remain supervised. Playback avoids extending already sustained durations twice. Output names remain `frame`, `velocity`, `onset`, `offset`, `pedal`, `pedal_onset` and `pedal_offset`.

Existing weighted BCE, target-weighted soft note-event BCE, release/velocity losses, comparable frame-BCE logging, equal pitch weights and three gradient-trained global thresholds remain. Best checkpoints minimize **validation F1–F5 AvgF loss**. Recognizer/threshold LR starts at **0.0003/0.003**; rates halve after **15 consecutive non-improving epochs**, using absolute 1e-6 tolerance. Early stopping remains disabled.

README commands use **batch 6 × accumulation 2**, effective batch 12, and request **100 initial epochs / 50 additional epochs**. At 131 training recordings and 32 windows per file, each epoch samples **4,192 windows / 699 microbatches / 350 optimizer updates**. The final update has four samples. Validation remains 16 recordings / 256 deterministic windows; the four test recordings remain unchanged. Accumulation retains actual-sample weighting and per-microbatch nonlinear reductions. Dataset contents were not changed by this implementation.

## Checkpoints and application support

V13 saves `piano-v13.pt`, `piano-v13.last.pt` and `piano-v13.history.jsonl`, with version 13 / format 25 and explicit 16 kHz / 320-sample timing. Fresh auto training selects V13. Start randomly or initialize from a compatible V13 checkpoint only. Earlier checkpoints resume their saved architecture; cross-version initialization is rejected.

Desktop discovery prefers a trained V13 best checkpoint once available. Version display, inference/evaluation, playback and all three overlap methods use shared loading. Window/full-recording evaluation uses 50 FPS targets and F1–F5 AvgF. Output probabilities are stitched before one decode pass. The browser-only Site exporter keeps its existing supported architectures.

## Verification and performance limits

On **2026-10-26**, **252 CPU checks passed** in **91.943 seconds**, with no failures, errors or skips. This includes 27 V13 checks and 225 older-model/shared regressions. Default-size four-second forward/backward/AdamW confirms the exact budget, 201 aligned frames and finite nonzero gradients in every trainable parameter, including both GRU directions/layers. Routing tests verify the exact concatenations, bypass survival when recurrent features are zeroed, independent output CNNs, and separation of left/right losses after shared fusion.

Pipeline checks exercise fresh defaults, custom dimensions and head width, initialization/resume, incompatible options, legacy timing/signatures, loss reporting, accumulation, minimum AvgF selection, exact 15-epoch LR timing, requested epoch completion, sustain/pedals, overlap, evaluation, calibrated checkpoints, desktop selection and playback. Every older version command remains unchanged.

A short **RTX 4050 Laptop GPU** float32/native-GRU check passed with **batch 6 × accumulation 2**: two four-second microbatches, 12 samples and one AdamW update took **2.170 seconds**, including gradient checks. Peak PyTorch allocation was **454.3 MiB**, with **526.0 MiB reserved**. These allocator measurements exclude CUDA/context and other-process overhead. They do not measure a full epoch or compare architecture speed.

See [the verification report](../diagnostics/v13-verification.json) and [GPU smoke results](../diagnostics/v13-gpu-smoke.json). Full training and recognition-quality comparison follow separately; improved accuracy is not assumed.
