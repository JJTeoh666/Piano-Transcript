# Version 13.1 model reference

[README](../README.md) · [Training commands](../README.md#training-commands) · [V13 reference](model-v13.md)

V13.1 is `onsets-dual-stft-triple-gru-sustain`, the default architecture for fresh automatic training. Its default configuration contains **19,888,998 total parameters**, model version **13.1** and checkpoint format **26**. Three independent recurrent paths specialize in frame/velocity, offset/pedal and onset predictions. Timing remains fixed at **320 samples / 20 ms**.

## Architecture

```mermaid
flowchart TD
    A[16 kHz audio] --> B[Short STFT 2048 / Linear 1025 to 512]
    A --> C[Long STFT 8192 / Linear 4097 to 512]
    B --> D[Concatenate 1024 / project to 512]
    C --> D
    D --> E[Frame residual CNN / 512 to 1024 to 512]
    D --> F[Duration residual CNN / 512 to 1024 to 512]
    D --> G[Onset residual CNN / 512 to 1024 to 512]
    E --> H[Frame BiGRU / 2 layers / 192 per direction]
    F --> I[Duration BiGRU / 2 layers / 192 per direction]
    G --> J[Onset BiGRU / 2 layers / 192 per direction]
    H --> K[LayerNorm 384]
    I --> L[LayerNorm 384]
    J --> M[LayerNorm 384]
    K --> N[Concatenate GRU 384 plus frame CNN 512]
    E --> N
    L --> O[Concatenate GRU 384 plus duration CNN 512]
    F --> O
    M --> P[Concatenate GRU 384 plus onset CNN 512]
    G --> P
    N --> Q[Frame CNN / 896 to 256]
    Q --> R[Frame and velocity / Linear 256 to 88 each]
    O --> S[Offset CNN / 896 to 256]
    O --> T[Pedal CNN / 896 to 256]
    S --> U[Offset / Linear 256 to 88]
    T --> V[Pedal activity, onset, offset / Three Linear 256 to 1]
    P --> W[Onset CNN / 896 to 256]
    W --> X[Onset / Linear 256 to 88]
```

The two FFT encoders use separate per-frame linear projections, LayerNorm, GELU and dropout. Their outputs concatenate before a shared `1024→512` linear projection, LayerNorm, GELU and dropout. The FFT projections contain no convolution or frequency pooling.

Each path receives the same fused 512-feature tensor, then applies its own residual stack. The default is one block with temporal convolutions `512→1024→512`, kernel 3, padding 1, eight-group GroupNorm and dropout. The existing block adds its input to the convolution output and applies GELU. No residual stack, recurrent weight or GRU-output normalization is shared between paths.

Each two-layer BiGRU has 192 hidden units per direction. A separate LayerNorm normalizes its 384-feature output. Each bypass carries that path's raw 512-feature residual-CNN output, concatenated after the normalized GRU features. No additional projection, normalization or activation is inserted on the bypass. Each resulting context has **896 features**.

Frame and velocity share the frame output CNN. Offset and pedal use separate CNNs on the duration context. Onset uses its own CNN on onset context. Each output CNN is one temporal `896→256` convolution, kernel 3, padding 1, eight-group GroupNorm, GELU and dropout. Default dropout is **0.2**, including between recurrent layers.

Frame, velocity, onset and offset each have an independent `256→88` linear head. The pedal CNN feeds three `256→1` heads for activity, onset and offset. Seven output names remain `frame`, `velocity`, `onset`, `offset`, `pedal`, `pedal_onset` and `pedal_offset`. Outputs are logits; shared inference applies sigmoid and constructs notes after stitching. FAN layers are absent.

## Parameter budget and configuration

| Component | Parameters |
| --- | ---: |
| Short FFT linear encoder | 526,336 |
| Long FFT linear encoder | 2,099,200 |
| Shared fusion | 525,824 |
| Three residual CNN paths | 9,451,008 |
| Three BiGRUs and output normalization | 4,439,808 |
| Four output CNNs | 2,755,584 |
| Seven linear heads | 91,235 |
| Global threshold parameters | 3 |
| **Total** | **19,888,998** |

This is approximately 0.56% below 20 million. With the three thresholds frozen, **19,888,995 parameters are trainable**. The ordinary learned-threshold mode can train all 19,888,998 parameters.

Defaults are `--feature-width 512`, `--hidden-size 192`, `--head-width 256`, `--gru-layers 2` and `--residual-blocks 1`. GRU depth and residual-block count apply to all three independently parameterized paths. `--head-width` controls all four output CNNs and is supported by V13 and V13.1. Custom concatenation width is `2 × hidden_size + feature_width`.

Feature/head widths must be integers at least 16 and divisible by eight; hidden size must be at least four and divisible by four. GRU layers and residual-block counts must be positive integers. Existing short/long FFT and recurrent-backend options retain their roles. All dimensions are saved in model configuration. FAN-specific `--event-width`, `--event-fan-layers` and `--fan-window` options are rejected.

## Timing, sustain and training

Both FFTs retain centered periodic Hann windows, constant padding, full magnitude spectra, scaling by `n_fft/2` and `log1p(10*magnitude)`. FFT processing remains float32 under autocast, and waveform windows receive no per-window amplitude normalization. FFT contexts are **128 ms / 512 ms**.

Each head returns `floor(samples/320)+1` frames, including the endpoint: **201 frames per four-second window**. Inference removes duplicate endpoint frames and samples beyond the recording. Loading V13.1 does not modify another model's timebase.

Targets extend physical key releases through pedal holds, capped by the next strike of the same pitch, before windows are selected. Playback avoids extending these already sustained durations twice. Note-event targets retain their 40 ms triangular half-width and target-weighted soft BCE; frame and pedal targets remain binary. Velocity, release-boundary loss and all three pedal heads retain their supervision.

The existing 20 ms decoder policy remains: two-frame onset/pedal peak separation, three-frame default release persistence, 60 ms shallow-duplicate consolidation with the 75% valley criterion, plateau handling and local timing interpolation bounded to ±10 ms. Minimum durations and note-matching tolerances are unchanged. All overlap methods combine probabilities before one decode pass.

The README's V13.1 start command explicitly uses `--fixed-thresholds 0.5 0.5 0.5`, freezes the three thresholds and trains the recognizer only. Threshold loss and threshold LR are zero. Comparable unweighted frame BCE, weighted loss components and fixed-threshold decoded scores remain in history and checkpoint metrics. Best checkpoints continue minimizing **validation F1–F5 AvgF loss** at those fixed cutoffs.

Omitting the fixed-threshold flag retains existing random global-threshold initialization and learned-threshold behavior. Explicit initial/reference threshold flags remain available. Same-mode resume restores threshold values, optimizer and comparison state; mode/value changes retain the existing explicit-reset requirements.

Commands request **100 initial / 50 additional epochs**, recognizer LR **0.0003**, **15 consecutive non-improving epochs** before halving active optimizer-group rates, and disabled early stopping. Batch size **12** with accumulation **1** gives effective batch 12, using actual-sample weighting for partial accumulation groups. Four-second windows, 32 windows per recording, augmentation and equal pitch weights continue. The dataset remains unchanged: 131 active training recordings give **4,192 windows / 350 microbatches / 350 optimizer updates** per epoch. Validation retains 16 recordings / 256 deterministic windows; test retains four recordings.

## Validation tuning and checkpoints

The [V13.1 README section](../README.md#v131-model) supplies the post-training validation tuning and final test commands. Tuning chooses frame/onset/offset thresholds against duration-aware decoded note F1, using validation recordings only. It saves `piano-v13.1-tuned.pt` separately; its validation provenance and selected threshold tensors accompany the recognition weights. Final test evaluation performs no search.

The tuned artifact loads in the desktop app but cannot resume training: optimizer/scheduler/comparison state is removed. Resume the original `.last.pt`, or use compatible initialization for a new experiment. Full-recording tuning uses Keep center with 0.5 seconds of context on each side; changing overlap/blending can change the optimal cutoffs.

Training saves `piano-v13.1.pt`, `piano-v13.1.last.pt` and `piano-v13.1.history.jsonl`, with version **13.1**, format **26**, sample rate **16000** and hop **320**. Fresh automatic training selects V13.1. Start randomly or initialize from a compatible V13.1 checkpoint only. Earlier checkpoints resume their own architectures and timing; V13 weights cannot initialize V13.1.

Desktop discovery prefers an available V13.1 best checkpoint; users can select the separate tuned checkpoint after calibration. Version display, shared inference/evaluation, piano playback and all three overlap methods support V13.1. The browser-only Site exporter retains its existing supported architectures.

## Verification and performance limits

On **2026-10-27**, **320 CPU checks passed** in **115.349 seconds**, with no failures, errors or skips: 34 V13.1 checks and 286 older-model/shared regressions. Default-size forward/backward and AdamW checks confirm the exact count, 201-frame alignment and finite nonzero gradients throughout all three paths. Routing checks verify each normalized-GRU/raw-CNN concatenation, surviving bypasses, output-head isolation and independent offset/pedal CNNs.

Pipeline checks cover fresh defaults, custom dimensions, strict initialization, checkpoint roundtrip/resume, fixed thresholds and reference metrics, validation-only duration-aware tuning, calibrated test evaluation, loss reporting, accumulation, minimum AvgF selection, exact 15-epoch LR timing, requested epoch completion, sustain, repeated strikes, overlap and desktop discovery. All 46 older training command rows remain unchanged; all four new README commands were parsed without launching training or evaluation. See [the verification report](../diagnostics/v131-verification.json) and [CPU check results](../diagnostics/v131-cpu-checks.json).

A short synthetic **RTX 4050 Laptop GPU** check passed with fixed thresholds and **batch 6 × accumulation 2**: two microbatches, 12 examples and one optimizer update took **4.347 seconds**, including gradient checks. Peak PyTorch allocation was **482.3 MiB**, with **552.0 MiB reserved**. These allocator measurements exclude CUDA/context and other-process overhead. See [the GPU smoke report](../diagnostics/v131-gpu-smoke.json). This check does not measure a full epoch or establish a speed comparison with earlier versions.

Full training and recognition-quality comparison follow separately. Parameter count and additional task separation do not establish faster training or higher accuracy.
