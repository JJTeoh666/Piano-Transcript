# Version 13.4 model reference

[README](../README.md) · [Training commands](../README.md#training-commands) · [V13.3 reference](model-v133.md)

V13.4 is `onsets-dual-stft-four-gru-no-bypass-sustain`, the default architecture for fresh automatic training. Its default configuration has **19,955,270 total parameters**, model version **13.4** and checkpoint format **29**. Three residual CNN stacks feed four independent two-layer BiGRUs. Pedal and offset share the middle CNN output, then have separate recurrent processing. Timing remains fixed at **320 samples / 20 ms**.

## Architecture

```mermaid
flowchart TD
    A[16 kHz audio] --> B[Short STFT 2048 / Linear 1025 to 512]
    A --> C[Long STFT 8192 / Linear 4097 to 512]
    B --> D[Concatenate 1024 / project to 512]
    C --> D
    D --> E[Frame residual CNN / 512 to 1024 to 512]
    D --> F[Shared middle residual CNN / 512 to 1024 to 512]
    D --> G[Onset residual CNN / 512 to 1024 to 512]
    E --> H[Frame BiGRU / 2 layers / 192 per direction]
    F --> I[Pedal BiGRU / 2 layers / 192 per direction]
    F --> J[Offset BiGRU / 2 layers / 192 per direction]
    G --> K[Onset BiGRU / 2 layers / 192 per direction]
    H --> L[Frame LayerNorm 384]
    I --> M[Pedal LayerNorm 384]
    J --> N[Offset LayerNorm 384]
    K --> O[Onset LayerNorm 384]
    L --> P[Frame CNN / 384 to 288]
    M --> Q[Pedal CNN / 384 to 288]
    N --> R[Offset CNN / 384 to 288]
    O --> S[Onset CNN / 384 to 288]
    P --> T[Frame and velocity / Linear 288 to 88 each]
    Q --> U[Pedal activity, onset, offset / Three Linear 288 to 1]
    R --> V[Offset / Linear 288 to 88]
    S --> W[Onset / Linear 288 to 88]
```

Both spectral encoders use separate per-frame linear projections, LayerNorm, GELU and dropout. Their 512-feature outputs concatenate before shared `1024→512` projection, LayerNorm, GELU and dropout. FFT encoders contain no convolution or frequency pooling.

The three residual stacks receive the same fused acoustic features. Each default stack has one independent block with temporal convolutions `512→1024→512`, kernel 3, padding 1, eight-group GroupNorm and dropout; internal residual addition and GELU remain. The middle CNN executes **once per forward pass**, and its identical output tensor feeds the pedal and offset GRUs. Calling the middle CNN twice would generate different dropout masks and duplicate its work.

The frame, pedal, offset and onset BiGRUs each have two layers and **192 hidden units per direction**, followed by an independent LayerNorm on their 384-feature outputs. GRU and normalization weights are independent across all four tasks. There is no raw-CNN bypass or concatenation around any GRU. Each output CNN receives only its corresponding normalized GRU tensor.

The four independent output CNNs each use a `384→288` temporal convolution, kernel 3, padding 1, eight-group GroupNorm, GELU and dropout. Default dropout is **0.2**, including between recurrent layers. Frame and velocity share the frame CNN with independent `288→88` linears. Pedal activity, onset and offset share the pedal CNN with three `288→1` linears. Offset and onset have separate CNNs and `288→88` linears.

Seven tensor names remain `frame`, `velocity`, `onset`, `offset`, `pedal`, `pedal_onset` and `pedal_offset`. Outputs are logits; shared inference applies sigmoid and decodes after probability stitching.

## Parameter budget and configuration

| Component | Parameters |
| --- | ---: |
| Short FFT linear encoder | 526,336 |
| Long FFT linear encoder | 2,099,200 |
| Shared fusion | 525,824 |
| Three residual CNN stacks | 9,451,008 |
| Four BiGRUs and output normalizations | 5,919,744 |
| Four output CNNs | 1,330,560 |
| Seven linear heads | 102,595 |
| Global threshold parameters | 3 |
| **Total** | **19,955,270** |

The total is approximately 0.224% below 20 million. With three thresholds frozen, **19,955,267 parameters are trainable**. Learned-threshold mode can train all 19,955,270 parameters.

Defaults are `--feature-width 512`, `--hidden-size 192`, `--head-width 288`, `--gru-layers 2` and `--residual-blocks 1`. GRU depth applies to **four independent GRUs**; residual-block count applies to **three independent CNN stacks**. Head width controls all four output CNNs, whose input width is `2 × hidden_size`.

Feature/head widths must be integers at least 16 and divisible by eight; hidden size must be at least four and divisible by four. Layer/block counts must be positive integers. Existing short/long FFT and recurrent-backend options retain their behavior. All dimensions and both FFT sizes are saved in configuration, with no single `fft_size` field. FAN-specific `--event-width`, `--event-fan-layers` and `--fan-window` remain unsupported.

## Timing, sustain and training

Default FFT contexts are **128 ms / 512 ms** at 16 kHz. Preserve centered periodic Hann windows, constant padding, full magnitude spectra, fixed scaling by each FFT size divided by two and `log1p(10 × magnitude)`. FFT computation stays float32 under autocast. Waveform windows receive no per-window amplitude normalization.

Both transforms and all output heads use the fixed **320-sample / 20 ms hop**. Four-second input yields **201 aligned frames**, including the endpoint. Inference removes duplicate endpoints and predictions beyond the recording. Loading V13.4 does not change other models' timebases.

Targets extend physical key releases through pedal holds, capped by the next strike of the same pitch before window selection. Playback avoids applying sustain twice. Preserve triangular onset/offset targets with a 40 ms half-width, target-weighted soft BCE, binary frame/pedal labels, velocity supervision and release-boundary loss. Equal pitch weights and ordinary random training windows remain.

The decoder retains 40 ms onset/pedal peak separation, three-frame default note-release persistence, 60 ms shallow-duplicate consolidation with the 75% valley rule, plateau handling and local interpolation bounded to ±10 ms. Minimum durations and matching tolerances remain unchanged. All three overlap methods combine probabilities before one decode pass.

The README start command explicitly uses `--fixed-thresholds 0.5 0.5 0.5`; threshold parameters remain stored but frozen, threshold loss and threshold LR are zero, and the optimizer updates recognition parameters only. Comparable frame BCE, weighted component losses and fixed-cutoff decoded scores remain in logs/checkpoints. Best checkpoints minimize **validation F1–F5 AvgF loss**. Omitting the fixed flag retains learned thresholds; explicit initial/reference threshold controls remain available.

Commands request **100 initial / 50 additional epochs**, recognizer LR **0.0003**, **15 consecutive non-improving epochs** before halving active optimizer-group rates, and disabled early stopping. Batch **12 × accumulation 1** gives effective batch 12. Keep four-second windows, augmentation and 32 windows per recording. The unchanged 131 training recordings yield **4,192 windows / 350 microbatches / 350 optimizer updates** per epoch, with four samples in the final batch. Validation retains 16 recordings / 256 deterministic windows; test retains four recordings.

## Checkpoints, tuning and application support

Training writes `piano-v13.4.pt`, `piano-v13.4.last.pt` and `piano-v13.4.history.jsonl`, with version **13.4**, format **29**, sample rate **16000** and hop **320**. Fresh automatic training selects V13.4. Start randomly or initialize from a compatible V13.4 checkpoint only. Earlier checkpoints resume their saved architectures and timing; V13.3 and earlier models cannot initialize V13.4.

Same-mode resume restores fixed thresholds, optimizer, scheduler, epoch and best-score comparison. Existing explicit-reset requirements apply when changing fixed values or threshold learning mode. Use the [README table](../README.md#training-commands) for complete start/resume commands; resume explicitly sets accumulation to 1.

The [V13.4 README section](../README.md#v134-model) provides validation tuning and final test commands. Tuning uses held-out validation recordings only, selecting three cutoffs by duration-aware decoded note F1 with matching pitch/onset and an ending within `max(50 ms, 20% of reference duration)`. It writes a separate `piano-v13.4-tuned.pt` inference artifact with chosen threshold tensors and validation provenance. Final test evaluation performs no threshold search.

The calibrated artifact works in the app but cannot resume training because optimizer/scheduler/comparison state is removed. Resume the original `.last.pt`, or initialize a compatible new experiment. Full-recording tuning uses Keep center with 0.5 seconds of context per side; different overlap/blending can change optimal cutoffs.

Desktop discovery prefers an available V13.4 best checkpoint. The tuned artifact remains separately selectable after calibration. Shared loading supports version display, inference/evaluation, piano playback and all three overlap methods. The browser-only Site exporter retains its existing supported architectures.

## Verification and performance limits

On **2026-10-29**, **432 CPU checks passed** in **251.581 seconds**, with no failures, errors or skips: 38 V13.4 checks and 394 older-model/shared regressions. Default-size four-second forward/backward and AdamW checks confirm the exact count, 201-frame alignment and finite nonzero gradients throughout all four GRUs, including both layers/directions. Tests verify that the middle CNN runs once and feeds the same tensor to pedal and offset GRUs, including with dropout enabled. Pedal-only and offset-only losses update their shared CNN and their own recurrent/output branches, while excluding the other branch's GRU, normalization and output CNN.

Pipeline checks cover fresh defaults, custom dimensions/depths/FFT sizes, strict initialization, old V13.1/V13.2/V13.3 resume, fixed thresholds and reference metrics, validation-only duration-aware tuning, calibrated test evaluation, batch-12 partial batches, losses, minimum AvgF selection, exact 15-epoch LR timing, requested epoch completion, sustain, repeated strikes, overlap and desktop discovery. All 52 older version command rows and all 94 pre-existing Python command-table rows remain unchanged; all four new README commands were parsed without launching training or evaluation. See [the verification report](../diagnostics/v134-verification.json) and [CPU check results](../diagnostics/v134-cpu-checks.json).

A short synthetic **RTX 4050 Laptop GPU** check passed with fixed thresholds and **batch 12 × accumulation 1**, using float32 and native GRUs. One microbatch, 12 four-second examples and one AdamW update took **3.469 seconds**, including gradient checks. Recognition gradients were finite and nonzero, and threshold loss remained zero. Peak PyTorch allocation was **777.2 MiB**, with **806.0 MiB reserved**. These allocator measurements exclude CUDA/context and other-process overhead. See [the GPU smoke report](../diagnostics/v134-gpu-smoke.json). This check does not measure full-epoch runtime or establish a speed comparison with earlier versions.

Full training and recognition-quality comparisons follow separately. Separating pedal and offset recurrence does not establish improved accuracy or faster training.
