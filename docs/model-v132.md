# Version 13.2 model reference

[README](../README.md) · [Training commands](../README.md#training-commands) · [V13.1 reference](model-v131.md)

V13.2 is `onsets-single-stft-triple-gru-sustain`, the default architecture for fresh automatic training. One fixed **4096-sample FFT** replaces V13.1's short/long pair. The three recurrent paths and their widths remain unchanged. The default has **18,051,942 total parameters**, model version **13.2** and checkpoint format **27**.

## Architecture

```mermaid
flowchart TD
    A[16 kHz audio] --> B[Single STFT 4096 / 2049 magnitude bins]
    B --> C[Linear 2049 to 512 / LayerNorm / GELU / dropout]
    C --> D[Shared Linear 512 to 512 / LayerNorm / GELU / dropout]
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

The single spectral encoder projects each frame's 2049 magnitude bins to 512 features, followed by LayerNorm, GELU and dropout. Retain the shared projection as a separate `512→512` linear stage with the same normalization and activation. No convolution or frequency pooling is added to the FFT projection.

All three paths receive the same shared tensor, then apply independently parameterized residual CNNs. Each default path contains one block with temporal convolutions `512→1024→512`, kernel 3, padding 1, eight-group GroupNorm and dropout. The residual block adds its input to its convolution output and applies GELU.

Each two-layer BiGRU has 192 hidden units per direction and a separate LayerNorm on its 384-feature output. Each path concatenates its normalized GRU features first and its own raw 512-feature residual-CNN bypass second. Each context has **896 features**, with no additional projection, normalization or activation on the bypass.

Frame and velocity share the frame output CNN. Offset and pedal use separate CNNs on the duration context. Onset reads only its own context through its output CNN. Each output CNN has one `896→256` temporal convolution, kernel 3, padding 1, eight-group GroupNorm, GELU and dropout. Default dropout remains **0.2**, including between GRU layers.

Frame, velocity, onset and offset each have a `256→88` linear head. Pedal activity, onset and offset each have a `256→1` linear head following the pedal CNN. The seven output names remain `frame`, `velocity`, `onset`, `offset`, `pedal`, `pedal_onset` and `pedal_offset`. Outputs are logits; inference applies sigmoid, stitches probabilities and decodes once.

## Parameter budget and configuration

| Component | Parameters |
| --- | ---: |
| Single FFT linear encoder | 1,050,624 |
| Shared projection | 263,680 |
| Three residual CNN paths | 9,451,008 |
| Three BiGRUs and output normalization | 4,439,808 |
| Four output CNNs | 2,755,584 |
| Seven linear heads | 91,235 |
| Global threshold parameters | 3 |
| **Total** | **18,051,942** |

The smaller frontend removes **1,837,056 parameters** from V13.1 while retaining its network widths. With the three thresholds frozen, **18,051,939 parameters are trainable**. Ordinary learned-threshold mode can train all 18,051,942 parameters.

Defaults remain `--feature-width 512`, `--hidden-size 192`, `--head-width 256`, `--gru-layers 2` and `--residual-blocks 1`. GRU depth and residual-block count apply to all three independently parameterized paths; head width controls all four output CNNs. Custom concatenation width remains `2 × hidden_size + feature_width`.

Feature/head widths must be integers at least 16 and divisible by eight; hidden size must be at least four and divisible by four. Layer/block counts must be positive integers. Dimensions and fixed `fft_size=4096` are saved in model configuration. V13.2 contains one FFT and one spectral encoder, with no `short_fft`/`long_fft` configuration fields or unused dual-FFT modules. It rejects `--short-fft`, `--long-fft` and FAN-specific options. Earlier architectures retain their existing FFT options.

## Timing, sustain and training

The 4096-sample FFT covers **256 ms** at 16 kHz, with frequency-bin spacing **3.90625 Hz**. Retain centered periodic Hann windows, constant padding, full magnitude spectra, fixed scaling by `4096/2` and `log1p(10 × magnitude)`. FFT computation stays float32 under autocast; waveform windows receive no per-window amplitude normalization.

The fixed **320-sample / 20 ms hop** gives `floor(samples/320)+1` frames: **201 aligned frames** for four-second input. Inference removes duplicate endpoints and predictions beyond the recording. Loading V13.2 does not change other models' timebases.

Targets continue extending physical releases through pedal holds, capped by the next strike of the same pitch before window selection. Playback avoids applying sustain twice. Preserve triangular onset/offset targets with a 40 ms half-width, target-weighted soft BCE, binary frame/pedal targets, velocity supervision and release-boundary loss.

The 20 ms decoder retains two-frame note-onset/pedal peak separation, three-frame default release persistence, 60 ms shallow-duplicate consolidation with the 75% valley rule, plateau handling and local interpolation bounded to ±10 ms. Minimum durations and matching tolerances remain unchanged. All three overlap methods combine probabilities before decoding.

The README start command explicitly uses `--fixed-thresholds 0.5 0.5 0.5`; threshold loss and threshold LR are zero, and only recognizer parameters are optimized. Comparable unweighted frame BCE, weighted component losses and fixed-cutoff decoded scores remain in logs/checkpoints. Best checkpoints minimize **validation F1–F5 AvgF loss**. Omitting the fixed flag retains existing learned-threshold behavior; explicit initial/reference threshold flags remain available.

Commands request **100 initial / 50 additional epochs**, recognizer LR **0.0003**, **15 consecutive non-improving epochs** before halving active optimizer-group rates, and disabled early stopping. Batch **12 × accumulation 1** gives effective batch 12 with actual-sample weighting for incomplete groups. Keep four-second windows, 32 windows per recording, augmentation and equal pitch weights.

Dataset contents are unchanged: 131 active training recordings supply **4,192 windows / 350 microbatches / 350 optimizer updates** per epoch at these settings. Validation retains 16 recordings / 256 deterministic windows; test retains four recordings.

## Checkpoints, validation tuning and application support

Training writes `piano-v13.2.pt`, `piano-v13.2.last.pt` and `piano-v13.2.history.jsonl`, with version **13.2**, format **27**, FFT size **4096**, sample rate **16000** and hop **320**. Fresh auto training selects V13.2. Start randomly or initialize from a compatible V13.2 checkpoint only. V13.1 cannot initialize this architecture; older checkpoints resume their saved architectures and timing.

Same-mode resume restores fixed thresholds, optimizer, scheduler, epoch and comparison state. Existing explicit-reset requirements apply when threshold mode or fixed values change. Use the [README start/resume table](../README.md#training-commands) for complete commands.

The [V13.2 README section](../README.md#v132-model) provides validation tuning and final test commands. Tuning uses validation recordings only, selecting frame/onset/offset cutoffs by duration-aware decoded note F1. A correct pitch/start and an ending within `max(50 ms, 20% of reference duration)` are required. It writes a separate `piano-v13.2-tuned.pt` inference artifact with selected threshold tensors and validation provenance. Final test evaluation performs no search.

The tuned checkpoint loads in the app but cannot resume training because optimizer/scheduler/comparison state is removed. Resume the original `.last.pt`, or use compatible initialization for a new experiment. Full-recording tuning uses Keep center with 0.5 seconds of context on each side; changing overlap or blending can change optimal cutoffs.

Desktop discovery prefers an available V13.2 best checkpoint. Users can select the separate tuned artifact after calibration. Shared loading supports version display, inference/evaluation, piano playback and all three overlap methods. The browser-only Site exporter retains its existing supported architectures.

## Verification and performance limits

On **2026-10-28**, **357 CPU checks passed** in **180.551 seconds**, with no failures, errors or skips: 37 V13.2 checks and 320 older-model/shared regressions. Default-size four-second forward/backward and AdamW checks confirm the exact count, 201-frame alignment, finite nonzero gradients and unchanged three-path routing. Checks establish that only one FFT/encoder exists, with correct 256 ms context and amplitude scaling, no dual-FFT checkpoint fields, and working CNN bypasses and independent heads.

Pipeline checks cover fresh defaults, custom dimensions, strict initialization, old V13.1 resume, fixed thresholds and reference metrics, validation-only duration-aware tuning, calibrated test evaluation, loss reporting, accumulation, minimum AvgF selection, exact 15-epoch LR timing, requested epoch completion, sustain, repeated strikes, overlap and desktop discovery. All 48 older version command rows and all 86 pre-existing command-table rows remain unchanged; all four new README commands were parsed without launching training or evaluation. See [the verification report](../diagnostics/v132-verification.json) and [CPU check results](../diagnostics/v132-cpu-checks.json).

The bounded batch-6/accumulation-2 GPU check was **not launched because the GPU was active**: 27% utilization and 1,665 MiB already used. No V13.2 GPU memory/runtime measurements are available from that attempt. See [the GPU check report](../diagnostics/v132-gpu-smoke.json). Rerun `python -m diagnostics.v132_gpu_smoke` when the GPU is idle.

Full training and recognition-quality comparison follow separately. A single FFT and fewer parameters do not establish faster epochs or improved accuracy.
