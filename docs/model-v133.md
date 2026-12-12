# Version 13.3 model reference

[README](../README.md) · [Training commands](../README.md#training-commands) · [V13.2 reference](model-v132.md) · [V13.1 reference](model-v131.md)

V13.3 is `onsets-dual-stft-triple-gru-no-bypass-sustain`, the default architecture for fresh automatic training. It has **19,952,582 total parameters**, model version **13.3** and checkpoint format **28**. The model restores short/long FFTs and has three independent recurrent paths. Each output CNN receives only its path's normalized GRU features. The hop remains **320 samples / 20 ms**.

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
    E --> H[Frame BiGRU / 2 layers / 224 per direction]
    F --> I[Duration BiGRU / 2 layers / 224 per direction]
    G --> J[Onset BiGRU / 2 layers / 224 per direction]
    H --> K[LayerNorm 448]
    I --> L[LayerNorm 448]
    J --> M[LayerNorm 448]
    K --> N[Frame CNN / 448 to 288]
    N --> O[Frame and velocity / Linear 288 to 88 each]
    L --> P[Offset CNN / 448 to 288]
    L --> Q[Pedal CNN / 448 to 288]
    P --> R[Offset / Linear 288 to 88]
    Q --> S[Pedal activity, onset, offset / Three Linear 288 to 1]
    M --> T[Onset CNN / 448 to 288]
    T --> U[Onset / Linear 288 to 88]
```

Both spectral encoders use per-frame linear projection, LayerNorm, GELU and dropout. Their 512-feature outputs concatenate before shared `1024→512` projection, LayerNorm, GELU and dropout. FFT encoders contain no convolution or frequency pooling.

All three paths receive this same fused acoustic tensor. Each has an independent residual stack, two-layer bidirectional GRU and GRU-output LayerNorm. The default residual block uses temporal convolutions `512→1024→512`, kernel 3, padding 1, eight-group GroupNorm and dropout; its internal residual addition and GELU remain. Each GRU has 224 hidden units per direction and a 448-feature normalized output.

There is no separate raw-CNN bypass around a GRU and no GRU/CNN feature concatenation. Frame, onset, offset and pedal output CNNs each consume exactly the normalized GRU tensor from their designated path. Each output CNN is one `448→288` temporal convolution, kernel 3, padding 1, eight-group GroupNorm, GELU and dropout. Default dropout is **0.2**, including between recurrent layers.

Frame and velocity share the frame CNN but have independent `288→88` linears. Offset and pedal use separate CNNs on duration context; offset has one `288→88` linear, and pedal has three `288→1` linears. Onset uses its own recurrent context, CNN and `288→88` linear. Output names remain `frame`, `velocity`, `onset`, `offset`, `pedal`, `pedal_onset` and `pedal_offset`. Outputs are logits; inference applies sigmoid and decodes after stitching.

## Parameter budget and configuration

| Component | Parameters |
| --- | ---: |
| Short FFT linear encoder | 526,336 |
| Long FFT linear encoder | 2,099,200 |
| Shared fusion | 525,824 |
| Three residual CNN paths | 9,451,008 |
| Three BiGRUs and output normalization | 5,695,872 |
| Four output CNNs | 1,551,744 |
| Seven linear heads | 102,595 |
| Global threshold parameters | 3 |
| **Total** | **19,952,582** |

The total is approximately 0.237% below 20 million. With three thresholds frozen, **19,952,579 parameters are trainable**. Learned-threshold mode can train all 19,952,582 parameters.

Defaults are `--feature-width 512`, `--hidden-size 224`, `--head-width 288`, `--gru-layers 2` and `--residual-blocks 1`. GRU depth and residual-block count apply to all three independently parameterized paths. Head width controls all four output CNNs. Their input width is `2 × hidden_size`; acoustic features do not concatenate at the heads.

Feature/head widths must be integers at least 16 and divisible by eight; hidden size must be at least four and divisible by four. Layer/block counts must be positive integers. Short/long FFT and recurrent-backend options retain their existing behavior. Configuration saves `short_fft` and `long_fft`, with no single `fft_size` field. FAN-specific `--event-width`, `--event-fan-layers` and `--fan-window` options remain rejected.

## Timing, sustain and training

FFT contexts are **128 ms / 512 ms** for the default 2048/8192 sizes at 16 kHz. Preserve centered periodic Hann windows, constant padding, full magnitude spectra, fixed scaling by each FFT size divided by two and `log1p(10 × magnitude)`. FFT processing stays float32 under autocast. Waveform windows receive no per-window amplitude normalization.

Both branches and every output head use the fixed **320-sample / 20 ms hop**. Four-second input gives **201 aligned frames**, including the endpoint. Inference removes duplicate endpoints and predictions beyond the recording. Loading V13.3 leaves other models' timebases unchanged.

Targets extend physical key releases through pedal holds, capped at the next strike of the same pitch before window selection. Playback avoids applying sustain twice. Preserve triangular onset/offset targets with a 40 ms half-width, target-weighted soft BCE, binary frame/pedal targets, velocity supervision and release-boundary loss. Equal pitch weights and ordinary random training windows continue.

The decoder retains 40 ms onset/pedal peak separation, three-frame default note-release persistence, 60 ms shallow-duplicate consolidation with the 75% valley criterion, plateau handling and local interpolation bounded to ±10 ms. Minimum durations and matching tolerances are unchanged. All three overlap methods combine probabilities before one decode pass.

The README start command explicitly uses `--fixed-thresholds 0.5 0.5 0.5`. Threshold parameters remain stored but frozen; threshold loss and threshold LR are zero, and the optimizer updates recognition parameters only. Comparable frame BCE, weighted loss components and fixed-cutoff decoded note scores remain in logs/checkpoints. Best checkpoints minimize **validation F1–F5 AvgF loss** at the training cutoffs. Omitting the fixed flag retains learned-threshold behavior; explicit initial/reference threshold controls remain available.

Commands request **100 initial / 50 additional epochs**, recognizer LR **0.0003**, **15 consecutive non-improving epochs** before halving active optimizer-group rates, and disabled early stopping. Batch **12 × accumulation 1** gives effective batch 12. Keep four-second windows, 32 windows per recording and augmentation. The dataset is unchanged: 131 active training recordings produce **4,192 windows / 350 microbatches / 350 optimizer updates** per epoch, with four samples in the final batch. Validation retains 16 recordings / 256 deterministic windows; test retains four recordings.

## Checkpoints, tuning and application support

Training writes `piano-v13.3.pt`, `piano-v13.3.last.pt` and `piano-v13.3.history.jsonl`, with version **13.3**, format **28**, sample rate **16000** and hop **320**. Fresh auto training selects V13.3. Start randomly or initialize from a compatible V13.3 checkpoint only. V13.1 and V13.2 cannot initialize V13.3; older checkpoints resume their saved architectures and timing.

Same-mode resume restores fixed thresholds, optimizer, scheduler, epoch and best-score comparison. Existing explicit-reset requirements apply when changing fixed threshold values or learning mode. Use the [README table](../README.md#training-commands) for complete start/resume commands; these use batch 12 and explicitly set accumulation to 1 on resume.

The [V13.3 README section](../README.md#v133-model) includes validation tuning and final test commands. Tuning uses held-out validation recordings to choose three cutoffs by duration-aware decoded note F1, requiring matching pitch/onset and an ending within `max(50 ms, 20% of reference duration)`. It saves `piano-v13.3-tuned.pt` separately with chosen threshold tensors and validation provenance. Final test evaluation performs no threshold search.

The calibrated checkpoint works in the app but cannot resume training because optimizer/scheduler/comparison state is removed. Resume the original `.last.pt`, or initialize a compatible new experiment. Full-recording tuning uses Keep center with 0.5 seconds of context on each side; different overlap/blending can change optimal cutoffs.

Desktop discovery prefers an available V13.3 best checkpoint. The tuned artifact remains separately selectable after calibration. Shared loading supports version display, inference/evaluation, piano playback and all three overlap methods. The browser-only Site exporter retains its existing supported architectures.

## Verification and performance limits

On **2026-10-28**, **394 CPU checks passed** in **167.438 seconds**, with no failures, errors or skips: 37 V13.3 checks and 357 older-model/shared regressions. Default-size four-second forward/backward and AdamW checks confirm the exact count, 201-frame alignment and finite nonzero gradients throughout. Hooks verify that each output CNN receives only its designated normalized GRU tensor. Zeroing each recurrent context removes waveform dependence from that branch, while internal CNN residual additions remain intact.

Pipeline checks cover fresh defaults, custom dimensions and FFT sizes, strict initialization, old V13.1/V13.2 resume, fixed thresholds and reference metrics, validation-only duration-aware tuning, calibrated test evaluation, batch-12 partial batches, loss reporting, minimum AvgF selection, exact 15-epoch LR timing, requested epoch completion, sustain, repeated strikes, overlap and desktop discovery. All 50 older version command rows and all 91 pre-existing command-table rows remain unchanged; all four new README commands were parsed without launching training or evaluation. See [the verification report](../diagnostics/v133-verification.json) and [CPU check results](../diagnostics/v133-cpu-checks.json).

The bounded **batch-12 / accumulation-1 GPU check was not launched because the GPU was active**: 35% utilization and 1,630 MiB already used. No V13.3 GPU memory/runtime measurements or batch-12 fit are established by that attempt. See [the GPU check report](../diagnostics/v133-gpu-smoke.json). Rerun `python -m diagnostics.v133_gpu_smoke` when the GPU is idle.

Full training and recognition-quality comparisons follow separately. Removing bypasses and changing widths do not establish improved accuracy or faster training.
