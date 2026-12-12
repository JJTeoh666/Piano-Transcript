# Version 12.8 model reference

[README](../README.md) · [Training command table](../README.md#training-commands) · [V12.7 structure](model-v127.md)

V12.8 is `onsets-dual-stft-linear-heads-sustain-10ms`, available for explicit training; V13 is the fresh automatic default. It retains **20,058,318 trainable parameters**, model version **12.8** and checkpoint format **23**. The structure and tensor dimensions match V12.7; the prediction hop changes to **160 samples / 10 ms**.

## Structure

```mermaid
flowchart TD
    A[16 kHz audio] --> B[Short STFT 2048 / hop 160]
    A --> C[Long STFT 8192 / hop 160]
    B --> D[Linear 1025 to 680 / LayerNorm / GELU / dropout]
    C --> E[Linear 4097 to 680 / LayerNorm / GELU / dropout]
    D --> F[Concatenate 1360 / Linear to 680 / LayerNorm / GELU / dropout]
    E --> F
    F --> G[Left residual CNN 680 to 1360 to 680]
    F --> H[Right residual CNN 680 to 1360 to 680]
    G --> I[Two-layer BiGRU / 340 per direction / LayerNorm 680]
    I --> J[Linear frame / velocity heads]
    I --> K[Concatenate normalized GRU 680 and raw right-CNN 680]
    H --> K
    K --> L[Linear onset / offset / three pedal heads]
```

FFT projections operate independently per frame. Both residual paths use one independent temporal CNN block by default, kernel 3, padding 1, GroupNorm with eight groups, GELU and dropout 0.2. The left path feeds two bidirectional GRU layers. Frame and velocity read the normalized GRU output directly; the five event linears read the exact GRU/right-CNN concatenation. FAN, its skip projection and output CNNs remain absent.

| Component | Parameters |
| --- | ---: |
| FFT linear projections and fusion | 4,413,880 |
| Two residual CNN paths | 11,109,840 |
| BiGRU and output normalization | 4,171,120 |
| Frame and velocity linears | 119,856 |
| Event linears | 243,619 |
| Learned thresholds | 3 |
| **Total** | **20,058,318** |

Custom feature, hidden, GRU-layer, FFT, residual-block and backend options retain V12.7’s rules. V12.8 rejects FAN-specific options. Its hop is fixed at 160; contradictory checkpoint timing is rejected.

## Prediction grid and temporal rules

Full-spectrum FFT magnitudes retain centered Hann windows, constant zero padding, fixed scaling by `n_fft/2` and `log1p(10*magnitude)`. Computation remains float32 under autocast, without per-window amplitude normalization. FFT windows remain **128 ms** and **512 ms**.

Each output has `floor(samples/160)+1` frames: four seconds produces **401**. Inference excludes duplicate endpoints and frames beyond the recording, leaving 400 timeline frames for an exact four-second recording. Outputs remain `frame`, `velocity`, `onset`, `offset`, `pedal`, `pedal_onset` and `pedal_offset`.

| Rule | V12.8 | V12.7 |
| --- | --- | --- |
| Note-onset and pedal-event peak separation | 4 frames / 40 ms | 2 frames / 40 ms |
| Default note-release persistence | 6 frames / nominal 60 ms | 3 frames / nominal 60 ms |
| Binary pedal-event label width | 4 frames / nominal 40 ms | 2 frames / nominal 40 ms |
| Frame-support neighborhood | −2 through +4 / −20 through +40 ms | −1 through +2 / −20 through +40 ms |
| Median smoothing | Kernel 5 / radius ±20 ms | Kernel 3 / radius ±20 ms |
| Release-loss dilation | Kernel 9, padding 4 / radius ±40 ms | Kernel 5, padding 2 / radius ±40 ms |
| Pedal-release fallback | 10 frames / 100 ms | 5 frames / 100 ms |
| Local interpolation bound | ±0.5 frame / ±5 ms | ±0.5 frame / ±10 ms |

Triangular note-event targets retain a **40 ms half-width**, sampled from unrounded MIDI times after sustain extension and before window selection. Onset velocity follows the strongest contributing triangle. Duplicate consolidation retains its 60 ms radius, 75% valley criterion, strongest-first selection and earlier ties. Minimum durations and note-matching tolerances are unchanged. Offsets retain their existing peak-selection logic; no new offset peak-distance restriction is introduced.

Logical index rules, plateau handling and recording boundaries are retained. Interpolation uses adjacent samples. CNN kernels and dilations remain unchanged, so their local temporal context in milliseconds is shorter. Bidirectional GRU context remains the full four-second training window.

## Timebase isolation and compatibility

`piano_ml.timing.model_hop_length(model)` resolves one model’s hop; loading V12.8 never changes the legacy global `HOP_LENGTH=320`. Datasets, supervised losses, calibration and decoding accept backward-compatible hop arguments. Cache reuse across timing grids is rejected.

Training/validation targets, full-recording labels and AvgF targets use 100 FPS. Cropping, context rounding, overlap weights, endpoint removal and recording limits use the selected model’s grid. Weighted average, 50/50 average and Keep center remain available; decoding runs once after stitching. Notation and playback consume seconds.

V12.8 checkpoints, history records, evaluation and result metadata save `sample_rate=16000` and `hop_length=160`. Its validation signature includes timing. Older signatures and missing legacy timing retain 320 samples, preserving resume comparisons. Earlier models resume their saved architectures; initialization between V12.8 and V12.7 is rejected even though weight shapes match. Use fresh random initialization or a compatible V12.8 checkpoint.

## Training

Sustain-extended note targets, repeated-strike caps, three pedal heads and playback handling remain. Supervised weighted BCE, release/velocity losses, soft note-event BCE weighting, equal pitch weights and three gradient-trained global thresholds continue. Best checkpoints minimize **validation F1–F5 AvgF loss**. Recognizer and threshold learning rates start at **0.0003/0.003**, halving after **15 consecutive non-improving epochs**, with absolute 1e-6 tolerance. Early stopping is disabled.

Use the [README table](../README.md#training-commands) for 100-epoch start and 50-additional-epoch resume commands. Both use **physical batch 6, accumulation 2**, effective batch 12. The existing 95 training recordings and 32 windows per file yield 3,040 windows, 507 microbatches and 254 optimizer updates per epoch; the final update contains four windows. Dataset contents and validation sampling are unchanged. Accumulation uses actual sample counts, but nonlinear per-microbatch reductions mean it need not equal one physical batch of 12.

V12.8 files are `piano-v12.8.pt`, `piano-v12.8.last.pt` and `piano-v12.8.history.jsonl`. Desktop discovery prefers the best V12.8 checkpoint once it exists; old checkpoints remain selectable. Full training and recognition-quality comparisons follow separately.

## Verification

On **2026-10-22**, **198 unique CPU checks passed**. Results are recorded in [diagnostics/v128-verification.json](../diagnostics/v128-verification.json). CPU checks include exact parameter count, default-size four-second forward/backward/AdamW, finite nonzero gradients, 401-frame alignment, short/odd inputs, routing, 100 FPS targets, physical timing rules, cache guards, all overlap methods, metadata, resume, accumulation, loss reporting, AvgF selection and LR timing, plus older-model regressions.

Longer sequences increase activation memory and computation. The GPU batch-6 check was not run: the RTX 4050 showed 39% utilization and an idle device could not be established. Batch-6 peak VRAM and runtime are **not measured**. The observed 1,094 MiB in use is background usage, not V12.8 usage. This implementation launches no long training and makes no recognition-improvement claim.
