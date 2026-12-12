# Version 12.9 model reference

[README](../README.md) · [Training commands](../README.md#training-commands) · [V12.7 reference](model-v127.md)

V12.9 is `onsets-long-stft-linear-heads-sustain`, available for explicit training; V13 is the fresh automatic default. It uses **18,896,878 trainable parameters**, model version **12.9** and checkpoint format **24**. It removes V12.7’s short-FFT branch while retaining the downstream structure and feature widths. The prediction grid is fixed at **320 samples / 20 ms** at 16 kHz.

## Structure

```mermaid
flowchart TD
    A[16 kHz audio] --> B[Long STFT 8192 / 4097 bins / hop 320]
    B --> C[Linear 4097 to 680 / LayerNorm / GELU / dropout]
    C --> D[Shared projection 680 to 680 / LayerNorm / GELU / dropout]
    D --> E[Left residual CNN / 680 to 1360 to 680]
    D --> F[Right residual CNN / 680 to 1360 to 680]
    E --> G[Two-layer BiGRU / 340 per direction / LayerNorm 680]
    G --> H[Linear 680 to 88 / frame activity]
    G --> I[Linear 680 to 88 / velocity]
    G --> J[Concatenate normalized GRU 680 plus raw right-CNN 680]
    F --> J
    J --> K[Linear 1360 to 88 / onset]
    J --> L[Linear 1360 to 88 / offset]
    J --> M[Three Linear 1360 to 1 heads / pedal activity, onset and offset]
```

Only the long spectrum is calculated. Its existing per-frame linear encoder projects all 4097 bins to 680 features. The former fusion projection is retained as a **single-input `680→680`** projection, followed by LayerNorm, GELU and dropout. There is no acoustic-branch concatenation. Neither the short STFT nor its encoder is constructed or saved.

The left and right residual CNN paths remain independent. Each default path has one block with temporal convolutions `680→1360→680`, kernel 3, padding 1, GroupNorm with eight groups, GELU and dropout. The left path feeds two bidirectional GRU layers with 340 hidden units per direction. Frame and velocity linears read normalized GRU features directly. Onset, offset and three pedal linears read the exact concatenation of normalized GRU features and raw right-CNN features, without an additional projection, normalization or activation. Default dropout is 0.2 in retained blocks. FAN and output CNNs remain absent.

## Parameter budget

| Component | Trainable parameters |
| --- | ---: |
| Long FFT linear encoder | 2,788,000 |
| Single-input shared projection | 464,440 |
| Left and right residual CNN paths | 11,109,840 |
| BiGRU and output normalization | 4,171,120 |
| Frame and velocity linears | 119,856 |
| Event linears | 243,619 |
| Learned thresholds | 3 |
| **Total** | **18,896,878** |

V12.7 has 20,058,318 parameters. Removing its 699,040-parameter short encoder and reducing the shared projection by 462,400 parameters removes **1,161,440 parameters**, about **5.79%**. Feature widths and downstream blocks are unchanged.

The acoustic width is 680, GRU hidden size 340 per direction, and event input width `2 × hidden_size + feature_width`, or 1360 by default. Custom dimensions and GRU/residual-block counts remain supported. `--long-fft` controls the long transform, default 8192. `--short-fft`, `--fan-window`, `--event-width` and `--event-fan-layers` are rejected for V12.9. Configuration omits `short_fft` and FAN-specific fields.

## Preprocessing and timing

The 8192-sample Hann window covers **512 ms** and retains the full magnitude spectrum, with frequency spacing **1.953125 Hz**. Centering uses constant zero padding. Magnitudes are scaled by the fixed window sum `n_fft/2` and transformed with `log1p(10*magnitude)`. FFT computation remains float32 under autocast. Individual waveform windows are not amplitude-normalized.

Every head produces `floor(samples/320)+1` frames. Four seconds produces **201 aligned raw frames**; an exact four-second recording has **200 stitched timeline frames** after excluding the duplicate FFT endpoint. The saved hop is fixed at 320; contradictory checkpoint timing is rejected. Loading V12.8, V12.9 or older models does not alter global timing.

V12.9 uses V12.7’s timing rules:

| Rule | V12.9 |
| --- | --- |
| Note-onset and pedal-event peak separation | 2 frames / 40 ms |
| Default note-release persistence | 3 frames / nominal 60 ms |
| Binary pedal-event target width | 2 frames / nominal 40 ms |
| Frame-support neighborhood | −1 through +2 frames / −20 through +40 ms |
| Median smoothing | Kernel 3 / radius ±20 ms |
| Release-loss dilation | Kernel 5 / radius ±40 ms |
| Pedal-release fallback | 5 frames / 100 ms |
| Triangular event-target half-width | 40 ms |
| Duplicate consolidation | 60 ms radius / 75% valley criterion |
| Subframe timing interpolation | At most ±0.5 frame / ±10 ms |

Offset peak-selection logic, plateau handling, recording boundaries, minimum durations and note-matching tolerances remain unchanged. Repeated same-pitch strikes cap the previous note’s duration. All three overlap methods blend or crop predictions on the model’s grid and decode once after stitching. App notation and playback consume event times in seconds.

## Targets, training and compatibility

Sustain-extended targets retain physical key releases extended to pedal-up, capped at the next strike of the same pitch. Complete performances are transformed before selecting windows. The seven outputs remain `frame`, `velocity`, `onset`, `offset`, `pedal`, `pedal_onset` and `pedal_offset`. Triangular note-event targets, velocity assignment and weighted soft-target BCE follow V12.7. Playback avoids applying sustain twice.

Supervised losses, component logging, equal pitch weights and three gradient-trained global thresholds remain. Best checkpoints minimize **validation AvgF loss over F1–F5**. Recognizer LR starts at 0.0003 and threshold LR at 0.003; both halve after **15 consecutive non-improving epochs**, using absolute `1e-6` tolerance. Early stopping is disabled.

README start/resume rows request **100 epochs / 50 additional epochs**, with **batch 6 × accumulation 2**, effective batch 12. After the 2026-10-25 data addition, 131 training recordings and 32 windows per file yield 4,192 windows and 350 optimizer updates per epoch. Validation retains its 16 recordings and 256 deterministic windows. See the [data-addition verification](../diagnostics/training-data-addition-2026-10-25.json). Accumulation uses actual sample counts, while nonlinear per-microbatch reductions can differ from a physical batch of 12.

V12.9 saves `piano-v12.9.pt`, `piano-v12.9.last.pt` and `piano-v12.9.history.jsonl`. Checkpoints, history, evaluation and inference results record sample rate 16000 and hop 320 explicitly. Validation signatures include this timing; older version signatures retain their prior definitions. Start randomly or initialize from a compatible V12.9 checkpoint only. Earlier checkpoints resume their own architecture and grid.

Desktop discovery prefers the best V12.9 checkpoint when available. Local inference/evaluation, all overlap modes, existing playback and the Python web service use the shared loader. The browser-only Site exporter keeps its existing supported architectures.

## Verification and limits

On **2026-10-25**, **225 checks passed** on CPU in **78.981 seconds**, with no failures, errors or skips. See [the verification report](../diagnostics/v129-verification.json). Checks cover exact parameter count, 201-frame alignment, default-size CPU forward/backward/optimizer, branch/head routing, absence of the short branch, timing isolation, checkpoint roundtrips, training/resume, loss reporting, accumulation, AvgF selection, LR timing, overlaps, evaluation and older-model compatibility.

GPU peak memory and runtime were not measured for V12.9. Full training and recognition-quality comparisons follow separately. Removing short-FFT features changes attack-time evidence; the single long FFT and existing downstream blocks must be evaluated together. Faster epochs or better recognition are not assumed.
