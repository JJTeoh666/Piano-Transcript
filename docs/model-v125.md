# Version 12.5 model reference

[README](../README.md) · [Training command table](../README.md#training-commands) · [V12.4 reference](model-v124.md)

V12.5 is `onsets-dual-stft-linear-pregru-residual-fan-sustain`, the default for fresh automatic training. Its default configuration has **20,243,718 trainable parameters**, model version **12.5** and checkpoint format **20**. It replaces V12.4's two spectral CNN encoders with per-frame linear projections, widens the downstream network and adds a projected residual connection around the two FAN layers.

## Structure

```mermaid
flowchart TD
    A[16 kHz mono audio] --> B[Short STFT 2048 / 1025 bins]
    A --> C[Long STFT 8192 / 4097 bins]
    B --> D[Linear 1025 to 608 / LayerNorm / GELU / dropout]
    C --> E[Linear 4097 to 608 / LayerNorm / GELU / dropout]
    D --> F[Concatenate 1216 / Linear to 608 / LayerNorm / GELU / dropout]
    E --> F
    F --> G[Left residual CNN / 608 to 1216 to 608]
    F --> H[Right residual CNN / 608 to 1216 to 608]
    G --> I[Two-layer BiGRU / 304 per direction / LayerNorm 608]
    I --> J[Plain frame CNN / 608 to 608]
    J --> K[Independent Linear 608 to 88 heads / frame activity and velocity]
    H --> L[LayerNorm / FAN 608 to 304 / LayerNorm / dropout]
    L --> M[FAN 304 to 304 / LayerNorm / dropout]
    H --> N[Skip Linear 608 to 304 / bias]
    M --> O[Add / 304 features / no extra activation or normalization]
    N --> O
    I --> P[Concatenate recurrent 608 plus residual-FAN 304 / 912]
    O --> P
    P --> Q[Onset CNN / 912 to 304 / Linear 304 to 88]
    P --> R[Offset CNN / 912 to 304 / Linear 304 to 88]
    P --> S[Pedal CNN / 912 to 304 / three Linear 304 to 1 heads]
```

Each spectral projection reads an entire magnitude spectrum at one frame. It contains one linear layer, LayerNorm, GELU and dropout, with **no convolution or pooling**. The short and long projections have independent weights. Their 608-feature outputs concatenate and pass through a `1216→608` projection with LayerNorm, GELU and dropout.

Two independent residual CNN paths read the fused acoustic features. Each default path has one block with temporal convolutions `608→1216→608`, kernel size 3, padding 1, eight-group GroupNorm, GELU and dropout, using the existing direct residual connection. The left path feeds a two-layer bidirectional GRU with **304 hidden units per direction**, then LayerNorm over its 608-feature output.

Frame activity and velocity read a **plain temporal CNN** after the GRU: `608→608`, kernel size 3, padding 1, eight-group GroupNorm, GELU and dropout. Its two independent `608→88` linear heads retain velocity prediction for piano playback. There is no shortcut around this frame CNN.

The right residual path feeds input LayerNorm and two FAN layers, `608→304→304`, each followed by LayerNorm and dropout. FAN learns cosine, sine and nonperiodic feature transformations. Its residual connection starts from the **raw right-CNN output**, before FAN's input normalization, and uses a learned `608→304` linear projection with bias.

For right-CNN features \(R\) and normalized GRU features \(G\):

\[
E=\operatorname{FANStack}(R)+\operatorname{Linear}_{608\rightarrow304}(R),
\qquad Z=\operatorname{concat}(G,E).
\]

`FANStack` includes its input normalization and both layers' normalization/dropout. The skip is added **after the final FAN normalization/dropout**, with no further normalization or activation. The sum has 304 features; concatenation with the GRU's 608 produces **912 features**. There is no third concatenated skip tensor and no additional fusion projection at this point.

Three independent task CNNs each read all 912 features and apply a `912→304` temporal convolution, kernel size 3, padding 1, eight-group GroupNorm, GELU and dropout. Onset and offset each have an 88-output linear head. The pedal CNN feeds three independent scalar linear heads: activity, onset and offset. Default dropout is **0.2** throughout.

## FFT preprocessing and timing

| Branch | Hann window | Frequency bins | Frequency spacing |
| --- | --- | ---: | ---: |
| Short STFT | 2048 samples / 128 ms | 1025 | 7.8125 Hz |
| Long STFT | 8192 samples / 512 ms | 4097 | 1.953125 Hz |

Both branches retain their complete linear magnitude spectra. At 16 kHz, centered periodic Hann windows use constant zero padding and a **320-sample / 20 ms hop**. Magnitudes are divided by the fixed Hann-window sum (`n_fft/2`) and transformed with `log1p(10*magnitude)`. FFT computation stays float32 under autocast. Individual audio windows are not amplitude-normalized.

All seven outputs have `floor(samples/320)+1` frames; four seconds produces **201 aligned frames**. Removing spectral CNNs does not change FFT context or the frame grid. Centered FFTs and bidirectional recurrence use future audio inside the available section. The right residual/FAN path has local convolutional context, and event predictions also receive recurrent context through the concatenation.

## Parameter budget and configuration

| Component | Trainable parameters |
| --- | ---: |
| FFT linear projections and acoustic fusion | 3,858,976 |
| Left pre-GRU residual CNN | 4,441,440 |
| Right residual CNN | 4,441,440 |
| Two-layer BiGRU and output normalization | 3,335,488 |
| Plain frame CNN and frame/velocity heads | 1,218,000 |
| FAN layers and normalization | 210,672 |
| Projected residual connection around FAN | 185,136 |
| Three independent event CNNs | 2,497,968 |
| Event linear heads | 54,595 |
| Learned global thresholds | 3 |
| **Total** | **20,243,718** |

The total is **1.22% above 20 million**. The FAN skip adds exactly `608*304 + 304 = 185,136` parameters to the same-width graph without the skip, whose total is 20,058,582.

Default feature width is **608**, hidden size is **304 per GRU direction**, event width is **304**, GRU depth is two and FAN depth is two. Configurable dimensions are saved in `model_config`. Existing FFT, feature-width, hidden-size, GRU-layer, event-width, event-FAN-layer, backend and release-persistence options apply. Feature and event widths must be at least 16 and divisible by eight; hidden size must be at least four and divisible by four. Changing these options changes the parameter budget.

`--residual-blocks` controls the **left residual stack before the GRU**. The right residual stack has one fixed block. The post-GRU frame CNN and each event CNN remain single plain convolutions. `--fan-window` belongs to V11's raw-audio FAN frontend and is rejected for V12.5; here FAN operates on learned features.

## Targets, decoding and training

V12.5 retains V12.4's saved note-event policy. Onset and offset targets are triangular, with a **40 ms half-width**, computed from unrounded event times on the complete sustain-extended performance before selecting windows. Frame and pedal targets remain binary. Note-event BCE weights the entire term by `1 + (event_weight - 1) × target`; velocity labels follow the strongest onset triangle, with earlier events winning ties.

The saved `triangular_peaks_v1` decoder retains the two-frame onset peak separation, flat-peak consolidation and conservative shallow-valley duplicate suppression. Same-pitch candidates within 60 ms consolidate only when the valley remains at least 75% of the lower peak; stronger peaks win, with earlier candidates winning ties. Accepted note events use local triangular timing interpolation bounded to ±10 ms, with boundary/degenerate fallbacks. Timing refinement runs after overlapping probabilities have been combined. Event policies are restored and reported separately from tensor dimensions; missing policy metadata preserves legacy behavior for older checkpoints.

V11's `sustain_extended` durations remain: physical key releases under pedal extend to pedal-up, capped by the next strike of the same pitch. This transformation precedes window selection. The three pedal heads retain supervised targets and their existing decoder. Playback avoids applying pedal extension twice to already extended notes.

Existing supervised losses, comparable frame-BCE reporting, equal pitch weights and three gradient-trained global thresholds remain in use. **Minimum validation AvgF loss over F1–F5** selects the best checkpoint. Recognizer LR starts at **0.0003** and threshold LR at **0.003**. Both rates halve after **15 consecutive non-improving epochs**, using the same absolute `1e-6` improvement tolerance as checkpoint selection. Early stopping remains disabled.

The README start command requests 100 epochs and the resume command requests 50 additional epochs, using **physical batch 3 with accumulation 2**. Only one microbatch graph stays in memory at a time. Actual sample counts weight gradients within each accumulation group, including the incomplete final group. Ratio-based threshold, release and velocity reductions remain per microbatch, so this is not guaranteed to match a physical batch of six exactly.

The active dataset is unchanged: **95 training, 16 validation and four test recordings**. At 32 windows per training file, each epoch samples **3,040 four-second windows**, forming 1,014 microbatches and 507 optimizer updates at 3×2; the final update contains four windows. Validation retains 256 fixed windows.

## Compatibility and verification

The output names remain `frame`, `velocity`, `onset`, `offset`, `pedal`, `pedal_onset` and `pedal_offset`. Separate files are `piano-v12.5.pt`, `piano-v12.5.last.pt` and `piano-v12.5.history.jsonl`. The best file is preferred in desktop checkpoint discovery after it exists; the latest file restores the saved architecture, optimizer, scheduler, thresholds, random state and training policies on resume.

Start with random weights or compatible V12.5 initialization. Earlier checkpoints resume their original architectures; V12.4-to-V12.5 initialization is rejected because the frontend, skip connection and tensor shapes differ. The desktop app, native inference/evaluation and all three overlap methods use the same checkpoint loading path. The browser-only Site exporter remains limited to its existing supported architectures.

On **2026-10-20**, verification completed with **147 passed checks and two optional skipped CUDA tests**. The default four-second CPU forward/backward/AdamW check confirmed the exact parameter count, 201-frame alignment and finite, nonzero gradients for every trainable parameter. Dedicated skip checks confirm that FAN and skip receive the same raw right-CNN tensor and that either contribution works when the other is disabled. Event-CNN gradient isolation and frame/velocity isolation from the right/FAN branch also passed.

Integration and V12.4/V12.3 regressions cover save/load/resume, initialization, policy restoration, AvgF, loss reporting, accumulation, exact LR timing, requested epoch completion, evaluation/calibration, app discovery, sustain and all three overlap methods. All **34 previous training command rows** are unchanged; V12.5 adds two rows. See [the verification report](../diagnostics/v125-verification.json).

Full training has not been launched as part of this implementation. GPU memory/runtime and recognition quality require measurement. Removing spectral convolution and adding the projected skip do not establish faster training or higher accuracy.
