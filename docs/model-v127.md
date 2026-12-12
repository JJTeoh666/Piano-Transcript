# Version 12.7 model reference

[README](../README.md) · [Training command table](../README.md#training-commands) · [V12.6 reference](model-v126.md)

V12.7 is `onsets-dual-stft-linear-heads-sustain`, available for explicit training; V13 is the fresh automatic default. Its default configuration has **20,058,318 trainable parameters**, model version **12.7** and checkpoint format **22**. It removes V12.6's FAN stack and its projected skip, and connects the right residual CNN directly to the event-feature concatenation. Retained widths increase slightly to preserve the approximate 20-million-parameter budget.

## Structure

```mermaid
flowchart TD
    A[16 kHz mono audio] --> B[Short STFT 2048 / 1025 bins]
    A --> C[Long STFT 8192 / 4097 bins]
    B --> D[Linear 1025 to 680 / LayerNorm / GELU / dropout]
    C --> E[Linear 4097 to 680 / LayerNorm / GELU / dropout]
    D --> F[Concatenate 1360 / Linear to 680 / LayerNorm / GELU / dropout]
    E --> F
    F --> G[Left residual CNN / 680 to 1360 to 680]
    F --> H[Right residual CNN / 680 to 1360 to 680]
    G --> I[Two-layer BiGRU / 340 per direction / LayerNorm 680]
    I --> J[Linear 680 to 88 / frame activity]
    I --> K[Linear 680 to 88 / velocity]
    I --> L[Concatenate normalized GRU 680 plus raw right-CNN 680 / 1360]
    H --> L
    L --> M[Linear 1360 to 88 / note onset]
    L --> N[Linear 1360 to 88 / note offset]
    L --> O[Three Linear 1360 to 1 heads / pedal activity, onset, offset]
```

Short and long spectral projections read one complete magnitude spectrum per frame. Each contains an independent linear layer, LayerNorm, GELU and dropout, with **no convolution or pooling**. Their 680-feature outputs concatenate and pass through a `1360→680` projection with LayerNorm, GELU and dropout.

Two independently parameterized residual CNN paths read the fused acoustic features. Each default path has one block with temporal convolutions `680→1360→680`, kernel size 3, padding 1, eight-group GroupNorm, GELU, dropout and the existing direct residual connection. The left path feeds a two-layer bidirectional GRU with **340 hidden units per direction**, followed by LayerNorm over its 680-feature output.

Frame activity and velocity each use an independent `680→88` linear head directly on normalized GRU features. The post-GRU frame CNN remains absent; no extra activation, normalization or dropout is added between the normalized GRU output and these linears.

The **raw right-CNN output** concatenates directly with normalized GRU features:

\[
R=\operatorname{RightResidualCNN}(X),\qquad
G=\operatorname{LayerNorm}(\operatorname{BiGRU}(\operatorname{LeftResidualCNN}(X))),
\]

\[
Z=\operatorname{concat}(G,R).
\]

The FAN stack and its former projected skip are entirely removed. No additional projection, normalization or activation is inserted before the concatenation. Both paths contribute 680 features by default, producing **1360 event features**. In a custom configuration, the event input width is `2 × hidden_size + feature_width`.

Onset and offset each have an independent `1360→88` linear head. Pedal activity, pedal onset and pedal offset each use their own `1360→1` linear head. Event CNNs remain absent; no additional processing is inserted between the concatenation and these linears. All seven heads return logits, with the existing sigmoid and decoding behavior. Default dropout is **0.2** in retained blocks.

## FFT preprocessing and timing

| Branch | Hann window | Frequency bins | Frequency spacing |
| --- | --- | ---: | ---: |
| Short STFT | 2048 samples / 128 ms | 1025 | 7.8125 Hz |
| Long STFT | 8192 samples / 512 ms | 4097 | 1.953125 Hz |

Both branches retain complete magnitude spectra. At 16 kHz, centered periodic Hann windows use constant zero padding and a **320-sample / 20 ms hop**. Magnitudes are divided by the fixed Hann-window sum (`n_fft/2`) and transformed with `log1p(10*magnitude)`. FFT computation stays float32 under autocast. Individual audio windows are not amplitude-normalized.

All seven outputs have `floor(samples/320)+1` frames, so four seconds produces **201 aligned frames**. Removing FAN does not change FFT context or frame spacing. Centered FFTs and bidirectional recurrence use future audio inside the available section. The right CNN has local temporal context; event heads also receive recurrent context through the final concatenation.

## Parameter budget and configuration

| Component | Trainable parameters |
| --- | ---: |
| FFT linear projections and acoustic fusion | 4,413,880 |
| Left and right residual CNN paths | 11,109,840 |
| Two-layer BiGRU and output normalization | 4,171,120 |
| Frame and velocity linear heads | 119,856 |
| Event linear heads | 243,619 |
| Learned global thresholds | 3 |
| **Total** | **20,058,318** |

The total is **0.29% above 20 million**. Default acoustic width is **680**, hidden size is **340 per GRU direction**, and GRU depth is two. The former FAN output width is no longer a configuration dimension.

Model dimensions are saved in `model_config`. Existing FFT, feature-width, hidden-size, GRU-layer, residual-block, backend and release-persistence options apply. Feature width must be at least 16 and divisible by eight; hidden size must be at least four and divisible by four. Changing these dimensions changes the parameter budget and the calculated event input width.

`--residual-blocks` controls the **left stack before the GRU**; the right path has one fixed residual block. V12.7 omits `event_width`, `event_fan_layers` and `fan_window` from model configuration. Explicit `--event-width`, `--event-fan-layers` or `--fan-window` is rejected for V12.7. Older architectures retain their original options and configurations.

## Targets, decoding and training

V12.7 retains V12.6's saved note-event policy. Onset and offset targets are triangular with a **40 ms half-width**, computed from unrounded events on the complete sustain-extended performance before selecting windows. Frame and pedal targets remain binary. Note-event BCE weights the entire term by `1 + (event_weight - 1) × target`; velocity labels follow the strongest onset triangle, with earlier events winning ties.

The saved `triangular_peaks_v1` decoder retains two-frame onset peak separation, plateau consolidation and conservative shallow-valley duplicate suppression. Same-pitch candidates within 60 ms consolidate only when the valley remains at least 75% of the lower peak; stronger peaks win, with earlier candidates winning ties. Accepted note events use local triangular timing interpolation bounded to ±10 ms, with recording-boundary and degenerate-fit fallbacks. Timing refinement runs after overlap probabilities have been combined. Missing event-policy metadata preserves legacy behavior when opening older checkpoints.

Sustain-extended durations remain: physical key releases under pedal extend to pedal-up, capped at the next strike of the same pitch, before window selection. The three pedal heads retain supervised targets and their decoder. Playback avoids applying pedal extension twice to durations that already include sustain.

Existing supervised losses, comparable frame-BCE logging, equal pitch weights and three gradient-trained global thresholds remain. **Minimum validation AvgF loss over F1–F5** selects the best checkpoint. Recognizer LR starts at **0.0003** and threshold LR at **0.003**. Both rates halve after **15 consecutive non-improving epochs**, using the same absolute `1e-6` improvement tolerance as checkpoint selection. Early stopping remains disabled.

The README start command requests 100 epochs; resume requests 50 additional epochs. Commands use **physical batch 6 with accumulation 2**, nominal effective batch 12. Only one microbatch graph remains on the GPU at a time. Gradients use actual sample counts within each accumulation group. Ratio-based threshold, release and velocity reductions remain per microbatch, so accumulated updates are not guaranteed to equal one physical batch of twelve.

The active dataset remains **95 training, 16 validation and four test recordings**. With 32 windows per training recording, each epoch samples **3,040 four-second windows**. Batch 6 gives 507 microbatches; accumulation 2 gives **254 optimizer updates**, with four windows in the final update. Validation retains its 256 fixed windows. Training windows can overlap and later epochs can sample different positions.

## Compatibility and verification

Output names remain `frame`, `velocity`, `onset`, `offset`, `pedal`, `pedal_onset` and `pedal_offset`. V12.7 saves `piano-v12.7.pt`, `piano-v12.7.last.pt` and `piano-v12.7.history.jsonl`. Desktop discovery prefers the best V12.7 checkpoint after it exists. Latest checkpoints restore architecture, optimizer, scheduler, thresholds, random state and training policies on resume.

Start with random weights or compatible V12.7 initialization. Earlier checkpoints resume their saved architectures. Cross-version initialization is rejected because FAN/skip removal and widths change the graph. Native inference/evaluation, desktop playback and all three overlap methods use shared checkpoint loading. The browser-only Site exporter retains its existing supported architectures.

On **2026-10-22**, verification completed with **154 passed CPU checks**. The default four-second forward/backward/AdamW check confirmed the exact parameter count, 201-frame alignment and finite, nonzero gradients for every trainable parameter. Routing checks confirm direct normalized-GRU frame/velocity inputs, the exact GRU/raw-right-CNN concatenation, independent output-head gradients and frame/velocity isolation from the right path. FAN, its former skip and output CNN modules and checkpoint parameters are absent.

Pipeline checks and V12.6/V12.5 regressions cover custom dimensions, rejected FAN options on fresh/resumed V12.7 runs, preserved older options, checkpoint initialization/resume, target policies, incomplete accumulation groups, loss reporting, AvgF selection, exact LR timing, requested epoch completion, sustain, repeated strikes, evaluation/calibration, desktop selection and all overlap methods. All **38 previous version training command rows** remain exactly unchanged; V12.7 adds two. See [the verification report](../diagnostics/v127-verification.json).

The dataset is unchanged. Full training and recognition-quality comparison follow separately; removing FAN and changing retained widths do not establish faster training or higher accuracy.
