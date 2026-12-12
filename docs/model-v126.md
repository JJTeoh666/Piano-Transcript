# Version 12.6 model reference

[README](../README.md) · [Training command table](../README.md#training-commands) · [V12.5 reference](model-v125.md)

V12.6 is `onsets-dual-stft-linear-heads-fan-sustain`, the default for fresh automatic training. Its default configuration has **20,057,206 trainable parameters**, model version **12.6** and checkpoint format **21**. It replaces V12.5's frame and event output CNNs with direct linear heads, retains the projected residual around FAN and widens the retained blocks to preserve the approximate 20-million-parameter budget.

## Structure

```mermaid
flowchart TD
    A[16 kHz mono audio] --> B[Short STFT 2048 / 1025 bins]
    A --> C[Long STFT 8192 / 4097 bins]
    B --> D[Linear 1025 to 672 / LayerNorm / GELU / dropout]
    C --> E[Linear 4097 to 672 / LayerNorm / GELU / dropout]
    D --> F[Concatenate 1344 / Linear to 672 / LayerNorm / GELU / dropout]
    E --> F
    F --> G[Left residual CNN / 672 to 1344 to 672]
    F --> H[Right residual CNN / 672 to 1344 to 672]
    G --> I[Two-layer BiGRU / 336 per direction / LayerNorm 672]
    I --> J[Linear 672 to 88 / frame activity]
    I --> K[Linear 672 to 88 / velocity]
    H --> L[LayerNorm / FAN 672 to 336 / LayerNorm / dropout]
    L --> M[FAN 336 to 336 / LayerNorm / dropout]
    H --> N[Skip Linear 672 to 336 / bias]
    M --> O[Add / 336 features / no extra activation or normalization]
    N --> O
    I --> P[Concatenate recurrent 672 plus residual-FAN 336 / 1008]
    O --> P
    P --> Q[Linear 1008 to 88 / note onset]
    P --> R[Linear 1008 to 88 / note offset]
    P --> S[Three Linear 1008 to 1 heads / pedal activity, onset, offset]
```

Each spectral projection reads one complete magnitude spectrum per frame. Short and long branches have independent Linear, LayerNorm, GELU and dropout modules with **no convolution or pooling**. Their 672-feature outputs concatenate and pass through a `1344→672` projection with LayerNorm, GELU and dropout.

Two independent residual CNN paths read the fused acoustic features. Each default path has one block with temporal convolutions `672→1344→672`, kernel size 3, padding 1, eight-group GroupNorm, GELU and dropout, using the existing direct residual connection. The left path feeds a two-layer bidirectional GRU with **336 hidden units per direction**, followed by LayerNorm over its 672-feature output.

Frame activity and velocity each use an independent `672→88` linear head directly on normalized GRU features. The post-GRU frame CNN is removed; no extra activation, dropout or normalization is inserted between the normalized GRU features and these linears.

The right residual path feeds input LayerNorm and two FAN layers, `672→336→336`, each followed by LayerNorm and dropout. FAN learns cosine, sine and nonperiodic feature transformations. A separate learned `672→336` linear projection with bias reads the **same raw right-CNN features**, before FAN's input normalization.

For right-CNN features \(R\) and normalized GRU features \(G\):

\[
E=\operatorname{FANStack}(R)+\operatorname{Linear}_{672\rightarrow336}(R),
\qquad Z=\operatorname{concat}(G,E).
\]

`FANStack` includes its input normalization and both layers' normalization/dropout. The skip adds **after the final FAN normalization/dropout**, with no further normalization or activation. Its 336-feature result concatenates with the 672 GRU features to form **1008 event features**.

Onset and offset each read these features through their own `1008→88` linear head. Pedal activity, pedal onset and pedal offset use three independent `1008→1` linear heads. The three event CNNs are removed, and there is no extra projection or nonlinear processing between concatenation and the output linears. All seven heads return logits; existing sigmoid and decoding behavior remains shared with earlier models. Default dropout is **0.2** in the retained blocks.

## FFT preprocessing and timing

| Branch | Hann window | Frequency bins | Frequency spacing |
| --- | --- | ---: | ---: |
| Short STFT | 2048 samples / 128 ms | 1025 | 7.8125 Hz |
| Long STFT | 8192 samples / 512 ms | 4097 | 1.953125 Hz |

Both branches retain complete linear magnitude spectra. At 16 kHz, centered periodic Hann windows use constant zero padding and a **320-sample / 20 ms hop**. Magnitudes are divided by the fixed Hann-window sum (`n_fft/2`) and transformed with `log1p(10*magnitude)`. FFT computation stays float32 under autocast. Individual audio windows are not amplitude-normalized.

All seven outputs have `floor(samples/320)+1` frames, so four seconds produces **201 aligned frames**. Removing output CNNs does not change FFT context or the frame grid. Centered FFTs and bidirectional recurrence use future audio inside the available section. FAN receives right-CNN features only; event heads receive recurrent context through the final concatenation.

## Parameter budget and configuration

| Component | Trainable parameters |
| --- | ---: |
| FFT linear projections and acoustic fusion | 4,351,200 |
| Left and right residual CNN paths | 10,850,112 |
| Two-layer BiGRU and output normalization | 4,073,664 |
| Frame and velocity linear heads | 118,448 |
| FAN layers and normalization | 257,040 |
| Projected residual around FAN | 226,128 |
| Event linear heads | 180,611 |
| Learned global thresholds | 3 |
| **Total** | **20,057,206** |

The total is **0.29% above 20 million**. The FAN skip has `672*336 + 336 = 226,128` parameters. Default feature width is **672**, hidden size is **336 per GRU direction**, event width is **336**, and GRU/FAN depths are two.

Configurable dimensions are saved in `model_config`. Existing FFT, feature-width, hidden-size, GRU-layer, event-width, event-FAN-layer, backend and release-persistence options apply. Feature and event widths must be at least 16 and divisible by eight; hidden size must be at least four and divisible by four. Changing these dimensions changes the parameter budget.

`--event-width` controls FAN output and its skip projection; there are no event CNN widths in V12.6. `--residual-blocks` controls the **left stack before the GRU**; the right path has one fixed residual block. `--fan-window` belongs to V11's raw-audio FAN frontend and is rejected for V12.6.

## Targets, decoding and training

V12.6 retains V12.5's saved note-event policy. Note onset/offset targets use triangular supports with a **40 ms half-width**, computed from unrounded events on the complete sustain-extended performance before window selection. Frame and pedal targets remain binary. Note-event BCE weights the entire term by `1 + (event_weight - 1) × target`; velocity labels follow the strongest onset triangle, with earlier events winning ties.

The saved `triangular_peaks_v1` decoder retains two-frame onset peak separation, plateau consolidation and conservative shallow-valley duplicate suppression. Same-pitch candidates within 60 ms consolidate only when the valley remains at least 75% of the lower peak; stronger peaks win, with earlier candidates winning ties. Accepted note events use local triangular timing interpolation bounded to ±10 ms, with recording-boundary and degenerate-fit fallbacks. Timing refinement runs after overlap probabilities have been combined. Missing event-policy metadata preserves legacy behavior on older checkpoints.

Sustain-extended durations remain: key releases under pedal extend to pedal-up, capped by the next strike of the same pitch, before window selection. The three pedal heads retain their supervised targets and decoder. Playback avoids applying pedal extension twice to notes whose durations already include sustain.

Existing supervised losses, comparable frame-BCE logging, equal pitch weights and three gradient-trained global thresholds remain. **Minimum validation AvgF loss over F1–F5** selects the best checkpoint. Recognizer LR starts at **0.0003** and threshold LR at **0.003**. Both rates halve after **15 consecutive non-improving epochs**, using absolute improvement tolerance `1e-6`. Early stopping remains disabled.

The README start command requests 100 epochs; resume requests 50 additional epochs. New commands use **physical batch 6 with accumulation 2**, nominal effective batch 12. Only one microbatch graph stays in GPU memory at a time. Gradients are weighted by actual sample counts within each accumulation group. Ratio-based threshold, release and velocity reductions remain per microbatch, so accumulation does not guarantee the same update as one physical batch of twelve.

The active dataset stays at **95 training, 16 validation and four test recordings**. With 32 windows per training recording, an epoch samples **3,040 four-second windows**. Batch 6 gives 507 microbatches; accumulation 2 gives **254 optimizer updates**. The final update contains four windows. Validation retains its 256 fixed windows. The 3,040 windows are sampled excerpts and can overlap; later epochs may select different positions.

## Compatibility and verification

Output names remain `frame`, `velocity`, `onset`, `offset`, `pedal`, `pedal_onset` and `pedal_offset`. Separate files are `piano-v12.6.pt`, `piano-v12.6.last.pt` and `piano-v12.6.history.jsonl`. Desktop discovery prefers the best V12.6 checkpoint after it exists; latest checkpoints restore the architecture, optimizer, scheduler, thresholds, random state and training policies on resume.

Start with random weights or compatible V12.6 initialization. Earlier checkpoints resume their original architectures. Cross-version initialization is rejected because direct heads and dimensions differ. Native inference/evaluation, desktop playback and all three overlap methods use the same checkpoint loading path. The browser-only Site exporter retains its existing supported architectures.

On **2026-10-21**, verification completed with **150 passed checks and one optional skipped CUDA test**. The default four-second CPU forward/backward/AdamW check confirmed the exact parameter count, 201-frame alignment and finite, nonzero gradients for every trainable parameter. Routing checks confirm direct linear inputs, shared raw right-CNN input to FAN and skip, either residual contribution working independently, isolated output-head gradients and frame/velocity isolation from the right/FAN branch.

Pipeline checks and V12.5/V12.4 regressions cover save/load/resume, compatible initialization, target policies, loss reporting, batch 6 with accumulation 2 including incomplete groups, AvgF, exact LR timing, requested epoch completion, evaluation/calibration, desktop discovery, sustain and all overlap methods. All **36 previous version training command rows** remain exactly unchanged; V12.6 adds two. See [the verification report](../diagnostics/v126-verification.json).

Full training and recognition-quality comparison follow separately. Removing output CNNs, changing widths and using a larger effective batch all affect training behavior; improved speed or accuracy is not assumed.
