# Version 12.4 model reference

[README](../README.md) · [Training command table](../README.md#training-commands) · [V12.3 reference](model-v123.md)

V12.4 is `onsets-dual-stft-pregru-residual-fan-sustain`, the default for fresh automatic training. It has **19,909,894 trainable parameters**, model version **12.4** and checkpoint format **19**. It moves the left residual CNN before the BiGRU and combines recurrent and FAN features after FAN processing.

## Structure

```mermaid
flowchart TD
    A[16 kHz mono audio] --> B[Short STFT 2048 / CNN / 576]
    A --> C[Long STFT 8192 / CNN / 576]
    B --> D[Concatenate 1152 / Linear to 576 / LayerNorm / GELU / dropout]
    C --> D
    D --> E[Left residual CNN / 576 to 1152 to 576]
    D --> F[Right residual CNN / 576 to 1152 to 576]
    E --> G[Two-layer BiGRU / 288 per direction / LayerNorm 576]
    G --> H[Plain frame CNN / 576 to 576]
    H --> I[Independent linear heads / frame activity and velocity]
    F --> J[LayerNorm / FAN 576 to 288 / LayerNorm / dropout]
    J --> K[FAN 288 to 288 / LayerNorm / dropout]
    G --> L[Concatenate recurrent 576 and FAN 288 / 864]
    K --> L
    L --> M[Onset CNN / 864 to 288]
    L --> N[Offset CNN / 864 to 288]
    L --> O[Pedal CNN / 864 to 288]
    M --> P[Linear 288 to 88 / note onset]
    N --> Q[Linear 288 to 88 / note offset]
    O --> R[Three linear 288 to 1 heads / pedal activity, onset, offset]
```

The two spectral encoders share a 576-feature acoustic fusion. Two independently parameterized residual CNN paths read that fusion. The left residual CNN precedes the recurrent stack. Its two-layer bidirectional GRU has **288 hidden units per direction**, producing 576 features followed by LayerNorm.

Frame activity and velocity read a **plain temporal CNN** after the GRU. It has one `576→576` convolution, kernel size 3, padding 1, eight-group GroupNorm, GELU and dropout. There is no residual CNN or shortcut around this post-GRU convolution. Frame and velocity each have an independent `576→88` linear head.

The right residual CNN feeds LayerNorm and **two FAN layers**: `576→288→288`, each followed by LayerNorm and dropout. FAN learns cosine, sine and nonperiodic features. **FAN receives only right-CNN features; it does not receive GRU output.** The 288 FAN features are concatenated with the 576 normalized GRU features after both paths finish.

Three independent task CNNs read that 864-feature concatenation. Each has one `864→288` temporal convolution, kernel size 3, padding 1, eight-group GroupNorm, GELU and dropout. Onset and offset each have their own 88-output linear head; pedal activity, pedal onset and pedal offset have three separate scalar linear heads after the pedal CNN. There is no extra projection between concatenation and these task CNNs.

Each pre-GRU or right residual block uses temporal convolutions `576→1152→576`, kernel size 3, padding 1, eight-group GroupNorm, dropout and a direct residual connection followed by GELU. Default dropout is **0.2**. Both residual paths have one block by default and use independent weights.

## FFT preprocessing and timing

Both acoustic encoders retain full magnitude spectra, CNN channels **16, 32, 64, 96**, GroupNorm, GELU and frequency-only ceiling pooling factors **2, 2, 2, 8**. Their final frequency-preserving projections produce 576 features.

| Branch | Hann window | Frequency bins | Frequency spacing |
| --- | --- | ---: | ---: |
| Short STFT | 2048 samples / 128 ms | 1025 | 7.8125 Hz |
| Long STFT | 8192 samples / 512 ms | 4097 | 1.953125 Hz |

At 16 kHz, both branches use centered periodic Hann windows, constant zero padding and a **320-sample / 20 ms hop**. Magnitudes are divided by the fixed Hann-window sum (`n_fft/2`) and transformed with `log1p(10*magnitude)`. FFT computation stays float32 under autocast. Individual audio windows are not amplitude-normalized.

All seven outputs have `floor(samples/320)+1` frames, so four seconds produces **201 frames**. The FFT context, frame spacing and default four-second training window are unchanged. Centered FFTs and bidirectional recurrence use future audio inside the available section. The FAN path has local convolutional context; the event heads also receive recurrent context through the final concatenation.

## Parameter budget and configuration

| Component | Trainable parameters |
| --- | ---: |
| FFT encoders and acoustic fusion | 5,361,216 |
| Left pre-GRU residual CNN | 3,986,496 |
| Right residual CNN | 3,986,496 |
| Two-layer BiGRU and output normalization | 2,994,048 |
| Plain frame CNN and frame/velocity heads | 1,098,608 |
| FAN layers and normalization | 189,216 |
| Three independent event CNNs | 2,242,080 |
| Event linear heads | 51,731 |
| Learned global thresholds | 3 |
| **Total** | **19,909,894** |

The count is **0.45% below 20 million**, and only 2,016 parameters above V12.3. Default feature width is 576, hidden size is 288 per GRU direction, event width is 288, GRU depth is two and FAN depth is two. All configurable dimensions are saved in `model_config`.

**For V12.4, `--residual-blocks` controls the left residual stack before the GRU.** The right residual stack has one fixed block. In V12.3 this option controlled the post-GRU frame residual stack; older checkpoints retain that behavior. The V12.4 post-GRU frame CNN stays a single plain convolution.

Existing FFT, feature-width, hidden-size, GRU-layer, event-width, event-FAN-layer, backend and release-persistence options apply. Feature and event widths must be at least 16 and divisible by eight. Hidden size must be at least four and divisible by four. `--fan-window` belongs to V11's raw-audio FAN and is rejected for V12.4.

## Targets, decoding and training

V12.4 keeps V12.3's saved event policy. Note onset and offset targets are triangular, with a **40 ms half-width**. Frame activity and all pedal targets remain binary. Note-event BCE uses the whole-term weight `1 + (event_weight - 1) × target`. Velocity labels follow the strongest onset triangle, with earlier events winning ties.

The `triangular_peaks_v1` decoder uses the same onset consolidation and event-time refinement as V12.3. Its policy is saved independently of tensor dimensions, restored on load and reported in transcription/evaluation metadata. Missing event-policy metadata retains legacy behavior when older checkpoints are opened or resumed.

V11's `sustain_extended` targets remain: a physical release under pedal extends to pedal-up, capped by the next strike of the same pitch. Extension happens on the complete recording before selecting windows. The three pedal outputs keep their supervised targets and decoder, and playback avoids applying sustain to already extended durations twice.

The existing supervised losses, comparable frame-BCE reporting, equal pitch weights and three gradient-trained global thresholds remain in use. Minimum validation AvgF loss over **F1–F5** selects the best checkpoint. Recognizer LR defaults to 0.0003 and threshold LR to 0.003. Rates halve after 15 consecutive non-improving epochs with absolute improvement tolerance `1e-6`; early stopping remains disabled.

The README commands use physical batches of three with two accumulation steps for a **nominal effective batch of six**. This retains one microbatch graph at a time. Ratio-based threshold, release and velocity objectives are calculated per microbatch, so accumulated training is not guaranteed to match a physical batch of six exactly. The current GPU was busy; V12.4's GPU memory and runtime have not been measured.

## Compatibility and verification

The output names remain `frame`, `velocity`, `onset`, `offset`, `pedal`, `pedal_onset` and `pedal_offset`. Fresh training starts randomly or from a compatible V12.4 checkpoint. Earlier architectures keep their original graphs and defaults on resume; cross-version initialization is rejected because the processing paths and tensor shapes differ. V12.4 writes `piano-v12.4.pt`, `piano-v12.4.last.pt` and `piano-v12.4.history.jsonl`.

On **2026-10-19**, seven CPU model checks passed; one optional idle-GPU check was skipped. The default four-second forward/backward/AdamW check confirmed the exact count and finite, nonzero gradients for every trainable parameter. Other checks cover short/odd inputs, FFT amplitude and float32 behavior, configuration/state roundtrips and older model budgets.

The complete integration and regression verification totals **89 passed checks and two optional skipped CUDA unit tests**. It includes nine V12.4 pipeline checks and the V12.3 model/pipeline regressions, plus shared targets, decoding, accumulation, AvgF, loss reporting, app, overlap and README checks. See [the verification report](../diagnostics/v124-verification.json).

Routing checks verify that the pre-GRU residual output is the actual GRU input and the right residual output is the actual FAN input. A FAN-only loss leaves GRU and pre-GRU parameters without gradients. Each event task reaches both recurrent and right/FAN paths while leaving the other task CNNs untouched. Frame/velocity losses leave the right CNN, FAN and event heads without gradients.

Full training and recognition-quality comparison follow separately. Moving the residual CNN, moving the concatenation and reducing GRU width change the model's behavior despite its similar parameter count. Improvements in accuracy, duration estimation, convergence or speed are not assumed.
