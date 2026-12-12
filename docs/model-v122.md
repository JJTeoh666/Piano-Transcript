# Version 12.2 model reference

[README](../README.md) · [Training command table](../README.md#training-commands) · [V12.1 reference](model-v121.md)

V12.2 is `onsets-dual-stft-separate-fan-sustain`, available through its explicit architecture flag. Fresh automatic training now selects V12.4. It has **9,988,582 trainable parameters**, model version **12.2** and checkpoint format **17**. It separates the temporal CNNs for note onset, note offset and pedal prediction.

## Structure

```mermaid
flowchart TD
    A[16 kHz mono audio] --> B[Short STFT 2048 / CNN / 384]
    A --> C[Long STFT 8192 / CNN / 384]
    B --> D[Concatenate 768 / Linear to 384 / LayerNorm / GELU / dropout]
    C --> D
    D --> E[Two-layer BiGRU / 224 per direction / LayerNorm 448]
    D --> F[Parallel residual CNN / 384 to 768 to 384]
    E --> G[Frame residual CNN / 448 to 896 to 448]
    G --> H[Independent linear heads / frame activity and velocity]
    E --> I[Concatenate 832 / LayerNorm]
    F --> I
    I --> J[FAN 832 to 192 / LayerNorm / dropout]
    J --> K[FAN 192 to 192 / LayerNorm / dropout]
    K --> L[Onset CNN / 192 to 192]
    K --> M[Offset CNN / 192 to 192]
    K --> N[Pedal CNN / 192 to 192]
    L --> O[Linear 192 to 88 / note onset]
    M --> P[Linear 192 to 88 / note offset]
    N --> Q[Three linear 192 to 1 heads / pedal activity, onset, offset]
```

Both acoustic encoders feed a shared 384-feature fusion, followed by independent recurrent and convolutional paths. **Frame and velocity read only the normalized BiGRU output through the frame residual CNN.** Their predictions have no direct connection to the parallel CNN or event FAN. The event FAN reads the concatenation of normalized recurrent features and parallel-CNN features directly, without V12.1's extra joint projection.

Two FAN layers learn cosine, sine and nonperiodic features at each time step. Their temporal context comes from the preceding BiGRU and CNN. After FAN, onset, offset and pedal each have an independent temporal convolution with independent weights and normalization. Every task CNN uses a kernel of 3, padding 1, eight-group GroupNorm, GELU and dropout. The pedal CNN feeds three distinct linear heads: activity, onset and offset.

The parallel and frame residual blocks have independent weights and use temporal convolutions `width → 2×width → width`, kernel size 3, padding 1, eight-group GroupNorm, dropout and a direct residual connection followed by GELU. Default dropout is 0.2. Note heads produce 88 logits per time step; pedal heads produce one each. Joint note construction happens in the existing decoder.

## FFT preprocessing and alignment

V12.2 preserves V11.1/V12's full-spectrum magnitude preprocessing and independent spectral CNNs. The CNN channels are 16, 32, 64 and 96, with frequency-only pooling factors 2, 2, 2 and 8, GroupNorm, GELU and ceiling pooling.

| Branch | Window | Frequency bins | Frequency spacing |
| --- | --- | ---: | ---: |
| Short STFT | 2048 samples / 128 ms | 1025 | 7.8125 Hz |
| Long STFT | 8192 samples / 512 ms | 4097 | 1.953125 Hz |

Both centered periodic Hann windows use constant zero padding and a **320-sample / 20 ms hop**. Magnitudes are divided by the fixed Hann sum (`n_fft/2`), then transformed with `log1p(10*magnitude)`. FFT calculations stay float32 under autocast. There is no normalization of individual waveform windows, so input loudness is preserved.

All outputs have `floor(samples/320)+1` time steps, including **201 frames for four seconds**. Centered FFTs and bidirectional recurrence use future sound inside the section. This remains an offline transcription model.

## Parameter budget and configuration

| Component | Trainable parameters |
| --- | ---: |
| FFT encoders and acoustic fusion | 3,479,424 |
| Two-layer BiGRU and output normalization | 1,726,592 |
| Parallel residual CNN | 1,772,928 |
| Frame residual CNN and frame/velocity heads | 2,491,504 |
| FAN layers and normalization | 150,080 |
| Three independent task CNNs | 333,504 |
| Event linear heads | 34,547 |
| Learned global thresholds | 3 |
| **Total** | **9,988,582** |

Default dimensions are feature width 384, GRU hidden size 224 per direction, two recurrent layers, one frame residual block, event width 192 and two FAN layers. There is one fixed parallel residual block and one convolution per event task. `--residual-blocks` controls the frame branch only.

Existing FFT, feature-width, hidden-size, GRU-layer, event-width, event-FAN-layer, backend and release-persistence options apply. All configurable dimensions are saved in `model_config`. Feature and event widths must be at least 16 and divisible by eight; this also keeps GroupNorm valid for a one-frame, single-item input. The GRU hidden size must be at least four and divisible by four. `--fan-window` belongs to V11's raw-audio FAN and is rejected for V12.2.

The seven existing output names remain `frame`, `velocity`, `onset`, `offset`, `pedal`, `pedal_onset` and `pedal_offset`. Native inference, evaluation and all three overlap methods can use them unchanged.

## Sustain, training and compatibility

V12.2 retains V11's `sustain_extended` targets: a note released during a pedal hold continues to pedal-up, capped by the next strike of the same pitch. Extension happens on the complete performance before training or validation windows are chosen. The three pedal heads retain their supervised targets and decoder. Playback recognizes the sustain marker and avoids extending note durations twice.

The existing weighted frame, onset, offset, release, velocity and pedal losses remain in use. Reporting includes weighted components and comparable unweighted frame BCE. All pitches have equal default weights. Three global note thresholds learn through gradient descent, using F1–F5. **Minimum validation AvgF loss** selects the best checkpoint; decoded note scores remain diagnostics.

Fresh training uses recognizer LR 0.0003, threshold LR 0.003 and four-second windows. Fifteen consecutive non-improving epochs halve both rates, with absolute improvement tolerance `1e-6` and a minimum LR of `1e-6`. Resuming retains the saved policy unless an explicit override is supplied. Early stopping remains disabled. The existing 95 training recordings are used, with validation and test data unchanged.

Start from random weights or a compatible V12.2 checkpoint. Cross-version initialization is rejected because the frame routing and event layers differ. Resume restores each checkpoint's saved architecture, including earlier versions. V12.2 files are `piano-v12.2.pt`, `piano-v12.2.last.pt` and `piano-v12.2.history.jsonl`. The desktop app discovers the new version and keeps older checkpoints available; the browser-only Site export limits are unchanged.

## Verification and comparison

Verification on **2026-10-17** passed **87 checks** across the model, training pipeline, comparison metrics and regressions; two optional CUDA cases were skipped. The six new CPU model cases include a default four-second forward/backward/AdamW test, exact parameter count and finite, nonzero gradients for every trainable parameter. Other checks verified FFT scaling and float32 behavior, short and odd-length audio, configuration/state roundtrips and earlier model budgets. See the [verification report](../diagnostics/v122-verification.json).

Gradient isolation checks confirm that onset loss reaches its own CNN and the shared features while leaving offset and pedal CNNs without gradients; the same holds for offset and pedal. Frame/velocity losses leave the parallel CNN, FAN and all event heads without gradients. Event losses reach both recurrent and parallel paths. These tests verify routing, not recognition accuracy.

Independent task CNNs may help onset, offset and pedal learn different cues. They also divide the event capacity, and this version changes recurrent width and frame routing. A V12.1/V12.2 quality difference therefore cannot be attributed solely to splitting the CNNs. Compare trained checkpoints on the same recordings and clip boundaries, with identical overlap and decoding settings. Report onset F1, onset-plus-offset note F1, note-duration errors, pedal metrics and runtime. Full training and that recognition-quality comparison follow separately; faster inference, faster convergence and higher accuracy are not assumed.

The [README comparison commands](../README.md#compare-trained-v121-and-v122) run `diagnostics.compare_v121_v122` against completed V12.1 and V12.2 checkpoints. It uses identical validation audio, overlap, minimum-duration and release-persistence settings, records each model's learned thresholds, and reports note timing, duration, pedal and runtime metrics. It rejects missing or untrained checkpoints and adds no training or threshold calibration. Excerpts use the existing clip-boundary handling; full recordings remain the default.
