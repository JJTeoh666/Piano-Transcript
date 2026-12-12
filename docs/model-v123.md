# Version 12.3 model reference

[README](../README.md) · [Training command table](../README.md#training-commands) · [V12.2 reference](model-v122.md)

V12.3 is `onsets-dual-stft-separate-fan-sustain-large`, available through its explicit architecture flag. Fresh automatic training now selects V12.4. It has **19,907,878 trainable parameters**, model version **12.3** and checkpoint format **18**. It uses the same network connections and layer counts as V12.2, with feature, recurrent and event widths each increased by **1.5×**.

## Structure

```mermaid
flowchart TD
    A[16 kHz mono audio] --> B[Short STFT 2048 / CNN / 576]
    A --> C[Long STFT 8192 / CNN / 576]
    B --> D[Concatenate 1152 / Linear to 576 / LayerNorm / GELU / dropout]
    C --> D
    D --> E[Two-layer BiGRU / 336 per direction / LayerNorm 672]
    D --> F[Parallel residual CNN / 576 to 1152 to 576]
    E --> G[Frame residual CNN / 672 to 1344 to 672]
    G --> H[Independent linear heads / frame activity and velocity]
    E --> I[Concatenate 1248 / LayerNorm]
    F --> I
    I --> J[FAN 1248 to 288 / LayerNorm / dropout]
    J --> K[FAN 288 to 288 / LayerNorm / dropout]
    K --> L[Onset CNN / 288 to 288]
    K --> M[Offset CNN / 288 to 288]
    K --> N[Pedal CNN / 288 to 288]
    L --> O[Linear 288 to 88 / note onset]
    M --> P[Linear 288 to 88 / note offset]
    N --> Q[Three linear 288 to 1 heads / pedal activity, onset, offset]
```

The acoustic encoders and their fusion project to 576 features, up from 384. The BiGRU has 336 hidden units in each direction, up from 224, producing 672 normalized features. **Frame and velocity read these recurrent features through their residual CNN.** They do not read the parallel CNN or event FAN directly.

The event branch concatenates all 672 recurrent features and 576 parallel-CNN features. It applies LayerNorm to those 1248 features and two FAN layers with width 288, up from 192. Each FAN layer is followed by LayerNorm and dropout. FAN learns cosine, sine and nonperiodic features per frame; its temporal context comes from the preceding recurrent and convolutional paths.

Onset, offset and pedal have independent temporal convolutions. Each task CNN uses `288→288`, kernel size 3, padding 1, eight-group GroupNorm, GELU and dropout. The onset and offset CNNs each feed an 88-output linear head. Pedal activity, pedal onset and pedal offset have three separate scalar linear heads after the pedal CNN.

The parallel and frame residual CNNs use independent weights, two temporal convolutions `width→2×width→width`, kernel size 3, padding 1, eight-group GroupNorm, dropout and a direct residual connection followed by GELU. Default dropout is 0.2. There is one parallel residual block and one frame residual block by default.

## Spectra and frame alignment

The FFT preprocessing is unchanged from V12.2: full magnitude spectra, centered periodic Hann windows, constant zero padding and a **320-sample / 20 ms hop** at 16 kHz. The short window has 2048 samples / 128 ms and 1025 frequency bins; the long window has 8192 samples / 512 ms and 4097 frequency bins.

Magnitudes are divided by the fixed Hann-window sum (`n_fft/2`) and transformed with `log1p(10*magnitude)`. FFT computation remains float32 under autocast. There is no amplitude normalization of individual audio windows.

Both spectral CNNs keep their existing channels **16, 32, 64, 96**, GroupNorm, GELU and frequency-only ceiling pooling factors **2, 2, 2, 8**. Their final frequency-preserving projections become wider; the convolutional channel counts stay the same.

Every output has `floor(samples/320)+1` frames: **four seconds produces 201 frames**. Centered FFTs and bidirectional recurrence use future audio inside the section. The larger widths do not increase the FFT window, training context or prediction rate.

## Parameter budget and options

| Component | Trainable parameters |
| --- | ---: |
| Short FFT CNN | 1,020,864 |
| Long FFT CNN | 3,675,072 |
| Acoustic fusion and normalization | 665,280 |
| Two-layer BiGRU and output normalization | 3,880,128 |
| Parallel residual CNN | 3,986,496 |
| Frame residual CNN and frame/velocity heads | 5,543,504 |
| FAN layers and normalization | 335,712 |
| Three independent event CNNs | 749,088 |
| Event linear heads | 51,731 |
| Learned global thresholds | 3 |
| **Total** | **19,907,878** |

The model is **0.46% below 20 million parameters**. Defaults are feature width 576, hidden size 336 per GRU direction, two GRU layers, one frame residual block, event width 288 and two FAN layers. All configurable dimensions are saved in `model_config`. Existing FFT, feature-width, hidden-size, GRU-layer, event-width, event-FAN-layer, backend and release-persistence options apply.

Feature and event widths must be at least 16 and divisible by eight. The GRU hidden size must be at least four and divisible by four. `--residual-blocks` controls the frame branch only. `--fan-window` remains specific to V11's raw-audio FAN and is rejected here.

## Outputs and compatibility

The seven output names are unchanged: `frame`, `velocity`, `onset`, `offset`, `pedal`, `pedal_onset` and `pedal_offset`. Four note heads produce 88 logits per frame and three pedal heads produce one. The network retains `sustain_extended` note-duration semantics and three gradient-trained global thresholds with F1–F5. Target construction and event decoding use V12.3's saved version policy; those policies are separate from network dimensions.

V12.3's note onset and offset targets are **triangular**, with half-width **40 ms** around the event. Frame activity and pedal targets remain binary. Note event BCE is multiplied by `1 + (event_weight - 1) × target` across the whole BCE term; it does not apply `pos_weight` to fractional note-event targets. Velocity labels use the strongest overlapping onset triangle, with the earlier event winning a tie. V11's pedal-extended note durations are retained.

The `triangular_peaks_v1` decoder retains a minimum onset-peak distance of two frames. It consolidates candidates within 60 ms only when the valley remains at least 75% of the lower peak. Strongest candidates are considered first, ties prefer earlier candidates, and consolidation is nontransitive. Event timing uses a local triangular fit limited to ±10 ms, with plateau midpoints where applicable. The saved `event_policy` records `event_target_mode`, `event_target_half_width`, `event_loss_weighting` and `decoder_profile`. Earlier versions retain their legacy event policy.

Fresh training starts from random weights or compatible V12.3 initialization. Earlier models keep their original dimensions, network connections and checkpoint formats on resume. V12.2's default weights have different shapes from V12.3's defaults, so cross-version initialization is rejected explicitly. The new checkpoint files are `piano-v12.3.pt`, `piano-v12.3.last.pt` and `piano-v12.3.history.jsonl`.

The inherited implementation constructs only the requested layers. At matching custom dimensions and initialization seed, V12.2 and V12.3 produce exactly matching state tensors and raw output logits. Version-specific labels and decoding can still give different trained models or transcriptions.

## Verification and practical limits

On **2026-10-18**, seven CPU model checks passed and one optional idle-GPU check was skipped. The default four-second forward/backward/AdamW check verified the exact parameter count and finite, nonzero gradients for every trainable parameter. Other checks covered short and odd-length audio, FFT scaling and float32 behavior, state/configuration roundtrips, previous model budgets, matching-width V12.2 graph identity and independent task gradients.

The complete implementation verification covers **127 passed checks and two optional skipped CUDA unit tests**. A separate default-size GPU accumulation check completed two real optimizer updates with finite gradients and approximately **3.8 GiB reserved VRAM**. See [the complete report](../diagnostics/v123-verification.json), [GPU report](../diagnostics/v123-gpu-smoke.json) and [trained comparison commands](../README.md#compare-trained-v122-and-v123).

Onset-only loss reaches its own CNN, the FAN and both shared feature paths, leaving offset and pedal CNNs without gradients. Equivalent checks cover offset and pedal losses. Frame and velocity losses leave the parallel CNN and all event processing without gradients, matching the diagram.

These model checks do not establish recognition quality or batch-size memory requirements. Larger widths increase activation, gradient and optimizer memory. A batch-size check must use the intended device, four-second audio and a real forward/backward/optimizer step. Full training and comparison against V12.2 follow separately; improved accuracy or faster convergence is not assumed.

The training configuration uses physical batches of three with two gradient-accumulation steps for an effective batch size of six. Accumulation reduces the number of simultaneously resident examples; GroupNorm remains independent of the physical batch size. See the README for the start/resume commands and the recorded device verification.
