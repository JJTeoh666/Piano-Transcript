# Version 12.10 model reference

[README](../README.md#v1210-model) · [Training commands](../README.md#training-commands) · [V12.2 reference](model-v122.md)

V12.10 is `onsets-dual-stft-separate-cnn-sustain`, model version **12.10**, checkpoint format **33**. It preserves V12.2's acoustic/recurrent design and removes the event FAN stack. Its selected direct event connection keeps width192, giving **10,946,086 total parameters** and **10,946,083 trainable** with the three note thresholds frozen.

## Structure and routing

```text
16 kHz mono audio
 ├─ STFT2048 → spectral CNN384 ─┐
 └─ STFT8192 → spectral CNN384 ─┴─ concat768 → Linear384 / LayerNorm / GELU / dropout
                                                    │
                      ┌─────────────────────────────┴─────────────────────┐
                      ↓                                                   ↓
             Two-layer BiGRU224/direction                       Parallel residual CNN
                      ↓ LayerNorm448                              384→768→384
                      ├───────────────────────────────────────────────────┘
                      │                         concat832 → LayerNorm832
                      │                         ├─ CNN832→192 → Linear88 → onset
                      │                         ├─ CNN832→192 → Linear88 → offset
                      │                         └─ CNN832→192 → three Linear1 → pedal activity/down/up
                      ↓
          Frame residual CNN448→896→448
                      ↓
          Separate Linear448→88 heads → frame / velocity
```

The event input is exactly the concatenation of **normalized recurrent features** and the **raw parallel residual-CNN output**, followed by standalone `event_input_norm`. There is no FAN, no shared learned event projection and no projected skip around the removed FAN. The three task CNNs each receive the same normalized832-feature tensor and independently learn a kernel3, padding1 convolution to192 channels, eight-group GroupNorm, GELU and dropout0.2.

Frame/velocity predictions pass through the recurrent branch and frame residual CNN; they do not read parallel-CNN or event-CNN features. Event predictions read both the recurrent and parallel paths. Onset, offset and pedal CNNs and their linears have independent weights. There is no dedicated pedal GRU.

Default acoustic width is384, GRU hidden size224 per direction, two GRU layers, one frame residual block and event width192. `--residual-blocks` controls the frame stack; the parallel residual CNN remains a single block. Feature/event widths must be integers at least16 and divisible by8; GRU hidden size must be at least4 and divisible by4. FFT, depth, backend and release-persistence controls remain available; FAN-specific options are rejected. Configuration stores all supported dimensions without obsolete FAN fields.

## Preprocessing and timing

Both FFTs retain full magnitude spectra, centered periodic Hann windows, constant padding and float32 processing under autocast. Magnitudes are divided by `n_fft/2` and transformed by `log1p(10 × scaled magnitude)`; waveform amplitude is preserved. Spectral encoders retain channels16/32/64/96, frequency-only pooling2/2/2/8, GroupNorm and GELU.

| Branch | Context | Bins | Frequency spacing |
| --- | --- | ---: | ---: |
| Short FFT2048 | 128 ms | 1025 | 7.8125 Hz |
| Long FFT8192 | 512 ms | 4097 | 1.953125 Hz |

The **320-sample /20 ms hop** produces `floor(samples/320)+1` outputs, including201 frames per four-second input. Four note tensors (`frame`, `velocity`, `onset`, `offset`) have88 values per frame; `pedal`, `pedal_onset` and `pedal_offset` have one each. Centered FFTs and bidirectional recurrence use future sound within each inference section.

## Targets, training and checkpoints

Onsets and offsets use the current triangular policy, sampled at absolute frame times:

\[
y(t)=\max\left(0,1-\frac{|t-t_{event}|}{0.04}\right).
\]

Targets use unrounded MIDI times and pointwise maximum for overlapping same-pitch events. Full-performance sustain extension precedes window selection, so event tails crossing windows are retained without artificial boundary events. Velocity follows the strongest contributing onset. Event BCE uses the current target-dependent element weighting; other losses and equal-pitch weighting are retained.

Frame and pedal targets remain binary. Three pedal outputs retain current sustain decoding and playback. Note releases during pedal holds extend to pedal-up, capped by the next same-pitch strike. Decoding retains40 ms note-peak separation, local timing interpolation bounded to±10 ms, conservative60 ms duplicate consolidation, three-frame release persistence and existing minimum-duration rules. Overlap probabilities are combined before one decoding pass.

Fresh V12.10 training defaults to fixed **frame/onset/offset0.5**, with no threshold optimization or threshold-loss contribution. Explicit threshold learning/initialization choices retain their behavior; resume restores checkpoint settings and preserves the existing optimizer-reset safeguards for policy changes. Earlier architectures keep their original defaults. Pedal decoding continues using its existing distinct activity/down/up thresholds.

The recipe uses four-second clips,32 sampled clips per recording, augmentation, batch12, accumulation1 and LR0.0003. LR halves after15 consecutive non-improving epochs. Early stopping is disabled. Primary selection remains minimum validation F1–F5 AvgF loss; the separate best-note checkpoint tracks decoded onset-plus-offset note F1. Training metrics retain comparable frame BCE and component logging. Dataset, validation and test splits remain unchanged.

Files are `piano-v12.10.pt`, `piano-v12.10.best-note.pt`, `piano-v12.10.last.pt` and `piano-v12.10.history.jsonl`. Start randomly or initialize from compatible V12.10 checkpoints only. Resume restores older models' original architectures. Calibration uses validation recordings and produces a separate tuned inference checkpoint; the untouched test split should be evaluated after selecting settings.

## Parameter budget and validation

| Component | Parameters |
| --- | ---: |
| FFT encoders and fusion | 3,479,424 |
| BiGRU and output normalization | 1,726,592 |
| Parallel residual CNN | 1,772,928 |
| Frame residual CNN and frame/velocity linears | 2,491,504 |
| Event input normalization | 1,664 |
| Three independent event CNNs | 1,439,424 |
| Five event linears | 34,547 |
| Thresholds | 3 |
| **Total** | **10,946,086** |

The tests check counts, alignment, direct connections, independent branch gradients, finite forward/backward/optimizer behavior, FFT scaling and state/configuration roundtrips. Native inference, desktop playback, three overlap modes, quiet normalization and velocity correction retain their existing APIs. The local architecture explorer documents the actual forward routing, and training/benchmark discovery recognizes numeric version12.10 after12.9.

Run a bounded batch12 GPU check only when idle. The spectral CNN frontend may use more activation memory than newer linear frontends; if necessary, use batch6 with accumulation2 while retaining effective batch12. Full training and quality comparison are separate work. This experiment changes event processing, target policy and thresholds together, so a quality difference cannot be attributed solely to removing FAN.
