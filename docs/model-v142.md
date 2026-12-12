# Version 14.2 model reference

[README](../README.md#v142-coordinated-duration-model) · [Training commands](../README.md#training-commands) · [Architecture explorer](http://127.0.0.1:8765/models)

V14.2 is `onsets-dual-logmel-coordinated-four-gru-sustain`, model version **14.2**, checkpoint format **37**. Its default configuration has **30,759,926 parameters**, with **30,759,923 trainable** when the three note thresholds are frozen. It is the fresh automatic-training default. Earlier checkpoints retain their original architecture when resumed.

## Acoustic paths

The acoustic model is V14's exact dual log-mel frontend and four independent task paths:

```text
16 kHz mono waveform, batch1 × 64000 samples
  ├─ STFT2048 → magnitude/1024 → Slaney mel512 → log1p(10 × mel)
  └─ STFT8192 → magnitude/4096 → Slaney mel512 → log1p(10 × mel)
                 ↓ concatenate short then long
                 batch1 × 201 frames × 1024 features
                       ↓ shared input tensor
        Frame path / Pedal path / Offset path / Onset path
                       ↓ independently in each path
        Projected residual CNN1024→1024→512
                       ↓
        Two-layer BiGRU224 per direction
                       ↓
        LayerNorm448 → Output CNN448→288
                       ↓
        Existing linear output heads
```

Both FFTs use centered periodic Hann windows, constant padding, float32 magnitude processing and a **320-sample / 20 ms hop**. Acoustic window contexts are **128 ms and 512 ms**. Slaney area-normalized mel filters cover **27.5–8000 Hz**. No learned projection or convolution precedes the task CNNs; mel features are calculated once and the same concatenated tensor feeds all four paths.

Each first residual block has biased convolutions `1024→1024→512`, kernel3, padding1, stride1 and dilation1. Its main path is convolution → GroupNorm8 → GELU → dropout0.2 → convolution → GroupNorm8 → dropout0.2. The skip is a biased kernel1 convolution `1024→512`; the block returns `GELU(main + skip)`. Additional depth blocks use `512→1024→512` with identity skips.

All four two-layer BiGRUs, their LayerNorms and output CNNs have independent parameters. GRUs use 224 hidden units per direction and dropout0.2 between layers. Each output CNN is a biased kernel3/padding1 convolution `448→288`, GroupNorm8, GELU and dropout0.2. There is no raw-CNN bypass around a GRU.

The frame path's two `288→88` linears produce raw frame and velocity logits. Offset/onset have independent `288→88` linears. The pedal path has three independent `288→1` linears for activity, pedal-down and pedal-up. These logits feed the coordination stages before the public result dictionary is returned.

## Offset coordination

Let `F0`, `O0`, `N` and `P` be raw frame, raw offset, onset and three pedal logits. Let `Hoff` be the live 288-wide output-CNN features from the offset path. With `sg` denoting stopped gradients:

```text
Xoff = concat(Hoff, sg(sigmoid(F0)), sg(sigmoid(N)), sg(sigmoid(P)))
       288 + 88 + 88 + 3 = 467 features

DeltaOff = Linear128→88(
    Dropout0.2(GELU(GroupNorm8(Conv1D467→128(Xoff)))))

O = O0 + DeltaOff
```

The correction convolution uses kernel3, padding1, stride1, dilation1 and bias. It operates on the temporal axis without changing frame count. Layer ordering is exactly convolution, GroupNorm, GELU, dropout, then the per-frame linear. There is no sigmoid on `DeltaOff` before adding it to logits.

Offset loss reaches the offset path through its raw logit and its live features. Frame, onset and pedal probabilities supply evidence but do not receive offset-loss gradients through these new cue connections. Detachment does not remove their values or temporal context.

## Frame coordination

```text
Xframe = concat(sigmoid(F0), sg(sigmoid(N)), sg(sigmoid(O)), sg(sigmoid(P)))
         88 + 88 + 88 + 3 = 267 features

Xframe → One-layer bidirectional GRU128 per direction
       → LayerNorm256 → Dropout0.2 → Linear256→88 → DeltaFrame

F = F0 + DeltaFrame
```

The frame refiner's own raw-frame input remains connected to the frame path. Onset, corrected offset and pedal cues are detached. The frame loss consequently cannot change the offset correction or onset/pedal paths through these connections. The correction GRU follows the selected native/cuDNN backend policy, with no internal recurrent dropout for its single layer.

All raw task predictions are computed first, offset correction second and frame correction last. There is no recurrent feedback loop between corrected outputs. Main acoustic BiGRUs see the complete supplied context; the added frame GRU learns temporal relationships among the task probabilities.

## Parameters, outputs and configuration

| Component | Parameters |
| --- | ---: |
| Four input residual CNN paths | 20,992,000 |
| Four acoustic BiGRUs and normalizations | 7,594,496 |
| Four acoustic output CNNs | 1,551,744 |
| Seven acoustic linear heads | 102,595 |
| Offset correction CNN, normalization and linear | 191,064 |
| Frame correction BiGRU, normalization and linear | 328,024 |
| Threshold parameters | 3 |
| **Total** | **30,759,926** |

The increase over V14 is **519,088 parameters / 1.72%**. Defaults retain acoustic width512, hidden224, head288, two acoustic GRU layers and one residual block per task. Correction CNN width and frame-correction hidden size default to128. `--offset-refine-width` controls the correction CNN width (at least16, divisible by8); `--frame-refine-hidden` controls the correction GRU hidden size per direction (at least4, divisible by4). Model configuration saves both FFT sizes/mel counts, all widths, the fixed hop and `coordination_policy=detached_cross_task_residual_v1`. Custom dimensions are included in checkpoint compatibility checks; FAN-specific options remain unsupported.

The seven public tensors remain `frame`, `velocity`, `onset`, `offset`, `pedal`, `pedal_onset` and `pedal_offset`. Corrected frame and offset tensors are logits. Onset, velocity and pedal tensors are their original task logits. Four note tensors have shape `batch × frames × 88`, and three pedal tensors have shape `batch × frames × 1`; four-second audio gives **201 frames**. Shared inference applies sigmoid once, stitches probabilities using the selected overlap mode and decodes once.

## Training and warm starts

Both correction output linears initialize with zero weights and biases, making the initial corrections zero. This preserves the raw V14 computation before learning. Correction-hidden parameters intentionally have zero gradients on the first optimizer step; their gradients become active after the zero output layers change. Tests must check internal learning after two steps rather than treating this expected first-step behavior as a defect.

Existing supervised losses consume the final corrected frame/offset predictions. No auxiliary losses, physical-key-release target family or hard pedal-extension rule is added. Preserve sustain-extended note targets capped at the next same-pitch strike, 40 ms triangular onset/offset targets, velocity supervision, binary pedal labels, equal pitch weights, duplicate suppression and interpolation bounded to ±10 ms. Playback continues avoiding a second sustain extension.

Fresh defaults are fixed note thresholds 0.5/0.5/0.5, recognizer LR 0.0003, the `v13.8.1` random-gain profile (−12 to +6 dB with peak ceiling 0.98), four-second clips and 32 clips per recording per epoch. Training uses the existing frame positive weight 5, event weight 10, offset multiplier 1, release multiplier 0.25, velocity multiplier 0.5 and pedal multipliers 0.2. Primary selection and scheduling minimize validation F1–F5 AvgF loss; best-note checkpoints independently maximize decoded onset-plus-offset note F1. LR halves after 15 consecutive non-improving epochs and early stopping stays disabled.

The README documents 100 initial/50 additional epochs with batch 12/accumulation1. Use 6/2 for both paired runs if the batch 12 preflight cannot fit. Four-second windows are sampled deterministically with explicit `--window-sampling uniform`; omission remains the legacy sampling behavior for older recipes. Gain changes do not change target velocities.

Ordinary `--init-from` accepts matching V14.2 architecture/configuration only. The explicit `--init-v14 PATH` exception copies acoustic weights from a matching V14 checkpoint into a new V14.2 run, zeroes correction output linears, and creates a fresh optimizer. It is mutually exclusive with resume and ordinary initialization. Initial evaluation probabilities must match the V14 source exactly. Warm-start metadata identifies the source/version so those results are distinguishable from fresh architecture controls. Resume restores V14.2 weights, optimizer, thresholds, sampler and schedule; older checkpoint resumes preserve their own computation.

Files are `piano-v14.2.pt` (AvgF-best), `piano-v14.2.best-note.pt`, `piano-v14.2.last.pt` and `piano-v14.2.history.jsonl`. Calibrate thresholds on validation recordings into a separately named inference checkpoint. Calibrated inference artifacts cannot resume training. No existing model checkpoint is overwritten by introducing this version.

## Evaluation and verification

Use the paired V14/V14.2 fresh-run commands in the README with the same frozen dataset manifest, seed42, deterministic uniform sampling, augmentation, batch, loss weights and training budget. Benchmark only the selected new best-note checkpoints into All models, preserving historical scores. Both variants use all 16 complete validation recordings, weighted two-second overlap and identical held-out calibration. Report note/onset F1, offset MAE/median/P90, signed duration bias, pedal activity/down/up F1 and runtime.

A promising provisional result requires at least **+0.01 absolute note F1**, onset decline at most 0.005, and non-worsening offset MAE/P90. Single-seed findings do not establish repeatability. V14's historical lead over V12.2 is only 0.0034 and earlier runs differ in target/threshold/data policies; V14.1 has fewer completed epochs.

The bounded checks verify exact counts, short/odd/four-second alignment, cue values and detachment, gradient isolation, two-step correction learning, warm-start equivalence, checkpoint/resume behavior and legacy models. Shared regressions cover fixed thresholds, losses, accumulation, LR timing, sustain, repeated notes, all overlap modes, normalization, app discovery and playback. The GPU preflight uses synthetic four-second clips only and runs when an idle device can be confirmed. It reports allocated/reserved memory and runtime and retries6/2 only after CUDA out-of-memory. It never starts a dataset epoch.

On **13 November 2026**, **268 Python checks passed** in **82.646 seconds**, with no failures, errors or skips. The checks include a default-size CPU forward/backward/optimizer test and a small training/resume smoke test. The dashboard's **21 Node checks passed** separately. Eight V14.2/control README commands were parsed with command dispatch intercepted; none launched training or evaluation. See [the regression report](../diagnostics/v142-checks.json) and [detailed log](../diagnostics/v142-checks.log). An initial run identified three stale assertions about the previous automatic default; those assertions were updated while preserving the older architecture tests.

The idle-gated RTX 4050 Laptop GPU check also passed with **batch12 × accumulation1**. Two synthetic four-second optimizer updates took **3.477 seconds**, with **1,145.8 MiB allocated / 1,282.0 MiB reserved** peak PyTorch memory. The main and correction GRUs used the native backend; every trainable parameter had finite, nonzero gradients after the second update and frozen thresholds were unchanged. These allocator figures exclude CUDA-context and other-process memory and do not predict full-epoch speed. See [the GPU report](../diagnostics/v142-gpu-smoke.json).

No long training, full benchmark, dataset change or accuracy improvement is implied by the implementation. The new coordination stages can amplify an incorrect cue as well as correct an inconsistent duration; validation must determine whether they help.
