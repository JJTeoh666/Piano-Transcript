# V14.4: restored task CNNs with stronger soft orthogonality

V14.4 uses architecture `onsets-dual-logmel-orthogonal-coordinated-four-gru-sustain`, checkpoint format **39**. It has **30,759,926 total parameters**, or **30,759,923 trainable** with its three thresholds frozen. Fresh automatic training selected V14.4 when introduced; V15 is now the default. Older checkpoints resume their own saved architectures and settings.

## Signal flow

```text
16 kHz mono audio
  Short STFT2048 -> 512 log-mel bands --+
  Long STFT8192  -> 512 log-mel bands --+-> concatenate 1024
                                           |
                  +------------+-----------+------------+
                  v            v           v            v
                Frame        Pedal       Offset        Onset
                  |            |           |            |
        independent projected residual CNN in each task:
        main 1024 -> 1024 -> 512, kernel3
        skip 1024 -> 512, kernel1, with bias
        output = GELU(main + skip)
                  |            |           |            |
        independent two-layer BiGRU224 per direction -> LayerNorm448
        independent output CNN448 -> 288 -> linear heads
                  |            |           |            |
             raw frame/     activity/    raw offset     onset
              velocity     down/up

Offset correction: live offset features288 + detached raw-frame88/onset88/pedal3
  -> Conv467 -> 128, kernel3 -> GroupNorm8/GELU/dropout -> Linear128 -> 88
  -> add to raw offset logits
Frame correction: live raw-frame probabilities88 + detached onset88/offset88/pedal3
  -> one-layer BiGRU128 per direction -> LayerNorm256/dropout -> Linear256 -> 88
  -> add to raw frame logits
```

Restore all four first task CNNs from V14.3's `1024 -> 768 -> 512` to **`1024 -> 1024 -> 512`**. Preserve the normalization/dropout placement, projected residual additions, four independent task paths and 512-feature CNN outputs. Additional depth blocks remain `512 -> 1024 -> 512` identity-residual blocks. There is no raw-CNN bypass around a main GRU. `--cnn-hidden-width` controls the first block's intermediate width; its default is **twice feature width** and it must be at least 16 and divisible by 8.

Both spectrograms are computed once and shared. Preprocessing remains centered Hann windows, constant padding, float32 full magnitude divided by each FFT size/2, Slaney area-normalized mel filters over 27.5–8000 Hz, and `log1p(10 * mel)`. Short/long contexts are 128/512 ms. Hop 320 at 16 kHz gives 20 ms predictions and 201 aligned frames per four-second input. No learned projection precedes the four task CNNs.

Keep acoustic width 512, main GRU hidden 224 per direction, two GRU layers, head width 288, one residual block per path and dropout 0.2. All seven public outputs remain: frame/velocity/onset/offset are88-wide; pedal activity/down/up are scalar. Raw predictions are computed first, corrected offsets second and corrected frames last. Cross-task cues are detached; offset correction's own features and frame correction's own raw-frame probabilities remain connected. Both correction output linears initialize to zero. No hard pedal-based extension is added.

| Component | Parameters |
| --- | ---: |
| Four first input CNN blocks, including projected skips | 20,992,000 |
| Four acoustic BiGRUs and normalizations | 7,594,496 |
| Four output CNNs | 1,551,744 |
| Seven acoustic linear heads | 102,595 |
| Offset correction | 191,064 |
| Frame correction | 328,024 |
| Thresholds | 3 |
| **Total** | **30,759,926** |

The increase over V14.3 is 4,721,664 parameters (**18.13%**). Memory and runtime depend on activations and backend as well as parameter count; batch 16 requires a measured training-step preflight.

## Training-only regularization

Keep policy `normalized_offdiag_per_filter_v1` unchanged, with a V14.4 default coefficient of **0.003**. V14.3 keeps its existing **0.001** default. Apply the penalty only to the first kernel-3 convolution's weights in each of the four task CNNs. Biases, second convolutions, projected skips, output CNNs, GRUs, correction stages and thresholds are excluded. There is no cross-task orthogonality constraint.

Flatten output filters into rows and L2-normalize each row with epsilon 1e-8, in float32. For layer l with C output filters:

```text
R_l = sum(i != j, dot(normalized_filter_i, normalized_filter_j)^2) / C
R = mean(R_l over the four selected layers)
training_total = existing_supervised_and_threshold_loss + 0.003 * R
```

The diagonal is excluded, so filter magnitudes are not forced to one. The reduction is per filter, not per filter pair. This is a soft weight penalty, not hard projection or a guarantee of uncorrelated activations. Increasing the coefficient threefold does not guarantee threefold effective optimization influence, especially when CNN width also changes.

Calculate/backpropagate once per optimizer update, after sample-weighted microbatch gradients and before common gradient clipping. Unequal batches and incomplete accumulation groups do not multiply its strength. Zero weight disables penalty calculation and these filter diagnostics. Inference performs no regularizer work and regularization adds no trainable parameters or audio forward passes.

History preserves `train_orthogonal_loss`, `train_loss_components.orthogonal`, `train_supervised_loss` and saved policy/coefficient. When regularization is enabled, V14.4 additionally records `orthogonal_diagnostics` once per completed epoch: each path's output-filter count, penalty and **RMS off-diagonal cosine = sqrt(R_l / (C - 1))**. These are post-update weight snapshots, distinct from the training-averaged penalty. RMS cosine supports comparison across CNN widths. Validation losses omit regularization; minimum F1–F5 AvgF controls primary checkpoint selection and LR, while decoded note F1 controls the independent note-best checkpoint.

## Training and compatibility

The [local command table](../README.md#training-commands) and [separate Colab table](../README.md#google-colab-training-commands-v143-onward) document **one fresh 100-epoch run**, then **50 additional epochs** on resume. Use fixed thresholds 0.5/0.5/0.5, recognizer LR 0.0003, exact 15 consecutive non-improving epochs before halving LR, disabled early stopping, seed 42, deterministic uniform sampling and 32 four-second clips per recording. Keep equal pitch weights, sustain-extended targets, 40 ms triangular note events, existing losses, velocity labels, decoding, overlap, quiet normalization, velocity correction and playback.

Use frozen manifest `checkpoints/datasets/maestro-all-2026-11-15.json` with the existing 370 training recordings: 11,840 sampled clips per epoch. The `v13.8.1` gain profile remains −12 to +6 dB with peak protection at 0.98. Do not change dataset contents.

The selected recipe is **batch 16 × accumulation1**. Preflight a complete forward/backward/optimizer update before a long run; if unavailable memory prevents it, use **8 × 2**, then **4 × 4**, preserving effective batch 16. Nonlinear per-batch reductions mean accumulated and physical batches need not be numerically identical. Keep the selected recipe consistent within the run. On Colab, verify the actual Drive mount at `/content/gdrive`; creating an unmounted Drive-like directory does not persist files.

Save `piano-v14.4.pt`, `.best-note.pt`, `.last.pt` and `.history.jsonl` separately. Colab commands use prefix `piano-v14.4-colab` on mounted Drive. Resume restores architecture, widths, regularization, sampler, augmentation, thresholds and optimizer/scheduler. Reject coefficient changes on resume; use a separate output with compatible V14.4 `--init-from` for a new experiment. Reject ordinary cross-version initialization even where tensor shapes happen to match. V14.3's narrower weights and `--init-v14` are unsupported. Older versions retain their original defaults and behavior.

## Bounded local GPU measurement

A short FP32 check on the local **RTX4050 Laptop GPU (6GB)** completed two four-second, batch16/accumulation1 AdamW updates in **5.017 seconds total**. Peak allocated memory was **1,402.0MiB**, with **1,490.0MiB reserved**. Gradients were finite and nonzero after the second update, and frozen thresholds remained unchanged. The check used the Windows native GRU backend. These measurements do not establish Colab T4/cuDNN memory use, a full epoch time or recognition quality. See the [measurement artifact](../diagnostics/v144-gpu-smoke.json).

## Evaluation

After training, add only the selected checkpoint to **All models**, leaving completed benchmarks intact:

```powershell
python -m piano_ml compare --data data/maestro --checkpoints checkpoints/piano-v14.4.best-note.pt --device auto
```

Tune thresholds on validation recordings and save a separate calibrated inference checkpoint:

```powershell
python -m piano_ml evaluate --data data/maestro --checkpoint checkpoints/piano-v14.4.best-note.pt --split validation --full-recordings --context-seconds 1 --overlap-blend weighted --tune-thresholds --calibrate-output checkpoints/piano-v14.4.tuned.pt --output diagnostics/v144-calibration.json --device auto
```

Compare using the same 16-recording held-out calibration protocol. V14.3's existing result is note F1 **0.7171**, onset F1 **0.8873**, offset MAE **133.7 ms** and offset P90 **347.3 ms**. A promising provisional outcome requires at least +0.01 absolute note F1, onset decline no greater than 0.005 and non-worsening offset MAE/P90. Historical changes in data, architecture and batch settings prevent attribution to regularization alone. V14.4 changes both width and coefficient in a single run, so it measures their combined result.

Implementation includes automated verification and short smoke checks. Long training and full benchmarks remain separately invoked; accuracy and runtime improvements are not assumed.
