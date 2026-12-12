# V14.5: identity residual paths and stronger filter regularization

V14.5 uses architecture `onsets-dual-logmel-identity-orthogonal-coordinated-four-gru-sustain`, checkpoint format **40**. It has **37,710,838 total parameters**, or **37,710,835 trainable** with three frozen note thresholds. Fresh automatic training selected V14.5 when introduced; V15 is now the default. Older checkpoints resume their saved architectures and computation.

## Signal flow

```text
16 kHz mono audio
  Short STFT2048 -> log-mel512 --+
  Long STFT8192  -> log-mel512 --+-> concatenate 1024, short then long
                                       |
              +------------+-----------+------------+
              v            v           v            v
            Frame        Pedal       Offset        Onset
              |            |           |            |
       independent first identity-residual CNN in each task:
       main: Conv3 1024->1024 -> GN8/GELU/dropout
             Conv3 1024->1024 -> GN8/dropout
       skip: original 1024-feature input, no learned parameters
       output = GELU(main + input)
              |            |           |            |
       independent two-layer BiGRU, input1024, hidden224/direction
       independent LayerNorm448 -> output CNN448->288
              |            |           |            |
         raw frame/     activity/    raw offset     onset
          velocity      down/up

Offset correction: live offset features288 + detached frame88/onset88/pedal3
  -> Conv467->128, kernel3 -> GN8/GELU/dropout -> Linear128->88
  -> add to raw offset logits
Frame correction: live raw-frame probabilities88 + detached onset88/offset88/pedal3
  -> one-layer BiGRU128/direction -> LayerNorm256/dropout -> Linear256->88
  -> add to raw frame logits
```

V14.4's learned `1024->512` kernel-1 skips are removed entirely. The second convolution in each first task block now outputs 1024 features, so its input can be added directly. Each main GRU accepts 1024 features; its hidden width, output width and downstream heads remain unchanged. The shortcut is an identity mapping; the complete block still applies GELU after addition. No raw-CNN bypass surrounds a GRU.

`feature_width=512` remains the number of mel bands **per FFT**, while the derived task-CNN input/output width is `2 * feature_width=1024`. `--cnn-hidden-width` controls the first block's intermediate width and defaults to 1024. Additional depth blocks use the existing identity residual block at task width: **1024->2048->1024** by default. One block per task, two GRU layers, head width 288 and dropout 0.2 remain the defaults. The four paths have independent weights.

Both spectrograms are calculated once and shared. Retain centered Hann windows, constant padding, float32 magnitude divided by each FFT size/2, Slaney area-normalized mel filters over 27.5–8000 Hz and `log1p(10 * mel)`. The FFT contexts remain 128/512 ms. A 320-sample hop at 16 kHz produces **20 ms predictions and 201 frames per four-second input**. There is no learned frontend projection.

The seven outputs remain frame, velocity, onset and offset with 88 values per frame, plus scalar pedal activity, pedal onset and pedal offset. Retain V14.4's detached cross-task coordination. Offset correction's own features and frame correction's own raw-frame probabilities remain connected; cross-task probabilities are detached. Corrections are evaluated in offset-then-frame order without a cycle. Both final correction linears initialize to zero.

| Component | Parameters |
| --- | ---: |
| Four identity residual CNNs | 25,190,400 |
| Four main BiGRUs and normalizations | 10,347,008 |
| Four output CNNs | 1,551,744 |
| Seven acoustic linear heads | 102,595 |
| Offset correction | 191,064 |
| Frame correction | 328,024 |
| Thresholds | 3 |
| **Total** | **37,710,838** |

This adds 6,950,912 parameters, **22.60%** over V14.4. Wider features increase activation and recurrent-input costs; parameter count alone does not establish memory use or runtime.

## Training-only orthogonal regularization

Keep policy `normalized_offdiag_per_filter_v1`; V14.5's default coefficient is **0.006**. V14.4 retains 0.003 and V14.3 retains 0.001. Select only the first kernel-3 convolution's weights in each task. Exclude biases, normalization, second convolutions, output CNNs, GRUs, correction stages and thresholds. There is no cross-task orthogonality constraint.

Flatten output filters into rows and L2-normalize each with epsilon 1e-8 in float32. For a selected layer with C filters:

```text
R_layer = sum(i != j, cosine(normalized_filter_i, normalized_filter_j)^2) / C
R = mean(R_layer across the four selected convolutions)
training_total = existing_supervised_and_threshold_loss + 0.006 * R
```

Exclude the diagonal. Compute/backpropagate once per optimizer update, after sample-weighted microbatch losses and before shared gradient clipping. Partial accumulation groups do not multiply its strength. Zero weight disables penalty work and filter diagnostics. This is a soft kernel-diversity penalty, not hard orthogonalization or a guarantee of independent activations. Inference performs no regularizer work.

History preserves raw `train_orthogonal_loss`, weighted `train_loss_components.orthogonal`, `train_supervised_loss`, policy/coefficient and per-path end-of-epoch filter diagnostics. RMS off-diagonal cosine is `sqrt(R_layer / (C-1))`. End-of-epoch weight snapshots differ from the training-averaged penalty. Validation scores exclude regularization.

## Training and compatible checkpoints

The [local command table](../README.md#training-commands) and [separate Colab table](../README.md#google-colab-training-commands-v143-onward) provide 100-epoch starts and 50-additional-epoch resumes. Use fixed thresholds 0.5/0.5/0.5, LR 0.0003, seed 42, uniform sampling, exact 15 consecutive non-improving epochs before halving LR, and disabled early stopping. Keep minimum validation F1–F5 AvgF for the primary checkpoint/scheduler and decoded note F1 for the independent note-best checkpoint.

Keep manifest `checkpoints/datasets/maestro-all-2026-11-15.json`: 370 training recordings, 32 four-second clips per recording and 11,840 sampled clips per epoch. Preserve equal pitch weights, existing losses, sustain-extended labels,40 ms triangular events, duplicate suppression, timing refinement and velocity supervision. Retain the `v13.8.1` augmentation profile, random gain −12 to +6 dB, 0.98 peak protection and unchanged velocity labels. Dataset contents are unchanged.

Preflight a full **batch 16 × accumulation1** optimizer step before long training. On CUDA OOM, try **8 × 2**, then **4 × 4**, preserving effective batch 16. Accumulation can differ from a physical batch because of nonlinear per-batch reductions. Keep the chosen recipe consistent within each comparison run. With 370 recordings, effective batch 16 produces 740 optimizer updates per epoch.

Save `piano-v14.5.pt`, `.best-note.pt`, `.last.pt` and `.history.jsonl`. Colab uses the separate prefix `piano-v14.5-colab` on the verified `/content/gdrive` mount. Compatible V14.5 initialization only; reject ordinary cross-version initialization and `--init-v14`. Resume restores architecture, dimensions, augmentation, sampler, thresholds, coefficient and optimizer/scheduler. Changing the coefficient requires a separately named run, not an in-place resume.

For the same-architecture **0.003 control**, copy the V14.5 start command, change `--orthogonal-weight 0.006` to `--orthogonal-weight 0.003`, and use output `checkpoints/piano-v14.5-ortho003.pt` or `/content/gdrive/MyDrive/PianoTraining/checkpoints/piano-v14.5-ortho003-colab.pt`. Keep all other flags identical and start fresh. This isolates coefficient effects within V14.5; comparison against V14.4 changes width and coefficient together.

## Colab package preparation

Create a new code archive without replacing the older V14.4 package. Run from the local project root:

```powershell
tar -cf piano-code-v14.5.tar piano_ml app.py web_app.py requirements.txt README.md docs checkpoints/datasets/maestro-all-2026-11-15.json
```

Upload `piano-code-v14.5.tar` to `My Drive/PianoTraining`. After mounting Drive in Colab, extract **this version's archive**, rather than the old `piano-code.tar`, into `/content/piano`. Keep using the existing `maestro-data.tar`; data is unchanged. Install requirements and select `/content/piano` before running the new table command. Verify the FFT/CNN configuration and model version before starting 100 epochs. Updating a code archive does not update already-extracted code in an existing runtime.

## Bounded local GPU measurement

A local **RTX4050 Laptop GPU (6GB)** completed two FP32, four-second **batch16 × accumulation1** AdamW updates in **6.218 seconds total**. Peak allocated memory was **1,566.8 MiB**, with **1,670.0 MiB reserved**. Gradients were finite and nonzero after the second update, and frozen thresholds remained unchanged. The check used the Windows native GRU backend and synthetic inputs. It does not establish Colab L4/T4 cuDNN memory use, full-epoch time or recognition quality. Retain the complete Colab optimizer-step preflight. See [the measurement](../diagnostics/v145-gpu-smoke.json).

## Evaluation and acceptance

The latest 16-recording full benchmark compares **primary** checkpoints. V14.4's held-out note F1 is 0.731278, onset F1 is 0.894575, offset MAE is 123.908 ms and P90 is 320.102 ms. Benchmark V14.5's primary checkpoint first to keep the checkpoint role comparable:

```powershell
python -m piano_ml compare --data data/maestro --checkpoints checkpoints/piano-v14.5.pt --device auto
```

This evaluates only the selected new model and merges it into **All models**, preserving completed reports. Separately compare best-note checkpoints against matching best-note checkpoints; do not compare one version's best-note weights with another version's primary weights and call it a controlled result.

Calibrate on validation recordings into a separate inference checkpoint:

```powershell
python -m piano_ml evaluate --data data/maestro --checkpoint checkpoints/piano-v14.5.best-note.pt --split validation --full-recordings --context-seconds 1 --overlap-blend weighted --tune-thresholds --calibrate-output checkpoints/piano-v14.5.tuned.pt --output diagnostics/v145-calibration.json --device auto
```

Use the existing alternating held-out calibration protocol, weighted overlap and 1 second of context per side. A promising provisional outcome requires note F1 improvement **at least 0.01 absolute**, onset F1 decline no greater than 0.005 and non-worsening offset MAE/P90. Rounded targets are note F1 ≥ 0.7413, onset F1 ≥ 0.8896, offset MAE ≤ 123.9 ms and P90 ≤ 320.1 ms. Apply gates to unrounded baseline values. Report pedal down/up F1, duration bias and inference runtime too; a single seed is provisional.

Implementation includes short CPU/GPU verification and routing/compatibility checks. Long training and full benchmarks are separately invoked. Larger capacity and stronger regularization do not establish improved recognition before measurement.
