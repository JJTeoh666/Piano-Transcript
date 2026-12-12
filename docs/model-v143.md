# V14.3: narrower task CNNs with soft filter orthogonality

V14.3 uses architecture `onsets-dual-logmel-narrow-orthogonal-coordinated-four-gru-sustain`, checkpoint format **38**. It has **26,038,262 total parameters**, or **26,038,259 trainable** with fixed note thresholds. Fresh automatic training selected this version when introduced; V15 is now the default. Existing checkpoints resume their saved architectures.

## Signal flow

```text
16 kHz waveform
  Short STFT2048 -> 512 log-mel bands --+
  Long STFT8192  -> 512 log-mel bands --+-> concatenate 1024
                                           |
                  +------------+-----------+------------+
                  v            v           v            v
                Frame        Pedal       Offset        Onset
                  |            |           |            |
        independent projected residual CNN in each task:
        main 1024 -> 768 -> 512, kernel3; skip 1024 -> 512, kernel1
        output = GELU(main + skip)
                  |            |           |            |
        independent two-layer BiGRU224 per direction -> LayerNorm448
        independent output CNN448 -> 288 -> linear heads
                  |            |           |            |
             raw frame/     activity/    raw offset     onset
              velocity     down/up

Offset correction: live offset features + detached raw-frame/onset/pedal probabilities
  -> CNN467 -> 128 -> linear88 -> add to raw offset logits
Frame correction: live raw-frame probabilities + detached onset/corrected-offset/pedal
  -> one-layer BiGRU128 per direction -> norm/dropout -> linear88
  -> add to raw frame logits
```

The four first task CNN blocks retain V14.2's normalization, dropout 0.2, projected residual additions and 512-feature outputs. Only their intermediate width changes from 1024 to 768. Additional depth blocks, when requested, retain the existing `512 -> 1024 -> 512` identity-residual computation. No raw-CNN bypass surrounds a GRU. The first-block width is configurable with `--cnn-hidden-width`; it defaults to 1.5 times feature width and must be at least 16 and divisible by eight. For custom feature widths where the derived width is not divisible by eight, supply an explicit valid hidden width.

The dual FFT contexts remain 128/512 ms. Both use centered Hann windows, constant padding, full magnitude scaled by FFT-size/2, Slaney area-normalized mel filters over 27.5-8000 Hz and `log1p(10 * mel)`. Hop320 gives 20 ms predictions and 201 frames for four seconds. All seven public outputs and V14.2's detached coordination routing remain unchanged. Both correction output linears start at zero.

| Component | Parameters |
| --- | ---: |
| Four first input CNN blocks including projected skips | 16,270,336 |
| Four acoustic BiGRUs and normalizations | 7,594,496 |
| Four output CNNs | 1,551,744 |
| Seven acoustic linear heads | 102,595 |
| Offset correction | 191,064 |
| Frame correction | 328,024 |
| Thresholds | 3 |
| **Total** | **26,038,262** |

This removes 4,721,664 parameters (15.35%) from V14.2. It does not establish that the removed width was unnecessary; training and benchmark comparisons must determine the accuracy tradeoff.

## Training-only regularization

Apply a soft penalty to the **first kernel-3 convolution's weights in each of the four task paths**. Biases, second convolutions, projected skips, output CNNs, GRUs, correction stages and thresholds are excluded. There is no penalty between different tasks.

Flatten output filters into rows and normalize each row with epsilon 1e-8. For layer l with C output filters:

```text
R_l = sum over i != j of (dot(normalized_filter_i, normalized_filter_j))^2 / C
R = mean(R_l over the four selected layers)
training_total = existing_supervised_and_threshold_loss + orthogonal_weight * R
```

The diagonal is excluded, so filter magnitudes are not forced to one. The reduction is **per filter**, not per filter pair: coefficients from implementations averaging all matrix entries are not interchangeable. Calculations use float32. The policy identifier is `normalized_offdiag_per_filter_v1`.

`--orthogonal-weight` defaults to **0.001**, a weak experimental starting value, and accepts finite nonnegative values. Zero disables penalty computation and provides a same-architecture control. This is regularization during optimization, not hard orthogonal projection, not orthogonal initialization, and not a guarantee of uncorrelated activations or an orthogonal convolution operator.

Compute/backpropagate the penalty **once per optimizer update**, after sample-weighted microbatch gradients and before common gradient clipping. Accumulation, incomplete groups and unequal final batch sizes do not multiply its strength. No extra model forward pass is needed. Inference performs no regularizer calculation and has no additional parameters from the penalty.

History records include raw `train_orthogonal_loss`, weighted `train_loss_components.orthogonal`, `train_supervised_loss`, and the exact policy/weight. The weighted contribution is included in total training loss. Validation losses omit it; minimum validation F1-F5 AvgF still controls the primary checkpoint and LR schedule. Independent note-best saving remains based on decoded note F1.

## Training and compatibility

Use the [README command table](../README.md#training-commands) for 100 initial or 50 additional epochs. Defaults retain fixed thresholds 0.5/0.5/0.5, recognizer LR0.0003, 15 consecutive non-improving epochs before halving LR, disabled early stopping, four-second clips, 32 clips per recording and the `v13.8.1` gain profile (-12 to +6 dB with peak protection at 0.98). Batch12/accumulation1 is documented; use6/2 if required by available memory. The existing downloaded dataset remains unchanged.

Save `piano-v14.3.pt`, `.best-note.pt`, `.last.pt` and `.history.jsonl`. Resume restores CNN dimensions, orthogonality policy/weight, sampler, thresholds and optimizer/scheduler. Contradictory hidden widths, unsupported policies and weight changes are rejected on resume; use a separate output and compatible `--init-from` for a new regularization experiment. V14/V14.2 warm-start and cross-version initialization are rejected because the CNN shapes differ. Old models retain their widths, weights, computation and regularization-free training.

Sustain-extended targets, 40 ms triangular note events, velocity supervision, duplicate suppression, timing refinement, pedal heads, decoder settings, overlap methods, quiet normalization and velocity correction retain their existing behavior. The architecture explorer and desktop checkpoint discovery include V14.3. No long training run or full benchmark is part of implementation. Both CNN width and regularization change together; add a zero-regularization V14.3 control to separate their effects.
