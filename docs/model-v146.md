# V14.6: normalized projected skips, cosine LR and decoupled regularization

V14.6 uses architecture `onsets-dual-logmel-normalized-skip-orthogonal-coordinated-four-gru-sustain`, checkpoint format **41**. It has **30,761,974 total parameters**, or **30,761,971 trainable** with three frozen note thresholds. Fresh automatic training now selects V15; older checkpoints resume their saved architectures, schedulers, selection metrics and computation.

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
       independent first normalized-projected residual CNN in each task:
       main: Conv3 1024->1024 -> GN8/GELU/dropout
             Conv3 1024->512  -> GN8/dropout
       skip: Conv1 1024->512 (no bias) -> GN8
       output = GELU(main + skip)
              |            |           |            |
       independent two-layer BiGRU, input512, hidden224/direction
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

V14.6 restores V14.4's `1024 -> 1024 -> 512` task-CNN bottleneck and `512`-input BiGRUs after V14.5's unprojected `1024`-wide identity shortcuts (`37.71M` parameters) regressed on both primary (`0.7179` vs `0.7313` held-out note F1) and epoch-100 best-note (`0.7366` vs `0.7412` validation note F1; `0.6031` vs `0.6195` macro note F1) evaluations. Each task's `1x1` skip projection now uses a bias-free `Conv1d(1024, 512, kernel_size=1, bias=False)` followed by `GroupNorm(8, 512)`, matching the zero-centered, group-normalized scale of `main` before `GELU(main + skip)` while preserving learned cross-FFT short/long mel fusion and the `512`-feature recurrent bottleneck.

`feature_width=512` controls both each FFT's mel band count and each task CNN's output width (`512`). `--cnn-hidden-width` controls the first block's intermediate width and defaults to `2 * feature_width = 1024`. Additional depth blocks (`--residual-blocks > 1`) use `512 -> 1024 -> 512` identity residual blocks. Two GRU layers, hidden size 224 per direction, head width 288 and dropout 0.2 remain defaults. Both spectrograms are computed once in float32 and shared across the four independent task paths on the 20 ms grid (201 frames per four-second clip). Detached offset-then-frame coordination and zero-initialized correction heads remain unchanged.

| Component | Parameters |
| --- | ---: |
| Four normalized-skip residual CNNs | 20,994,048 |
| Four main BiGRUs and normalizations | 7,594,496 |
| Four output CNNs | 1,551,744 |
| Seven acoustic linear heads | 102,595 |
| Offset correction | 191,064 |
| Frame correction | 328,024 |
| Thresholds | 3 |
| **Total** | **30,761,974** |

This adds 2,048 parameters (+0.0067%) over V14.4 (`512` GroupNorm scale weights per task skip) and removes 6,948,864 parameters (-18.43%) relative to V14.5.

## Training-only orthogonal regularization and decoupled weight decay

Keep policy `normalized_offdiag_per_filter_v1` on the first kernel-3 convolution in each of the four task CNNs; V14.6's default `--orthogonal-weight` is **0.004** (between V14.4's `0.003` and V14.5's `0.006`, while V14.3 retains `0.001`). Compute once per optimizer update before shared gradient clipping, with end-of-epoch `orthogonal_diagnostics` (`output_filters`, `penalty`, `rms_offdiagonal_cosine`) recorded in `.history.jsonl`.

Fresh V14.6 training defaults to decoupled AdamW weight decay (`--weight-decay 0.001 --weight-decay-policy decoupled_2d_only`):
- `recognizer` group (`ndim >= 2` trainable weight matrices/kernels): `weight_decay = 0.001`
- `recognizer_no_decay` group (`ndim < 2` biases, `GroupNorm` and `LayerNorm` parameters): `weight_decay = 0.0`

V14.5 and earlier models retain `weight_decay = 0.0001` across `all_recognizer` parameters unless explicitly overridden.

## Warmup + cosine LR schedule and `note_f_avg` primary selection

To avoid `ReduceLROnPlateau` stalling on noisy `avgf_loss` dips (which froze V14.5's primary checkpoint at pre-decay epoch 75 and delayed its LR drop to epoch 90), fresh V14.6 runs default to:
- **Primary checkpoint selection (`--selection-metric auto` -> `note_f_avg`)**: maximizes the mean of decoded validation onset+offset note $F_0, F_1, F_2, F_3, F_4$ (`max` mode), while `.best-note.pt` continues tracking decoded `note_f1` independently and validation `avgf_loss` continues to be logged every epoch.
- **Deterministic epoch cosine schedule (`--lr-schedule cosine`)**: 5-epoch linear warmup (`--lr-warmup-epochs 5`) from `0.6e-4` (epoch 1) to `3.0e-4` (epoch 5), followed by half-cosine decay to `--lr-min 1e-5` at `--lr-horizon 100` (holding `1e-5` beyond the horizon unless `--lr-horizon` is extended on resume).

Because the cosine LR at epoch `e` is a deterministic function of `(epoch, initial_lr, lr_min, lr_warmup_epochs, lr_horizon)`, a 1-epoch Colab preflight (`--epochs 1 --lr-horizon 100`) followed by `--resume ... --epochs 99` produces the exact same epoch-by-epoch learning rates as an uninterrupted 100-epoch run.

## Training and compatible checkpoints

Use frozen manifest `checkpoints/datasets/maestro-all-2026-11-15.json` (370 training recordings, 32 four-second clips per recording, 11,840 clips / 740 optimizer updates per epoch at `batch 16 x accumulation 1`), seed 42, uniform sampling, fixed thresholds `0.5/0.5/0.5`, and the `v13.8.1` gain profile (`-12` to `+6` dB, `0.98` peak ceiling). On CUDA OOM during preflight, fall back to `8 x 2`, then `4 x 4`, keeping effective batch 16 consistent within the run.

Save `piano-v14.6.pt` (`note_f_avg` best), `piano-v14.6.best-note.pt` (`note_f1` best), `piano-v14.6.last.pt` (latest resumable state) and `piano-v14.6.history.jsonl`. Colab commands write `piano-v14.6-colab*` on `/content/gdrive`. Ordinary `--init-from` is version-isolated to compatible V14.6 checkpoints; older checkpoints retain their original architectures and training policies on resume.

## Colab package preparation

Build the clean V14.6 code archive from the local project root (excluding `__pycache__` and `.pyc` files):

```powershell
python -c "import pathlib, tarfile; root = pathlib.Path('.'); items = ['piano_ml', 'app.py', 'web_app.py', 'requirements.txt', 'README.md', 'docs', 'checkpoints/datasets/maestro-all-2026-11-15.json']; tf = tarfile.open('piano-code-v14.6.tar', 'w'); [tf.add(p, filter=lambda ti: None if '__pycache__' in ti.name or ti.name.endswith('.pyc') else ti) for p in items]; tf.close()"
```

Upload `piano-code-v14.6.tar` to `My Drive/PianoTraining` alongside the existing `maestro-data.tar`. Extract into `/content/piano` in a fresh Colab GPU runtime and verify `NormalizedSkipOrthogonalCoordinatedPianoNet.model_version == "14.6"` and `30,761,974` parameters before starting training.

## Local GPU preflight helper

Run `python -B -m diagnostics.v146_gpu_smoke --output diagnostics/v146-gpu-smoke.json` when the local GPU is idle (`<= 5%` utilization and `<= 1024 MiB` used) to measure two synthetic four-second FP32 batch-16 updates. During implementation on 2026-12-01, the RTX 4050 Laptop GPU was active (`30%` utilization, `2,181 MiB` in use), so the helper safely recorded `status="skipped"` without launching a trial; run the 1-epoch Colab preflight (`--epochs 1 --lr-horizon 100`) on the target Colab GPU before the remaining 99 epochs.

## Evaluation and acceptance

Compare V14.6's primary checkpoint against existing full-recording models:

```powershell
python -m piano_ml compare --data data/maestro --checkpoints checkpoints/piano-v14.6-colab.pt --device auto
```

Calibrate validation thresholds into a separate inference checkpoint:

```powershell
python -m piano_ml evaluate --data data/maestro --checkpoint checkpoints/piano-v14.6-colab.best-note.pt --split validation --full-recordings --context-seconds 1 --overlap-blend weighted --tune-thresholds --calibrate-output checkpoints/piano-v14.6-colab.tuned.pt --output diagnostics/v146-calibration.json --device auto
```

Against V14.4-colab's held-out leader (`note_f1 = 0.731278`, `onset_f1 = 0.894575`, `offset_mae = 123.908 ms`, `offset_p90 = 320.102 ms`), a promising provisional result targets `note_f1 >= 0.7413` (+0.01 absolute), `onset_f1 >= 0.8896` (decline <= 0.005) and non-worsening offset MAE/P90 (`<= 123.9 ms` / `<= 320.1 ms`), evaluated on unrounded baseline figures alongside pedal F1, macro note F1, duration bias and runtime.
