# Piano note and chord recognition with PyTorch

Identify piano notes and chords from WAV recordings, display the transcription on a piano grand staff, and play it with sampled piano sound.

Fresh training builds **V15 with 13,957,238 parameters**. Each of its four task encoders applies 3×3 residual convolutions across time and logarithmic frequency, then pools frequency while retaining one prediction every 20 ms. Four-second clips produce 201 frames. See the [V15 architecture, parameter budget, local training and Colab setup](docs/model-v15.md).

## Contents

- [Setup](#setup) · [Training data](#data)
- [Local training](#training-commands) · [Colab training](#google-colab-training-commands-v143-onward) · [Colab command lookup](#colab-command-lookup)
- [V16.1 10 ms grid and onset transient branch](#v161-10-ms-grid-and-onset-transient-branch) · [V16 frequency-attention key queries](#v16-frequency-attention-key-queries) · [V15.3 fresh training](#v153-six-second-training-and-inference) · [Colab setup for V15.1 and V15.2](#v151-and-v152-colab-setup) · [V15.1 release-loss experiment](#v151-release-loss-experiment) · [V15.2 wider CNNs and linear heads](#v152-wider-cnns-and-linear-heads)
- [Training dashboard](#live-training-comparison) · [Full-recording benchmarks](#benchmark-graphs-and-overall-recognition-score) · [Model architectures](#model-architecture-explorer)
- [Desktop app (Piano Notes Studio)](#desktop-app-and-playback) · [Command-line transcription](#command-line-transcription)
- [Evaluation](#evaluation) · [Troubleshooting](#troubleshooting) · [Project files and checks](#project-files-and-checks)

<details>
<summary>Model versions and experiments</summary>

- [V14.6 Colab step by step](#v146-colab-step-by-step)
- [V14.6 normalized projected skips and cosine schedule](#v146-normalized-projected-skips-and-cosine-schedule)
- [V14.5 identity residual CNNs](#v145-identity-residual-cnns)
- [V14.4 restored CNNs and stronger orthogonal regularization](#v144-restored-cnns-and-stronger-orthogonal-regularization)
- [V14.3 narrower CNNs and orthogonal regularization](#v143-narrower-cnns-and-orthogonal-regularization)
- [V14.2 coordinated duration model](#v142-coordinated-duration-model)
- [V14.1 single log-mel model](#v141-single-log-mel-model)
- [V14 dual log-mel model](#v14-dual-log-mel-model)
- [V13.8.1 random-volume training](#v1381-random-volume-training)
- [V14 duration and sampling study](#v14-duration-and-sampling-study)
- [Fixed-threshold experiment](#fixed-threshold-experiment)
- [V12.10 model](#v1210-model)
- [V13.7 model](#v137-model)
- [V13.6 model](#v136-model)
- [V13.5 model](#v135-model)
- [V13.4 model](#v134-model)
- [V13.3 model](#v133-model)
- [V13.2 model](#v132-model)
- [V13.1 model](#v131-model)
- [V13 model](#v13-model)
- [V12.9 model](#v129-model)
- [V12.8 model](#v128-model)
- [V12.7 model](#v127-model)
- [V12.6 model](#v126-model)
- [V12.5 model](#v125-model)
- [V12.4 model](#v124-model)
- [V12.3 model and timing](#v123-model-and-timing)
- [V12.2 model](#v122-model)
- [V12.1 model](#v121-model)
- [V12 model](#v12-model)
- [V11.1 model](#v111-model)
- [V11 model](#v11-model)
- [V10.1 model](#v101-model)
- [V10 model](#v10-model)
- [V9 model and checkpoint selection](#v9-model-and-checkpoint-selection)
- [V8.1 model reference](#v81-model-reference)
- [Older models](#older-models)

</details>

## Setup

Use Python 3.10 or newer with a compatible PyTorch/TorchAudio pair. Follow the [PyTorch installation instructions](https://pytorch.org/get-started/locally/) for your CPU or CUDA setup, then install the project requirements:

| Step | Command |
| --- | --- |
| 1 | `cd C:\jj\AI` |
| 2 | `python -m pip install -r requirements.txt` |

Commands below run from the project directory. `--device auto` uses CUDA when available and otherwise uses the CPU. The desktop app also needs `pywebview` and, to rebuild its interface, Node.js (`studio/launcher/build.ps1` installs pywebview).

## Data

Training uses [MAESTRO v3.0.0](https://magenta.withgoogle.com/datasets/maestro): 1,276 solo-piano recordings with aligned WAV audio and MIDI, about 199 hours in total. Official train, validation and test splits separate compositions. The dataset uses [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

### Current local inventory

Verified on **2026-12-04**:

| Split | Complete recordings |
| --- | ---: |
| Training | 517 (53.7% of 962) |
| Validation | 16 |
| Test | 4 |
| **Total** | **537** |

The **2026-12-04 V16 addition** downloaded **6.997 GB / 118 official training pairs** (`--additional-gb 7 --train-only --seed 1604`; size and CRC32 verified; [plan](diagnostics/2026-12-04-v16-additional-download-plan.json)). The 29 V15.3 pairs that existed only in `data/maestro-v15.3` were hard-linked into `data/maestro` ([list](diagnostics/2026-12-04-v16-hardlinked-from-v15.3.json)). Training now contains all 455 V15.3 recordings plus 62 new ones. The frozen manifest is `checkpoints/datasets/maestro-v16-2026-12-04.json`; its V15.3 file hashes, CSV and exclusions are unchanged. `data/maestro-data-v16.tar` (29,715,496,960 bytes, 1,076 members, SHA-256 `5c3c56cd805386f1bdcd4b5b0689d6d06a5cc1b45edd53d35e5a063103e1b2fb`) holds all 537 pairs for Colab.

The earlier 2026-11-15 inventory had 370 / 16 / 4 recordings, including all previously inactive training backups.

Training now uses **19.988 GB / 370 recordings / 30.921 hours**: all **91** retired backup recordings were reactivated and **143** official training recordings (**8.187 GB**) were downloaded. All new files pass size and CRC32 checks; all training WAV headers and MIDI files were validated. Validation/test files and official split metadata are unchanged. See the [download and coverage verification](diagnostics/2026-11-15-all-training-verification.json).

With `--windows-per-file 32` and no `--max-files`, every training recording contributes **32 sampled clips**, giving **11,840 windows per epoch** and **987 optimizer updates** at batch12/accumulation1. This samples every recording; it does not cover every second of audio each epoch. Restart training to load the new inventory; an already-running process keeps its existing recording list.

For new controlled runs, use `--dataset-manifest checkpoints/datasets/maestro-all-2026-11-15.json`. Older frozen experiment manifests remain unchanged and intentionally reject this expanded dataset; start a new experiment with the new manifest instead of overwriting an old one.

The **2026-10-30 high-note replacement** downloaded **2.995 GB / 61 new recordings** rich in notes **above G4 (MIDI 68-108)** and retired **56 recordings / 2.996 GB** as inactive backups. After that replacement, active training contained **136 recordings / 10.527 hours**. High-note strikes increase from **203,787 to 271,465 (+33.2%)**. All **122 new WAV/MIDI files** pass size and CRC32 verification, and all 61 pairs load four-second sustain/pedal targets. Validation and test files are unchanged. See the [replacement and epoch-coverage verification](diagnostics/high-training-refresh-2026-10-30.json).

For the selected coverage policy, each **completed epoch** samples **32 four-second clips from every active recording**, shuffled across mini-batches. With batch **12**, accumulation **1**, this gives **4,352 windows / 363 optimizer updates**, including the final batch of **8**. Clip positions are random and may overlap; this does not mean the full audio timeline is heard each epoch. Use `--windows-per-file 32`, omit `--max-files`, and keep bass/treble/middle sampling at zero so sampling does not redirect a recording's slots to another recording. The V12.10, V13.7, V13.6 and V13.5 start/resume commands explicitly enforce these sampling settings. Restart or resume training to load the new active list; a running process keeps its startup dataset.

The **2026-10-25 addition** supplies **2.000 GB / 36 new training recordings**, **3.109 hours** of audio and **111,186 note events**, without pitch-focused selection. Active training grows from **95 / 7.467 hours** to **131 / 10.576 hours**. All **72 new WAV/MIDI files** match the official archive’s sizes and CRC32 checksums, and every new pair loads with four-second sustain/pedal targets. Active paired files across all splits occupy **7.869 GB**. Validation/test recordings, metadata, exclusions and existing files were preserved. Details: [2026-10-25 addition verification](diagnostics/training-data-addition-2026-10-25.json).

The earlier **2026-10-17 addition** supplied 1.998 GB / 35 recordings, expanding training from 60 / 4.375 hours to 95 / 7.467 hours. Its historical verification remains in [the V12.1 addition report](diagnostics/training-data-addition-v121-2026-10-17.json).

The earlier **2026-10-08 replacement** added 25 recordings rich in notes above G4 and retired 16 recordings as inactive backups. Its historical pitch and storage statistics remain in the [replacement report](diagnostics/high-training-refresh-2026-10-08.json).

Training includes complete local pairs in the official training split, excluding names in `data/maestro/training-exclusions.json`, when `--max-files` is omitted. A running process keeps its startup file list; restart or resume it to use the addition. Retired WAV/MIDI files stay at their original paths as inactive backups.

### Download data

On a new installation, fetch a small starting subset:

| Step | Command |
| --- | --- |
| 1 | `python -m piano_ml download --data data/maestro --train 8 --validation 2 --test 2` |

Add about **1 GB of training data**:

| Step | Command |
| --- | --- |
| 1 | `python -m piano_ml download --data data/maestro --additional-gb 1 --train-only` |

Add about **2 GB of training data**:

| Step | Command |
| --- | --- |
| 1 | `python -m piano_ml download --data data/maestro --additional-gb 2 --train-only --seed 20261017` |

The example above completed the V12.1 addition. Another 2 GB addition completed on 2026-10-25 with seed `20261025`; its [verified plan](diagnostics/additional-download-plan-2026-10-25.json) contains 36 new training pairs. Running the command again adds another batch.

This skips existing complete files and adds only official training pairs. The budget measures extracted audio/MIDI bytes; compressed transfer is smaller, and the final size may be slightly below the budget. Add `--dry-run` to inspect the plan first. Running the command again adds another batch. Its manifest is `data/maestro/additional-download-plan.json`.

For recordings ranked by rare bass-note coverage:

| Step | Command |
| --- | --- |
| 1 | `python -m piano_ml download --data data/maestro --bass-gb 1` |

This also uses only training pairs. It caches a separate, verified 56 MB MIDI index in `data/maestro/.bass-index/` and saves `bass-download-plan.json`. `--dry-run` prepares the index and plan without downloading audio.

Replace about **1 GB** with new recordings rich in notes **strictly above G4 (MIDI 68–108 inclusive)**:

| Step | Command |
| --- | --- |
| 1 | `python -m piano_ml download --data data/maestro --replace-high-gb 1` |

Add `--dry-run` to preview the selection. Each candidate must have at least 50% of its piano note strikes above G4; ranking favors scarce pitches in that range per byte. The command retires active recordings with lower high-note fractions, downloads genuinely new official training pairs, verifies their sizes and CRC32 checksums in staging, and then switches the active list. All 88 keys still have equal training loss weights and ordinary random window sampling. This changes the data distribution; it does not change V8.1's model or minimum validation AvgF selection.

The plan is `data/maestro/high-refresh-plan.json`; individual runs are retained in `.high-refresh-manifests/`. Downloads use up to eight independent archive readers. If interrupted, rerun the same command: a matching plan reuses complete staged files after checking their sizes and CRC32 again; incomplete files restart. Retired files stay as inactive backups, so the replacement needs space for the new files. Validation and test data stay unchanged. Restart or resume training to load the updated active set; omit `--max-files` to include every active recording.

The earlier **MIDI 30–68** replacement remains available:

| Step | Command |
| --- | --- |
| 1 | `python -m piano_ml download --data data/maestro --replace-middle-gb 1` |

Add `--dry-run` to preview the selection. Candidates must have at least 75% of piano notes within the focus range; ranking favors scarce focus pitches per byte. The command retires training recordings with lower focus fractions, verifies all new WAV/MIDI sizes and CRC32 checksums in staging, and then switches the active list. It uses only the official training split. The official CSV and validation/test recordings stay unchanged.

Its manifest is `data/maestro/middle-refresh-plan.json`; individual runs are retained in `.middle-refresh-manifests/`. To restore a retired pair from either replacement mode, remove its `audio_filename` from `excluded_audio_filenames` in `training-exclusions.json` and restart training. Repeating a replacement command replaces another batch.

To expand validation to a **target total** of 24 recordings:

| Step | Command |
| --- | --- |
| 1 | `python -m piano_ml download --data data/maestro --validation-total 24 --validation-budget-gb 1 --seed 42` |

Changing validation recordings starts a new best-score comparison on resume. Without `--train-only`, `--additional-gb` allocates approximately 80% of added bytes to training, 10% to validation and 10% to test.

Downloads use HTTP range requests to fetch selected entries from official ZIP archives. To use the full dataset instead, extract the official archive so `data/maestro/maestro-v3.0.0.csv` and its year directories sit alongside each other. The full ZIP is about 101 GB compressed.

## Training

Use the matching start or resume command for your version. [Local training commands](#training-commands) · [Colab training commands](#google-colab-training-commands-v143-onward) · [V15.1 and V15.2 Colab setup](#v151-and-v152-colab-setup)

### Google Colab training commands (V14.3 onward)

Run each command in a separate Colab code cell from `/content/piano`. Mount Drive, extract the archives, and install dependencies first. [Colab setup for V15.1 and V15.2](#v151-and-v152-colab-setup) · [V14.6 setup](#v146-colab-step-by-step)

Confirm `/content/gdrive` is the actual mounted Drive before training: `import os; assert os.path.ismount('/content/gdrive')`. Creating a folder under `/content/drive` does not mount Drive; files saved there without a mount are temporary. Create `/content/gdrive/MyDrive/PianoTraining/checkpoints` after mounting. The frozen manifest must be extracted at `checkpoints/datasets/maestro-all-2026-11-15.json` alongside the code.

| Version | Action | Colab command |
| --- | --- | --- |
| V16.1 | Fresh 100-epoch start and resume | [V16.1 Colab cells](#v161-10-ms-grid-and-onset-transient-branch) |
| V16 | Fresh 100-epoch start, resume and V15.3 control | [V16 Colab cells](#v16-frequency-attention-key-queries) |
| V15.3 | Fresh 100-epoch start and resume | [V15.3 Colab cells](#v153-six-second-training-and-inference) |
| V15.2 | 100-epoch start, resume | [V15.2 Colab cells](#v152-wider-cnns-and-linear-heads) |
| V15.1 | 12-epoch control and candidate | [V15.1 Colab cells](#v151-release-loss-experiment) |
| V15 | GPU preflight | `!python -B -m diagnostics.v15_gpu_smoke --output /content/v15-gpu-smoke.json` |
| V15 | Start | `!python -u -m piano_ml train --data data/maestro --dataset-manifest checkpoints/datasets/maestro-all-2026-11-15.json --architecture onsets-dual-logfreq-2d-cnn-coordinated-four-gru-sustain --output /content/gdrive/MyDrive/PianoTraining/checkpoints/piano-v15-colab.pt --epochs 100 --lr-horizon 100 --seconds 4 --windows-per-file 32 --batch-size 16 --accumulation-steps 1 --window-sampling uniform --seed 42 --amp auto --workers 2 --device cuda` |
| V15 | Resume | `!python -u -m piano_ml train --data data/maestro --dataset-manifest checkpoints/datasets/maestro-all-2026-11-15.json --resume /content/gdrive/MyDrive/PianoTraining/checkpoints/piano-v15-colab.last.pt --output /content/gdrive/MyDrive/PianoTraining/checkpoints/piano-v15-colab.pt --epochs 50 --seconds 4 --windows-per-file 32 --batch-size 16 --accumulation-steps 1 --workers 2 --device cuda` |
| V15 (8s experiment) | Start | `!python -u -m piano_ml train --data data/maestro --dataset-manifest checkpoints/datasets/maestro-all-2026-11-15.json --architecture onsets-dual-logfreq-2d-cnn-coordinated-four-gru-sustain --output /content/gdrive/MyDrive/PianoTraining/checkpoints/piano-v15-colab-8s.pt --epochs 100 --lr-horizon 100 --seconds 8 --windows-per-file 16 --batch-size 16 --accumulation-steps 1 --window-sampling uniform --seed 42 --amp auto --workers 2 --device cuda` |
| V14.6 | Start: 100 epochs | `!python -u -m piano_ml train --data data/maestro --dataset-manifest checkpoints/datasets/maestro-all-2026-11-15.json --architecture onsets-dual-logmel-normalized-skip-orthogonal-coordinated-four-gru-sustain --training-profile v13.8.1 --gain-db -12 6 --orthogonal-weight 0.004 --weight-decay 0.001 --weight-decay-policy decoupled_2d_only --lr-schedule cosine --lr-warmup-epochs 5 --lr-min 0.00001 --lr-horizon 100 --output /content/gdrive/MyDrive/PianoTraining/checkpoints/piano-v14.6-colab.pt --fixed-thresholds 0.5 0.5 0.5 --epochs 100 --lr 0.0003 --selection-metric note_f_avg --seconds 4 --windows-per-file 32 --window-sampling uniform --batch-size 16 --accumulation-steps 1 --seed 42 --augment --bass-sampling 0 --treble-sampling 0 --middle-sampling 0 --workers 2 --device cuda` |
| V14.6 | Resume: 50 additional epochs | `!python -u -m piano_ml train --data data/maestro --dataset-manifest checkpoints/datasets/maestro-all-2026-11-15.json --resume /content/gdrive/MyDrive/PianoTraining/checkpoints/piano-v14.6-colab.last.pt --output /content/gdrive/MyDrive/PianoTraining/checkpoints/piano-v14.6-colab.pt --epochs 50 --windows-per-file 32 --batch-size 16 --accumulation-steps 1 --bass-sampling 0 --treble-sampling 0 --middle-sampling 0 --workers 2 --device cuda` |
| V14.5 | Start: 100 epochs | `!python -u -m piano_ml train --data data/maestro --dataset-manifest checkpoints/datasets/maestro-all-2026-11-15.json --architecture onsets-dual-logmel-identity-orthogonal-coordinated-four-gru-sustain --training-profile v13.8.1 --gain-db -12 6 --orthogonal-weight 0.006 --output /content/gdrive/MyDrive/PianoTraining/checkpoints/piano-v14.5-colab.pt --fixed-thresholds 0.5 0.5 0.5 --epochs 100 --lr 0.0003 --selection-metric avgf_loss --lr-patience 15 --seconds 4 --windows-per-file 32 --window-sampling uniform --batch-size 16 --accumulation-steps 1 --seed 42 --augment --bass-sampling 0 --treble-sampling 0 --middle-sampling 0 --workers 2 --device cuda` |
| V14.5 | Resume: 50 additional epochs | `!python -u -m piano_ml train --data data/maestro --dataset-manifest checkpoints/datasets/maestro-all-2026-11-15.json --resume /content/gdrive/MyDrive/PianoTraining/checkpoints/piano-v14.5-colab.last.pt --output /content/gdrive/MyDrive/PianoTraining/checkpoints/piano-v14.5-colab.pt --epochs 50 --windows-per-file 32 --batch-size 16 --accumulation-steps 1 --bass-sampling 0 --treble-sampling 0 --middle-sampling 0 --workers 2 --device cuda` |
| V14.5 | Control 0.003: 100 epochs | `!python -u -m piano_ml train --data data/maestro --dataset-manifest checkpoints/datasets/maestro-all-2026-11-15.json --architecture onsets-dual-logmel-identity-orthogonal-coordinated-four-gru-sustain --training-profile v13.8.1 --gain-db -12 6 --orthogonal-weight 0.003 --output /content/gdrive/MyDrive/PianoTraining/checkpoints/piano-v14.5-ortho003-colab.pt --fixed-thresholds 0.5 0.5 0.5 --epochs 100 --lr 0.0003 --selection-metric avgf_loss --lr-patience 15 --seconds 4 --windows-per-file 32 --window-sampling uniform --batch-size 16 --accumulation-steps 1 --seed 42 --augment --bass-sampling 0 --treble-sampling 0 --middle-sampling 0 --workers 2 --device cuda` |
| V14.4 | Start: 100 epochs | `!python -u -m piano_ml train --data data/maestro --dataset-manifest checkpoints/datasets/maestro-all-2026-11-15.json --architecture onsets-dual-logmel-orthogonal-coordinated-four-gru-sustain --training-profile v13.8.1 --gain-db -12 6 --orthogonal-weight 0.003 --output /content/gdrive/MyDrive/PianoTraining/checkpoints/piano-v14.4-colab.pt --fixed-thresholds 0.5 0.5 0.5 --epochs 100 --lr 0.0003 --selection-metric avgf_loss --lr-patience 15 --seconds 4 --windows-per-file 32 --window-sampling uniform --batch-size 16 --accumulation-steps 1 --seed 42 --augment --bass-sampling 0 --treble-sampling 0 --middle-sampling 0 --workers 2 --device cuda` |
| V14.4 | Resume: 50 additional epochs | `!python -u -m piano_ml train --data data/maestro --dataset-manifest checkpoints/datasets/maestro-all-2026-11-15.json --resume /content/gdrive/MyDrive/PianoTraining/checkpoints/piano-v14.4-colab.last.pt --output /content/gdrive/MyDrive/PianoTraining/checkpoints/piano-v14.4-colab.pt --epochs 50 --windows-per-file 32 --batch-size 16 --accumulation-steps 1 --bass-sampling 0 --treble-sampling 0 --middle-sampling 0 --workers 2 --device cuda` |
| V14.3 | Start: 100 epochs | `!python -u -m piano_ml train --data data/maestro --dataset-manifest checkpoints/datasets/maestro-all-2026-11-15.json --architecture onsets-dual-logmel-narrow-orthogonal-coordinated-four-gru-sustain --training-profile v13.8.1 --gain-db -12 6 --orthogonal-weight 0.001 --output /content/gdrive/MyDrive/PianoTraining/checkpoints/piano-v14.3-colab.pt --fixed-thresholds 0.5 0.5 0.5 --epochs 100 --lr 0.0003 --selection-metric avgf_loss --lr-patience 15 --seconds 4 --windows-per-file 32 --window-sampling uniform --batch-size 6 --accumulation-steps 2 --seed 42 --augment --bass-sampling 0 --treble-sampling 0 --middle-sampling 0 --workers 2 --device cuda` |
| V14.3 | Resume: 50 additional epochs | `!python -u -m piano_ml train --data data/maestro --dataset-manifest checkpoints/datasets/maestro-all-2026-11-15.json --resume /content/gdrive/MyDrive/PianoTraining/checkpoints/piano-v14.3-colab.last.pt --output /content/gdrive/MyDrive/PianoTraining/checkpoints/piano-v14.3-colab.pt --epochs 50 --windows-per-file 32 --batch-size 6 --accumulation-steps 2 --bass-sampling 0 --treble-sampling 0 --middle-sampling 0 --workers 2 --device cuda` |

The V15, V14.6, V14.5 and V14.4 commands use effective batch **16** via `--batch-size 16 --accumulation-steps 1` (also V15's fresh default if omitted; `--resume` restores the saved pair when omitted). For V15, run `python -B -m diagnostics.v15_gpu_smoke --output /content/v15-gpu-smoke.json` (or locally `--output diagnostics/v15-gpu-smoke.json`) before a long run and replace `--batch-size 16 --accumulation-steps 1` with the measured pair that fits your GPU: `--batch-size 8 --accumulation-steps 2`, `--batch-size 4 --accumulation-steps 4`, or `--batch-size 2 --accumulation-steps 8` (used on 6 GB GPUs). GroupNorm in V15 keeps per-sample normalization independent of microbatch size; keep the selected pair consistent through a run.

The V14.3 commands use effective batch 12. If a measured training step fits, use `--batch-size 12 --accumulation-steps 1`; if memory runs out, use `--batch-size 3 --accumulation-steps 4`. GPU memory/runtime measurements for V14.3 on Colab are not yet available. For a first-epoch check, change the start command to `--epochs 1`, then resume with `--epochs 99` to reach 100 completed epochs. Resume always requests **additional** epochs and restores the saved architecture, thresholds, regularization, augmentation, optimizer and scheduler. Do not launch another command while the same run is active.

V14.5 requires an updated code package: upload and extract `piano-code-v14.5.tar` rather than the previous archive. See [package preparation](docs/model-v145.md#colab-package-preparation); keep using the existing data archive. The 0.003 control is a separately named fresh run with the same V14.5 architecture. Do not run the main and control commands concurrently on one runtime.

Outputs saved to Drive use the version-specific prefix: `piano-v14.5-colab.pt` (AvgF best), `piano-v14.5-colab.best-note.pt` (note-F1 best), `piano-v14.5-colab.last.pt` (resume) and `piano-v14.5-colab.history.jsonl` (history). V14.4 and V14.3 retain their corresponding older prefixes. Download them into `C:\jj\AI\checkpoints` for local inference and history discovery. After a new runtime, remount Drive, extract the code/data and reinstall dependencies before resuming; existing Drive outputs do not need uploading again.

#### V15.1 and V15.2 Colab setup

Use `piano-code-v15.2.tar` for both experiments. It contains both model architectures and is already in **My Drive → PianoTraining**, where Colab also expects `maestro-data.tar`. [Google Drive code archive](https://drive.google.com/file/d/1eXFbTpKc1vsQGAwQbpT8ghqcJN0JrNxd/view?usp=drivesdk) · [Local code archive](piano-code-v15.2.tar)

Select a GPU runtime and run each block in a separate Colab cell.

**Mount Drive and extract the code**

```python
import os
from pathlib import Path
import tarfile

from google.colab import drive

drive.mount("/content/gdrive")
assert os.path.ismount("/content/gdrive"), "Google Drive is not mounted"
piano_drive = Path("/content/gdrive/MyDrive/PianoTraining")
piano_root = Path("/content/piano")
piano_root.mkdir(parents=True, exist_ok=True)
with tarfile.open(piano_drive / "piano-code-v15.2.tar") as archive:
    archive.extractall(piano_root, filter="data")
(piano_drive / "checkpoints").mkdir(exist_ok=True)
```

**Extract the dataset**

Run this cell once per runtime.

```python
with tarfile.open(piano_drive / "maestro-data.tar") as archive:
    archive.extractall(piano_root, filter="data")
```

**Install dependencies and check the GPU**

```python
%cd /content/piano
%pip install -r requirements.txt

import torch

assert torch.cuda.is_available(), "Select a GPU runtime before training"
print(torch.cuda.get_device_name(0))
```

#### V15.1 release-loss experiment

Both runs start from the epoch-80 V15 checkpoint at `/content/gdrive/MyDrive/PianoTraining/checkpoints/piano-v15-colab.pt`. After setup, run the two cells one at a time with the same measured four-second batch size and accumulation pair. [Colab setup](#v151-and-v152-colab-setup)

**Control — release-loss weight 0.25**

```python
!python -u -m piano_ml train --data data/maestro --dataset-manifest checkpoints/datasets/maestro-all-2026-11-15.json --architecture onsets-dual-logfreq-2d-cnn-coordinated-four-gru-sustain --init-from /content/gdrive/MyDrive/PianoTraining/checkpoints/piano-v15-colab.pt --output /content/gdrive/MyDrive/PianoTraining/checkpoints/piano-v15.1-control-colab.pt --epochs 12 --lr-schedule cosine --lr-horizon 12 --lr 4e-5 --lr-min 1e-5 --lr-warmup-epochs 1 --seconds 4 --windows-per-file 32 --window-sampling uniform --fixed-thresholds 0.5 0.5 0.5 --release-loss-weight 0.25 --batch-size 16 --accumulation-steps 1 --training-profile v13.8.1 --seed 42 --amp fp16 --workers 2 --device cuda
```

**Candidate — release-loss weight 0.35**

```python
!python -u -m piano_ml train --data data/maestro --dataset-manifest checkpoints/datasets/maestro-all-2026-11-15.json --architecture onsets-dual-logfreq-2d-cnn-coordinated-four-gru-sustain --init-from /content/gdrive/MyDrive/PianoTraining/checkpoints/piano-v15-colab.pt --output /content/gdrive/MyDrive/PianoTraining/checkpoints/piano-v15.1-candidate-colab.pt --epochs 12 --lr-schedule cosine --lr-horizon 12 --lr 4e-5 --lr-min 1e-5 --lr-warmup-epochs 1 --seconds 4 --windows-per-file 32 --window-sampling uniform --fixed-thresholds 0.5 0.5 0.5 --release-loss-weight 0.35 --batch-size 16 --accumulation-steps 1 --training-profile v13.8.1 --seed 42 --amp fp16 --workers 2 --device cuda
```

After both runs reach epoch 12, compare `piano-v15.1-control-colab.last.pt` and `piano-v15.1-candidate-colab.last.pt`.

#### V15.2 wider CNNs and linear heads

V15.2 uses four independent 2D CNNs with **32, 64, 96, and 128 channels** and sends the BiGRU outputs directly to linear heads. The offset correction is linear and the frame correction retains its BiGRU. The model has **14,268,894 parameters** and predicts on the 20 ms grid.

Run the following cells from `/content/piano` after the shared setup. [Colab setup](#v151-and-v152-colab-setup)

**Start a fresh 100-epoch run**

Run this cell immediately after setup. It uses the Colab L4 configuration with four-second clips, FP16, batch size 24, and one accumulation step.

```python
!python -u -m piano_ml train --data data/maestro --dataset-manifest checkpoints/datasets/maestro-all-2026-11-15.json --architecture onsets-dual-logfreq-2d-cnn-coordinated-four-gru-linear-sustain --cnn2d-channels 32 64 96 128 --output /content/gdrive/MyDrive/PianoTraining/checkpoints/piano-v15.2-colab.pt --epochs 100 --lr-schedule cosine --lr-horizon 100 --lr 3e-4 --lr-min 1e-5 --lr-warmup-epochs 5 --seconds 4 --windows-per-file 32 --window-sampling uniform --fixed-thresholds 0.5 0.5 0.5 --release-loss-weight 0.25 --batch-size 24 --accumulation-steps 1 --training-profile v13.8.1 --seed 42 --amp fp16 --workers 2 --device cuda
```

**Resume an interrupted run**

The resume cell reads the last completed epoch and uses the checkpoint’s saved schedule, precision, and batch settings.

```python
import torch

piano_resume = "/content/gdrive/MyDrive/PianoTraining/checkpoints/piano-v15.2-colab.last.pt"
piano_remaining = 100 - torch.load(piano_resume, map_location="cpu", weights_only=True, mmap=True)["epoch"]
if piano_remaining <= 0:
    raise ValueError("This run has completed the 100-epoch schedule.")

!python -u -m piano_ml train --data data/maestro --dataset-manifest checkpoints/datasets/maestro-all-2026-11-15.json --architecture onsets-dual-logfreq-2d-cnn-coordinated-four-gru-linear-sustain --resume "{piano_resume}" --output /content/gdrive/MyDrive/PianoTraining/checkpoints/piano-v15.2-colab.pt --epochs {piano_remaining} --seconds 4 --windows-per-file 32 --workers 2 --device cuda
```

**Compare after training**

Copy the primary `piano-v15.2-colab.pt` into local `checkpoints/` and use the same 16 validation recordings and calibration folds as V15.

```powershell
python -m piano_ml compare --data data/maestro --extend-report diagnostics/comparisons/all-models/comparison.json --checkpoints checkpoints/piano-v15.2-colab.pt --output-dir diagnostics/comparisons/v15.2-architecture --device auto
```

Aim for at least **77.56% calibrated note F1**, **91.38% onset F1**, and **245.72 ms P90 offset error or better**. The report compares the scores with V15’s **77.06%**, **91.58%**, and **245.72 ms**, respectively.

#### V16.1 10 ms grid and onset transient branch

V16.1 (`onsets-dual-logfreq-freq-attention-key-query-transient-10ms-coordinated-four-gru-sustain`, **14,029,630 parameters**, format **46**) keeps V16's shared frequency-attention encoder (256 log bands, 128 tokens, 88 key queries), BiGRUs, coordination and decoder. It changes five things. **10 ms grid**: hop 160 (ByteDance's frame rate) with ±50 ms (11-frame) onset, offset and pedal triangles and 60 ms release persistence (`release_frames 6`). **8192-point long STFT**: 1.95 Hz bass bins instead of 3.91 Hz, same 256 bands. **Onset/velocity transient stem**: a small 2D CNN on the short spectrum and its frame difference, added to the onset branch before its BiGRU (zero-initialised, so training starts on the V16 path). **Losses**: onset weight 2.5, quiet-note onset weighting (`1 + (1 − velocity)`, normalised), and velocity BCE. **Regularisation**: pedal-branch dropout 0.35 and EMA weights (decay 0.999); validation, `.pt` and `.best-note.pt` use the EMA weights, `.last.pt` keeps raw + EMA for resume. It reuses the 517-recording V16 manifest and data archive. [V16.1 reference](docs/model-v161.md)

**Set up the V16.1 runtime**

Put `piano-code-v16.1.tar` and `maestro-data-v16.tar` in **My Drive → PianoTraining**. The data archive is the same one V16 uses (537 recordings, 29.7 GB). Use a GPU runtime and run setup once before the training cell.

```python
import os
from pathlib import Path
import tarfile

from google.colab import drive

drive.mount("/content/gdrive")
assert os.path.ismount("/content/gdrive"), "Google Drive is not mounted"
piano_drive = Path("/content/gdrive/MyDrive/PianoTraining")
piano_root = Path("/content/piano-v16.1")
piano_root.mkdir(parents=True, exist_ok=True)
with tarfile.open(piano_drive / "piano-code-v16.1.tar") as archive:
    archive.extractall(piano_root, filter="data")
data_ready = piano_root / ".maestro-v16-extracted"
if not data_ready.is_file():
    with tarfile.open(piano_drive / "maestro-data-v16.tar") as archive:
        archive.extractall(piano_root, filter="data")
    data_ready.touch()
(piano_drive / "checkpoints").mkdir(exist_ok=True)
%cd /content/piano-v16.1
%pip install -r requirements.txt
```

**Start a fresh 100-epoch run**

Run this after setup finishes. The 10 ms grid doubles activations (measured 1.31 GB per six-second sample against V16's 0.58 GB), so the recipe uses `--batch-size 12 --accumulation-steps 2`: effective batch 24, about 16 GB on a 22 GB L4, and `12 × 601 = 7,212` frames per band-norm update (V16 at batch 24: `24 × 301 = 7,224`). Batch 24 in one step needs about 32 GB. Expect roughly twice V16's epoch time. The V16.1 loss, pedal-dropout and EMA defaults apply automatically; they are listed here so the run is explicit.

```python
!python -u -m piano_ml train --data data/maestro --dataset-manifest checkpoints/datasets/maestro-v16-2026-12-04.json --model-version 16.1 --architecture onsets-dual-logfreq-freq-attention-key-query-transient-10ms-coordinated-four-gru-sustain --cnn2d-channels 32 64 96 16 --short-fft 2048 --long-fft 8192 --positive-weight 2 --event-weight 4 --onset-loss-weight 2.5 --quiet-onset-weight 1 --velocity-loss bce --pedal-dropout 0.35 --ema-decay 0.999 --output /content/gdrive/MyDrive/PianoTraining/checkpoints/piano-v16.1-colab.pt --epochs 100 --lr-schedule cosine --lr-horizon 100 --lr 3e-4 --lr-min 1e-5 --lr-warmup-epochs 5 --seconds 6 --windows-per-file 20 --window-sampling uniform --fixed-thresholds 0.5 0.5 0.5 --release-loss-weight 0.25 --batch-size 12 --accumulation-steps 2 --training-profile v13.8.1 --seed 42 --amp fp16 --workers 2 --device cuda
```

**Resume an interrupted run**

Run the setup cell again if the runtime disconnected. Resume from the last saved epoch; the loss options, pedal dropout and EMA state are restored from the checkpoint.

```python
import torch

piano_resume = "/content/gdrive/MyDrive/PianoTraining/checkpoints/piano-v16.1-colab.last.pt"
piano_remaining = 100 - torch.load(piano_resume, map_location="cpu", weights_only=True, mmap=True)["epoch"]
if piano_remaining <= 0:
    raise ValueError("This run has completed the 100-epoch schedule.")

!python -u -m piano_ml train --data data/maestro --dataset-manifest checkpoints/datasets/maestro-v16-2026-12-04.json --model-version 16.1 --architecture onsets-dual-logfreq-freq-attention-key-query-transient-10ms-coordinated-four-gru-sustain --resume "{piano_resume}" --output /content/gdrive/MyDrive/PianoTraining/checkpoints/piano-v16.1-colab.pt --epochs {piano_remaining} --seconds 6 --windows-per-file 20 --batch-size 12 --accumulation-steps 2 --workers 2 --device cuda
```

After training, compare V16.1 with V16 on the same 16 recordings with a 20 ms minimum note:

```powershell
python -m piano_ml compare --data data/maestro --checkpoints checkpoints/piano-v16-colab.pt checkpoints/piano-v16.1-colab.pt --chunk-seconds 4 --min-note-seconds 0.02 --cache-dir diagnostics/comparisons/all-models/cache --output-dir diagnostics/comparisons/v16.1-4s-min20ms --device auto
```

#### V16 frequency-attention key queries

V16 (`onsets-dual-logfreq-freq-attention-key-query-coordinated-four-gru-sustain`, **13,483,982 parameters**, format **45**) keeps V15.3's frontend, BiGRUs, coordination, loss weights, six-second windows and decoder. It replaces the four 2D CNN pyramids with one shared encoder: a frequency-preserving 2D stem (128 bands), two frequency self-attention layers, and **88 learned key queries** whose attention starts on each key's fundamental and partials 2–8 (three harmonic-guided heads plus one open head for hammer attacks; soft −3.5 floor; the learned bias is a zero-initialised delta excluded from weight decay, as are positions and key queries). Each task reads the 88 key tokens through its own projection. It trains on the **517-recording** manifest `maestro-v16-2026-12-04.json` (V15.3's 455 + 62 new). [V16 reference](docs/model-v16.md)

**Set up the V16 runtime**

Put `piano-code-v16.tar` and `maestro-data-v16.tar` in **My Drive → PianoTraining**. The data archive holds all 537 recordings used by this run (29.7 GB). Use a GPU runtime and run setup once before the training cell.

```python
import os
from pathlib import Path
import tarfile

from google.colab import drive

drive.mount("/content/gdrive")
assert os.path.ismount("/content/gdrive"), "Google Drive is not mounted"
piano_drive = Path("/content/gdrive/MyDrive/PianoTraining")
piano_root = Path("/content/piano-v16")
piano_root.mkdir(parents=True, exist_ok=True)
with tarfile.open(piano_drive / "piano-code-v16.tar") as archive:
    archive.extractall(piano_root, filter="data")
data_ready = piano_root / ".maestro-v16-extracted"
if not data_ready.is_file():
    for name in ("maestro-data-v16.tar",):
        with tarfile.open(piano_drive / name) as archive:
            archive.extractall(piano_root, filter="data")
    data_ready.touch()
(piano_drive / "checkpoints").mkdir(exist_ok=True)
%cd /content/piano-v16
%pip install -r requirements.txt
```

**Start a fresh 100-epoch run**

Run this after setup finishes. The recipe matches V15.3: FP16, batch size 8, two accumulation steps (effective batch 16), 2048/4096 STFTs, `--positive-weight 2`, and `--event-weight 4`. `--cnn2d-channels 32 64 96 16` sets stem 1, stem 2, attention width and per-key readout width. On a Colab L4 (22.5 GiB), V16 uses ~22% less per-sample activation memory than V15.3, so you can switch to `--batch-size 16 --accumulation-steps 1` for faster epochs and larger `FrequencyBandNorm` batch statistics. It starts from random weights and saves a resumable checkpoint to Drive every epoch.

```python
!python -u -m piano_ml train --data data/maestro --dataset-manifest checkpoints/datasets/maestro-v16-2026-12-04.json --model-version 16 --architecture onsets-dual-logfreq-freq-attention-key-query-coordinated-four-gru-sustain --cnn2d-channels 32 64 96 16 --short-fft 2048 --long-fft 4096 --positive-weight 2 --event-weight 4 --output /content/gdrive/MyDrive/PianoTraining/checkpoints/piano-v16-colab.pt --epochs 100 --lr-schedule cosine --lr-horizon 100 --lr 3e-4 --lr-min 1e-5 --lr-warmup-epochs 5 --seconds 6 --windows-per-file 20 --window-sampling uniform --fixed-thresholds 0.5 0.5 0.5 --release-loss-weight 0.25 --batch-size 8 --accumulation-steps 2 --training-profile v13.8.1 --seed 42 --amp fp16 --workers 2 --device cuda
```

**Resume an interrupted run**

Run the setup cell again if the runtime disconnected. Resume from the last saved epoch using the same dataset manifest.

```python
import torch

piano_resume = "/content/gdrive/MyDrive/PianoTraining/checkpoints/piano-v16-colab.last.pt"
piano_remaining = 100 - torch.load(piano_resume, map_location="cpu", weights_only=True, mmap=True)["epoch"]
if piano_remaining <= 0:
    raise ValueError("This run has completed the 100-epoch schedule.")

!python -u -m piano_ml train --data data/maestro --dataset-manifest checkpoints/datasets/maestro-v16-2026-12-04.json --model-version 16 --architecture onsets-dual-logfreq-freq-attention-key-query-coordinated-four-gru-sustain --resume "{piano_resume}" --output /content/gdrive/MyDrive/PianoTraining/checkpoints/piano-v16-colab.pt --epochs {piano_remaining} --seconds 6 --windows-per-file 20 --workers 2 --device cuda
```

**Train a V15.3 control on the same data (optional)**

Run this in a separate runtime to separate the data change from the architecture change. It is V15.3's recipe pointed at the V16 manifest with a new output name.

```python
!python -u -m piano_ml train --data data/maestro --dataset-manifest checkpoints/datasets/maestro-v16-2026-12-04.json --model-version 15.3 --architecture onsets-dual-logfreq-norm-2d-cnn-velocity-coordinated-four-gru-sustain --cnn2d-channels 32 48 64 96 --short-fft 2048 --long-fft 4096 --positive-weight 2 --event-weight 4 --output /content/gdrive/MyDrive/PianoTraining/checkpoints/piano-v15.3-v16data-colab.pt --epochs 100 --lr-schedule cosine --lr-horizon 100 --lr 3e-4 --lr-min 1e-5 --lr-warmup-epochs 5 --seconds 6 --windows-per-file 20 --window-sampling uniform --fixed-thresholds 0.5 0.5 0.5 --release-loss-weight 0.25 --batch-size 8 --accumulation-steps 2 --training-profile v13.8.1 --seed 42 --amp fp16 --workers 2 --device cuda
```

After training, compare the checkpoints on the same 16 recordings with a 20 ms minimum note. Run the four-second weighted comparison first (`4 s + 2×1 s = 6 s` exact training input length, which beat `6 s` on V15.3 at `82.69%` vs. `82.55%` and ran 1.4× faster), and optionally pair it with six-second chunks:

```powershell
python -m piano_ml compare --data data/maestro --checkpoints checkpoints/piano-v15.3-colab.pt checkpoints/piano-v15.3-v16data-colab.pt checkpoints/piano-v16-colab.pt --chunk-seconds 4 --min-note-seconds 0.02 --cache-dir diagnostics/comparisons/all-models/cache --output-dir diagnostics/comparisons/v16-4s-min20ms --device auto
python -m piano_ml compare --data data/maestro --checkpoints checkpoints/piano-v15.3-colab.pt checkpoints/piano-v15.3-v16data-colab.pt checkpoints/piano-v16-colab.pt --chunk-seconds 6 --min-note-seconds 0.02 --output-dir diagnostics/comparisons/v16-6s-min20ms --device auto
```

#### V15.3 six-second training and inference

V15.3 (`onsets-dual-logfreq-norm-2d-cnn-velocity-coordinated-four-gru-sustain`, **14,219,470 parameters**, format **44**) pairs reflect-padded **2,048 / 4,096** STFTs (`log1p(10,000 × filtered)` and per-band `FrequencyBandNorm`) with **32, 48, 64, and 96 channel** 2D CNNs, an onset-aligned velocity readout + onset-velocity coordination BiGRU, triangular `pedal_onset`/`pedal_offset` targets, and recalibrated `--positive-weight 2 --event-weight 4` loss weights. It trains on **six-second windows** and uses **six-second inference chunks** across the expanded 455-recording MAESTRO v3 manifest.

**Set up the V15.3 runtime**

Put `piano-code-v15.3.tar` and `maestro-data-v15.3.tar` in **My Drive → PianoTraining**. The data archive includes all 475 MAESTRO recordings used by this run. Use a GPU runtime and run setup once before the training cell.

```python
import os
from pathlib import Path
import tarfile

from google.colab import drive

drive.mount("/content/gdrive")
assert os.path.ismount("/content/gdrive"), "Google Drive is not mounted"
piano_drive = Path("/content/gdrive/MyDrive/PianoTraining")
piano_root = Path("/content/piano-v15.3")
piano_root.mkdir(parents=True, exist_ok=True)
with tarfile.open(piano_drive / "piano-code-v15.3.tar") as archive:
    archive.extractall(piano_root, filter="data")
data_ready = piano_root / ".maestro-v15.3-extracted"
if not data_ready.is_file():
    with tarfile.open(piano_drive / "maestro-data-v15.3.tar") as archive:
        archive.extractall(piano_root, filter="data")
    data_ready.touch()
(piano_drive / "checkpoints").mkdir(exist_ok=True)
%cd /content/piano-v15.3
%pip install -r requirements.txt
```

**Start a fresh 100-epoch run**

Run this after setup finishes. The recipe uses FP16, batch size 8, two accumulation steps, reflect-padded `2048`/`4096` STFTs, `--positive-weight 2`, and `--event-weight 4`. It starts from random weights and saves a resumable checkpoint to Drive every epoch.

```python
!python -u -m piano_ml train --data data/maestro --dataset-manifest checkpoints/datasets/maestro-v15.3-2026-12-03.json --model-version 15.3 --architecture onsets-dual-logfreq-norm-2d-cnn-velocity-coordinated-four-gru-sustain --cnn2d-channels 32 48 64 96 --short-fft 2048 --long-fft 4096 --positive-weight 2 --event-weight 4 --output /content/gdrive/MyDrive/PianoTraining/checkpoints/piano-v15.3-colab.pt --epochs 100 --lr-schedule cosine --lr-horizon 100 --lr 3e-4 --lr-min 1e-5 --lr-warmup-epochs 5 --seconds 6 --windows-per-file 20 --window-sampling uniform --fixed-thresholds 0.5 0.5 0.5 --release-loss-weight 0.25 --batch-size 8 --accumulation-steps 2 --training-profile v13.8.1 --seed 42 --amp fp16 --workers 2 --device cuda
```

**Resume an interrupted run**

Run the setup cell again if the runtime disconnected. Resume from the last saved epoch using the same dataset manifest.

```python
import torch

piano_resume = "/content/gdrive/MyDrive/PianoTraining/checkpoints/piano-v15.3-colab.last.pt"
piano_remaining = 100 - torch.load(piano_resume, map_location="cpu", weights_only=True, mmap=True)["epoch"]
if piano_remaining <= 0:
    raise ValueError("This run has completed the 100-epoch schedule.")

!python -u -m piano_ml train --data data/maestro --dataset-manifest checkpoints/datasets/maestro-v15.3-2026-12-03.json --model-version 15.3 --architecture onsets-dual-logfreq-norm-2d-cnn-velocity-coordinated-four-gru-sustain --resume "{piano_resume}" --output /content/gdrive/MyDrive/PianoTraining/checkpoints/piano-v15.3-colab.pt --epochs {piano_remaining} --seconds 6 --windows-per-file 20 --workers 2 --device cuda
```

After training, compare both checkpoints on the same GPU and 16 recordings. Review held-out note F1, note-end error, and runtime before deciding whether to use the new model.

```powershell
python -m piano_ml compare --data data/maestro --checkpoints checkpoints/piano-v15-colab.pt checkpoints/piano-v15.3-colab.pt --chunk-seconds 4 --output-dir diagnostics/comparisons/v15.3-4s --device auto
python -m piano_ml compare --data data/maestro --checkpoints checkpoints/piano-v15-colab.pt checkpoints/piano-v15.3-colab.pt --chunk-seconds 6 --output-dir diagnostics/comparisons/v15.3-6s --device auto
```

### V14.6 Colab step by step

Run each numbered block in a **separate Colab code cell**, in order. These commands use `/content/gdrive` throughout. Replace any older setup cell containing Base64 archive text; do not run it afterward because it can overwrite the new code. Uploading a new archive alone does not update code already extracted in a runtime. If old project modules were imported, restart the runtime before following these steps.

**1. Upload the code archive and select a GPU.** On your computer, upload `C:\jj\AI\piano-code-v14.6.tar` into **My Drive → PianoTraining**. Keep the existing `maestro-data.tar` there. In Colab, select **Runtime → Change runtime type → GPU**. Upload the archive as `piano-code-v14.6.tar`; renaming it to `piano-code.tar` is unnecessary.

**2. Mount Drive and check both archives.** Complete Google's authorization prompt yourself. If `/content/gdrive` already contains ordinary local files, choose an empty mount path and change **every** later path consistently; do not delete those files to force a mount.

```python
from google.colab import drive
drive.mount("/content/gdrive")

from pathlib import Path
import os

assert os.path.ismount("/content/gdrive"), "Google Drive is not mounted"
folder = Path("/content/gdrive/MyDrive/PianoTraining")
for name in ("piano-code-v14.6.tar", "maestro-data.tar"):
    archive = folder / name
    assert archive.is_file(), f"Missing archive: {archive}"
    print(name, f"{archive.stat().st_size / 1e9:.3f} GB")
(folder / "checkpoints").mkdir(exist_ok=True)
```

**3. Extract code and data onto Colab's local disk.** Data extraction can take several minutes. Run the data extraction once per new runtime; skip its block when the same runtime already has the complete dataset. Code extraction should run whenever you upload an updated code archive. Neither extraction changes your Drive checkpoints.

```python
import tarfile

destination = Path("/content/piano")
destination.mkdir(parents=True, exist_ok=True)
with tarfile.open(folder / "piano-code-v14.6.tar") as archive:
    archive.extractall(destination, filter="data")
print("V14.6 code extracted")
```

```python
with tarfile.open(folder / "maestro-data.tar") as archive:
    archive.extractall(destination, filter="data")
print("Dataset extracted")
```

**4. Install dependencies and check the GPU.** Keep Colab's working CUDA-enabled PyTorch/TorchAudio installation. If installation reports an incompatible pair, resolve that error before training.

```python
%cd /content/piano
%pip install -r requirements.txt

import torch
assert torch.cuda.is_available(), "Select a GPU runtime before training"
print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)
```

**5. Verify V14.6 and all frozen-manifest files.** This CPU check confirms the new code, parameter count and required dataset paths. It does not measure GPU training memory. Missing files mean the data archive is incomplete or has the wrong directory layout; fix that before starting.

```python
import json
from piano_ml.model import NormalizedSkipOrthogonalCoordinatedPianoNet

model = NormalizedSkipOrthogonalCoordinatedPianoNet()
assert model.model_version == "14.6"
count = sum(p.numel() for p in model.parameters())
assert count == 30_761_974, count
print("Model:", model.model_version, "Parameters:", f"{count:,}")
del model

manifest = json.loads(Path(
    "checkpoints/datasets/maestro-all-2026-11-15.json"
).read_text())
data = Path("data/maestro")
assert (data / "maestro-v3.0.0.csv").is_file()
missing = [name for pairs in manifest["splits"].values()
           for pair in pairs for name in pair if not (data / name).is_file()]
assert not missing, f"Missing {len(missing)} files; first examples: {missing[:5]}"
print("Training recordings:", len(manifest["splits"]["train"]))
print("All manifest audio/MIDI paths exist")
```

**6. Start training.** Copy the **V14.6 Start: 100 epochs** command from the [Colab table below](#google-colab-training-commands-v143-onward) into a new code cell. It explicitly selects V14.6, orthogonal weight `0.004`, decoupled weight decay `0.001`, 5-epoch warmup + cosine LR decay (`--lr-horizon 100`), `note_f_avg` primary checkpoint selection, fixed thresholds and Drive output paths. Run only one training command at a time.

For a first-run preflight, change `--epochs 100` to `--epochs 1` while keeping `--lr-horizon 100`. If it completes successfully, run the V14.6 resume command with `--epochs 99` to reach **100 total completed epochs** on the exact same cosine LR curve. Resume's epoch count is always **additional**, not a target total. For an interrupted run, subtract the completed epochs from 100 instead.

If CUDA runs out of memory, restart the runtime to release the failed process, repeat setup and use `--batch-size 8 --accumulation-steps 2`; if necessary use `--batch-size 4 --accumulation-steps 4`. Both retain effective batch 16. Apply the chosen pair to start and resume commands. A local GPU measurement does not guarantee the same memory use on Colab.

**7. Find and download the outputs.** These files are written directly into **My Drive → PianoTraining → checkpoints** as training progresses; no final copy from `/content` is needed. Download the files from Drive to `C:\jj\AI\checkpoints` for use on your computer.

| File | Use |
| --- | --- |
| `piano-v14.6-colab.pt` | Best validation `note_f_avg` checkpoint |
| `piano-v14.6-colab.best-note.pt` | Best decoded `note_f1` checkpoint |
| `piano-v14.6-colab.last.pt` | Latest completed epoch; resume from this file |
| `piano-v14.6-colab.history.jsonl` | Epoch-by-epoch training history |

After training has finished and the files appear in Drive, disconnect the Colab runtime to stop using GPU compute. A new runtime requires setup again; the saved Drive checkpoints remain available.

### Training commands

Copy one complete command from the table. Run it from the project folder shown in Setup. **V15 is the default architecture for fresh auto training**, including the `v13.8.1` random-volume profile, 5-epoch warmup + cosine LR decay, `note_f_avg` primary selection, `0.002` orthogonal filter regularization and `0.001` decoupled 2D-only AdamW weight decay. Explicit architecture flags preserve the earlier versions; V13.8 without a profile retains its legacy augmentation. Start commands use random weights; resume commands require the corresponding existing latest checkpoint. Fresh V15, V14.6, V14.5, V14.4, V14.3, V14.2, V14.1, V14 and V12.10 training initialize and freeze frame/onset/offset thresholds at 0.5 when no explicit threshold mode is supplied. Explicit learning/initialization options opt into a separate experiment; resume restores the saved policy. Earlier architectures retain their existing threshold defaults.

| Version | Action | Command |
| --- | --- | --- |
| V16.1 | Start | `python -m piano_ml train --data data/maestro --dataset-manifest checkpoints/datasets/maestro-v16-2026-12-04.json --model-version 16.1 --architecture onsets-dual-logfreq-freq-attention-key-query-transient-10ms-coordinated-four-gru-sustain --cnn2d-channels 32 64 96 16 --short-fft 2048 --long-fft 8192 --positive-weight 2 --event-weight 4 --onset-loss-weight 2.5 --quiet-onset-weight 1 --velocity-loss bce --pedal-dropout 0.35 --ema-decay 0.999 --output checkpoints/piano-v16.1.pt --epochs 100 --lr-schedule cosine --lr-horizon 100 --lr 3e-4 --lr-min 1e-5 --lr-warmup-epochs 5 --seconds 6 --windows-per-file 20 --window-sampling uniform --fixed-thresholds 0.5 0.5 0.5 --release-loss-weight 0.25 --batch-size 12 --accumulation-steps 2 --training-profile v13.8.1 --seed 42 --amp auto --device auto` |
| V16.1 | Resume | `python -m piano_ml train --data data/maestro --dataset-manifest checkpoints/datasets/maestro-v16-2026-12-04.json --model-version 16.1 --architecture onsets-dual-logfreq-freq-attention-key-query-transient-10ms-coordinated-four-gru-sustain --resume checkpoints/piano-v16.1.last.pt --output checkpoints/piano-v16.1.pt --epochs 50 --seconds 6 --windows-per-file 20 --batch-size 12 --accumulation-steps 2 --device auto` |
| V16 | Start | `python -m piano_ml train --data data/maestro --dataset-manifest checkpoints/datasets/maestro-v16-2026-12-04.json --model-version 16 --architecture onsets-dual-logfreq-freq-attention-key-query-coordinated-four-gru-sustain --cnn2d-channels 32 64 96 16 --short-fft 2048 --long-fft 4096 --positive-weight 2 --event-weight 4 --output checkpoints/piano-v16.pt --epochs 100 --lr-schedule cosine --lr-horizon 100 --lr 3e-4 --lr-min 1e-5 --lr-warmup-epochs 5 --seconds 6 --windows-per-file 20 --window-sampling uniform --fixed-thresholds 0.5 0.5 0.5 --release-loss-weight 0.25 --batch-size 8 --accumulation-steps 2 --training-profile v13.8.1 --seed 42 --amp auto --device auto` |
| V16 | Resume | `python -m piano_ml train --data data/maestro --dataset-manifest checkpoints/datasets/maestro-v16-2026-12-04.json --model-version 16 --architecture onsets-dual-logfreq-freq-attention-key-query-coordinated-four-gru-sustain --resume checkpoints/piano-v16.last.pt --output checkpoints/piano-v16.pt --epochs 50 --seconds 6 --windows-per-file 20 --batch-size 8 --accumulation-steps 2 --device auto` |
| V15.3 | Start | `python -m piano_ml train --data data/maestro --dataset-manifest checkpoints/datasets/maestro-v15.3-2026-12-03.json --model-version 15.3 --architecture onsets-dual-logfreq-norm-2d-cnn-velocity-coordinated-four-gru-sustain --cnn2d-channels 32 48 64 96 --short-fft 2048 --long-fft 4096 --positive-weight 2 --event-weight 4 --output checkpoints/piano-v15.3.pt --epochs 100 --lr-schedule cosine --lr-horizon 100 --lr 3e-4 --lr-min 1e-5 --lr-warmup-epochs 5 --seconds 6 --windows-per-file 20 --window-sampling uniform --fixed-thresholds 0.5 0.5 0.5 --release-loss-weight 0.25 --batch-size 8 --accumulation-steps 2 --training-profile v13.8.1 --seed 42 --amp auto --device auto` |
| V15.3 | Resume | `python -m piano_ml train --data data/maestro --dataset-manifest checkpoints/datasets/maestro-v15.3-2026-12-03.json --model-version 15.3 --architecture onsets-dual-logfreq-norm-2d-cnn-velocity-coordinated-four-gru-sustain --resume checkpoints/piano-v15.3.last.pt --output checkpoints/piano-v15.3.pt --epochs 50 --seconds 6 --windows-per-file 20 --batch-size 8 --accumulation-steps 2 --device auto` |
| V15 | Start | `python -m piano_ml train --data data/maestro --dataset-manifest checkpoints/datasets/maestro-all-2026-11-15.json --architecture onsets-dual-logfreq-2d-cnn-coordinated-four-gru-sustain --output checkpoints/piano-v15.pt --epochs 100 --lr-horizon 100 --seconds 4 --windows-per-file 32 --batch-size 16 --accumulation-steps 1 --window-sampling uniform --seed 42 --amp auto --device auto` |
| V15 | Resume | `python -m piano_ml train --data data/maestro --dataset-manifest checkpoints/datasets/maestro-all-2026-11-15.json --resume checkpoints/piano-v15.last.pt --output checkpoints/piano-v15.pt --epochs 50 --seconds 4 --windows-per-file 32 --batch-size 16 --accumulation-steps 1 --device auto` |
| V15 (8s experiment) | Start | `python -m piano_ml train --data data/maestro --dataset-manifest checkpoints/datasets/maestro-all-2026-11-15.json --architecture onsets-dual-logfreq-2d-cnn-coordinated-four-gru-sustain --output checkpoints/piano-v15-8s.pt --epochs 100 --lr-horizon 100 --seconds 8 --windows-per-file 16 --batch-size 16 --accumulation-steps 1 --window-sampling uniform --seed 42 --amp auto --device auto` |
| V14.6 | Start | `python -m piano_ml train --data data/maestro --dataset-manifest checkpoints/datasets/maestro-all-2026-11-15.json --architecture onsets-dual-logmel-normalized-skip-orthogonal-coordinated-four-gru-sustain --training-profile v13.8.1 --gain-db -12 6 --orthogonal-weight 0.004 --weight-decay 0.001 --weight-decay-policy decoupled_2d_only --lr-schedule cosine --lr-warmup-epochs 5 --lr-min 0.00001 --lr-horizon 100 --output checkpoints/piano-v14.6.pt --fixed-thresholds 0.5 0.5 0.5 --epochs 100 --lr 0.0003 --selection-metric note_f_avg --seconds 4 --windows-per-file 32 --window-sampling uniform --batch-size 16 --accumulation-steps 1 --seed 42 --augment --bass-sampling 0 --treble-sampling 0 --middle-sampling 0 --device auto` |
| V14.6 | Resume | `python -m piano_ml train --data data/maestro --dataset-manifest checkpoints/datasets/maestro-all-2026-11-15.json --resume checkpoints/piano-v14.6.last.pt --output checkpoints/piano-v14.6.pt --epochs 50 --windows-per-file 32 --batch-size 16 --accumulation-steps 1 --bass-sampling 0 --treble-sampling 0 --middle-sampling 0 --device auto` |
| V14.5 | Start | `python -m piano_ml train --data data/maestro --dataset-manifest checkpoints/datasets/maestro-all-2026-11-15.json --architecture onsets-dual-logmel-identity-orthogonal-coordinated-four-gru-sustain --training-profile v13.8.1 --gain-db -12 6 --orthogonal-weight 0.006 --output checkpoints/piano-v14.5.pt --fixed-thresholds 0.5 0.5 0.5 --epochs 100 --lr 0.0003 --selection-metric avgf_loss --lr-patience 15 --seconds 4 --windows-per-file 32 --window-sampling uniform --batch-size 16 --accumulation-steps 1 --seed 42 --augment --bass-sampling 0 --treble-sampling 0 --middle-sampling 0 --device auto` |
| V14.5 | Resume | `python -m piano_ml train --data data/maestro --dataset-manifest checkpoints/datasets/maestro-all-2026-11-15.json --resume checkpoints/piano-v14.5.last.pt --output checkpoints/piano-v14.5.pt --epochs 50 --windows-per-file 32 --batch-size 16 --accumulation-steps 1 --bass-sampling 0 --treble-sampling 0 --middle-sampling 0 --device auto` |
| V14.5 | Control 0.003 | `python -m piano_ml train --data data/maestro --dataset-manifest checkpoints/datasets/maestro-all-2026-11-15.json --architecture onsets-dual-logmel-identity-orthogonal-coordinated-four-gru-sustain --training-profile v13.8.1 --gain-db -12 6 --orthogonal-weight 0.003 --output checkpoints/piano-v14.5-ortho003.pt --fixed-thresholds 0.5 0.5 0.5 --epochs 100 --lr 0.0003 --selection-metric avgf_loss --lr-patience 15 --seconds 4 --windows-per-file 32 --window-sampling uniform --batch-size 16 --accumulation-steps 1 --seed 42 --augment --bass-sampling 0 --treble-sampling 0 --middle-sampling 0 --device auto` |
| V14.4 | Start | `python -m piano_ml train --data data/maestro --dataset-manifest checkpoints/datasets/maestro-all-2026-11-15.json --architecture onsets-dual-logmel-orthogonal-coordinated-four-gru-sustain --training-profile v13.8.1 --gain-db -12 6 --orthogonal-weight 0.003 --output checkpoints/piano-v14.4.pt --fixed-thresholds 0.5 0.5 0.5 --epochs 100 --lr 0.0003 --selection-metric avgf_loss --lr-patience 15 --seconds 4 --windows-per-file 32 --window-sampling uniform --batch-size 16 --accumulation-steps 1 --seed 42 --augment --bass-sampling 0 --treble-sampling 0 --middle-sampling 0 --device auto` |
| V14.4 | Resume | `python -m piano_ml train --data data/maestro --dataset-manifest checkpoints/datasets/maestro-all-2026-11-15.json --resume checkpoints/piano-v14.4.last.pt --output checkpoints/piano-v14.4.pt --epochs 50 --windows-per-file 32 --batch-size 16 --accumulation-steps 1 --bass-sampling 0 --treble-sampling 0 --middle-sampling 0 --device auto` |
| V14.3 | Start | `python -m piano_ml train --data data/maestro --architecture onsets-dual-logmel-narrow-orthogonal-coordinated-four-gru-sustain --training-profile v13.8.1 --gain-db -12 6 --orthogonal-weight 0.001 --output checkpoints/piano-v14.3.pt --fixed-thresholds 0.5 0.5 0.5 --epochs 100 --lr 0.0003 --selection-metric avgf_loss --lr-patience 15 --seconds 4 --windows-per-file 32 --window-sampling uniform --batch-size 12 --accumulation-steps 1 --seed 42 --augment --bass-sampling 0 --treble-sampling 0 --middle-sampling 0 --device auto` |
| V14.3 | Resume | `python -m piano_ml train --data data/maestro --resume checkpoints/piano-v14.3.last.pt --output checkpoints/piano-v14.3.pt --epochs 50 --lr-patience 15 --windows-per-file 32 --batch-size 12 --accumulation-steps 1 --bass-sampling 0 --treble-sampling 0 --middle-sampling 0 --device auto` |
| V14.2 | Start | `python -m piano_ml train --data data/maestro --architecture onsets-dual-logmel-coordinated-four-gru-sustain --training-profile v13.8.1 --gain-db -12 6 --output checkpoints/piano-v14.2.pt --fixed-thresholds 0.5 0.5 0.5 --epochs 100 --lr 0.0003 --selection-metric avgf_loss --lr-patience 15 --seconds 4 --windows-per-file 32 --window-sampling uniform --batch-size 12 --accumulation-steps 1 --seed 42 --augment --bass-sampling 0 --treble-sampling 0 --middle-sampling 0 --device auto` |
| V14.2 | Resume | `python -m piano_ml train --data data/maestro --resume checkpoints/piano-v14.2.last.pt --output checkpoints/piano-v14.2.pt --epochs 50 --lr-patience 15 --windows-per-file 32 --batch-size 12 --accumulation-steps 1 --bass-sampling 0 --treble-sampling 0 --middle-sampling 0 --device auto` |
| V14.1 | Start | `python -m piano_ml train --data data/maestro --architecture onsets-single-logmel-projected-four-residual-four-gru-sustain --training-profile v13.8.1 --gain-db -12 6 --output checkpoints/piano-v14.1.pt --fixed-thresholds 0.5 0.5 0.5 --epochs 100 --lr 0.0003 --selection-metric avgf_loss --lr-patience 15 --windows-per-file 32 --batch-size 12 --accumulation-steps 1 --seed 42 --augment --bass-sampling 0 --treble-sampling 0 --middle-sampling 0 --device auto` |
| V14.1 | Resume | `python -m piano_ml train --data data/maestro --resume checkpoints/piano-v14.1.last.pt --output checkpoints/piano-v14.1.pt --epochs 50 --lr-patience 15 --windows-per-file 32 --batch-size 12 --accumulation-steps 1 --bass-sampling 0 --treble-sampling 0 --middle-sampling 0 --device auto` |
| V14 | Start | `python -m piano_ml train --data data/maestro --architecture onsets-dual-logmel-four-residual-four-gru-sustain --training-profile v13.8.1 --gain-db -12 6 --output checkpoints/piano-v14.pt --fixed-thresholds 0.5 0.5 0.5 --epochs 100 --lr 0.0003 --selection-metric avgf_loss --lr-patience 15 --windows-per-file 32 --batch-size 6 --accumulation-steps 2 --seed 42 --augment --bass-sampling 0 --treble-sampling 0 --middle-sampling 0 --device auto` |
| V14 | Resume | `python -m piano_ml train --data data/maestro --resume checkpoints/piano-v14.last.pt --output checkpoints/piano-v14.pt --epochs 66 --lr-patience 15 --windows-per-file 32 --batch-size 12 --accumulation-steps 1 --bass-sampling 0 --treble-sampling 0 --middle-sampling 0 --device auto` |
| V12.10 | Start | `python -m piano_ml train --data data/maestro --architecture onsets-dual-stft-separate-cnn-sustain --output checkpoints/piano-v12.10.pt --fixed-thresholds 0.5 0.5 0.5 --epochs 100 --lr 0.0003 --selection-metric avgf_loss --lr-patience 15 --windows-per-file 32 --batch-size 12 --accumulation-steps 1 --seed 42 --augment --bass-sampling 0 --treble-sampling 0 --middle-sampling 0 --device auto` |
| V12.10 | Resume | `python -m piano_ml train --data data/maestro --resume checkpoints/piano-v12.10.last.pt --output checkpoints/piano-v12.10.pt --epochs 50 --lr-patience 15 --windows-per-file 32 --batch-size 12 --accumulation-steps 1 --bass-sampling 0 --treble-sampling 0 --middle-sampling 0 --device auto` |
| V13.8.1 | Start | `python -m piano_ml train --data data/maestro --architecture onsets-single-logmel-four-residual-four-gru-sustain --training-profile v13.8.1 --gain-db -12 6 --output checkpoints/piano-v13.8.1.pt --fixed-thresholds 0.5 0.5 0.5 --epochs 100 --lr 0.0003 --selection-metric avgf_loss --lr-patience 15 --windows-per-file 32 --batch-size 12 --accumulation-steps 1 --seed 42 --augment --bass-sampling 0 --treble-sampling 0 --middle-sampling 0 --device auto` |
| V13.8.1 | Resume | `python -m piano_ml train --data data/maestro --resume checkpoints/piano-v13.8.1.last.pt --output checkpoints/piano-v13.8.1.pt --epochs 50 --lr-patience 15 --windows-per-file 32 --batch-size 12 --accumulation-steps 1 --bass-sampling 0 --treble-sampling 0 --middle-sampling 0 --device auto` |
| V13.8 | Start | `python -m piano_ml train --data data/maestro --architecture onsets-single-logmel-four-residual-four-gru-sustain --output checkpoints/piano-v13.8.pt --fixed-thresholds 0.5 0.5 0.5 --epochs 100 --lr 0.0003 --selection-metric avgf_loss --lr-patience 15 --windows-per-file 32 --batch-size 12 --accumulation-steps 1 --seed 42 --augment --bass-sampling 0 --treble-sampling 0 --middle-sampling 0 --device auto` |
| V13.8 | Resume | `python -m piano_ml train --data data/maestro --resume checkpoints/piano-v13.8.last.pt --output checkpoints/piano-v13.8.pt --epochs 50 --lr-patience 15 --windows-per-file 32 --batch-size 12 --accumulation-steps 1 --bass-sampling 0 --treble-sampling 0 --middle-sampling 0 --device auto` |
| V13.7 | Start | `python -m piano_ml train --data data/maestro --architecture onsets-single-stft-four-residual-four-gru-sustain --output checkpoints/piano-v13.7.pt --fixed-thresholds 0.5 0.5 0.5 --epochs 100 --lr 0.0003 --selection-metric avgf_loss --lr-patience 15 --windows-per-file 32 --batch-size 12 --accumulation-steps 1 --seed 42 --augment --bass-sampling 0 --treble-sampling 0 --middle-sampling 0 --device auto` |
| V13.7 | Resume | `python -m piano_ml train --data data/maestro --resume checkpoints/piano-v13.7.last.pt --output checkpoints/piano-v13.7.pt --epochs 50 --lr-patience 15 --windows-per-file 32 --batch-size 12 --accumulation-steps 1 --bass-sampling 0 --treble-sampling 0 --middle-sampling 0 --device auto` |
| V13.6 | Start | `python -m piano_ml train --data data/maestro --architecture onsets-single-stft-four-gru-plain-cnn-sustain --output checkpoints/piano-v13.6.pt --fixed-thresholds 0.5 0.5 0.5 --epochs 100 --lr 0.0003 --selection-metric avgf_loss --lr-patience 15 --windows-per-file 32 --batch-size 12 --accumulation-steps 1 --seed 42 --augment --bass-sampling 0 --treble-sampling 0 --middle-sampling 0 --device auto` |
| V13.6 | Resume | `python -m piano_ml train --data data/maestro --resume checkpoints/piano-v13.6.last.pt --output checkpoints/piano-v13.6.pt --epochs 50 --lr-patience 15 --windows-per-file 32 --batch-size 12 --accumulation-steps 1 --bass-sampling 0 --treble-sampling 0 --middle-sampling 0 --device auto` |
| V13.5 | Start | `python -m piano_ml train --data data/maestro --architecture onsets-single-stft-four-gru-no-bypass-sustain --output checkpoints/piano-v13.5.pt --fixed-thresholds 0.5 0.5 0.5 --epochs 100 --lr 0.0003 --selection-metric avgf_loss --lr-patience 15 --windows-per-file 32 --batch-size 12 --accumulation-steps 1 --seed 42 --augment --bass-sampling 0 --treble-sampling 0 --middle-sampling 0 --device auto` |
| V13.5 | Resume | `python -m piano_ml train --data data/maestro --resume checkpoints/piano-v13.5.last.pt --output checkpoints/piano-v13.5.pt --epochs 50 --lr-patience 15 --windows-per-file 32 --batch-size 12 --accumulation-steps 1 --bass-sampling 0 --treble-sampling 0 --middle-sampling 0 --device auto` |
| V13.4 | Start | `python -m piano_ml train --data data/maestro --architecture onsets-dual-stft-four-gru-no-bypass-sustain --output checkpoints/piano-v13.4.pt --fixed-thresholds 0.5 0.5 0.5 --epochs 100 --lr 0.0003 --selection-metric avgf_loss --lr-patience 15 --windows-per-file 32 --batch-size 12 --accumulation-steps 1 --seed 42 --augment --device auto` |
| V13.4 | Resume | `python -m piano_ml train --data data/maestro --resume checkpoints/piano-v13.4.last.pt --output checkpoints/piano-v13.4.pt --epochs 50 --lr-patience 15 --windows-per-file 32 --batch-size 12 --accumulation-steps 1 --device auto` |
| V13.3 | Start | `python -m piano_ml train --data data/maestro --architecture onsets-dual-stft-triple-gru-no-bypass-sustain --output checkpoints/piano-v13.3.pt --fixed-thresholds 0.5 0.5 0.5 --epochs 100 --lr 0.0003 --selection-metric avgf_loss --lr-patience 15 --windows-per-file 32 --batch-size 12 --accumulation-steps 1 --seed 42 --augment --device auto` |
| V13.3 | Resume | `python -m piano_ml train --data data/maestro --resume checkpoints/piano-v13.3.last.pt --output checkpoints/piano-v13.3.pt --epochs 50 --lr-patience 15 --windows-per-file 32 --batch-size 12 --accumulation-steps 1 --device auto` |
| V13.2 | Start | `python -m piano_ml train --data data/maestro --architecture onsets-single-stft-triple-gru-sustain --output checkpoints/piano-v13.2.pt --fixed-thresholds 0.5 0.5 0.5 --epochs 100 --lr 0.0003 --selection-metric avgf_loss --lr-patience 15 --windows-per-file 32 --batch-size 12 --accumulation-steps 1 --seed 42 --augment --device auto` |
| V13.2 | Resume | `python -m piano_ml train --data data/maestro --resume checkpoints/piano-v13.2.last.pt --output checkpoints/piano-v13.2.pt --epochs 50 --lr-patience 15 --windows-per-file 32 --batch-size 12 --accumulation-steps 1 --device auto` |
| V13.1 | Start | `python -m piano_ml train --data data/maestro --architecture onsets-dual-stft-triple-gru-sustain --output checkpoints/piano-v13.1.pt --fixed-thresholds 0.5 0.5 0.5 --epochs 100 --lr 0.0003 --selection-metric avgf_loss --lr-patience 15 --windows-per-file 32 --batch-size 12 --accumulation-steps 1 --seed 42 --augment --device auto` |
| V13.1 | Resume | `python -m piano_ml train --data data/maestro --resume checkpoints/piano-v13.1.last.pt --output checkpoints/piano-v13.1.pt --epochs 50 --lr-patience 15 --windows-per-file 32 --batch-size 12 --accumulation-steps 1 --device auto` |
| V13 | Start | `python -m piano_ml train --data data/maestro --architecture onsets-dual-stft-dual-gru-sustain --output checkpoints/piano-v13.pt --epochs 100 --lr 0.0003 --threshold-lr 0.003 --selection-metric avgf_loss --lr-patience 15 --windows-per-file 32 --batch-size 6 --accumulation-steps 2 --augment --device auto` |
| V13 | Resume | `python -m piano_ml train --data data/maestro --resume checkpoints/piano-v13.last.pt --output checkpoints/piano-v13.pt --epochs 50 --lr-patience 15 --windows-per-file 32 --batch-size 6 --accumulation-steps 2 --device auto` |
| V12.9 | Start | `python -m piano_ml train --data data/maestro --architecture onsets-long-stft-linear-heads-sustain --output checkpoints/piano-v12.9.pt --epochs 100 --lr 0.0003 --threshold-lr 0.003 --selection-metric avgf_loss --lr-patience 15 --windows-per-file 32 --batch-size 6 --accumulation-steps 2 --augment --device auto` |
| V12.9 | Resume | `python -m piano_ml train --data data/maestro --resume checkpoints/piano-v12.9.last.pt --output checkpoints/piano-v12.9.pt --epochs 50 --lr-patience 15 --windows-per-file 32 --batch-size 6 --accumulation-steps 2 --device auto` |
| V12.8 | Start | `python -m piano_ml train --data data/maestro --architecture onsets-dual-stft-linear-heads-sustain-10ms --output checkpoints/piano-v12.8.pt --epochs 100 --lr 0.0003 --threshold-lr 0.003 --selection-metric avgf_loss --lr-patience 15 --windows-per-file 32 --batch-size 6 --accumulation-steps 2 --augment --device auto` |
| V12.8 | Resume | `python -m piano_ml train --data data/maestro --resume checkpoints/piano-v12.8.last.pt --output checkpoints/piano-v12.8.pt --epochs 50 --lr-patience 15 --windows-per-file 32 --batch-size 6 --accumulation-steps 2 --device auto` |
| V12.7 | Start | `python -m piano_ml train --data data/maestro --architecture onsets-dual-stft-linear-heads-sustain --output checkpoints/piano-v12.7.pt --epochs 100 --lr 0.0003 --threshold-lr 0.003 --selection-metric avgf_loss --lr-patience 15 --windows-per-file 32 --batch-size 6 --accumulation-steps 2 --augment --device auto` |
| V12.7 | Resume | `python -m piano_ml train --data data/maestro --resume checkpoints/piano-v12.7.last.pt --output checkpoints/piano-v12.7.pt --epochs 50 --lr-patience 15 --windows-per-file 32 --batch-size 6 --accumulation-steps 2 --device auto` |
| V12.6 | Start | `python -m piano_ml train --data data/maestro --architecture onsets-dual-stft-linear-heads-fan-sustain --output checkpoints/piano-v12.6.pt --epochs 100 --lr 0.0003 --threshold-lr 0.003 --selection-metric avgf_loss --lr-patience 15 --windows-per-file 32 --batch-size 6 --accumulation-steps 2 --augment --device auto` |
| V12.6 | Resume | `python -m piano_ml train --data data/maestro --resume checkpoints/piano-v12.6.last.pt --output checkpoints/piano-v12.6.pt --epochs 50 --lr-patience 15 --windows-per-file 32 --batch-size 6 --accumulation-steps 2 --device auto` |
| V12.5 | Start | `python -m piano_ml train --data data/maestro --architecture onsets-dual-stft-linear-pregru-residual-fan-sustain --output checkpoints/piano-v12.5.pt --epochs 100 --lr 0.0003 --threshold-lr 0.003 --selection-metric avgf_loss --lr-patience 15 --windows-per-file 32 --batch-size 3 --accumulation-steps 2 --augment --device auto` |
| V12.5 | Resume | `python -m piano_ml train --data data/maestro --resume checkpoints/piano-v12.5.last.pt --output checkpoints/piano-v12.5.pt --epochs 50 --lr-patience 15 --windows-per-file 32 --batch-size 3 --accumulation-steps 2 --device auto` |
| V12.4 | Start | `python -m piano_ml train --data data/maestro --architecture onsets-dual-stft-pregru-residual-fan-sustain --output checkpoints/piano-v12.4.pt --epochs 100 --lr 0.0003 --threshold-lr 0.003 --selection-metric avgf_loss --lr-patience 15 --windows-per-file 32 --batch-size 3 --accumulation-steps 2 --augment --device auto` |
| V12.4 | Resume | `python -m piano_ml train --data data/maestro --resume checkpoints/piano-v12.4.last.pt --output checkpoints/piano-v12.4.pt --epochs 50 --lr-patience 15 --windows-per-file 32 --batch-size 3 --accumulation-steps 2 --device auto` |
| V12.3 | Start | `python -m piano_ml train --data data/maestro --architecture onsets-dual-stft-separate-fan-sustain-large --output checkpoints/piano-v12.3.pt --epochs 100 --lr 0.0003 --threshold-lr 0.003 --selection-metric avgf_loss --lr-patience 15 --windows-per-file 32 --batch-size 3 --accumulation-steps 2 --augment --device auto` |
| V12.3 | Resume | `python -m piano_ml train --data data/maestro --resume checkpoints/piano-v12.3.last.pt --output checkpoints/piano-v12.3.pt --epochs 50 --lr-patience 15 --windows-per-file 32 --batch-size 3 --accumulation-steps 2 --device auto` |
| V12.2 | Start | `python -m piano_ml train --data data/maestro --architecture onsets-dual-stft-separate-fan-sustain --output checkpoints/piano-v12.2.pt --epochs 100 --lr 0.0003 --threshold-lr 0.003 --selection-metric avgf_loss --lr-patience 15 --windows-per-file 32 --batch-size 4 --augment --device auto` |
| V12.2 | Resume | `python -m piano_ml train --data data/maestro --resume checkpoints/piano-v12.2.last.pt --output checkpoints/piano-v12.2.pt --epochs 50 --lr-patience 15 --windows-per-file 32 --batch-size 4 --device auto` |
| V12.1 | Start | `python -m piano_ml train --data data/maestro --architecture onsets-dual-stft-parallel-fan-sustain --output checkpoints/piano-v12.1.pt --epochs 100 --lr 0.0003 --threshold-lr 0.003 --selection-metric avgf_loss --lr-patience 15 --windows-per-file 32 --batch-size 4 --augment --device auto` |
| V12.1 | Resume | `python -m piano_ml train --data data/maestro --resume checkpoints/piano-v12.1.last.pt --output checkpoints/piano-v12.1.pt --epochs 50 --lr-patience 15 --windows-per-file 32 --batch-size 4 --device auto` |
| V12 | Start | `python -m piano_ml train --data data/maestro --architecture onsets-dual-stft-split-fan-sustain --output checkpoints/piano-v12.pt --epochs 100 --lr 0.0003 --threshold-lr 0.003 --selection-metric avgf_loss --lr-patience 15 --windows-per-file 32 --batch-size 4 --augment --device auto` |
| V12 | Resume | `python -m piano_ml train --data data/maestro --resume checkpoints/piano-v12.last.pt --output checkpoints/piano-v12.pt --epochs 50 --lr-patience 15 --windows-per-file 32 --batch-size 4 --device auto` |
| V11.1 | Start | `python -m piano_ml train --data data/maestro --architecture onsets-dual-stft-sustain-recurrent --output checkpoints/piano-v11.1.pt --epochs 100 --lr 0.0003 --threshold-lr 0.003 --selection-metric avgf_loss --lr-patience 15 --windows-per-file 32 --batch-size 4 --augment --device auto` |
| V11.1 | Resume | `python -m piano_ml train --data data/maestro --resume checkpoints/piano-v11.1.last.pt --output checkpoints/piano-v11.1.pt --epochs 50 --lr-patience 15 --windows-per-file 32 --batch-size 4 --device auto` |
| V11 | Start | `python -m piano_ml train --data data/maestro --architecture onsets-stft-fan-sustain-recurrent --output checkpoints/piano-v11.pt --epochs 100 --lr 0.0003 --threshold-lr 0.003 --selection-metric avgf_loss --lr-patience 6 --windows-per-file 32 --batch-size 4 --augment --device auto` |
| V11 | Resume | `python -m piano_ml train --data data/maestro --resume checkpoints/piano-v11.last.pt --output checkpoints/piano-v11.pt --epochs 50 --windows-per-file 32 --batch-size 4 --device auto` |
| V10.1 | Start | `python -m piano_ml train --data data/maestro --architecture onsets-stft-cqt-harmonic-recurrent --output checkpoints/piano-v10.1.pt --epochs 100 --lr 0.0003 --threshold-lr 0.003 --selection-metric avgf_loss --lr-patience 6 --windows-per-file 32 --batch-size 4 --augment --device auto` |
| V10.1 | Resume | `python -m piano_ml train --data data/maestro --resume checkpoints/piano-v10.1.last.pt --output checkpoints/piano-v10.1.pt --epochs 50 --windows-per-file 32 --batch-size 4 --device auto` |
| V10 | Start | `python -m piano_ml train --data data/maestro --architecture onsets-cqt-harmonic-recurrent --output checkpoints/piano-v10.pt --epochs 100 --lr 0.0003 --threshold-lr 0.003 --selection-metric avgf_loss --lr-patience 6 --windows-per-file 32 --batch-size 4 --augment --device auto` |
| V10 | Resume | `python -m piano_ml train --data data/maestro --resume checkpoints/piano-v10.last.pt --output checkpoints/piano-v10.pt --epochs 50 --windows-per-file 32 --batch-size 4 --device auto` |
| V9 | Start | `python -m piano_ml train --data data/maestro --architecture onsets-triple-residual-recurrent --output checkpoints/piano-v9.pt --epochs 100 --lr 0.0003 --threshold-lr 0.003 --selection-metric avgf_loss --lr-patience 6 --windows-per-file 32 --batch-size 4 --augment --device auto` |
| V9 | Resume | `python -m piano_ml train --data data/maestro --resume checkpoints/piano-v9.last.pt --output checkpoints/piano-v9.pt --epochs 50 --windows-per-file 32 --batch-size 4 --device auto` |
| V8.1 | Start | `python -m piano_ml train --data data/maestro --architecture onsets-fourier-recurrent --output checkpoints/piano-v8.1.pt --epochs 100 --lr 0.0003 --threshold-lr 0.003 --selection-metric avgf_loss --lr-patience 6 --windows-per-file 32 --batch-size 4 --augment --device auto` |
| V8.1 | Resume | `python -m piano_ml train --data data/maestro --resume checkpoints/piano-v8.1.last.pt --output checkpoints/piano-v8.1.pt --epochs 50 --windows-per-file 32 --batch-size 4 --device auto` |
| V7 | Start | `python -m piano_ml train --data data/maestro --architecture onsets-multires-balanced --output checkpoints/piano-v7.pt --epochs 100 --lr 0.0003 --windows-per-file 32 --batch-size 4 --device auto` |
| V7 | Resume | `python -m piano_ml train --data data/maestro --resume checkpoints/piano-v7.last.pt --output checkpoints/piano-v7.pt --epochs 50 --windows-per-file 32 --batch-size 4 --device auto` |
| V6 | Start | `python -m piano_ml train --data data/maestro --architecture onsets-multires-global --output checkpoints/piano-v6.pt --epochs 100 --lr 0.0003 --windows-per-file 32 --batch-size 4 --device auto` |
| V6 | Resume | `python -m piano_ml train --data data/maestro --resume checkpoints/piano-v6.last.pt --output checkpoints/piano-v6.pt --epochs 50 --windows-per-file 32 --batch-size 4 --device auto` |
| V5 | Start | `python -m piano_ml train --data data/maestro --architecture onsets-recurrent-global --output checkpoints/piano-v5.pt --epochs 100 --lr 0.0003 --windows-per-file 32 --batch-size 4 --device auto` |
| V5 | Resume | `python -m piano_ml train --data data/maestro --resume checkpoints/piano-v5.last.pt --output checkpoints/piano-v5.pt --epochs 50 --windows-per-file 32 --batch-size 4 --device auto` |
| V4 | Start | `python -m piano_ml train --data data/maestro --architecture onsets-recurrent --output checkpoints/piano-v4.pt --epochs 100 --lr 0.0003 --windows-per-file 32 --batch-size 4 --device auto` |
| V4 | Resume | `python -m piano_ml train --data data/maestro --resume checkpoints/piano-v4.last.pt --output checkpoints/piano-v4.pt --epochs 50 --windows-per-file 32 --batch-size 4 --device auto` |
| V3 | Start | `python -m piano_ml train --data data/maestro --architecture onsets-calibrated --output checkpoints/piano-v3.pt --epochs 100 --lr 0.0003 --windows-per-file 32 --batch-size 4 --device auto` |
| V3 | Resume | `python -m piano_ml train --data data/maestro --resume checkpoints/piano-v3.last.pt --output checkpoints/piano-v3.pt --epochs 50 --windows-per-file 32 --batch-size 4 --device auto` |
| V2 | Start | `python -m piano_ml train --data data/maestro --architecture onsets --output checkpoints/piano-v2.pt --epochs 100 --lr 0.0003 --windows-per-file 32 --batch-size 4 --device auto` |
| V2 | Resume | `python -m piano_ml train --data data/maestro --resume checkpoints/piano-v2.last.pt --output checkpoints/piano-v2.pt --epochs 50 --windows-per-file 32 --batch-size 4 --device auto` |
| Frame | Start | `python -m piano_ml train --data data/maestro --architecture frame --output checkpoints/piano.pt --epochs 100 --lr 0.0003 --windows-per-file 32 --batch-size 4 --device auto` |
| Frame | Resume | `python -m piano_ml train --data data/maestro --resume checkpoints/piano.last.pt --output checkpoints/piano.pt --epochs 50 --windows-per-file 32 --batch-size 4 --device auto` |
| V8 to V8.1 | Continue with fresh optimizer | `python -m piano_ml train --data data/maestro --resume checkpoints/piano-v8.last.pt --output checkpoints/piano-v8.1.pt --middle-sampling 0 --bass-sampling 0 --treble-sampling 0 --middle-loss-weight 1 --edge-loss-weight 1 --reset-optimizer --lr 0.0001 --threshold-lr 0.001 --epochs 50 --windows-per-file 32 --batch-size 4 --augment --device auto` |

## Live training comparison

The training dashboard is part of **Piano Notes Studio** (see [Desktop app](#desktop-app-and-playback)). Choose **Training**, **Benchmarks**, **Models** or **Colab** in the left rail. It reads local files only; nothing is uploaded, trained or analysed by opening it.

The page discovers history files under `checkpoints`, including subdirectories and custom experiment names. Logged model versions take precedence over filenames. All versions from **V12.2 onward, including V13.7**, are shown automatically. V12.8 appears when a history file becomes available. It checks every **five seconds** while visible, refreshes when you return to the tab, and handles partially written records, log restarts and replacements. Refreshing reads logs and benchmark reports; it does not load model checkpoints or run GPU analysis.

Choose models, metric, epoch range and horizontal axis (epoch, recorded hours or recorded optimizer updates). Raw values and EMA trends with span 5 are available. Hover for raw values, inspect the sortable table, or export the current selection as CSV/JSON/PNG. Filters persist in this browser. Missing older metrics show **Not recorded**. AvgF curves with binary and triangular event targets are separated by default; fixed-threshold runs use dashed lines. Different training data, seeds and budgets still limit architecture comparisons.

### Colab command lookup

Open **Colab commands** in the dashboard and type a version such as `V15.2` or `15.2`. Select a notebook cell and click **Copy cell**. Expand **Colab setup** to copy the Drive mount, archive extraction, and dependency cells. [Open Colab commands](http://127.0.0.1:8765/colab)

The lookup uses the Colab recipes in this README. For versions with local recipes, it keeps the training flags and adapts the device and checkpoint paths for Colab. Paste each copied cell into Colab when you are ready to run it.

### Benchmark graphs and overall recognition score

Open **Full-recording benchmarks**, or visit [the benchmark view](http://127.0.0.1:8765/training#benchmarks). Choose a report and visible models. **All models** is selected initially when available; smoke reports remain separately labelled. Six horizontal bar charts show stored-threshold note F1, held-out note F1, held-out onset F1, held-out offset MAE in milliseconds, held-out pedal **activity** F1 and recorded inference seconds. Each metric has its own units and better-direction label. Click **Sort by this metric** on any chart, including the overall score, to rank its models best first; click again to reverse. Lower offset error and inference time rank first in their best-first views. Chart sorts are independent of the table and other charts; model colors stay consistent.

The **duration-focused overall recognition score**, out of 100, is:

`45 * held_out_note_F1 + 15 * onset_F1 + 30 / (1 + offset_MAE_ms / 50) + 10 * pedal_activity_F1`

All F1 inputs use the 0–1 scale. Offset quality is 1 at 0 ms, 0.5 at 50 ms and approximately 0.333 at 100 ms. Expand **How the overall score works** and inspect the four contribution columns. Missing components show **Not recorded**; weights are never redistributed. Scores do not change when models are filtered. Stored-threshold F1 and runtime stay separate from this recognition score. This dashboard summary does not change the benchmark command's held-out note-F1 winner, checkpoint selection or LR scheduling. Conditional timing errors should be read alongside matched-note coverage and recall.

Report/model selection, table sorting and each chart’s sorting persist across updates and reloads. CSV follows the visible table order, PNG preserves each chart’s order, and JSON includes chart sort directions, the score formula policy and contribution values. Existing reports and caches are read without rerunning inference. Recorded timings may have come from cached calculations; older reports do not record hardware, so these are descriptive runtime comparisons.

### Model architecture explorer

Open **Model architectures**, or visit [the architecture page](http://127.0.0.1:8765/models). The searchable sidebar groups versions numerically, including V12.10 after V12.9 and V12.8 without a training log. It distinguishes **Version defaults**, **Frozen benchmark** configurations and **Current saved run** checkpoints. A benchmark table's model link opens its frozen configuration. V12.10 defaults open initially; selection is retained in the URL and browser storage.

Use **Fit width**, **100%**, **+** and **−** to navigate the signal-flow diagram. Related stages stay in vertical lanes, with right-angle connectors routed around boxes. Task colors identify frame/velocity, pedal, offset and onset paths; thresholds sit beside the final decoder with a dashed connection. Select a stage to highlight its complete incoming/outgoing path and inspect its operation, shapes, parameters and child layers. Every original stage and connection is retained. **Every layer** provides search and expand/collapse controls. Details cover FFT preprocessing, timing, residual additions, bypasses, concatenations, shared paths, CNN/GRU/FAN settings, seven output heads, parameter/buffer accounting, losses, event targets, thresholds, sustain and decoding. Saved training settings and source locations appear separately from version defaults. Export the complete description with **Export architecture JSON**.

Shapes come from one synthetic four-second, batch-one input in CPU evaluation mode: 201 frames for 20 ms models and 401 for V12.8. Version defaults show potentially trainable counts. Recorded trainable counts are derived from the saved threshold-freezing policy and remain **Not recorded** if that policy is absent. Shared weights are counted once in the component total; direct layer counts exclude child modules.

Opening a model performs a bounded CPU-only inspection in a separate single worker, then caches metadata by configuration and source/checkpoint revision. Weights are not retained by the website. Automatic five-second dashboard refreshes never construct models, inspect checkpoints or run model forwards. Refresh the catalog and select a current saved run again after a checkpoint changes. The server exposes read-only architecture endpoints; transcription, uploads and GPU analysis remain absent.

### Three checkpoint files

After restarting training with this code, completed epochs save independent best-note checkpoints without extra model forward passes:

| File example | Selection |
| --- | --- |
| `piano-v13.6.pt` | Existing primary selection: minimum validation AvgF loss |
| `piano-v13.6.best-note.pt` | Maximum decoded note F1, including offset matching |
| `piano-v13.6.last.pt` | Latest epoch; use this to resume |

AvgF continues controlling the learning-rate scheduler. A note-F1 increase must exceed `1e-6`; ties retain the earlier checkpoint. New histories include `best_note_f1`, `best_note_epoch`, `note_checkpoint_improved` and `note_tracking_started_epoch`. Resuming an older checkpoint starts secondary tracking from available weights and matching saved metrics. Historical epoch weights cannot be recovered from a log.

New validation fields include `head_losses` (unweighted BCE per binary/soft head and onset-masked velocity MSE), `loss_components` (six weighted recognizer contributions), `timing` (onset/offset/duration errors, bias, median and 90th-percentile absolute errors in milliseconds, with matched-note coverage), and `pedal_metrics` (activity/down/up precision, recall and F1). Detailed timing/pedal diagnostics are collected for single threshold choices. Multi-candidate searches avoid duplicating timing arrays; the comparison command evaluates held-out recordings at the selected thresholds. These reuse validation predictions; existing `loss`, `frame_bce`, training gradients, selection and scheduler settings are preserved. Timing diagnostics match pitch/onset within 50 ms before measuring endings; censored endings are excluded. Running training processes pick up the changes only after restart/resume.

### Complete-recording comparison

Full evaluation is an explicit command. It defaults to every discovered V12.2-or-newer run with a matching primary checkpoint. Missing checkpoints are listed as unavailable. It snapshots all selected model weights before inference, checks frozen validation-file fingerprints, and uses all available complete validation recordings (currently 16), weighted averaging with **two seconds of overlap**, and quiet normalization off. Each checkpoint retains its own decoder policy.

| Action | Command |
| --- | --- |
| Compare all available models | `python -m piano_ml compare --data data/maestro --output-dir diagnostics/comparisons/all-models --device auto` |
| Compare selected checkpoints | `python -m piano_ml compare --data data/maestro --checkpoints checkpoints/piano-v13.1.pt checkpoints/piano-v12.10.pt --output-dir diagnostics/comparisons/selected --device auto` |
| Benchmark only V12.10 and update all-models | `python -m piano_ml compare --data data/maestro --checkpoints checkpoints/piano-v12.10.pt --device auto` |
| Short CPU smoke check | `python -m piano_ml compare --data data/maestro --checkpoints checkpoints/piano-v13.5.pt --output-dir diagnostics/comparisons/smoke --max-files 2 --smoke-seconds 4 --device cpu` |
| Evaluate with app-like overlap | `python -m piano_ml evaluate --data data/maestro --checkpoint checkpoints/piano-v13.5.pt --split validation --full-recordings --context-seconds 1 --overlap-blend weighted --output diagnostics/full-validation.json --device auto` |

Probability caches avoid repeated forwards during threshold searches and reruns. Cache keys include model/audio/MIDI fingerprints, source filenames, inference settings, relevant preprocessing code, device and Torch version; cache files are checked for corruption. Cached inference timings retain their originally measured values. Snapshots and caches consume disk space under the selected output directory.

**You do not need to rerun older models.** In **Full-recording benchmarks → Benchmark only a new model**, enter your checkpoint path and copy the command into the project terminal. `--checkpoints` selects exactly which models to evaluate; the website's model checkboxes control graph visibility only. Full comparisons now update **all-models** automatically. The command checks validation filenames, audio/MIDI fingerprints, overlap settings and calibration folds before reusing existing scores. No old checkpoint files, model calculations or threshold searches are needed. A completed selected checkpoint replaces its previous row; all other saved rows remain. An unsuccessful replacement retains the previous completed measurement and records the failed attempt separately. Progress is written separately until the completed report is published. Use an explicit custom `--output-dir` to create a separate report; `--extend-report` remains available for custom reports. Smoke checks stay separate. Superseded combined reports are retained with archived originals but omitted from the report selector.

Keep **All models** selected; the completed update appears within the usual five-second refresh. Reused rows are labelled **Reused saved result** and retain their source-report provenance in exports. Use the same command with the next checkpoint to carry all results forward automatically. Only one all-models update can run at a time; a second command reports that the comparison is busy. The website itself never starts GPU work. Reused runtimes remain their originally recorded measurements; they are not measured again. A mismatch requires a separate report or a deliberate fresh comparison on common inputs.

Calibration uses two alternating folds of filename-sorted validation recordings. Thresholds are tuned on one fold and scored on the other, then the roles reverse and held-out counts are pooled. Search candidates are `{0.3, 0.5, 0.7}` plus stored cutoffs, followed by `±0.05` refinement within supported bounds. Reports include stored-threshold and held-out calibrated scores, note/onset F1, precision/recall, timing/pedal metrics, inference time and `stitched_frame_bce`. The latter is calculated from blended probabilities clipped to `[1e-7, 1-1e-7]`, so it is distinct from logits-based training BCE.

Results are written as `comparison.json`, `summary.csv`, `comparison.png` and `report.md`. The website automatically discovers reports in `diagnostics/comparisons/<run>/comparison.json`. Its benchmark view is separate from training-window trends. Smoke or limited-recording reports are labelled **smoke** and cannot select production experiments. A validation benchmark is development evidence, not a final test result.

### Controlled positive-weight experiments

Use a finished full-recording benchmark to prepare fresh baseline/experiment commands. Preparation **does not execute training**. It fingerprints the current dataset, which can take time, and writes a manifest, `experiment-plan.json` and `commands.ps1.txt`.

| Step | Command |
| --- | --- |
| Prepare the controlled runs | `python -m piano_ml experiments --comparison diagnostics/comparisons/all-models/comparison.json --data data/maestro --output-dir checkpoints/controlled` |
| Compare the seed-42 best-note outputs | `python -m piano_ml compare --data data/maestro --checkpoints checkpoints/controlled/piano-v13.1-pw5-seed42.best-note.pt checkpoints/controlled/piano-v13.1-pw2-seed42.best-note.pt --output-dir diagnostics/comparisons/seed42 --device auto` |
| Assess the seed-42 gate | `python -m piano_ml assess-experiments --reports diagnostics/comparisons/seed42/comparison.json` |
| Assess all three seeds | `python -m piano_ml assess-experiments --reports diagnostics/comparisons/seed42/comparison.json diagnostics/comparisons/seed43/comparison.json diagnostics/comparisons/seed44/comparison.json` |

The comparison command above illustrates a V13.1 winner; use the actual filenames generated in `commands.ps1.txt`. Both runs use random initialization, the winning architecture/dimensions, seed 42, 100 epochs, physical batch 12, accumulation 1, four-second windows, 32 clips per recording, ordinary random sampling, equal pitch weights, fixed thresholds 0.5/0.5/0.5, LR 0.0003 and 15-epoch LR patience. The only intended difference is frame positive weight **5 versus 2**. Other supervised loss weights and architecture policies match. The `--dataset-manifest` training option checks inventory, WAV/MIDI contents and dataset metadata before starting; resume restores this guard automatically.

If seed 42 improves held-out note F1 by at least **0.01 absolute**, run both settings for seeds 43 and 44 using the prepared commands. Promote positive weight 2 only if the three-seed mean improvement remains at least 0.01; otherwise retain weight 5. Review recall, onset and duration tradeoffs. New experiment histories appear automatically on the website.

Finally, tune the chosen model on all validation recordings into a separate inference checkpoint, then evaluate the untouched test recordings once. Add `--context-seconds 1 --overlap-blend weighted` to both full-recording evaluation commands to preserve the benchmark's inference conditions. Full benchmarks, calibration searches and long training runs are always started explicitly.

## Fixed-threshold experiment

Use this optional V13 workflow to keep frame/onset/offset cutoffs fixed while learning recognition weights, then tune the final cutoffs on held-out validation recordings. Each command writes separate experiment files. The existing version commands above retain their behavior.

| Stage | Command |
| --- | --- |
| Start fixed training | `python -m piano_ml train --data data/maestro --architecture onsets-dual-stft-dual-gru-sustain --output checkpoints/piano-v13-fixed.pt --fixed-thresholds 0.5 0.5 0.5 --epochs 100 --lr 0.0003 --selection-metric avgf_loss --lr-patience 15 --windows-per-file 32 --batch-size 6 --accumulation-steps 2 --seed 42 --augment --device auto` |
| Resume fixed training | `python -m piano_ml train --data data/maestro --resume checkpoints/piano-v13-fixed.last.pt --output checkpoints/piano-v13-fixed.pt --epochs 50 --windows-per-file 32 --batch-size 6 --accumulation-steps 2 --device auto` |
| Learned-threshold control | `python -m piano_ml train --data data/maestro --architecture onsets-dual-stft-dual-gru-sustain --output checkpoints/piano-v13-threshold-control.pt --initial-thresholds 0.5 0.5 0.5 --reference-thresholds 0.5 0.5 0.5 --epochs 100 --lr 0.0003 --threshold-lr 0.003 --selection-metric avgf_loss --lr-patience 15 --windows-per-file 32 --batch-size 6 --accumulation-steps 2 --seed 42 --augment --device auto` |
| Tune after training | `python -m piano_ml evaluate --data data/maestro --checkpoint checkpoints/piano-v13-fixed.pt --split validation --full-recordings --tune-thresholds --calibrate-output checkpoints/piano-v13-fixed-tuned.pt --output diagnostics/piano-v13-fixed-tuning.json --device auto` |
| Final test evaluation | `python -m piano_ml evaluate --data data/maestro --checkpoint checkpoints/piano-v13-fixed-tuned.pt --split test --full-recordings --selection-metric note_f1 --output diagnostics/piano-v13-fixed-test.json --device auto` |

`--fixed-thresholds FRAME ONSET OFFSET` accepts three finite values strictly between **0.05 and 0.95**, initializes them and disables their optimization. Their weighted threshold-loss contribution and reported threshold LR are zero; the optimizer contains only recognition parameters. The values remain in checkpoint tensors for existing app/inference loading. Resume restores the fixed values automatically.

The fixed run reports `train_frame_bce`, `validation.frame_bce`, and decoded onset/note scores at its fixed values. The control uses the same seed and explicit initial thresholds, while `--reference-thresholds` also reports fixed-cutoff scores under **`validation.reference`**, from the same model predictions. Reference reporting adds no model forward passes, although the extra decoding adds CPU work. It does not change the main checkpoint metric or LR schedule. Compare frame BCE and the reference note metrics across runs; checkpoint selection still uses minimum F1–F5 AvgF, now at constant cutoffs in the fixed run.

`--initial-thresholds` initializes **learnable** cutoffs for fresh or compatible `--init-from` experiments and cannot be used on resume. It is mutually exclusive with explicit fixed values. `--reference-thresholds` is optional and is restored on resume; fixed runs default to their fixed values. All three flags use frame/onset/offset order. The 0.5 triplet is a controlled baseline, not a claim that these are optimal decoding cutoffs.

**Resume behavior:** the same fixed mode restores optimizer, scheduler, epoch and comparison state. Changing fixed values or switching between explicit fixed and learned modes requires **`--reset-optimizer`**; use a separate output for that changed experiment. A fresh explicit-threshold experiment rejects existing output/latest files to avoid replacing a trained run. Legacy `--freeze-thresholds` continues to freeze current/saved values, including random 0.35–0.65 values on fresh runs; its legacy mode-switch reset behavior remains. The new fixed flag conflicts with `--learn-thresholds`, `--thresholds-only` and training-time validation calibration.

**Post-training tuning:** `--tune-thresholds` searches independent global frame/onset/offset values and chooses **decoded onset-plus-offset note F1**. Correct pitch/start and an ending within `max(50 ms, 20% of reference duration)` are required, so duration quality participates. The default axes use `0.15,0.25,...,0.85` plus each saved cutoff: up to 729 triples. Use evaluation `--calibration-values` with any comma-separated decimal candidates for a focused or finer search. The report includes the original baseline, chosen values, candidate grid, validation filenames and decoder/timing settings. Best means best among the tested candidates.

This tuning mode requires the official validation split and a separate `--calibrate-output`; test-set tuning and path collisions among checkpoint/JSON/CSV outputs are rejected. Candidate searches reuse predictions and cached decoding decisions, and skip unnecessary AvgF calculations. CPU decoding cost grows with the grid. Complete-recording evaluation uses the existing crop stitching with 0.5 seconds of context per side; changing app overlap/blending can change the best cutoffs. Window evaluation remains available and retains clip-boundary handling.

The tuned checkpoint is an **inference-calibrated artifact** with selected threshold tensors and validation provenance. It loads in the app and final test evaluation. Training optimizer/scheduler/comparison state is removed; `--resume` rejects it. Resume training from the original `.last.pt`, or use compatible `--init-from` for a separate new experiment. The final test command performs no threshold search. No long experiment or real-data calibration is launched by this feature change.

**Verification:** 286 CPU checks passed, including 20 new fixed-training/tuning checks and 266 older/shared regressions. See [the verification report](diagnostics/fixed-threshold-verification.json). The commands above were parsed without launching a long run.

### Model settings

- **V13.4:** dual FFT encoders (2048/8192) and fusion feed three residual CNN stacks and four independent two-layer BiGRUs. The middle CNN runs once and feeds the same tensor to separate pedal and offset GRUs. Frame/velocity and onset each retain their own CNN/GRU path. Each output CNN reads only its normalized GRU output; internal CNN residual additions remain. Defaults are feature width **512**, GRU hidden size **192 per direction** and **head width 288**, for **19,955,270 total parameters** or **19,955,267 trainable parameters** with fixed thresholds. Four output CNNs use `384→288`; timing remains 20 ms / 201 frames. `--gru-layers` applies to four independent GRUs; `--residual-blocks` applies to three independent CNN stacks. FFT/backend/head controls remain; FAN-specific options are rejected.
- **V13.3:** dual FFT encoders (2048/8192) and shared fusion feed three independent residual-CNN / two-layer BiGRU paths. Output CNNs receive only normalized GRU features: there are no raw-CNN bypass concatenations around the GRUs, while additions inside residual CNN blocks remain. Frame/velocity use the frame path, offset/pedal share duration context through separate CNNs, and onset uses its own path. Defaults are feature width **512**, hidden size **224 per direction** and **head width 288**, giving **19,952,582 total parameters** or **19,952,579 trainable parameters** with fixed thresholds. The four output CNNs use `448→288`; timing stays 20 ms / 201 frames. Existing short/long FFT, width/depth and backend options remain; FAN-specific options are rejected.
- **V13.2:** one fixed **4096-sample FFT** feeds a `2049→512` linear encoder and a shared `512→512` projection. V13.1's three independent residual-CNN / two-layer BiGRU paths, 896-feature bypass concatenations and four output CNNs retain their widths. Defaults are feature width **512**, hidden size **192 per direction** and **head width 256**, for **18,051,942 total parameters**, or **18,051,939 trainable parameters** with fixed thresholds. The FFT covers **256 ms**; prediction hop stays **20 ms**, with 201 frames per four-second window. `--short-fft`, `--long-fft` and FAN-specific options are rejected; the checkpoint records fixed `fft_size=4096`.
- **V13.1:** dual FFT linear encoders and shared fusion feed three independent residual-CNN / two-layer BiGRU paths. Frame/velocity use the frame path; offset and pedal share the duration path with independent output CNNs; onset uses its own path. Each concatenation combines normalized GRU 384 with its own raw CNN 512, giving 896 features. Defaults are feature width **512**, hidden size **192 per direction** and **head width 256**, for **19,888,998 total parameters**, or **19,888,995 trainable parameters** with the documented fixed thresholds. `--gru-layers` and `--residual-blocks` apply to all three independently parameterized paths; `--head-width` controls the four output CNNs. FAN-specific options are rejected.
- **V13:** dual FFT linear encoders and a shared fusion feed two independent residual-CNN / BiGRU paths. Each output path concatenates normalized GRU features with its own raw residual-CNN bypass. The left CNN feeds frame/velocity heads; independent onset/offset/pedal CNNs read only the right context. Defaults are feature width **576**, GRU hidden size **256 per direction**, two GRU layers, and **head width 256**, for **19,958,182 parameters**. `--head-width` controls all four output CNNs and is available for V13, V13.1, V13.2, V13.3 and V13.4. `--gru-layers` and `--residual-blocks` control the depth of both independent paths. FAN-specific flags are rejected.
- **V12.9:** only the long FFT remains. Its `4097→680` linear encoder feeds a `680→680` shared projection, then V12.7’s two residual paths, BiGRU and direct linear heads. Widths stay 680/340; removing the short branch reduces the parameter count to **18,896,878**. Fixed 20 ms hop, 201 frames per four-second window, and default release persistence of three frames. `--short-fft` and FAN-specific options are rejected; `--long-fft` remains available.
- **V12.8:** same structure and parameter count as V12.7, with a fixed 10 ms grid and 401 frames per four-second window. Peak separation, release persistence, support neighborhoods, median filtering and release-loss dilation retain their physical durations. The checkpoint saves its hop; loading an older model keeps its original grid. V12.8 initializes only from V12.8 checkpoints.
- **V12.7:** per-frame FFT linear projections and fusion feed independent residual CNNs. The left path uses two BiGRU layers with direct frame/velocity linears; the right CNN output connects directly to the event concatenation. Normalized GRU 680 plus raw right-CNN 680 gives 1360 features for direct onset, offset and three pedal linears. **20,058,318 parameters**, feature width 680 and GRU hidden size 340 per direction. FAN, its projected skip and output CNNs are absent. Event input width is `2 × hidden_size + feature_width`; `--event-width`, `--event-fan-layers` and `--fan-window` are rejected for V12.7. `--residual-blocks` controls the left pre-GRU stack; the right path has one block.
- **V12.6:** per-frame FFT linear projections and fusion feed independent residual CNNs. The left path uses two BiGRU layers and direct frame/velocity linear heads; the right uses FAN with a projected residual. Concatenating normalized GRU 672 with residual-FAN 336 gives 1008 features for direct onset, offset and three pedal linear heads. **20,057,206 parameters**, feature width 672, GRU hidden size 336 per direction and event width 336. The post-GRU frame CNN and three event CNNs are removed. `--event-width` controls FAN and its skip; `--residual-blocks` controls the left pre-GRU stack, while the right has one block.
- **V12.5:** separate per-frame FFT linear projections and fusion → independent residual CNNs → left BiGRU or right FAN with a projected residual connection. Normalized GRU features concatenate with the sum of FAN output and the projected right-CNN skip, producing 912 event features. **20,243,718 parameters**, feature width 608, two GRU layers with 304 units per direction and event width 304. The frame path remains a plain temporal CNN; the three event CNNs remain independent. `--residual-blocks` controls the left residual stack; the right path has one block.
- **V12.4:** dual FFT/CNNs and fusion → independent residual CNNs → left BiGRU or right FAN. GRU features feed a plain frame/velocity CNN; concatenated GRU and FAN outputs feed three independent event CNNs. **19,909,894 parameters**, feature width 576, two GRU layers with 288 units per direction and event width 288. `--residual-blocks` controls the left residual CNN count before the GRU; the right path has one residual block.
- **V12.3:** V12.2's connections and layer counts, widened to feature width 576, two GRU layers with 336 units per direction and event width 288. **19,907,878 parameters**. Note-event targets use 40 ms half-width triangles; the saved `triangular_peaks_v1` decoder refines timing and consolidates shallow duplicate peaks.
- **V12.2:** dual FFT/CNNs → parallel BiGRU and residual CNN; frames/velocity use GRU features only, while concatenated GRU/CNN features feed FANs and three independent event CNNs. **9,988,582 parameters**, feature width 384, two GRU layers with 224 units per direction, event width 192 and two FAN layers. One parallel residual block and three event CNNs are fixed; `--residual-blocks` controls the frame residual path.
- **V12.1:** two full STFT/CNN branches → parallel two-layer BiGRU and residual CNN → concatenate/fuse → frame residual CNN or event FANs → temporal CNN. **9,976,422 parameters** with feature width 384, GRU hidden size 256 per direction, event width 256 and two FAN layers. The parallel residual CNN and event CNN each have one block; `--residual-blocks` controls the later frame CNN.
- **V12:** short 2048-sample and long 8192-sample STFT → CNN branches; **9,991,654 parameters**. Feature width 384, two GRU layers with 256 units per direction. One residual CNN predicts frames/velocity; two FAN layers of width 768 predict onset/offset/pedal from GRU features plus the direct short-CNN connection. Use `--short-fft`, `--long-fft`, `--event-width`, `--event-fan-layers` and `--residual-blocks` for fresh experiments. V11 sustain targets and F1–F5 AvgF remain in use.
- **V11.1:** short 2048-sample STFT → CNN plus long 8192-sample STFT → CNN; **9,929,470 parameters**. Feature width 384, four GRU layers with 224 units per direction, then one residual CNN. Retains V11's separate three-output pedal branch, sustain targets and F1–F5 AvgF objective. Use `--short-fft` and `--long-fft` for fresh experiments.
- **V11:** short 2048-sample STFT → CNN plus raw 8192-sample FAN → CNN; 10,256,830 parameters. Feature width 384, four GRU layers with 224 units per direction, then one residual CNN. A separate pedal branch predicts activity, onset and offset. Use `--fan-window` and `--short-fft` for fresh experiments.
- **V10.1:** short 2048-sample STFT → CNN, plus CQT → harmonic stack → CNN; 3,054,988 parameters. Feature width is 200, GRU hidden size is 128 per direction, with two GRU layers and three residual CNN blocks. Use --short-fft to change the short window for a fresh run. The long FFT branch has been replaced by CQT.
- **V10:** harmonic CQT → CNN plus long FFT → CNN; unchanged 3,035,788 parameters. Its explicit start/resume commands remain above, and --long-fft still applies.
- **V9:** short FFT, long FFT and raw FAN branches; unchanged 10,168,060 parameters.
- **V8.1:** two FFT branches, FAN fusion and temporal Fourier mixing; unchanged 10,012,924 parameters. V8 checkpoints remain compatible and continue as V8.1.
- **Earlier versions:** the table retains their architecture choices and versioned outputs. The current trainer applies its ordinary random sampling and equal pitch weights; historical experiment settings remain documented in docs/model-versions.md.

V13.4 uses `piano-v13.4.pt`, `piano-v13.4.last.pt` and `piano-v13.4.history.jsonl`, with `model_version=13.4`, checkpoint `format_version=29`, `sample_rate=16000` and `hop_length=320`. V13.3 uses `piano-v13.3.pt`, `piano-v13.3.last.pt` and `piano-v13.3.history.jsonl`, with `model_version=13.3`, checkpoint `format_version=28`, `sample_rate=16000` and `hop_length=320`. V13.2 uses `piano-v13.2.pt`, `piano-v13.2.last.pt` and `piano-v13.2.history.jsonl`, with `model_version=13.2`, checkpoint `format_version=27`, fixed `fft_size=4096`, `sample_rate=16000` and `hop_length=320`. V13.1 uses `piano-v13.1.pt`, `piano-v13.1.last.pt` and `piano-v13.1.history.jsonl`, with `model_version=13.1`, checkpoint `format_version=26`, `sample_rate=16000` and `hop_length=320`. V13 uses `piano-v13.pt`, `piano-v13.last.pt` and `piano-v13.history.jsonl`, with `model_version=13`, checkpoint `format_version=25`, `sample_rate=16000` and `hop_length=320`. V12.9 uses `piano-v12.9.pt`, `piano-v12.9.last.pt` and `piano-v12.9.history.jsonl`, with `model_version=12.9`, checkpoint `format_version=24`, `sample_rate=16000` and `hop_length=320`. V12.8 uses `piano-v12.8.pt`, `piano-v12.8.last.pt` and `piano-v12.8.history.jsonl`, with `model_version=12.8`, checkpoint `format_version=23`, `sample_rate=16000` and `hop_length=160`. V12.7 uses `piano-v12.7.pt`, `piano-v12.7.last.pt` and `piano-v12.7.history.jsonl`, with `model_version=12.7` and checkpoint `format_version=22`. V12.6 uses `piano-v12.6.pt`, `piano-v12.6.last.pt` and `piano-v12.6.history.jsonl`, with `model_version=12.6` and checkpoint `format_version=21`. V12.5 uses `piano-v12.5.pt`, `piano-v12.5.last.pt` and `piano-v12.5.history.jsonl`, with `model_version=12.5` and checkpoint `format_version=20`. V12.4 uses `piano-v12.4.pt`, `piano-v12.4.last.pt` and `piano-v12.4.history.jsonl`, with `model_version=12.4` and checkpoint `format_version=19`. V12.3 uses `piano-v12.3.pt`, `piano-v12.3.last.pt` and `piano-v12.3.history.jsonl`, with `model_version=12.3` and checkpoint `format_version=18`. V12.2 uses `piano-v12.2.pt`, `piano-v12.2.last.pt` and `piano-v12.2.history.jsonl`, with `model_version=12.2` and checkpoint `format_version=17`. V12.1 uses `piano-v12.1.pt`, `piano-v12.1.last.pt` and `piano-v12.1.history.jsonl`, with `model_version=12.1` and checkpoint `format_version=16`. V12 uses `piano-v12.pt`, `piano-v12.last.pt` and `piano-v12.history.jsonl`, with `model_version=12` and checkpoint `format_version=15`. V11.1 uses `piano-v11.1.pt`, `piano-v11.1.last.pt` and `piano-v11.1.history.jsonl`, with `model_version=11.1` and checkpoint `format_version=14`. V11 uses `piano-v11.pt`, `piano-v11.last.pt` and `piano-v11.history.jsonl`, with `model_version=11` and checkpoint `format_version=13`. V10.1 uses separate files named piano-v10.1.pt, piano-v10.1.last.pt and piano-v10.1.history.jsonl. Its model_version is 10.1 and checkpoint format_version is 12. V10 retains model_version 10 / format_version 11; V9 retains 9 / 10; V8.1 retains 8.1 / 9.

### Resume, initialization and training length

Use the latest completed .last.pt checkpoint. --epochs 50 requests **50 additional epochs**. Resume restores the checkpoint's architecture, weights, learned thresholds, optimizer, scheduler, epoch and random state. **Early stopping is disabled for every version.** Older --patience options remain accepted and ignored.

V13.4, V13.3, V13.2, V13.1, V13, V12.9, V12.8, V12.7, V12.6, V12.5, V12.4, V12.3, V12.2, V12.1, V12, V11.1, V11 and V10.1 start with random recognizer weights and three random global thresholds in 0.35–0.65. A random seed is printed and saved; add --seed 42 for repeatable initialization. Each needs fresh training or a compatible checkpoint from the same version via --init-from. Explicit `--fixed-thresholds` overrides the random threshold initialization; the V13.4 command uses fixed 0.5 values. V13.4 initializes only from compatible V13.4 checkpoints because pedal and offset now have separate recurrent paths and the GRU widths differ. V13.3 initializes only from compatible V13.3 checkpoints because its output CNNs no longer receive CNN bypass features and its recurrent/head widths differ. V13.2 initializes only from compatible V13.2 checkpoints because its single-FFT frontend differs. V13.1 initializes only from compatible V13.1 checkpoints because it has three recurrent paths and different widths. V13 initialization is restricted to compatible V13 checkpoints because both recurrent paths and output CNNs are new. V12.9 initialization is restricted to compatible V12.9 checkpoints; earlier checkpoints resume their own architectures. V12.6 and earlier checkpoints cannot initialize V12.7 because FAN/skip modules are removed and feature/head widths differ. V12.5 and earlier checkpoints cannot initialize V12.6 because its direct output heads and widths differ. V12.4 and earlier checkpoints cannot initialize V12.5 because its FFT projections, residual FAN connection and dimensions differ. Earlier architectures cannot initialize V12 because its recurrent and output branches differ. V11 weights cannot initialize V11.1 because the frontend differs. Earlier architectures cannot initialize V11 because its structure and note-duration targets differ. V10, V9 and V8.1 weights cannot initialize V10.1. Other versions retain their own initialization rules.

With **131 active training recordings** and `--windows-per-file 32`, an epoch contains **4,192 four-second training windows** and **256 fixed validation windows**. At batch 12 with accumulation 1, this gives **350 microbatches / 350 optimizer updates**; at batch 4, it gives 1,048 microbatches. This is about 38% more training windows than the earlier 95-recording / 3,040-window dataset. Training uses ordinary random windows with the augmentation settings from its command; validation uses deterministic ordinary windows.

#### Is the window count enough?

The window count is the sampling budget for **one epoch**. The earlier 3,040 windows came from `95 recordings × 32`; the current count is `131 × 32 = 4,192`. Windows are sampled at random positions when loaded, so they can overlap and later epochs see different positions. Four-second context length and windows per recording are separate settings.

| Setting | Before addition | After addition |
| --- | ---: | ---: |
| Training recordings | 95 | 131 |
| Available training audio | 7.47 hours | 10.58 hours |
| Windows at 32 per recording | 3,040 | 4,192 |
| Sampled audio per epoch, including overlaps | 3.38 hours | 4.66 hours |
| Optimizer updates at effective batch 12 | 254 | 350 |

**Start with 32 windows per recording.** The count alone cannot establish sufficient training: follow validation AvgF loss, onset-plus-offset note scores and per-pitch errors. Wider coverage across recordings and successive epochs matters. The current 10.58 hours is still a small subset of MAESTRO’s 159.2-hour official training split.

Trying `--windows-per-file 64` gives 8,384 windows and 699 optimizer updates at 12×1, with roughly twice the training work per epoch. It does not add new recordings or guarantee better recognition. The current trainer also increases validation windows from 256 to 512 and resets the best-score comparison because validation sampling changes. Keep 32 for now and compare changes using consistent validation settings.

Restart or resume training to include newly downloaded recordings; a running process retains its startup file list. Omit `--max-files` to use the entire active dataset. No training hyperparameters were changed by this download.

All 88 keys have pitch weight 1 by default; bass, middle and treble sampling default to 0. Positive-note/event weights still distinguish active and inactive targets equally across pitches. Optional pitch-focus flags remain available for explicit experiments. Checkpoints from older trainers clear saved pitch emphasis when migrated; new checkpoints record training_config.pitch_emphasis_version=2 and restore their recorded settings.

Keep the same --seconds and --windows-per-file to preserve the validation comparison. Ctrl+C discards an incomplete epoch and leaves the latest completed checkpoint available. Supply --lr or --threshold-lr to override a restored learning rate. --reset-optimizer starts fresh optimizer/scheduler state.

**Learning-rate reduction:** fresh V13.4, V13.3, V13.2, V13.1, V13, V12.9, V12.8, V12.7, V12.6, V12.5, V12.4, V12.3, V12.2, V12.1, V12 and V11.1 use `--lr-patience 15`: after one baseline epoch, 15 consecutive epochs without an improvement halve the active optimizer-group rates, down to `1e-6` (only the recognizer group in fixed-threshold mode). An improvement resets the counter. New schedulers use the same absolute `1e-6` improvement tolerance as best-checkpoint saving. PyTorch's internal patience is one smaller because it reduces when the bad-epoch count exceeds that value. Earlier fresh architectures default to three consecutive failures unless the command specifies a value; the preserved command rows specify six where shown.

On resume, omitting `--lr-patience` restores the saved scheduler exactly, including older relative improvement rules. Supplying it applies the new consecutive-epoch rule **after** loading state, preserving the accumulated non-improvement counter. Changing patience alone does not raise an already reduced learning rate; use `--lr` and optionally `--threshold-lr` to do that. The console prints the active rule; checkpoints record `training_config.lr_patience`, its semantics, improvement tolerance and threshold mode.

The V8-to-V8.1 continuation row preserves the earlier command, writes under the V8.1 filenames, and evaluates the starting model with validation AvgF loss before comparing improvements. A change of selection criterion resets its comparison state; previous decoded scores are not compared numerically to a loss.

### Saved files and training length

| File | Use |
| --- | --- |
| `checkpoints/piano-v13.4.pt` | Best V13.4 validation F1–F5 AvgF loss at the training thresholds. |
| `checkpoints/piano-v13.4.last.pt` | Latest V13.4 epoch; resume with saved thresholds, optimizer and policy. |
| `checkpoints/piano-v13.4.history.jsonl` | V13.4 component losses, comparable frame BCE, note scores and timing. |
| `checkpoints/piano-v13.4-tuned.pt` | Separate inference-calibrated V13.4 checkpoint; use in the app after validation tuning. |
| `checkpoints/piano-v13.3.pt` | Best V13.3 validation F1–F5 AvgF loss at the training thresholds. |
| `checkpoints/piano-v13.3.last.pt` | Latest V13.3 epoch; resume with saved thresholds, optimizer and policy. |
| `checkpoints/piano-v13.3.history.jsonl` | V13.3 component losses, comparable frame BCE, note scores and timing. |
| `checkpoints/piano-v13.3-tuned.pt` | Separate inference-calibrated V13.3 checkpoint; use in the app after validation tuning. |
| `checkpoints/piano-v13.2.pt` | Best V13.2 validation F1–F5 AvgF loss at the training thresholds. |
| `checkpoints/piano-v13.2.last.pt` | Latest V13.2 epoch; resume with saved thresholds, optimizer and policy. |
| `checkpoints/piano-v13.2.history.jsonl` | V13.2 component losses, comparable frame BCE, note scores and timing. |
| `checkpoints/piano-v13.2-tuned.pt` | Separate inference-calibrated V13.2 checkpoint; use in the app after validation tuning. |
| `checkpoints/piano-v13.1.pt` | Best V13.1 validation F1–F5 AvgF loss at the training thresholds. |
| `checkpoints/piano-v13.1.last.pt` | Latest V13.1 epoch; resume with saved fixed thresholds, optimizer and policy. |
| `checkpoints/piano-v13.1.history.jsonl` | V13.1 component losses, comparable frame BCE, note scores and timing. |
| `checkpoints/piano-v13.1-tuned.pt` | Separate inference-calibrated V13.1 checkpoint; use in the app after validation tuning. |
| `checkpoints/piano-v13.pt` | Best V13 validation F1–F5 AvgF loss; use this checkpoint in the app. |
| `checkpoints/piano-v13.last.pt` | Latest V13 epoch; resume with its saved optimizer, thresholds and policy. |
| `checkpoints/piano-v13.history.jsonl` | V13 component losses, scores, thresholds, optimizer-step counts and timing. |
| `checkpoints/piano-v12.7.pt` | Best V12.7 validation AvgF loss; use this checkpoint in the app. |
| `checkpoints/piano-v12.7.last.pt` | Latest V12.7 epoch; resume with its saved optimizer, thresholds and policy. |
| `checkpoints/piano-v12.7.history.jsonl` | V12.7 losses, scores, thresholds, optimizer-step counts and timing. |
| `checkpoints/piano-v12.6.pt` | Best V12.6 validation AvgF loss; use this checkpoint in the app. |
| `checkpoints/piano-v12.6.last.pt` | Latest V12.6 epoch; resume with its saved optimizer, thresholds and policy. |
| `checkpoints/piano-v12.6.history.jsonl` | V12.6 losses, scores, thresholds, optimizer-step counts and timing. |
| `checkpoints/piano-v12.5.pt` | Best V12.5 validation AvgF loss; use this checkpoint in the app. |
| `checkpoints/piano-v12.5.last.pt` | Latest V12.5 epoch; resume with its saved optimizer, thresholds and policy. |
| `checkpoints/piano-v12.5.history.jsonl` | V12.5 losses, scores, thresholds, optimizer-step counts and timing. |
| `checkpoints/piano-v12.4.pt` | Best V12.4 validation AvgF loss; use this checkpoint in the app. |
| `checkpoints/piano-v12.4.last.pt` | Latest V12.4 epoch; resume with its saved optimizer, thresholds and policy. |
| `checkpoints/piano-v12.4.history.jsonl` | V12.4 losses, scores, thresholds, optimizer-step counts and timing. |
| `checkpoints/piano-v12.3.pt` | Best V12.3 validation AvgF loss; use this checkpoint in the app. |
| `checkpoints/piano-v12.3.last.pt` | Latest V12.3 epoch with accumulation/policy metadata; resume this file. |
| `checkpoints/piano-v12.3.history.jsonl` | V12.3 losses, thresholds, optimizer-step counts and timing. |
| `checkpoints/piano-v12.2.pt` | Best V12.2 validation AvgF loss using F1–F5; select it in the app after training. |
| `checkpoints/piano-v12.2.last.pt` | Latest completed V12.2 epoch; resume from this file. |
| `checkpoints/piano-v12.2.history.jsonl` | V12.2 losses, scores, thresholds and timing. |
| `checkpoints/piano-v12.1.pt` | Best V12.1 validation AvgF loss using F1–F5; select it in the app after training. |
| `checkpoints/piano-v12.1.last.pt` | Latest completed V12.1 epoch; resume from this file. |
| `checkpoints/piano-v12.1.history.jsonl` | V12.1 losses, scores, thresholds and timing. |
| `checkpoints/piano-v12.pt` | Best V12 validation AvgF loss using F1–F5; select it in the app after training. |
| `checkpoints/piano-v12.last.pt` | Latest completed V12 epoch; resume from this file. |
| `checkpoints/piano-v12.history.jsonl` | V12 losses, scores, thresholds and timing. |
| `checkpoints/piano-v11.1.pt` | Best V11.1 validation AvgF loss using F1–F5; select it in the app after training. |
| `checkpoints/piano-v11.1.last.pt` | Latest completed V11.1 epoch; resume from this file. |
| `checkpoints/piano-v11.1.history.jsonl` | V11.1 losses, scores, thresholds and timing. |
| `checkpoints/piano-v11.pt` | Best V11 validation AvgF loss using F1–F5; select it in the app after training. |
| `checkpoints/piano-v11.last.pt` | Latest completed V11 epoch; resume from this file. |
| `checkpoints/piano-v11.history.jsonl` | V11 losses, scores, thresholds and timing. |
| `checkpoints/piano-v10.1.pt` | Best V10.1 validation AvgF loss; select it in the app after training. |
| `checkpoints/piano-v10.1.last.pt` | Latest completed V10.1 epoch; resume from this file. |
| `checkpoints/piano-v10.1.history.jsonl` | V10.1 losses, scores, thresholds and timing. |
| `checkpoints/piano-v10.pt` | Best validation AvgF loss; select V10 in the app after training. |
| `checkpoints/piano-v10.last.pt` | Latest completed V10 epoch; resume from this file. |
| `checkpoints/piano-v10.history.jsonl` | V10 losses, scores, thresholds, learning rates and timing. |
| `checkpoints/piano-v9.pt` | Best validation AvgF loss; select V9 in the app after training. |
| `checkpoints/piano-v9.last.pt` | Latest completed V9 epoch; resume from this file. |
| `checkpoints/piano-v9.history.jsonl` | V9 losses, scores, thresholds, learning rates and timing. |
| `checkpoints/piano-v8.1.pt` | Best validation score; select this model in the app. |
| `checkpoints/piano-v8.1.last.pt` | Latest completed epoch; resume training from this file. |
| `checkpoints/piano-v8.1.history.jsonl` | Per-epoch scores, thresholds, learning rates and timing. |

For V13.4, V13.3, V13.2, V13.1, V13, V12.9, V12.8, V12.7, V12.6, V12.5, V12.4, V12.3, V12.2, V12.1, V12, V11.1, V11, V10.1, V10, V9 and V8.1, **`avgf_loss`** controls best-model selection and learning rate scheduling. **Lower is better**: replace best when `val_avgf_loss < best_loss - 1e-6`. The scheduler runs in minimum mode. `best_score` stores the minimum loss, and `selection_mode="min"` records its direction. Training runs all requested epochs even when validation stops improving. The `stale_epochs` count remains a diagnostic; learning rate reduction uses `--lr-patience`.

Validation AvgF loss uses the same smooth threshold objective as training: **mean(F1,F2,F3,F4,F5) for V11/V11.1/V12/V12.1/V12.2/V12.3/V12.4/V12.5/V12.6/V12.7**, and mean(F0,F1,F2,F3) for V8.1–V10.1, with equal key weights, inactive-key false-activity penalties and threshold-prior regularization. Soft decisions are `sigmoid((probability - threshold) / temperature)`. Counts from frame, onset and offset targets are summed across **all validation frames before computing the loss**, so a smaller final batch or different batch size does not alter weighting. This reuses the existing validation predictions and adds no model forward passes.

The console prints `val_avgf_loss`; checkpoints/history save it as `validation.avgf_loss`, alongside `avgf_data_loss` and `avgf_prior_loss`. Training `threshold_loss` remains the raw per-batch threshold objective. Decoded pitch F12345 for V11/V11.1/V12/V12.1/V12.2/V12.3/V12.4/V12.5/V12.6/V12.7, F0123 for earlier versions, note F1 and onset F1 remain recognition diagnostics. Smooth-loss improvements do not guarantee higher decoded note scores. Use `--selection-metric note_macro_f0123` for an explicit comparison using the previous selection method.

Changing the validation files, window settings or selection metric starts a new comparison. Adding training recordings alone preserves comparison with the previous best.

### Comparing training and validation loss

Compare **`train_frame_bce` with `val_frame_bce`**. Both use unweighted binary cross-entropy over frame/key elements, with no positive-note or pitch-range weights. Each epoch averages over all elements, so a smaller final batch contributes proportionally.

Example output (illustrative numbers):

```text
epoch=101 train_total_loss=0.4875 train_frame_bce=0.0912 val_frame_bce=0.0798 ...
  train_loss_components: frame=0.1800 onset=0.0550 offset=0.0400 release=0.0110 velocity=0.0030 pedal=0.0017 threshold=0.1968
```

| Field | Meaning |
| --- | --- |
| `train_total_loss` | Console name for the complete optimization objective; saved as the existing `train_loss` history field. |
| `train_frame_bce` | Unweighted frame loss on the training predictions already computed during optimization. |
| `val_frame_bce` | Unweighted frame loss on validation; saved as `validation.frame_bce`. |
| `train_loss_components` | Seven contributions after applying their weights, averaged per batch. Their sum equals `train_loss`, within floating-point rounding. |
| `threshold_loss` | Existing raw threshold objective before applying `threshold_loss_weight`; the component report includes that multiplier. It is zero when threshold learning is disabled. |
| `validation.loss` | Existing unweighted frame loss averaged equally over batches, retained for compatibility. It can differ from `frame_bce` when batch sizes differ. |

Completed-epoch best/latest checkpoints also save `training_metrics` with `total_loss`, `frame_bce` and `loss_components`. Frame-only models report zero for unsupported components. New fields appear after restarting/resuming with this trainer; existing history lines remain unchanged, and older checkpoints can still resume.

Training still uses augmentation, dropout and ordinary random sampling; validation uses evaluation mode and deterministic ordinary windows. These conditions can create a gap even with the same frame-loss formula. Reporting reuses existing predictions and adds no model forward passes. Validation **AvgF loss** selects the primary checkpoint for V8.1 and later models; use decoded pitch scores and note scores to assess recognition quality.

## Desktop app and playback

Open **Piano Notes Studio**: double-click `studio\Piano Notes Studio.exe` or its Desktop / Start menu shortcut (build it once with `powershell -ExecutionPolicy Bypass -File studio\launcher\build.ps1 -Shortcuts`). A file can be opened directly: `"studio\Piano Notes Studio.exe" recording.wav`. The left rail switches between **Studio** (transcription and sheet music) and the [training dashboard](#live-training-comparison) pages. Details are in `studio/README.md`.

1. Drop a 16-bit PCM WAV (or a saved result JSON) on the window, or use **Open**. The newest checkpoint is chosen automatically; change it on the home screen or in **Analysis settings** (sliders icon), which also holds thresholds, overlap (0–4 s, **Weighted average** by default), quiet-section normalization, velocity correction and the device (**Auto**, **CPU**, **CUDA**).
2. Select **Transcribe**. **Compare** runs the pretrained ByteDance note-and-pedal model on the same recording; the result switch in the top bar chooses which transcription is shown.
3. **Sheet** shows the engraved grand staff with a playback cursor; the **Sheet** panel on the right holds tempo, meter, first bar line, key, rhythm grid, hand split, Beat This!, PM2S and beat refit (see [Staff score](#staff-score-and-sheet-music)). **Piano roll**, **Notes** and **Chords** show the detected events; click anything to seek.
4. The transport bar plays the **Detected notes** (rendered with the piano sound) or the **Recording**, keeping the position when you switch. Volume and a 0 to +24 dB boost apply while playing. Space plays/pauses, ←/→ seek.
5. **Export** saves MusicXML, MIDI (as written, with pedal), PDF pages, the result JSON or the notes audio (WAV), or opens the score in MuseScore.

Staff notation is quantized to the chosen tempo and meter; playback follows the detected event times. The playback cursor follows the sound inside the score and scrolls the sheet automatically; click a note to seek there. Result playback works without the original recording.

### Staff score and sheet music

The **Sheet** tab of Piano Notes Studio turns the selected result into a readable grand-staff score. The score always starts at the first note: silent bars before it are skipped, and a first note that is not on a downbeat opens a short pickup measure (numbered 0, `implicit` in MusicXML). Score actions are in **Export**:

- **PDF** saves all pages with the classic engraver (title, 4 systems per page).
- **Export MusicXML…** saves the score as `.musicxml`.
- **Open in MuseScore** writes the score to a temporary `.musicxml` and opens it in MuseScore Studio (found in `Program Files\MuseScore 4`, on `PATH`, or via the `PIANO_MUSESCORE` environment variable).

1. When a result opens, the app suggests a **tempo**, **time signature**, **key** and **first downbeat**, then renders the score. **Auto-detect tempo, meter & key** runs it again.
   - *Tempo and beats:* a local onset-autocorrelation tempogram (8 s windows, so drift does not cancel out; steady 8ths/16ths/triplets reinforce the beat) picks a beat that is a whole number of the fastest regular pulse, and a dynamic-programming beat tracker places every beat along the local tempo. The line shows the median BPM and, when it moves, the 10th–90th percentile range.
   - *Time signature and downbeat:* off-beat notes vote for duple or triple subdivision (simple vs compound meter); each beat gets an accent from loudness, bass, note length and harmonic change; the clearest 2-, 3- or 4-beat pattern gives the meter and bar lines. A 6-eighth bar is checked separately for 6/8 (accents on eighths 1 and 4) vs 3/4 (eighths 1, 3 and 5).
   - *Key:* pitch classes weighted by pedal-held length, bass, opening and ending, correlated with corpus key profiles (Temperley/Kostka-Payne, mixed with Krumhansl–Kessler). The percentage is a calibrated probability among the 24 keys; the next two keys are listed with theirs.
   - **Follow tempo changes** (on by default) quantizes to the tracked beats instead of one fixed BPM, so rubato does not push notes off the grid; MusicXML export then carries a playback tempo per bar. Turn it off, or type a different BPM, for a constant tempo. Doubling/halving the BPM, or switching between simple and compound meter, keeps following the tracked beats at that level.
   - **Short notes under pedal** (on by default): transcriptions end a note when its sound stops, which under the sustain pedal is the pedal lift, so the written length is chosen instead. A pedalled note (struck under the pedal, or up to a beat before a syncopated pedal press) is written up to the next note in its hand, never past the pedal lift or the bar line, so legato pedalling no longer leaves a tied eighth across the bar line. A note ending in silence takes the end within half a beat that needs the fewest tied values. In the left hand, the lowest sounding note on a strong beat stays held as one untied value (half, dotted half, whole) in a second voice, but only if every note played over it is within an octave; a bass under a wider broken chord cannot be held by the fingers and is cut, so the pattern reads as one beamed line. On 40 pedalled MAESTRO excerpts with sustain-extended ends (like model output): ties per note 0.219 → 0.092, ties across bar lines 0.083 → 0.016, staves needing a second voice 62.5% → 11.3%. Turn it off to write every note's full sounding length.
   - **Triplets first** (Rhythm grid **16th + triplets**, now the default): each beat is read both as duple (onsets on 1/4, 1/2, 3/4) and as eighth triplets (1/3, 2/3); simultaneous notes count once, the reading scores the timing distance plus how unusual the rhythm is, the triplet reading gets a bonus, and a pass over the whole piece lets an ambiguous beat follow its neighbours. Unevenly played triplets stay triplets, while a beat with a plain eighth, sixteenths, or more notes than a triplet can hold stays duple. In 6/8, 9/8 and 12/8 the same choice keeps uneven eighths from snapping to sixteenths. Pieces are read as compound meter only when at least 90% of the off-beat notes sit on thirds of the beat (was 55%); mixed pieces stay in 2/4-4/4 with triplets, which can also write their duple notes. On 60 synthetic pieces with uneven triplets and jitter (`python -m benchmarks.sheet_analysis.triplets`), with the right beats, triplets written correctly 98.5% (0% with the 16th grid; the previous triplet test managed about 58% on 20 of these pieces), duple notes 98.5%. With auto-detected beats the remaining errors are mostly pieces read at half or double tempo; type the right BPM in the Tempo box (it keeps following the tracked beats) to fix those.
   - **Note ends are tidied everywhere**, not only under the pedal: a key release may move one grid step to the end that needs the fewest tied values, so a release just before a beat no longer prints as a quarter tied to a dotted eighth plus a sixteenth rest. Starts never move.
   - **Bars stay aligned after a pause**: if the beat tracker invents a beat in a fermata or long pause (or misses one), a Viterbi pass over the bar positions drops or adds that beat when the downbeat accents clearly moved, instead of shifting every later bar line. With a held pause in the middle of 60 synthetic pieces, correct downbeats 42% → 78%; plain pieces 93% → 95%. Local tempo may now move 0.6-1.7x away from the main beat (was 0.8-1.25x), so a section 40% faster or slower keeps its beat (beat F-measure 0.61 → 0.72 on such pieces).
   - **Neural beats (Beat This!)**, optional and off by default: tick it next to **Auto-detect** to refine beats and bar lines with [Beat This!](https://github.com/CPJKU/beat_this) (Foscarin et al., ISMIR 2024, MIT) from the original recording. The usual suggestion appears at once; the model runs in the background (about 260x real time on the GPU) and the staff redraws. The model's beats are the written beats and its downbeats the bar lines (beats per bar from its bars; when it marks every beat as a downbeat, the bar length comes from the onset analyzer); the notes decide only simple vs compound meter (6/8, 9/8, 12/8 when off-beat notes sit on thirds of the beat), slow beats (under 55 BPM) holding 5 or more note starts are split in two, and the analyzer's bar re-sync keeps every bar the same length with the model's downbeats as its strongest evidence. Too few model beats fall back to the onset analysis. On 267 real performances with human-annotated beats (ASAP, below), the option went from right pulse 30% → 91%, beat F-measure 0.58 → 0.90, downbeat F-measure 0.52 → 0.83, meter 58% → 75% and written quarter tempo 41% → 60% (Chopin 23% → 77%), after the earlier version forced the model onto the analyzer's beat level and fell back to it on most real pieces ([staff before/after](diagnostics/staff-beat-this-wrapper-fix.png): Ballade No. 1 at 41 BPM instead of 162). Install it with `pip install https://github.com/CPJKU/beat_this/archive/main.zip einops soxr rotary-embedding-torch soundfile`; the checkpoint (77 MB) downloads to the PyTorch hub cache on first use. On the synthetic sets rendered with the Salamander piano (`python -m benchmarks.sheet_analysis.neural`, [results](diagnostics/sheet-analysis-neural.json)) downbeats are 91.7% (analyzer) / 95.2%, after a fermata 76.7% / 93.3%, after a tempo change 70% / 100%; there the model often pulses at half the beat of the mechanical rendering, so beat F-measure is 0.87 / 0.82, quarter tempo 62% / 46% and triplets written right 65% / 56%. Notation timing fit on 30 MAESTRO recordings is 19.2 / 29.4 ms: beats that follow the rubato fall between played notes more often than the analyzer's onset-snapped beats.
   - **Neural key & beats (PM2S)**, optional and off by default: tick it next to **Auto-detect** (it is greyed out until PM2S is set up). On its own it takes beats, bar lines and the key signature from PM2S, from the notes alone, so it also works for a saved result without its recording; with **Neural beats (Beat This!)** also ticked and the recording available, the beats and bar lines come from Beat This! and the key signature from PM2S, the best mix on ASAP below. It runs in the background and the staff redraws; the suggestion line names the models used and marks the key as "(PM2S)" ([screenshot](diagnostics/staff-pm2s-app-option.png)). `piano_ml/sheet/pm2s_backend.py` runs [PM2S](https://github.com/cheriell/PM2S) (Liu et al., ISMIR 2022, MIT; pretrained weights on [Zenodo](https://zenodo.org/records/10520196), CC-BY-4.0) on the note list itself, so it needs no recording: beats, downbeats, 3/4-or-4/4, key signature and a left/right hand per note. Setup: the repository in `third_party/PM2S` (git-ignored) with its five checkpoints (392 MB) in `pm2s/_model_state_dicts/<task>/`, and `pip install pretty_midi`; about 2 s per 90 s on the CPU. Its beats and downbeats go through the same steps as Beat This! (`neural_beats.suggest_from_beats`). On ASAP (267 performances; PM2S was trained on ASAP, so also its 38 validation-split ones in brackets) against the onset analyzer: right pulse 85% (89%) vs 29% (13%), beat F-measure 0.83 (0.85) vs 0.55 (0.48), downbeat F-measure 0.59 (0.60) vs 0.39 (0.43), written quarter tempo 60% (58%) vs 40% (24%), key signature 94% (76%) vs 78% (63%); it fails on Liszt (right pulse 18%). On 170 key-labelled MAESTRO performances outside ASAP its key signature is right 84% of the time vs 61% for the analyzer. Beat This! stays ahead on bar lines (ASAP downbeat F 0.83, synthetic downbeats 95% vs 80%); Beat This! beats and bars with the PM2S key signature give ASAP key signatures 95% (76% on the validation split) with the same beats. On the synthetic sets it is close to Beat This! on beats (F 0.815) and makes the cleanest MAESTRO notation (rests 0.15, ties 0.025 per note, residual 21 ms). Its 3/4-or-4/4 model did not improve the meter on ASAP. Its hand-part model assigns notes to the treble and bass staves (not benchmarked); its note-value (quantisation) model is downloaded but not evaluated or used (scoring written durations needs ASAP's score MIDIs, not downloaded).
   - **Real-score benchmark (ASAP):** `python -m benchmarks.sheet_analysis.asap` scores the trackers against human-annotated beats, downbeats, time signatures and key signatures from [ASAP](https://github.com/fosfrancesco/asap-dataset) (put `metadata.csv` and `asap_annotations.json` in `data/asap/`, git-ignored) on the 267 annotated performances that are in the local MAESTRO download (first 90 s of each; about 6 minutes with PM2S, 1.5 without; `--quick` for 30, `--no-neural` / `--no-pm2s` to skip a model). ASAP times are matched to MAESTRO by searching the offset near its `start` column that puts the most beats on played onsets. Results ([details](diagnostics/sheet-analysis-asap.json)), onset analyzer / app's Beat This! option / Beat This! beats and bars used as is: right pulse 29% / 30% / 93% (the analyzer is twice too fast on 18%), beat F-measure 0.55 / 0.58 / 0.92, downbeat F-measure 0.39 / 0.52 / 0.84, meter (2/4~4/4~2/2, 6/8~12/8) 55% / 58% / 73%, written quarter tempo 40% / 41% / -, key signature 78%. The app's Beat This! option now uses those beats as is (0.90 beat, 0.83 downbeat F-measure); the earlier version kept the analyzer's beat level and fell back to it on most pieces (0.58 / 0.52). Beat This! was trained with ASAP among its data, so its numbers here may be optimistic.
   - **Beat This! decoders (ASAP):** `python -m benchmarks.sheet_analysis.frames` caches the model's frame-wise beat and downbeat probabilities and compares its peak picking (what the app uses) with a joint beat/downbeat HMM decoder (`benchmarks/sheet_analysis/beat_decode.py`, the bar-pointer state space of madmom's DBN that Beat This! uses with `dbn=True`, in NumPy) and with averaging the `final0` and `small0` checkpoints ([details](diagnostics/sheet-analysis-asap-decoders.json), 267 performances, through the app's staff suggestion): right pulse peaks 92.5%, HMM 74–82% (best with a loose tempo prior, lambda 10–30; madmom's own settings 76%), averaged checkpoints 91%; beat F-measure 0.90 / 0.80–0.85 / 0.90; downbeat F-measure 0.82 / 0.72–0.83 / 0.81. The HMM's tempo prior charges every beat-to-beat rubato swing (about ±8% on real piano), so it often settles on half the tempo; the model's peaks are already clean, so the app keeps peak picking.
   - **Transcribed vs recorded MIDI:** `python -m benchmarks.sheet_analysis.transcribed` transcribes 40 of the ASAP excerpts with the app's model (`checkpoints/piano-v16-colab.pt`; the 7 in MAESTRO's validation/test splits first, the rest are training pieces) and runs the staff analysis on the transcription and on MAESTRO's MIDI ([details](diagnostics/sheet-analysis-transcribed.json)). Note F-measure is 0.97 (0.96 held out). Beat This! (and Beat This! + PM2S) scores are unchanged (right pulse 92.5%, beat F 0.86, downbeat F 0.78, PM2S key 100%); PM2S alone loses a little (beat F 0.77 → 0.72, downbeat F 0.50 → 0.45); the onset analyzer stays at 22% right pulse. The notation is not more cluttered: per note, rests 0.18 → 0.14 and written notes shorter than a 16th 23% → 22% with Beat This!, because the transcriber's minimum note length and release decoding drop the softest ghost notes. MAESTRO is a concert Disklavier recording, so home recordings may transcribe worse.
   - Measured before/after on the synthetic set with known beats and 323 key-labelled MAESTRO performances: beat F-measure 0.48 → 0.87, correct downbeats 17% → 92%, exact meter 43% → 69%, duple/triple meter 71% → 94%, MAESTRO key accuracy 77% → 87%, median MAESTRO onset distance from the grid 0.043 → 0.023 beats; following the beats roughly halves the notated-vs-played timing error (33 → 17 ms) and ties per note go from 0.10 to 0.04 ([details](diagnostics/sheet-analysis-before-after.json)). Rerun with `python -m benchmarks.sheet_analysis` (about 1.5 minutes; add `--quick` for a smaller run). It compares the previous analyzer (`benchmarks/sheet_analysis/previous_analyzer.py`) with the current one on the synthetic set (`synth.py`) and the locally downloaded MAESTRO files, which are cached in `benchmarks/sheet_analysis/.cache/` (git-ignored) after the first read.
2. Change **Tempo (♩ BPM)**, **Key**, **Time** (2/4, 3/4, 4/4, 6/8, 9/8, 12/8), **First downbeat (s)**, **Rhythm grid** (8th, 16th, or 16th + triplets, the default), **Hand split**, or **Ignore notes < (ms)**. Then press **Update staff** (**Render score** in the sheet window) or Enter. In 6/8, 9/8 and 12/8, the tempo field is still the quarter-note BPM. The printed mark shows the dotted-quarter tempo.
3. Notes are snapped to the grid. Notes struck together form chords, and notes before the first downbeat become a pickup. Each hand goes to the treble or bass staff. Long notes held under or over a moving line go to a second voice. Notes that cross a barline are split and tied, and gaps are filled with rests.
4. Notation spells notes for the chosen key (for example B♭ in F major and G♯ in A minor). It adds key and time signatures, accidentals for each measure, beams by beat, dots, ties, triplet marks and ledger lines. **Note names**, **Pedal marks** and velocity **Dynamics** are optional.
5. **Export → MusicXML** writes `.musicxml` for MuseScore, Finale, Sibelius or Dorico. **Export → PDF** saves all pages as a PDF; previously the current page could also be saved as a PNG.

Steady recordings with an accurate tempo give the cleanest score. Rubato performances need the tempo and first downbeat set by hand. The code is in `piano_ml/sheet/` (`analyze`, `quantize`, `arrange`, `spelling`, `engrave`, `musicxml`, `musescore`), the Sheet tab in `studio/` (`piano_studio/session.py`, `web/src/sheet/`). Tests are in `tests/test_sheet_music.py`.

### Playback performance

Playback moves only the cursor on the visible chart, reusing its static image. Hidden charts skip cursor redraws and catch up when opened. Active notes/chords use a time index, and staff pages batch noteheads, stems and ledger lines for faster drawing. Cursor updates run at up to 30 frames per second during playback; dragging the progress slider combines rapid preview updates and seeks to the final position on release. Zoom, resize and tempo changes refresh the chart normally.

A local synthetic test with **3,000 notes and 300 chord spans** reduced median cursor-update time from **119–124 ms to about 5 ms** on Staff/Timeline. A score-page transition decreased from **463 ms to 160 ms**. These are display timings on this computer, excluding model analysis and first-play audio rendering: [before](diagnostics/playback-ui-before.json) / [after](diagnostics/playback-ui-after.json). Notes, event timing and synthesized audio are unchanged.

The **Volume** slider sits below the progress slider and shows the current percentage. It starts at 50% and can be increased to 100% or lowered to 0% (mute). It controls app playback. Exported WAV files retain their rendered volume.

The **Gain** slider beside Volume starts at **0 dB**. Try **+6 dB** for about twice the signal amplitude, or **+12 dB** for about four times. Volume and gain apply together; 0% volume still mutes at any gain. Loud peaks are limited to the 16-bit range; reduce gain if they sound distorted. Gain affects playback, and exported WAVs retain their rendered volume.

To compare your checkpoints, select another checkpoint and analyze the same audio again. This replaces the **Your model** result and keeps ByteDance for that recording. Expand **Analysis settings** and uncheck **Use model thresholds** to edit **Frame**, **Onset** and **Offset** individually; analyze again to apply the changes.

### Optional quiet-section normalization

Expand **Analysis settings** and enable **Normalize quiet sections (experimental)** to try detecting softer passages. Both normalization switches apply to the **next Analyze** and are disabled during analysis. Analyze creates one own-model result at a time, replacing its previous transcription and cached piano audio. Export JSON or a result WAV before reanalyzing if you want to keep the earlier result. The completed result summary shows whether quiet boost and velocity correction were used; opening an own-model JSON restores the switches. Older JSON files select normalization off.

For a fair listening comparison, keep the WAV, checkpoint, thresholds and overlap settings identical:

1. Analyze with normalization off, then listen and optionally export the result.
2. Enable normalization and analyze again. The original WAV and **Original recording** playback stay unchanged; ByteDance always receives the original input.
3. To compare velocity correction, keep normalization on, toggle **Divide velocity by input gain**, then analyze again. This switch changes velocity only; detections, timings, confidence, chords and pedal intervals stay the same for identical model predictions.

Normalization makes one cancellable, streamed pass over the mono 16 kHz input. It measures centered **500 ms RMS** every **10 ms**, requests upward gain toward **−24 dBFS**, and caps the boost at **+12 dB (about 3.98× amplitude)**. A **250 ms Hann** smoother operates in dB and is capped by the original gain request. A smooth gate gives no boost below **−60 dBFS** and full boost above **−50 dBFS**. The local 500 ms peak limits gain toward a **0.98** ceiling; sections already exceeding that ceiling retain unity gain. Recording edges use available audio rather than counting padded silence. A single gain curve is interpolated at absolute recording times, so shared audio has identical gain across all overlap methods and both 10/20 ms models. This adds preprocessing but no model forward passes.

For each note with predicted velocity, the app saves `input_gain_ratio` and `velocity_uncompensated`. With correction enabled it uses `clip(round(velocity_uncompensated / input_gain_ratio), 1, 127)` at the decoded onset; predicted velocity **80** with **2×** gain becomes **40**. Correction off retains the prediction. Legacy models without velocity predictions keep their notes unchanged.

This correction is approximate: [MIDI velocity has an instrument-dependent relationship with amplitude](https://www.cs.cmu.edu/~rbd/papers/velocity-icmc2006.pdf), and training already varies input gain without changing velocity labels. Normalization can amplify noise or sustain tails; improved recognition or exact dynamic restoration is not assumed. The existing playback **Volume/Gain** sliders affect listening independently. Models, training, thresholds and decoder settings are unchanged; no retraining is needed.

Saved JSON includes settings, algorithm `quiet_gain_v1`, processing parameters and applied-gain statistics under `inference_config.quiet_normalization`. Shared Python callers can use `transcribe_audio(..., normalize_quiet=True, compensate_velocity=True)`; `predict_probabilities(..., normalization_profile=profile)` accepts a profile prepared once with `piano_ml.normalization.build_quiet_gain_profile`. Both additions are optional and preserve existing positional arguments and probability return formats. Website and CLI controls are unchanged.

Verification: **450 checks passed**, covering gain limits, block-independent preprocessing, both prediction grids, overlap modes, velocity isolation, JSON restoration, desktop layout and earlier models. Two eight-second CPU smoke comparisons used the trained V13.3 checkpoint: an original validation excerpt and a copy reduced to 25% amplitude. Correction preserved all normalized detections and timings, changing 33 velocities on the quieter copy. These are functional checks, not recognition-accuracy measurements. See the [verification report](diagnostics/quiet-normalization-verification.json), [test results](diagnostics/quiet-normalization-checks.json), [original clip comparison](diagnostics/quiet-normalization-smoke.json) and [quieter copy comparison](diagnostics/quiet-normalization-smoke-attenuated.json). Rerun the checks with `python -m diagnostics.run_quiet_checks`.

### Desktop ByteDance comparison

1. Choose a WAV and analyze your checkpoint.
2. Click **Compare with ByteDance**. Your own checkpoint is optional for this step. The **Device** selector applies to both engines: **auto**, **cpu** or **cuda**.
3. Select either result card to inspect its staff, timeline, notes and chords. Under **LISTEN**, choose **Your model**, **ByteDance** or **Original recording**, then **Play**. Pause and drag the progress slider to compare the same passage. Each transcription has a separate cached piano rendering.
4. Export the selected result with **Export JSON…**, **Save view…** or **Export result WAV…**.

Both results stay available for the same recording. Choosing another WAV or opening a saved JSON clears the comparison. Both use the same piano sound bank, volume and gain. ByteDance predicts velocities and sustain pedal intervals; its result piano uses those pedal events. Event counts and listening alone are not accuracy scores; measuring accuracy requires reference MIDI.

The app uses the official combined note/pedal checkpoint from [Zenodo record 4034264](https://doi.org/10.5281/zenodo.4034264), with the architecture and regression decoder from [ByteDance piano transcription](https://github.com/bytedance/piano_transcription). Its frontend is restored directly from the checkpoint's frozen DFT kernels and mel filter bank. No old `piano_transcription_inference`, librosa or torchlibrosa installation is required, and no Python downgrade is needed.

ByteDance keeps its published defaults: **16 kHz** mono audio, **2048-sample Hann STFT**, **229 mel bands**, **10 ms hop**, **10-second segments** with **5-second overlap** and center stitching. Decoder thresholds are **frame 0.10**, **onset 0.30**, **offset 0.30**, **pedal offset 0.20**, **pedal frame 0.50**. Your checkpoint's learned thresholds and app overlap settings apply to **Your model**. Notes and pedals are closed and clamped at the recording boundary; there are no pitch bends. ByteDance uses a larger model and can take longer; first analysis includes loading, later analyses reuse the loaded model. Cancellation is checked between segments and during decoding.

The **172 MB** checkpoint is stored separately in `assets/bytedance/note-pedal.pth`; it is verified against the publisher's size and checksum before loading. Only tensor checkpoint data is loaded. Code is Apache 2.0; the checkpoint is **CC BY 4.0**. Attribution and licenses are in `piano_ml/_bytedance/NOTICE` and `assets/bytedance/`. If the checkpoint is missing or damaged, restore it with:

| Step | Command |
| --- | --- |
| 1 | `python -m pip install -r requirements.txt` |
| 2 | `python diagnostics/download_bytedance.py` |

Compatibility was checked locally with **Python 3.13.11** and **PyTorch 2.12.0.dev20260402+cu128**, on CPU and CUDA. The eight-second test clip produced 20 notes and four pedal intervals on both devices. All seven output heads matched the upstream calculation within an absolute tolerance of `1e-5` (largest difference about `1.61e-6`), and the regression decoder produced identical events from the same probabilities. This verifies the integration, rather than transcription accuracy. Reports: `diagnostics/bytedance-compatibility.json` and `diagnostics/desktop-comparison-check.json`.

Desktop comparison uses ByteDance. The browser transcription version and browser export dependencies have been removed.

### Analysis overlap

The app processes consecutive **4-second sections**. **Analysis overlap (s)** controls extra audio context: half the selected overlap is added on each side. The default is **2 seconds** of overlap (**1 second per side**), increased from the previous 1-second overlap.

| Section | Input with 2-second overlap | Input with 4-second overlap |
| --- | --- | --- |
| 4–8 seconds | 3–9 seconds | 2–10 seconds |
| 8–12 seconds | 7–13 seconds | 6–14 seconds |

**Keep center** retains only each section's central predictions. **Weighted average** (the app default) combines probabilities before thresholds and note decoding, using the same linear weights for frame, onset, offset, velocity and pedal. Across an overlap it gradually favours the later calculation, whose predictions are farther from its input's left edge. At an 8-second boundary with a 2-second overlap:

| Time | Earlier calculation | Later calculation |
| --- | ---: | ---: |
| 7 seconds | 100% | 0% |
| 7.5 seconds | 75% | 25% |
| 8 seconds | 50% | 50% |
| 8.5 seconds | 25% | 75% |
| 9 seconds | 0% | 100% |

**50/50 average** gives both calculations equal weight at every shared timestamp: `(earlier_probability + later_probability) / 2`. It averages probabilities after sigmoid for all five outputs, then decodes notes once. For the example above, every frame from 7 seconds up to (excluding) 9 seconds uses 50/50; at 9 seconds only the later calculation supplies the prediction. Unlike the linear blend, the equal average can change abruptly at the overlap's edges.

Outside overlaps, one calculation supplies the prediction. With zero overlap, all three methods behave identically. Inputs are clipped at the recording's start and padded with silence past its end; predictions past the actual recording and duplicate FFT endpoint frames are excluded. The completed timeline is decoded once.

Blending adds no model forward passes. It may smooth section boundaries, but can weaken onset or offset peaks; recognition improvement is not guaranteed. More overlap increases analysis time and memory use. Blending preserves each model’s FFT sizes, prediction interval (10 ms for V12.8, 20 ms for V12.9 and older versions) and training settings. Compare all three methods on the same recording with the same overlap and thresholds.

Exported JSON records `inference_config` with `chunk_seconds`, `context_seconds` (each side), `overlap_seconds` (shared between neighbours) and `overlap_blend` (`weighted`, `equal` or `crop`). Loading a result restores its selections; older files select **Keep center**. The Python inference APIs accept `overlap_blend="weighted"` or `overlap_blend="equal"`; their default and command-line transcription retain `crop`, with the existing overlap (1 second for multitask models, 0 for legacy frame-only models).

A spot check on the current V8 checkpoint used the first 60 seconds of three validation recordings, with identical saved thresholds and 2-second overlap:

| Measurement | Keep center | Weighted average | 50/50 average |
| --- | ---: | ---: | ---: |
| Pitch F0123 | 0.4267 | 0.4307 | 0.4356 |
| Onset F1 | 0.8067 | 0.8111 | 0.8129 |
| Note F1 with offsets | 0.5141 | 0.5184 | 0.5227 |
| Total analysis time, CUDA | 2.70 s | 2.53 s | 2.55 s |

50/50 scored highest on these three excerpts. They are a small comparison, and a single timing run does not establish a speed improvement. The checkpoint was unchanged. The [comparison report](diagnostics/overlap-blending-comparison.json) contains recording names, exact scores, per-pitch results, thresholds and timing details. The comparison command below rotates the methods' running order across recordings.

| Action | Command |
| --- | --- |
| Repeat the overlap comparison | `python diagnostics/compare_overlap.py` |

### Sampled piano sound

This workspace has **Salamander Grand Piano V3+20200602** and a portable **FluidSynth 2.6.1** Windows runtime installed. Result playback and WAV export use the same sampled Yamaha C5, with stereo sound, velocity layers, sustain, light reverb and a 2.5-second release tail.

To restore the assets or install them on another machine:

| Step | Command |
| --- | --- |
| 1 | `python -m piano_ml download-piano` |

The piano download is approximately 310 MB and expands to a 1.27 GB SoundFont; the Windows runtime download is about 2.7 MB. Pinned SHA-256 checksums verify downloads, and playback works offline afterward. On Linux/macOS, install `libfluidsynth` through the system package manager.

The sound bank by Alexander Holm, converted for FreePats by Roberto, uses **CC BY 3.0**. Sources: [FreePats piano samples](https://freepats.zenvoid.org/Piano/acoustic-grand-piano.html) and [FluidSynth runtime](https://github.com/FluidSynth/fluidsynth/releases/tag/v2.6.1). Local attribution and licenses are in `assets/piano/ATTRIBUTION.txt` and `assets/fluidsynth/LICENSE.txt`; provenance is in `assets/piano-playback.json`. If assets are missing, the app labels its fallback **Basic piano tone**.

The browser transcription app, browser-only Site source, ONNX export tools, the Tkinter desktop app (`python app.py`) and the separate dashboard server (`python web_app.py`) have been removed. Piano Notes Studio (`studio/`) now provides transcription, playback and the training dashboard.

## Command-line transcription

| Step | Command |
| --- | --- |
| 1 | `python -m piano_ml predict path\to\solo-piano.wav --checkpoint checkpoints/piano-v9.pt --output prediction.json --device auto` |
| 2 | `python -m piano_ml predict path\to\solo-piano.wav --checkpoint checkpoints/piano-v10.1.pt --output prediction-v10.1.json --device auto` |

Input must be uncompressed **16-bit PCM WAV**, mono or stereo. The reader resamples it to 16 kHz mono. Output includes note names, MIDI pitches, start/end times, confidence, velocity, pedal events and recognized chord spans. Open the JSON in the app to view and play it.

## Evaluation

Evaluate complete validation recordings, then use the test split for the final assessment. Validation reports are stored in [diagnostics/validation](diagnostics/validation/). Test reports and logs are stored in [diagnostics/tests](diagnostics/tests/). Standalone evaluation logs are stored in [diagnostics/evaluation](diagnostics/evaluation/).

| Step | Command |
| --- | --- |
| 1 | `python -m piano_ml evaluate --data data/maestro --checkpoint checkpoints/piano-v9.pt --split validation --full-recordings --output diagnostics/validation/validation-v9.json --device auto` |
| 2 | `python -m piano_ml evaluate --data data/maestro --checkpoint checkpoints/piano-v9.pt --split test --full-recordings --output diagnostics/tests/test-v9.json --device auto` |
| 3 | `python -m piano_ml evaluate --data data/maestro --checkpoint checkpoints/piano-v10.1.pt --split validation --full-recordings --output diagnostics/validation/validation-v10.1.json --device auto` |
| 4 | `python -m piano_ml evaluate --data data/maestro --checkpoint checkpoints/piano-v10.1.pt --split test --full-recordings --output diagnostics/tests/test-v10.1.json --device auto` |

Each `--output` also creates a `.pitches.csv` report, such as `diagnostics/validation/validation-v9.pitches.csv`, with counts and scores for all 88 keys. Inspect `reference_count`, precision and recall to judge rare bass/treble pitches. Use your V8.1 checkpoint path to evaluate that version with the same commands.

Reports include frame precision/recall/F1, onset F1, note F0–F4, macro per-key scores and the selection metric. V11/V11.1/V12/V12.1/V12.2/V12.3/V12.4/V12.5/V12.6/V12.7 additionally report macro F12345 and per-key F4, F5 and F12345; `avgf_betas` identifies the loss definition. A note match requires exact MIDI pitch, onset within 50 ms, and offset within `max(50 ms, 20% of reference duration)`.

Training evaluates fixed windows; `--full-recordings` avoids artificial clip boundaries and is useful for final comparisons. Compare models using the same recordings, metric and evaluation mode. For a V7/V8 comparison, explicitly select `--selection-metric note_macro_f0123`.

Threshold sweeps and `--calibrate-output` are restricted to validation data. See the [older-model calibration example](docs/model-versions.md#validation-threshold-calibration). Plain evaluation does not modify a checkpoint.

### Limits

V11, V11.1, V12, V12.1, V12.2, V12.3, V12.4, V12.5, V12.6, V12.7, V12.8, V12.9, V13, V13.1, V13.2, V13.3 and V13.4 frame/offset targets and note metrics use durations extended through sustain pedal holds and capped at the next strike of the same pitch. Earlier versions use physical key-release durations. These versions additionally predict pedal onset and offset alongside pedal activity. Compare offset scores using matching duration definitions. Chord names are derived from detected simultaneous notes using common-chord matches. Evaluation currently measures notes and frames; it does not establish velocity or pedal accuracy.

The model analyzes files offline using bidirectional context. The local dataset remains a small subset of MAESTRO, and recordings with other instruments, noise or unfamiliar pianos may perform worse. Trial checkpoints verify execution; their short runs do not establish recognition quality.

## V12.10 model

V12.10 returns to V12.2's dual-resolution FFT/CNN frontend and recurrent/parallel event routing, removing both FAN layers. It has **10,946,086 total parameters**, or **10,946,083 trainable parameters** with thresholds frozen. The selected direct connection preserves event width **192**: three independent temporal CNNs each compress **832→192** features. There is no shared event linear projection or FAN skip. Model version is **12.10**, checkpoint format **33**.

```text
16 kHz audio
 ├─ STFT2048 → CNN384 ─┐
 └─ STFT8192 → CNN384 ─┴─ Concatenate → shared projection384
                                      ├─ BiGRU224/direction ×2 → Norm448 ─┬─ Residual CNN → frame / velocity
                                      │                                 │
                                      └─ Parallel residual CNN384 ───────┴─ Concatenate832 → LayerNorm832
                                                                                ├─ CNN832→192 → onset
                                                                                ├─ CNN832→192 → offset
                                                                                └─ CNN832→192 → pedal activity / down / up
```

The spectral encoders retain channels **16/32/64/96**, frequency-only pooling, centered Hann windows, constant padding, full magnitude spectra and `log1p(10 × magnitude / (n_fft/2))`. The FFT contexts are **128/512 ms**; the **20 ms hop** produces **201 aligned frames** per four-second input. Dropout is **0.2**. The frame residual CNN is **448→896→448** and the independent parallel residual CNN is **384→768→384**. Each event CNN uses kernel3, padding1, eight-group GroupNorm, GELU and dropout. There is no additional pedal GRU.

| Component | Parameters |
| --- | ---: |
| FFT encoders and acoustic fusion | 3,479,424 |
| BiGRU and output normalization | 1,726,592 |
| Parallel residual CNN | 1,772,928 |
| Frame residual CNN and frame/velocity heads | 2,491,504 |
| Event input LayerNorm | 1,664 |
| Three event CNNs | 1,439,424 |
| Five event linear heads | 34,547 |
| Frozen note thresholds | 3 |
| **Total** | **10,946,086** |

Both note-onset and note-offset targets use the current **40 ms half-width triangles**, centered on unrounded MIDI times. Soft-target event BCE, timing interpolation and duplicate suppression follow the current V13 policy. Frame/pedal targets remain binary. Sustain-extended note targets, pedal activity/down/up prediction, repeated-strike caps and playback behavior are unchanged.

Fresh V12.10 training defaults to fixed **0.5/0.5/0.5** note thresholds, including commands without threshold flags. Explicit learning/initialization options retain their meaning; older-model defaults and saved resume policies are preserved. Frozen thresholds receive no optimizer updates or threshold-loss gradients. Primary checkpoint selection and LR scheduling still use minimum validation **F1–F5 AvgF loss**; the independent best-note checkpoint uses maximum decoded onset-plus-offset note F1. LR starts at **0.0003**, halves after **15 consecutive non-improving epochs**, and early stopping remains disabled.

Use the command-table rows for **100 initial / 50 additional epochs**, batch **12 × accumulation1**, augmentation, equal pitch weights and **32 random clips per active recording per epoch**. The dataset is unchanged. If batch 12 exceeds available VRAM, use `--batch-size 6 --accumulation-steps 2` to retain effective batch 12; accumulation is not numerically identical to one physical batch. The spectral CNN frontend can use more activation memory than recent linear-front-end models despite having fewer parameters.

| File | Purpose |
| --- | --- |
| `checkpoints/piano-v12.10.pt` | Primary checkpoint: minimum validation AvgF loss |
| `checkpoints/piano-v12.10.best-note.pt` | Highest decoded onset-plus-offset note F1 |
| `checkpoints/piano-v12.10.last.pt` | Latest completed epoch; resume from this |
| `checkpoints/piano-v12.10.history.jsonl` | Epoch metrics, losses and diagnostics |

After training, tune thresholds on validation recordings and save a separate inference checkpoint. Run the final test command only after choosing settings; avoid repeatedly selecting models using the test split.

| Action | Command |
| --- | --- |
| Tune validation | `python -m piano_ml evaluate --data data/maestro --checkpoint checkpoints/piano-v12.10.pt --split validation --full-recordings --tune-thresholds --selection-metric note_f1 --calibrate-output checkpoints/piano-v12.10-tuned.pt --output checkpoints/piano-v12.10-validation.json --device auto` |
| Final test | `python -m piano_ml evaluate --data data/maestro --checkpoint checkpoints/piano-v12.10-tuned.pt --split test --full-recordings --selection-metric note_f1 --output checkpoints/piano-v12.10-test.json --device auto` |

Start randomly or initialize from compatible V12.10 checkpoints only. Older checkpoints resume their original architectures. Existing FFT/feature/GRU/event-width/backend options apply; `--residual-blocks` controls the frame stack, while the parallel residual block remains single. FAN-layer/window options are rejected. Desktop inference, overlap blending, quiet normalization, velocity correction, playback, the architecture explorer and automatic log/benchmark discovery support V12.10. See [the full V12.10 reference](docs/model-v1210.md).

This version changes event processing, event targets and threshold policy together. Full training and recognition-quality comparisons follow separately; improved accuracy is not assumed.

Verification: **164 Python checks and 13 JavaScript checks passed**; an opt-in legacy GPU test was skipped. The default-size CPU forward/backward/optimizer check and short synthetic training/resume checks passed. The bounded V12.10 batch 12 GPU check was skipped because the RTX 4050 was active (32% utilization, 1,054 MiB in use), so its GPU memory/runtime is not yet measured. See the [verification report](diagnostics/v1210-verification.json), [CPU checks](diagnostics/v1210-cpu-checks.json) and [GPU status](diagnostics/v1210-gpu-smoke.json).

## V13.7 model

V13.7 keeps **V13.5's single 4096-sample FFT and widths**, splitting its shared pedal/offset residual CNN into **two independent residual stacks**. It has **23,164,486 total parameters**, or **23,164,483 trainable parameters** with the three thresholds frozen. The extra residual stack adds **3,150,336 parameters**. Model version is **13.7**, checkpoint format **32**.

```text
16 kHz -> STFT4096 -> Linear2049->512 + LayerNorm/GELU/dropout
                  -> Shared Linear512->512 + LayerNorm/GELU/dropout
  Frame residual CNN512->1024->512  -> Frame BiGRU224/direction  -> Norm448 -> CNN448->288 -> frame/velocity
  Pedal residual CNN512->1024->512  -> Pedal BiGRU224/direction  -> Norm448 -> CNN448->288 -> three pedal heads
  Offset residual CNN512->1024->512 -> Offset BiGRU224/direction -> Norm448 -> CNN448->288 -> offset
  Onset residual CNN512->1024->512  -> Onset BiGRU224/direction  -> Norm448 -> CNN448->288 -> onset
```

| Component | Parameters |
| --- | ---: |
| FFT encoder and shared projection | 1,314,304 |
| Four independent residual CNN stacks | 12,601,344 |
| Four BiGRUs and normalizations | 7,594,496 |
| Four output CNNs | 1,551,744 |
| Seven linear heads | 102,595 |
| Thresholds | 3 |
| **Total** | **23,164,486** |

All four GRUs have two layers. Pedal and offset now process separate CNN features, with independent residual stacks, GRUs, LayerNorms and output CNNs. Each output CNN receives only its own normalized GRU tensor; there is no bypass around a GRU. The pre-GRU blocks retain `GELU(x + CNN(x))`, two kernel-3 convolutions and eight-group GroupNorm. V13.7 uses **residual** blocks from V13.5, rather than V13.6's plain blocks. Dropout remains **0.2**. `--residual-blocks` controls the block count independently in each of the four paths (default 1).

FFT preprocessing is unchanged: centered Hann windows, constant padding, float32 full magnitude spectra, scaling by `4096/2` and `log1p(10 * magnitude)`. The 4096-sample window spans **256 ms**. A fixed **320-sample / 20 ms hop** produces **201 aligned frames** per four-second window. Keep sustain-extended targets, 40 ms triangular onset/offset targets, velocity supervision, seven outputs, decoder timing refinement, duplicate suppression, existing losses and equal pitch weights.

Use the V13.7 command-table rows for **100 initial / 50 additional epochs**, fixed frame/onset/offset thresholds **0.5/0.5/0.5**, **batch 12 x accumulation 1**, augmentation, seed 42 and 32 clips from every active training recording per epoch. The dataset is unchanged: 136 recordings provide **4,352 windows / 363 optimizer updates**, including a final batch of 8. Primary selection remains minimum validation **F1-F5 AvgF loss**; LR starts at **0.0003**, halves after **15 consecutive non-improving epochs**, and early stopping is disabled. Omitting `--fixed-thresholds` retains existing learned-threshold behavior.

| File | Purpose |
| --- | --- |
| `checkpoints/piano-v13.7.pt` | Primary checkpoint: minimum validation AvgF loss |
| `checkpoints/piano-v13.7.best-note.pt` | Highest decoded onset-plus-offset note F1 |
| `checkpoints/piano-v13.7.last.pt` | Latest completed epoch; use for resume |
| `checkpoints/piano-v13.7.history.jsonl` | Epoch metrics, loss components and diagnostics |

Start randomly or initialize from compatible V13.7 checkpoints only. Older checkpoints resume their original structures, including V13.5's shared middle CNN and V13.6's plain CNNs. Configuration retains one fixed `fft_size=4096`; explicit short/long FFT and FAN options are rejected. Existing feature/hidden/head widths, depth and recurrent backend controls remain available.

Desktop discovery/version display, evaluation, calibration, all overlap modes, quiet-section normalization, velocity correction and playback support V13.7. The [live training dashboard](#live-training-comparison) discovers its history automatically; the `compare` command includes it once its history and primary checkpoint exist. Historical losses remain recorded as before. No published website is required.

After training, tune on validation recordings and save a separate inference checkpoint, then evaluate the untouched test split once with the saved thresholds:

| Action | Command |
| --- | --- |
| Tune validation | `python -m piano_ml evaluate --data data/maestro --checkpoint checkpoints/piano-v13.7.pt --split validation --full-recordings --tune-thresholds --selection-metric note_f1 --calibrate-output checkpoints/piano-v13.7-tuned.pt --output checkpoints/piano-v13.7-validation.json --device auto` |
| Final test | `python -m piano_ml evaluate --data data/maestro --checkpoint checkpoints/piano-v13.7-tuned.pt --split test --full-recordings --selection-metric note_f1 --output checkpoints/piano-v13.7-test.json --device auto` |

Resume training from the original `.last.pt`, not the tuned artifact. Implementation checks do not launch long training or change the data. Separating task features may change recognition and runtime; the extra parameters also affect comparison with V13.5, so accuracy improvements must be measured.

## V13.6 model

V13.6 keeps V13.5's widths and routing, replacing only the three pre-GRU residual blocks with **plain two-convolution blocks**. Each now computes `GELU(CNN(x))` instead of `GELU(x + CNN(x))`. The identity additions have no parameters: the total remains **20,014,150**, or **20,014,147 trainable** with thresholds frozen. Model version is **13.6**, checkpoint format **31**.

```text
16 kHz -> STFT4096 -> Linear2049->512 + LayerNorm/GELU/dropout
                  -> Shared Linear512->512 + LayerNorm/GELU/dropout
  Frame plain CNN512->1024->512 -> BiGRU224/direction -> Norm448 -> CNN448->288 -> frame/velocity
  Middle plain CNN512->1024->512 -> independent pedal and offset BiGRUs224/direction
                                -> independent Norm448 and CNN448->288 -> pedal / offset
  Onset plain CNN512->1024->512 -> BiGRU224/direction -> Norm448 -> CNN448->288 -> onset
```

| Component | Parameters |
| --- | ---: |
| FFT encoder and shared projection | 1,314,304 |
| Three plain CNN stacks | 9,451,008 |
| Four BiGRUs and normalizations | 7,594,496 |
| Four output CNNs | 1,551,744 |
| Seven linear heads | 102,595 |
| Thresholds | 3 |
| **Total** | **20,014,150** |

All four GRUs have two layers; the middle CNN runs once and shares its exact output between pedal and offset. The plain stacks retain both kernel-3 convolutions, eight-group GroupNorm, dropout and final GELU. There are no identity additions in those stacks and no bypass around a GRU. The legacy `--residual-blocks` option controls the number of **plain blocks per path** for V13.6 (default 1); its behavior for older models is unchanged.

FFT preprocessing, seven heads, sustain targets, triangular events, decoding, losses and equal pitch weights are unchanged. The fixed 4096-sample FFT spans 256 ms; a 320-sample / 20 ms hop produces **201 frames** per four-second window. Keep minimum validation F1-F5 AvgF loss, LR 0.0003, exact 15-epoch LR patience and disabled early stopping. The dataset is unchanged: 136 recordings contribute 32 sampled clips each, giving **4,352 windows / 363 updates**, including a final batch of 8 at **batch 12 x accumulation 1**.

Use the command-table rows for **100 initial / 50 additional epochs**, fixed thresholds 0.5/0.5/0.5 and augmentation. Files are `piano-v13.6.pt`, `piano-v13.6.last.pt` and `piano-v13.6.history.jsonl`. Start randomly or initialize from compatible V13.6 checkpoints only. Earlier versions resume their original computations; cross-version initialization is rejected even when tensor shapes match. Configuration retains `fft_size=4096`; dual-FFT and FAN options remain unsupported. Desktop selection, all overlap modes, quiet normalization, velocity correction and playback are supported.

After training, tune on validation recordings, then evaluate the test split with those saved thresholds:

| Step | Command |
| --- | --- |
| Tune validation | `python -m piano_ml evaluate --data data/maestro --checkpoint checkpoints/piano-v13.6.pt --split validation --full-recordings --tune-thresholds --selection-metric note_f1 --calibrate-output checkpoints/piano-v13.6-tuned.pt --output checkpoints/piano-v13.6-validation.json --device auto` |
| Final test | `python -m piano_ml evaluate --data data/maestro --checkpoint checkpoints/piano-v13.6-tuned.pt --split test --full-recordings --selection-metric note_f1 --output checkpoints/piano-v13.6-test.json --device auto` |

Removing residual additions may change optimization. Faster training or higher accuracy requires measurement; full training is separate from implementation checks.

## V13.5 model

V13.5 uses one **4096-sample / 256 ms FFT** and V13.4's routing. It has **20,014,150 total parameters**, including **20,014,147 trainable** with thresholds frozen; model version **13.5**, checkpoint format **30**.

```text
16 kHz -> STFT4096 -> Linear2049->512 + LayerNorm/GELU/dropout
                  -> Shared Linear512->512 + LayerNorm/GELU/dropout
  Frame residual CNN512->1024->512 -> BiGRU224/direction -> Norm448 -> CNN448->288 -> frame/velocity
  Middle residual CNN512->1024->512 -> independent pedal and offset BiGRUs224/direction
                                   -> independent Norm448 and CNN448->288 -> pedal / offset
  Onset residual CNN512->1024->512 -> BiGRU224/direction -> Norm448 -> CNN448->288 -> onset
```

| Component | Parameters |
| --- | ---: |
| FFT projection and shared projection | 1,314,304 |
| Three residual CNN stacks | 9,451,008 |
| Four BiGRUs and normalizations | 7,594,496 |
| Four output CNNs | 1,551,744 |
| Seven output linears | 102,595 |
| Threshold parameters | 3 |
| **Total** | **20,014,150** |

All four GRUs have two layers. The middle CNN runs once and feeds the same tensor to pedal and offset. All output CNNs receive normalized GRU features only, with no bypasses; internal CNN residual additions remain. Four independent output CNNs use kernel 3, eight-group GroupNorm, GELU and dropout 0.2. Preserve centered Hann windows, constant padding, float32 full spectra, scaling by 2048 and `log1p(10 * magnitude)`.

The 320-sample hop produces **201 frames per four-second window**. Preserve sustain targets, triangular events, duplicate suppression, timing refinement, velocity and all three pedal heads. Dataset, losses, equal pitch weights, validation F1-F5 AvgF selection, LR 0.0003, 15 non-improving epochs before halving LR and disabled early stopping remain unchanged.

Use the command-table rows for **100 initial / 50 additional epochs**, fixed 0.5 thresholds and **batch 12 x accumulation 1**. Files are `piano-v13.5.pt`, `piano-v13.5.last.pt` and `piano-v13.5.history.jsonl`. Start randomly or initialize from compatible V13.5 checkpoints only. Older checkpoints resume their saved architectures. Configuration stores `fft_size=4096` without short/long FFT fields; explicit dual-FFT and FAN options are rejected. Desktop selection, all overlap modes, quiet normalization, velocity correction and playback remain supported.

After training, tune on validation recordings and save a separate inference artifact, then evaluate the test split using its saved thresholds:

| Action | Command |
| --- | --- |
| Tune validation | `python -m piano_ml evaluate --data data/maestro --checkpoint checkpoints/piano-v13.5.pt --split validation --full-recordings --tune-thresholds --selection-metric note_f1 --calibrate-output checkpoints/piano-v13.5-tuned.pt --output checkpoints/piano-v13.5-validation.json --device auto` |
| Final test | `python -m piano_ml evaluate --data data/maestro --checkpoint checkpoints/piano-v13.5-tuned.pt --split test --full-recordings --selection-metric note_f1 --output checkpoints/piano-v13.5-test.json --device auto` |

Resume training from the original `.last.pt`; tuned artifacts are for inference. No long training or recognition-quality comparison is launched by this implementation. Speed and accuracy improvements require measurement. See [verification](diagnostics/v135-verification.json). **476 checks passed** in 229.811 seconds, including a small training/resume smoke test and default-size backward/optimizer checks. The idle RTX 4050 batch-12 check passed in **2.334 seconds**, with **793 MiB peak allocated / 850 MiB reserved**. These are one-update measurements, not full-training speed estimates. Rerun CPU checks with `python -m diagnostics.run_v135_checks`.

## V13.4 model

V13.4 uses **19,955,270 total parameters**, or **19,955,267 trainable parameters** with the documented fixed thresholds. It retains three residual CNN stacks but uses **four independent two-layer BiGRUs**: frame, pedal, offset and onset. Pedal and offset share the middle CNN output, then process it independently.

```text
Short FFT 2048 → Linear → 512 ─┐
Long FFT 8192  → Linear → 512 ─┴→ concatenate / project to 512
                                  ├→ frame residual CNN → frame BiGRU → LayerNorm 384 → CNN 288 → frame / velocity
                                  ├→ middle residual CNN ─┬→ pedal BiGRU → LayerNorm 384 → CNN 288 → three pedal linears
                                  │                       └→ offset BiGRU → LayerNorm 384 → CNN 288 → offset
                                  └→ onset residual CNN → onset BiGRU → LayerNorm 384 → CNN 288 → onset
```

Compute the shared middle residual CNN **once per forward pass**, then feed its identical tensor into both pedal and offset GRUs. Recomputing it twice would apply different dropout masks. Each GRU has **192 units per direction**, with independent weights and LayerNorm. Each output CNN receives only its own normalized 384-feature GRU output. No raw-CNN bypass surrounds a GRU; additions inside the `512→1024→512` residual CNNs remain. Four independent output CNNs use `384→288`, kernel 3, padding 1, eight-group GroupNorm, GELU and dropout **0.2**.

Frame and velocity share the frame output CNN and have independent `288→88` linears. Pedal activity, onset and offset share the pedal output CNN and use three `288→1` linears. Offset and onset each have an independent CNN and `288→88` linear. The seven output tensor names remain unchanged.

Full-spectrum FFT preprocessing, centered Hann windows, constant padding, amplitude scaling and `log1p` remain. FFT contexts are **128 ms / 512 ms**; the **320-sample / 20 ms hop** produces **201 aligned frames** per four-second window. Sustain-extended targets, triangular event labels, duplicate suppression, timing refinement, losses and equal pitch weights continue. Existing width/depth, short/long FFT and backend controls remain; the configuration stores both FFT sizes and has no single `fft_size` field. FAN-specific flags stay unsupported.

Use the V13.4 rows for **100 initial / 50 additional epochs**, fixed frame/onset/offset thresholds **0.5 / 0.5 / 0.5**, **batch 12 × accumulation 1**, augmentation and 32 windows per recording. Best checkpoints minimize **validation F1–F5 AvgF loss**. Recognizer LR starts at **0.0003**, halves after **15 consecutive non-improving epochs**, and early stopping remains disabled. Omitting `--fixed-thresholds` retains learned-threshold behavior. The unchanged dataset supplies **4,192 windows / 350 microbatches / 350 optimizer updates** per epoch.

After training, tune cutoffs on validation recordings and evaluate the chosen settings on test recordings:

| Action | Command |
| --- | --- |
| Tune on validation | `python -m piano_ml evaluate --data data/maestro --checkpoint checkpoints/piano-v13.4.pt --split validation --full-recordings --tune-thresholds --calibrate-output checkpoints/piano-v13.4-tuned.pt --output diagnostics/piano-v13.4-tuning.json --device auto` |
| Final test evaluation | `python -m piano_ml evaluate --data data/maestro --checkpoint checkpoints/piano-v13.4-tuned.pt --split test --full-recordings --selection-metric note_f1 --output diagnostics/piano-v13.4-test.json --device auto` |

Tuning selects duration-aware decoded note F1 using validation recordings only, writing a separate inference checkpoint. Use `piano-v13.4-tuned.pt` in the app afterward; resume training from the original `.last.pt`. The test command performs no threshold search. See the [fixed-threshold workflow](#fixed-threshold-experiment) for candidate grids, tolerances and resume rules. Full-recording tuning uses Keep center with 0.5 seconds of context on each side; different overlap/blending can change optimal cutoffs.

V13.4 saves `piano-v13.4.pt`, `.last.pt` and `.history.jsonl`, with model version **13.4**, checkpoint format **29**, sample rate **16000** and hop **320**. Start fresh or initialize from a compatible V13.4 checkpoint only; older models resume their own architectures. Desktop discovery, version display, inference/evaluation, playback and all three overlap methods support V13.4. See [the V13.4 reference](docs/model-v134.md) for the parameter budget and configuration.

**Verification:** 432 CPU checks passed, including 38 V13.4 checks and 394 older-model/shared regressions. Coverage includes exact counts, one shared middle-CNN calculation, identical pedal/offset GRU inputs, independent recurrent gradients, checkpoint resume, fixed thresholds, tuning, batch-12 training, losses, AvgF selection, LR timing, sustain, overlap and app discovery. See [the verification report](diagnostics/v134-verification.json).

A short synthetic **RTX 4050 Laptop GPU** check passed with fixed thresholds and **batch 12 × accumulation 1**: one microbatch, 12 four-second examples and one AdamW update took **3.469 seconds**, including gradient checks. Peak PyTorch allocation was **777.2 MiB**, with **806.0 MiB reserved**; CUDA/context and other-process overhead are excluded. This does not measure full-epoch runtime or establish a speed comparison. See [the GPU smoke report](diagnostics/v134-gpu-smoke.json).

Full training and recognition-quality comparisons follow separately. Separating recurrent paths does not establish improved accuracy or faster training.

## V13.3 model

V13.3 restores **short FFT 2048 / long FFT 8192** and uses **19,952,582 total parameters**, or **19,952,579 trainable parameters** with the documented fixed thresholds. The three independent recurrent paths remain, with output CNNs reading only their normalized GRU features.

```text
Short FFT 2048 → Linear → 512 ─┐
Long FFT 8192  → Linear → 512 ─┴→ concatenate / project to 512
                                  ├→ frame residual CNN → two-layer BiGRU → LayerNorm 448 → CNN 288 → frame / velocity
                                  ├→ duration residual CNN → two-layer BiGRU → LayerNorm 448 → offset CNN 288 / pedal CNN 288 → linears
                                  └→ onset residual CNN → two-layer BiGRU → LayerNorm 448 → CNN 288 → onset
```

Each residual CNN uses `512→1024→512` with its internal residual addition preserved. Each BiGRU has **224 units per direction** and independent weights/normalization. Four output CNNs use `448→288`, kernel 3, padding 1, eight-group GroupNorm, GELU and dropout. No separate raw-CNN bypass or concatenation surrounds any GRU. Frame/velocity share the frame CNN; offset and pedal have independent CNNs on duration context; the pedal CNN feeds activity, onset and offset scalar linears. Onset uses its own recurrent path and CNN. Seven output tensors remain.

Full-spectrum FFT preprocessing, centered Hann windows, constant padding, amplitude scaling and `log1p` remain. The FFT contexts are **128 ms / 512 ms**, and the **320-sample / 20 ms hop** produces **201 aligned frames** per four-second window. Sustain targets, triangular event labels, duplicate suppression, timing refinement, losses and equal pitch weights continue. `--short-fft` and `--long-fft` are available again; V13.3 stores both sizes and has no single `fft_size` field. FAN-specific flags remain unsupported.

The new rows request **100 initial / 50 additional epochs**, fixed frame/onset/offset thresholds **0.5 / 0.5 / 0.5**, **batch 12 × accumulation 1**, augmentation and 32 windows per recording. Best checkpoints minimize **validation F1–F5 AvgF loss**. Recognizer LR starts at **0.0003**, halves after **15 consecutive non-improving epochs**, and early stopping stays disabled. Omitting the fixed-threshold flag retains learned-threshold behavior. The unchanged dataset supplies **4,192 windows / 350 microbatches / 350 optimizer updates** per epoch at these settings.

After training, tune cutoffs using validation recordings and evaluate the chosen settings on test recordings:

| Action | Command |
| --- | --- |
| Tune on validation | `python -m piano_ml evaluate --data data/maestro --checkpoint checkpoints/piano-v13.3.pt --split validation --full-recordings --tune-thresholds --calibrate-output checkpoints/piano-v13.3-tuned.pt --output diagnostics/piano-v13.3-tuning.json --device auto` |
| Final test evaluation | `python -m piano_ml evaluate --data data/maestro --checkpoint checkpoints/piano-v13.3-tuned.pt --split test --full-recordings --selection-metric note_f1 --output diagnostics/piano-v13.3-test.json --device auto` |

Tuning selects duration-aware decoded note F1 and writes a separate inference checkpoint. Use `piano-v13.3-tuned.pt` in the app after tuning; resume training from the original `.last.pt`. Test evaluation performs no threshold search. See the [fixed-threshold workflow](#fixed-threshold-experiment) for candidate grids, duration tolerances and resume rules. Full-recording tuning uses Keep center with 0.5 seconds of context on each side; changing overlap/blending can change the best cutoffs.

V13.3 saves `piano-v13.3.pt`, `.last.pt` and `.history.jsonl`, with model version **13.3**, checkpoint format **28**, sample rate **16000** and hop **320**. Start fresh or initialize from a compatible V13.3 checkpoint only; older models resume their own architectures. Desktop discovery, version display, inference/evaluation, playback and all three overlap methods support V13.3. See [the V13.3 reference](docs/model-v133.md) for the parameter budget and configuration.

**Verification:** 394 CPU checks passed, including 37 V13.3 checks and 357 older-model/shared regressions. Coverage includes exact counts, normalized-GRU-only routing, waveform independence with zeroed recurrent contexts, internal CNN residuals, gradients, checkpoint resume, fixed thresholds, tuning, batch-12 training, losses, AvgF selection, LR timing, sustain, overlap and app discovery. See [the verification report](diagnostics/v133-verification.json).

The bounded **batch-12 / accumulation-1 GPU check was not launched because the GPU was active**: 35% utilization and 1,630 MiB already used. No V13.3 GPU memory/runtime measurement or batch-12 fit is established by that attempt. See [the GPU check report](diagnostics/v133-gpu-smoke.json); rerun `python -m diagnostics.v133_gpu_smoke` when the GPU is idle.

Full training and recognition-quality comparison follow separately; removing the bypasses does not establish faster training or improved accuracy.

## V13.2 model

V13.2 uses one **4096-sample FFT** in place of V13.1's short/long pair. All three recurrent paths and their widths remain unchanged, reducing the total to **18,051,942 parameters**, or **18,051,939 trainable parameters** with the documented fixed thresholds.

```text
16 kHz audio → STFT 4096 → Linear 2049→512 → shared Linear 512→512
                                                   ├→ frame residual CNN ────┬→ BiGRU → LayerNorm 384 ─┐
                                                   │                          └──── raw bypass 512 ──────┴→ concat 896 → CNN 256 → frame / velocity
                                                   ├→ duration residual CNN ─┬→ BiGRU → LayerNorm 384 ─┐
                                                   │                          └──── raw bypass 512 ──────┴→ concat 896 → offset CNN 256 / pedal CNN 256 → linears
                                                   └→ onset residual CNN ────┬→ BiGRU → LayerNorm 384 ─┐
                                                                              └──── raw bypass 512 ──────┴→ concat 896 → CNN 256 → onset
```

The spectral encoder and shared projection each use LayerNorm, GELU and dropout after their linear layer. The FFT retains its full 2049 magnitude bins, centered Hann window, constant padding, fixed amplitude scaling by `4096/2`, float32 processing and `log1p(10 × magnitude)`. The FFT context is **256 ms**. Prediction hop remains **320 samples / 20 ms**, with **201 aligned frames per four-second window**.

Each independent residual CNN uses `512→1024→512`; each two-layer BiGRU uses **192 units per direction**. Its normalized 384 features concatenate with its own raw 512-feature residual output. Four independent output CNNs use `896→256` and retain the frame/velocity, offset, pedal and onset routing. Sustain targets, triangular note-event labels, duplicate suppression, timing refinement, seven output heads and losses are unchanged. `--short-fft` and `--long-fft` are rejected for V13.2; its checkpoint records a fixed `fft_size=4096` and contains no dual-FFT modules or configuration fields.

Use the V13.2 table rows for **100 initial / 50 additional epochs**, fixed frame/onset/offset thresholds **0.5 / 0.5 / 0.5**, **batch 12 × accumulation 1**, four-second windows, augmentation and 32 windows per recording. Best checkpoints minimize **validation F1–F5 AvgF loss**. Recognizer LR starts at **0.0003**, halves after **15 consecutive non-improving epochs**, and early stopping remains disabled. Omitting `--fixed-thresholds` retains the existing learned-threshold mode. The dataset remains unchanged, supplying **4,192 windows / 350 optimizer updates** per epoch at the documented settings.

After training, tune thresholds on validation recordings and evaluate the chosen settings on test recordings:

| Action | Command |
| --- | --- |
| Tune on validation | `python -m piano_ml evaluate --data data/maestro --checkpoint checkpoints/piano-v13.2.pt --split validation --full-recordings --tune-thresholds --calibrate-output checkpoints/piano-v13.2-tuned.pt --output diagnostics/piano-v13.2-tuning.json --device auto` |
| Final test evaluation | `python -m piano_ml evaluate --data data/maestro --checkpoint checkpoints/piano-v13.2-tuned.pt --split test --full-recordings --selection-metric note_f1 --output diagnostics/piano-v13.2-test.json --device auto` |

Validation tuning selects duration-aware decoded note F1 and writes a separate inference checkpoint. Select `piano-v13.2-tuned.pt` in the app after tuning; resume training from the original `.last.pt`. The test command performs no search. See the [fixed-threshold workflow](#fixed-threshold-experiment) for candidate grids, duration tolerances and resume rules. Full-recording tuning uses Keep center with 0.5 seconds of context per side; changing overlap/blending can change the best cutoffs.

V13.2 saves `piano-v13.2.pt`, `.last.pt` and `.history.jsonl`, with model version **13.2**, checkpoint format **27**, fixed FFT size **4096**, sample rate **16000** and hop **320**. Start fresh or initialize from a compatible V13.2 checkpoint only. Earlier checkpoints resume their saved architectures and timing. Desktop discovery, version display, evaluation, playback and all three overlap methods support V13.2. See [the V13.2 reference](docs/model-v132.md) for the parameter budget and configuration.

**Verification:** 357 CPU checks passed, including 37 V13.2 checks and 320 older-model/shared regressions. Coverage includes exact counts, single-FFT preprocessing, branch gradients/bypasses, checkpoint resume, fixed thresholds, tuning, accumulation, losses, AvgF selection, LR timing, sustain, overlap and desktop discovery. See [the verification report](diagnostics/v132-verification.json).

A bounded batch-6 GPU check was **not launched because the GPU was active** (27% utilization, 1,665 MiB already used). No V13.2 GPU memory/runtime measurement is claimed. See [the GPU check report](diagnostics/v132-gpu-smoke.json); rerun `python -m diagnostics.v132_gpu_smoke` when the GPU is idle.

Full training and recognition-quality comparison follow separately; the smaller frontend does not establish improved accuracy or speed.

## V13.1 model

V13.1 uses **19,888,998 total parameters** and three independent residual-CNN / two-layer BiGRU paths. All paths receive the same fused short/long FFT features. Frame and velocity use the frame path; offset and pedal share the duration path; onset uses its own path.

```text
Short FFT 2048 → Linear → 512 ─┐
Long FFT 8192  → Linear → 512 ─┴→ concatenate / project to 512
                                  ├→ frame residual CNN ────┬→ BiGRU → LayerNorm 384 ─┐
                                  │                          └──── raw bypass 512 ──────┴→ concat 896 → CNN 256 → frame / velocity
                                  ├→ duration residual CNN ─┬→ BiGRU → LayerNorm 384 ─┐
                                  │                          └──── raw bypass 512 ──────┴→ concat 896 → offset CNN 256 / pedal CNN 256 → linears
                                  └→ onset residual CNN ────┬→ BiGRU → LayerNorm 384 ─┐
                                                             └──── raw bypass 512 ──────┴→ concat 896 → CNN 256 → onset
```

Each BiGRU has **192 units per direction**, with independent weights and normalization. Residual blocks use `512→1024→512` temporal convolutions. Each concatenation contains normalized GRU features followed by that path's unmodified residual-CNN output. Four independent output CNNs use `896→256`, kernel 3, GroupNorm, GELU and dropout. The frame CNN feeds frame/velocity linears; the duration path has separate offset and pedal CNNs; the pedal CNN feeds activity, onset and offset scalar heads. No FAN layers are present.

Both full-spectrum FFT branches retain the **320-sample / 20 ms hop**, centered Hann windows, amplitude scaling and `log1p` preprocessing. Four seconds produces **201 aligned frames** for every head. V13's sustain-extended durations, 40 ms triangular event targets, duplicate suppression, ±10 ms local interpolation, loss components and equal pitch weights continue.

The new start command above trains **19,888,995 recognition parameters** with `--fixed-thresholds 0.5 0.5 0.5`; its three threshold parameters are stored but frozen. Best checkpoints still minimize **validation F1–F5 AvgF loss**, with fixed-cutoff decoded note scores and comparable frame BCE in the logs. Recognizer LR starts at **0.0003** and halves after **15 consecutive non-improving epochs**; early stopping remains disabled. Omitting `--fixed-thresholds` retains learned thresholds and their existing separate LR.

Use the V13.1 rows for **100 initial / 50 additional epochs**, **batch 12 × accumulation 1**, augmentation and 32 windows per recording. Resume restores the fixed thresholds automatically. The current dataset still supplies **4,192 windows / 350 optimizer updates** per epoch. The dataset and validation sampling were not changed for this version.

After training, tune cutoffs on validation recordings and evaluate the selected settings on test recordings:

| Action | Command |
| --- | --- |
| Tune on validation | `python -m piano_ml evaluate --data data/maestro --checkpoint checkpoints/piano-v13.1.pt --split validation --full-recordings --tune-thresholds --calibrate-output checkpoints/piano-v13.1-tuned.pt --output diagnostics/piano-v13.1-tuning.json --device auto` |
| Final test evaluation | `python -m piano_ml evaluate --data data/maestro --checkpoint checkpoints/piano-v13.1-tuned.pt --split test --full-recordings --selection-metric note_f1 --output diagnostics/piano-v13.1-test.json --device auto` |

Tuning selects duration-aware note F1, requiring matching pitch/onset and an offset within `max(50 ms, 20% of reference duration)`. It saves a separate inference checkpoint; the original best/latest files remain available for training. Use `piano-v13.1-tuned.pt` in the app after tuning. The test command performs no threshold search. See the [fixed-threshold workflow](#fixed-threshold-experiment) for candidate grids, reference metrics and resume rules. Full-recording tuning uses Keep center with 0.5 seconds of context per side; different app overlap settings can change the best cutoffs.

V13.1 saves `piano-v13.1.pt`, `.last.pt` and `.history.jsonl`, with model version **13.1**, checkpoint format **26**, and explicit 16 kHz / 320-sample timing. Start fresh or initialize from a compatible V13.1 checkpoint. Older models resume their saved structures. Desktop discovery, version display, evaluation, playback and all three overlap methods support V13.1. See [the V13.1 reference](docs/model-v131.md) for the parameter budget and configuration rules.

**Verification:** 320 CPU checks passed, including 34 V13.1 checks and 286 older-model/shared regressions. These cover exact parameter counts, every branch's gradients and bypass, checkpoint resume, fixed thresholds, validation tuning, accumulation, loss reporting, AvgF selection, LR timing, sustain, overlap and desktop discovery. See [the verification report](diagnostics/v131-verification.json).

A short synthetic **RTX 4050 Laptop** check passed with fixed thresholds and **batch 6 × accumulation 2**: two microbatches, 12 samples and one optimizer update took **4.347 seconds**, including gradient checks. Peak PyTorch allocation was **482.3 MiB**, with **552.0 MiB reserved**; CUDA/context and other-process overhead are excluded. This does not measure full-epoch runtime. See [the GPU smoke report](diagnostics/v131-gpu-smoke.json).

Full training and recognition-quality comparison follow separately; this structure does not establish improved accuracy or speed.

## V13 model

V13 uses **19,958,182 parameters** and independent recurrent paths for frame/velocity and event predictions. Both paths receive the same fused short/long FFT features, but have separate residual CNN and BiGRU weights.

```text
Short FFT 2048 → Linear → 576 ─┐
Long FFT 8192  → Linear → 576 ─┴→ concatenate / project to 576
                                  ├→ left residual CNN ─┬→ two-layer BiGRU → LayerNorm 512 ─┐
                                  │                     └────────── raw bypass 576 ─────────┴→ concat 1088 → CNN 256 → frame / velocity
                                  └→ right residual CNN ┬→ two-layer BiGRU → LayerNorm 512 ─┐
                                                        └────────── raw bypass 576 ─────────┴→ concat 1088 → three CNNs 256 → onset / offset / pedal
```

Each BiGRU has **256 units per direction**. Each bypass is concatenated after GRU normalization; no projection, normalization or activation is added to the bypass. The frame CNN is shared by frame/velocity linears. Onset, offset and pedal each have independent CNNs; the pedal CNN feeds activity, onset and offset scalar heads. `--head-width 256` controls the output width of all four CNNs. Both GRU depth and residual-block count apply to both paths while keeping their weights independent.

The full-spectrum FFT preprocessing, **320-sample / 20 ms hop**, **201 frames** per four-second input, sustain-extended targets, 40 ms triangular event targets, duplicate suppression and interpolation bounded to ±10 ms remain. Best checkpoints minimize validation **F1–F5 AvgF loss**. Training retains equal pitch weights, three learned global thresholds, LR **0.0003/0.003**, exact **15-epoch** LR patience and disabled early stopping.

Use the V13 start/resume rows above for **100 initial / 50 additional epochs**, with **batch 6 × accumulation 2**. The current 131 training recordings give **4,192 windows / 350 optimizer updates** at 32 windows per file. Dataset contents and validation sampling are unchanged.

V13 saves `piano-v13.pt`, `.last.pt` and `.history.jsonl`, with model version **13**, checkpoint format **25**, and explicit 16 kHz / 320-sample timing metadata. Start fresh or initialize from a compatible V13 checkpoint; older models retain their saved architecture on resume. Desktop selection, evaluation, playback and all three overlap methods support V13. See [the V13 reference](docs/model-v13.md).

Full training and recognition-quality comparison follow separately; the architecture change does not establish improved accuracy.

**Verification:** 252 CPU checks passed. A synthetic RTX 4050 batch-6 × accumulation-2 update passed in 2.170 seconds, with 454.3 MiB peak PyTorch allocation and 526.0 MiB reserved; CUDA/context and other-process overhead are excluded. Full-epoch runtime remains unmeasured. See [the V13 verification report](diagnostics/v13-verification.json).

## V12.9 model

V12.9 removes the short FFT from V12.7 and retains its downstream structure and widths. It has **18,896,878 trainable parameters**. The shared projection now accepts one 680-feature input. No short-FFT transform or encoder is constructed or saved.

```text
16 kHz audio → long STFT 8192 → linear 4097→680 → shared projection 680→680
                                                     ├→ left residual CNN → 2-layer BiGRU → frame / velocity
                                                     └→ right residual CNN ───────┐
                                                          GRU + right CNN → concat 1360 → onset / offset / three pedal heads
```

The long FFT covers **512 ms**. Its fixed **320-sample / 20 ms hop** produces **201 raw frames** for each output on four-second input; inference excludes duplicate endpoint frames, leaving 200 frames on an exact four-second recording’s stitched timeline. FFT scaling, centered Hann windows, constant padding and `log1p(10 × magnitude)` are preserved.

The two residual CNN paths, two GRU layers with 340 units per direction, normalized 680-feature recurrent output, raw right-CNN features and seven independent linears follow V12.7. Sustain targets, 40 ms triangular event labels, local interpolation bounded to ±10 ms, duplicate suppression, three learned global thresholds, equal pitch weights and minimum validation F1–F5 AvgF remain. Timing rules match V12.7, including three-frame release persistence, two-frame peak separation and two-frame pedal-event targets.

Start/resume commands above use **batch 6 × accumulation 2**, effective batch 12, with 100 initial / 50 additional epochs. The current 4,192 training windows give **350 optimizer updates per epoch**. LR starts at 0.0003/0.003 and halves after 15 consecutive non-improving epochs; early stopping is disabled. Dataset contents are unchanged.

Files are `piano-v12.9.pt`, `piano-v12.9.last.pt` and `piano-v12.9.history.jsonl`, with model version **12.9** / checkpoint format **24**. The 20 ms grid is saved explicitly. Start fresh or initialize from a compatible V12.9 checkpoint; older models resume their saved architectures and timing. Desktop discovery, inference, evaluation, playback and all three overlap methods support V12.9. See [the V12.9 reference](docs/model-v129.md).

Removing the short FFT changes the available attack-time features; faster training or better recognition requires measurement. Full training follows separately.

**Verification:** 225 CPU checks passed, including default-size forward/backward/AdamW, training/resume, timing, overlap, app support and older-model regressions. See [the V12.9 verification report](diagnostics/v129-verification.json).

## V12.8 model

V12.8 retains V12.7’s two FFT projections, independent residual CNN paths, two-layer BiGRU and seven direct linear heads. It changes the prediction grid to **10 ms**, with **20,058,318 parameters**. See [the V12.8 reference](docs/model-v128.md) for routing and the full timing table.

```text
16 kHz audio → short FFT 2048 + linear ─┐
            → long FFT 8192 + linear ──┴→ concatenate / project to 680
                                          ├→ left residual CNN → 2-layer BiGRU → frame / velocity
                                          └→ right residual CNN ───────┐
                                               GRU + right CNN → concat 1360 → onset / offset / three pedal heads
```

Both FFTs use a fixed **160-sample hop**. Four seconds produces **401 raw frames** per head; a four-second recording’s stitched timeline contains 400 frames, excluding the duplicate FFT endpoint. Inference crops, all three overlap methods, labels, calibration, decoding and full-recording AvgF evaluation share this grid. Loading models never changes the global legacy 320-sample hop.

| Timing rule | V12.8 |
| --- | --- |
| Note-onset / pedal-event peak separation | 4 frames / 40 ms |
| Default note-release persistence | 6 frames / nominal 60 ms |
| Binary pedal-event targets | 4 frames / nominal 40 ms |
| Frame-support neighborhood | −2 through +4 frames / −20 through +40 ms |
| Median smoothing | Kernel 5 / radius ±20 ms |
| Release-loss dilation | Kernel 9 / radius ±40 ms |
| Pedal-release fallback | 10 frames / 100 ms |
| Triangular event-target half-width | 40 ms |
| Duplicate consolidation | Within 60 ms, 75% valley criterion |
| Subframe interpolation | At most ±5 ms |

CNN kernel sizes remain unchanged, reducing their local context in milliseconds. FFT context remains **128/512 ms**; the GRU still processes four-second training windows. Longer sequences increase activation memory and computation; better recognition is not assumed.

Commands use **batch 6 × accumulation 2**, effective batch 12. The current 4,192 training windows produce **350 optimizer updates per epoch**. If batch 6 exceeds available VRAM, reduce the physical batch and increase accumulation; this changes the per-microbatch reductions and may change training behavior. No long training run is launched by adding the version.

V12.8 saves `piano-v12.8.pt`, `.last.pt` and `.history.jsonl`, model version **12.8** / format **23**. Start randomly or initialize from a compatible V12.8 checkpoint only; V12.7 initialization is rejected. Older checkpoints resume their original architecture and grid. Timing metadata is saved in checkpoints, history, evaluation and results. V12.8 validation signatures include the grid; historical signatures are preserved.

**Verification:** 198 unique CPU checks passed, including a default-size forward/backward/AdamW step. See [the verification report](diagnostics/v128-verification.json). The GPU was active, so batch-6 peak VRAM and runtime remain unmeasured.

## V12.7 model

```mermaid
flowchart TD
    A[16 kHz audio] --> B[Short STFT 2048 / Linear 1025 to 680 / LN / GELU / dropout]
    A --> C[Long STFT 8192 / Linear 4097 to 680 / LN / GELU / dropout]
    B --> D[Concatenate 1360 / Linear to 680 / LN / GELU / dropout]
    C --> D
    D --> E[Left residual CNN / 680 to 1360 to 680]
    D --> F[Right residual CNN / 680 to 1360 to 680]
    E --> G[Two-layer BiGRU / 340 per direction / LayerNorm 680]
    G --> H[Independent Linear 680 to 88 heads / frame and velocity]
    G --> I[Concatenate normalized GRU 680 plus raw right-CNN 680 / 1360]
    F --> I
    I --> J[Linear 1360 to 88 / onset]
    I --> K[Linear 1360 to 88 / offset]
    I --> L[Three Linear 1360 to 1 heads / pedal activity, onset, offset]
```

V12.7 removes the entire FAN stack and its projected skip. The raw right-CNN output connects directly to normalized GRU features through concatenation, with no intervening projection, normalization or activation. Frame and velocity linears read normalized GRU output directly; event linears read all 1360 concatenated features. Default dimensions are 680 acoustic features and 340 GRU units per direction, for **20,058,318 trainable parameters**. FAN-specific options and configuration fields are absent for V12.7; earlier versions retain them.

Sustain-extended durations, seven outputs, 40 ms triangular event targets, the `triangular_peaks_v1` decoder, three learned global thresholds, equal note weights and minimum F1–F5 validation AvgF selection continue. Four-second windows produce **201 frames** on the 20 ms grid. Commands use **batch 6 × accumulation 2**, effective batch 12: 4,192 windows give 699 microbatches and **350 optimizer updates per epoch**. Learning rates halve after 15 consecutive non-improving epochs; early stopping remains disabled.

Files are `piano-v12.7.pt`, `piano-v12.7.last.pt` and `piano-v12.7.history.jsonl`, with model version **12.7** and checkpoint format **22**. Start fresh or initialize from a compatible V12.7 checkpoint. Older checkpoints resume their saved architectures; cross-version initialization is rejected. See [the V12.7 reference](docs/model-v127.md) and [start/resume commands](#training-commands).

The dataset and all older commands are unchanged. Full training and recognition-quality comparison follow separately; improved speed or accuracy is not assumed.

## V12.6 model

```mermaid
flowchart TD
    A[16 kHz audio] --> B[Short STFT 2048 / Linear 1025 to 672 / LN / GELU / dropout]
    A --> C[Long STFT 8192 / Linear 4097 to 672 / LN / GELU / dropout]
    B --> D[Concatenate 1344 / Linear to 672 / LN / GELU / dropout]
    C --> D
    D --> E[Left residual CNN / 672 to 1344 to 672]
    D --> F[Right residual CNN / 672 to 1344 to 672]
    E --> G[Two-layer BiGRU / 336 per direction / LayerNorm 672]
    G --> H[Independent Linear 672 to 88 heads / frame and velocity]
    F --> I[LayerNorm / FAN 672 to 336 / LN / dropout / FAN 336 to 336 / LN / dropout]
    F --> J[Skip Linear 672 to 336 / bias]
    I --> K[Add / 336 features]
    J --> K
    G --> L[Concatenate GRU 672 plus residual-FAN 336 / 1008]
    K --> L
    L --> M[Linear 1008 to 88 / onset]
    L --> N[Linear 1008 to 88 / offset]
    L --> O[Three Linear 1008 to 1 heads / pedal activity, onset, offset]
```

V12.6 removes V12.5's post-GRU frame CNN and all three event CNNs. Frame and velocity linears read normalized GRU output directly. The event linears read concatenated GRU and residual-FAN features directly. The biased `672→336` skip starts at the raw right-CNN output and adds after the last FAN normalization/dropout, with no extra activation or normalization. Default dimensions are 672 acoustic features, 336 GRU units per direction and 336 FAN/event features, for **20,057,206 trainable parameters**.

Sustain-extended durations, seven outputs, 40 ms triangular event targets, the `triangular_peaks_v1` decoder, three learned global thresholds, equal note weights and minimum F1–F5 validation AvgF selection continue. Four-second windows produce **201 frames** on the 20 ms grid. The new commands use **batch 6 × accumulation 2**, effective batch 12: 4,192 windows give 699 microbatches and **350 optimizer updates per epoch**. Learning rates halve after 15 consecutive non-improving epochs; early stopping remains disabled.

Files are `piano-v12.6.pt`, `piano-v12.6.last.pt` and `piano-v12.6.history.jsonl`, with model version **12.6** and checkpoint format **21**. Start fresh or initialize from a compatible V12.6 checkpoint. Earlier checkpoints resume their saved architectures; cross-version initialization is rejected. See [the V12.6 reference](docs/model-v126.md) and [start/resume commands](#training-commands).

The dataset and all older commands are unchanged. Full training and recognition-quality comparison follow separately; improved speed or accuracy is not assumed.

## V12.5 model

```mermaid
flowchart TD
    A[16 kHz audio] --> B[Short STFT 2048 / Linear 1025 to 608 / LN / GELU / dropout]
    A --> C[Long STFT 8192 / Linear 4097 to 608 / LN / GELU / dropout]
    B --> D[Concatenate 1216 / Linear to 608 / LN / GELU / dropout]
    C --> D
    D --> E[Left residual CNN / 608 to 1216 to 608]
    D --> F[Right residual CNN / 608 to 1216 to 608]
    E --> G[Two-layer BiGRU / 304 per direction / LayerNorm 608]
    G --> H[Plain CNN 608 to 608 / frame and velocity linear heads]
    F --> I[LayerNorm / FAN 608 to 304 / LN / dropout / FAN 304 to 304 / LN / dropout]
    F --> J[Skip Linear 608 to 304 / bias]
    I --> K[Add / 304 features]
    J --> K
    G --> L[Concatenate GRU 608 plus residual-FAN 304 / 912]
    K --> L
    L --> M[Onset CNN / 912 to 304 / Linear88]
    L --> N[Offset CNN / 912 to 304 / Linear88]
    L --> O[Pedal CNN / 912 to 304 / Three Linear1]
```

The short and long STFTs retain their full spectra and now use separate per-frame linear projections, with no convolution or pooling inside either projection. Downstream routing follows V12.4, widened to 608 acoustic features, 304 GRU units per direction and 304 event features. The new `608→304` skip projects the raw right-CNN output and adds it **after the second FAN layer's normalization/dropout**, with no extra normalization or activation before concatenation. Event CNNs still receive **912 features**. The default model has **20,243,718 trainable parameters**, including **185,136** in the skip.

V12.5 keeps 40 ms triangular note-event targets, the `triangular_peaks_v1` decoder, sustain-extended durations, seven output heads, three learned global thresholds, equal note weights and minimum F1–F5 validation AvgF selection. Four seconds produces **201 frames** on the 20 ms grid. Commands retain physical batch 3 with accumulation 2; learning rates halve after 15 consecutive non-improving epochs and early stopping remains disabled.

The versioned files are `piano-v12.5.pt`, `piano-v12.5.last.pt` and `piano-v12.5.history.jsonl`, with model version **12.5** and checkpoint format **20**. Start fresh or initialize from a compatible V12.5 checkpoint. Older checkpoints resume their saved architectures; cross-version initialization is rejected. See [the V12.5 reference](docs/model-v125.md) and [start/resume commands](#training-commands).

The dataset and older training commands remain unchanged. Full training, GPU memory/runtime measurement and recognition-quality comparison follow separately; improved accuracy or speed is not assumed.

## V12.4 model

```mermaid
flowchart TD
    A[16 kHz audio] --> B[Short STFT 2048 / CNN / 576]
    A --> C[Long STFT 8192 / CNN / 576]
    B --> D[Concatenate / project to 576]
    C --> D
    D --> E[Left residual CNN / 576 to 1152 to 576]
    D --> F[Right residual CNN / 576 to 1152 to 576]
    E --> G[Two-layer BiGRU / 288 per direction / LayerNorm 576]
    G --> H[Plain CNN / frame and velocity linear heads]
    F --> I[FAN 576 to 288 / FAN 288 to 288]
    G --> J[Concatenate GRU 576 plus FAN 288 / 864]
    I --> J
    J --> K[Onset CNN / 864 to 288 / Linear88]
    J --> L[Offset CNN / 864 to 288 / Linear88]
    J --> M[Pedal CNN / 864 to 288 / Three Linear1]
```

This follows the new drawing: the left residual block precedes the BiGRU, the frame path has a plain temporal CNN, and recurrent features join the event path **after** the right path's FAN processing. The two residual paths have independent weights and both receive fused short/long FFT features. Velocity prediction is retained for piano playback. Default parameters total **19,909,894**, approximately 20 million.

V12.4 inherits V12.3's 40 ms triangular note-event targets, event BCE weighting, `triangular_peaks_v1` decoder, sustain-extended note durations, seven output heads, F1–F5 AvgF selection, three learned global thresholds and 3×2 accumulation commands. Four seconds still produces **201 frames** on the 20 ms grid. Early stopping remains disabled and learning rates halve after 15 consecutive non-improving epochs. Architecture changes alone do not establish improved accuracy or speed.

The files are `piano-v12.4.pt`, `piano-v12.4.last.pt` and `piano-v12.4.history.jsonl`, with model version **12.4** and checkpoint format **19**. Start from random weights or compatible V12.4 initialization; V12.3 checkpoints resume as V12.3. Cross-version initialization is rejected because the module routing and tensor shapes differ. See [the V12.4 reference](docs/model-v124.md) and [start/resume commands](#training-commands). The dataset and previous commands remain unchanged. Full training and a matched quality comparison follow separately.

Verified on **2026-10-19**: **89 checks passed**, covering exact parameters, default-size CPU forward/backward/AdamW, branch routing and isolation, real training/resume, accumulation, scheduling, timing policies, app/overlap and V12.3 regressions. Two optional CUDA unit tests were skipped because the GPU was in use. V12.4 GPU memory/runtime and recognition quality have not been measured. [Verification report](diagnostics/v124-verification.json).

## V12.3 model and timing

V12.3 preserves V12.2's routing and increases its acoustic, GRU and event widths by 1.5×. The frame residual CNN is `672→1344→672`; the parallel residual CNN is `576→1152→576`. Their event features concatenate to 1248 before FAN layers `1248→288→288` and independent onset, offset and pedal CNNs. The default has **19,907,878 parameters**. See [the diagram and parameter breakdown](docs/model-v123.md).

### Effective batch size 6

The V12.3 commands use **`--batch-size 3 --accumulation-steps 2`**. Each normal optimizer update combines gradients from six windows while only three windows occupy the GPU at once. Losses are weighted by actual sample counts within each group; an incomplete final group still updates correctly. Gradients are clipped and AdamW steps once per group. Nonlinear threshold and masked-loss reductions remain per microbatch, so this is not numerically identical to one physical batch of six.

`--accumulation-steps` defaults to 1 for a fresh run; resume restores its saved value unless overridden. The existing global `--batch-size` default remains 4, so use the complete V12.3 command above. With 131 training recordings and 32 windows each, an epoch contains **4,192 windows, 1,398 microbatches and 699 optimizer updates** at 3×2; the last update contains four windows. Validation remains 256 fixed windows.

Checkpoints record `training_config.batch_size`, `accumulation_steps` and nominal `effective_batch_size`; history adds per-epoch `optimizer_steps`, `microbatches`, `train_samples` and cumulative `optimizer_steps_total`. Reported losses remain unscaled microbatch means, and frame BCE remains element-weighted. Accumulation does not divide the displayed loss.

The short RTX 4050 6 GB check completed two real accumulated updates at the default model size in float32, with finite losses and gradients. See [the GPU report](diagnostics/v123-gpu-smoke.json). Direct batch 6 exceeded dedicated VRAM in the preliminary check and ran much slower; memory and speed depend on concurrent GPU use. No long training was launched.

### Between-frame timing and repeated notes

V12.3 samples note onset/offset targets as `max(0, 1 - abs(frame_time - event_time) / 0.04)` from unrounded, sustain-extended MIDI times. Triangle tails crossing window boundaries are retained; overlapping events use their maximum, with onset velocity following the strongest contribution and earlier event on ties. Frame and pedal targets stay binary. Event BCE uses the whole-term weight `1 + (event_weight - 1) * target`, preserving the soft target's pointwise optimum.

After overlap blending, the decoder collapses flat peaks and keeps the existing two-frame onset distance. Within 60 ms, a weaker candidate is removed only when the intervening valley stays at least 75% of the lower peak. Strongest-first selection avoids transitive merging. Distinct 40 ms peaks with a deep valley remain. Accepted onset/offset times use local triangular interpolation bounded to ±10 ms; flat peaks use their midpoint. No polynomial smoothing is applied across the timeline. This cannot eliminate every false strike or resolve every very fast repetition on a 20 ms grid.

The checkpoint's `event_policy` stores target mode, 40 ms half-width, loss weighting and decoder profile. Inference/results/evaluation also record the decoder policy. V12.3 training, calibration and app inference use this same profile. Missing metadata preserves legacy binary targets and grid decoding; older checkpoint structures and decoding remain available. Validation signatures include the new policy: **V12.3 and older AvgF loss values are not directly comparable**, even though both use F1–F5. Compare decoded note scores against identical MIDI references.

V12.3 uses `piano-v12.3.pt`, `piano-v12.3.last.pt` and `piano-v12.3.history.jsonl`, model version **12.3** and checkpoint format **18**. Start fresh or initialize from a compatible V12.3 checkpoint. Earlier checkpoints resume their own versions. Full training and matched recognition-quality comparison follow separately; increased capacity and timing changes do not guarantee an accuracy gain.

Verified on **2026-10-18**: **127 checks passed**, including default-size CPU forward/backward/AdamW, real training/resume, accumulation, target/decoder timing, app/overlap and older-model regressions. Two optional CUDA unit tests were skipped; the separate default-size GPU accumulation check passed. See [the verification report](diagnostics/v123-verification.json).

### Compare trained V12.2 and V12.3

After V12.3 has completed training, compare both checkpoints on the same official validation recordings:

| Comparison | Command |
| --- | --- |
| All available validation recordings | `python -m diagnostics.compare_v122_v123 --data data/maestro --v122 checkpoints/piano-v12.2.pt --v123 checkpoints/piano-v12.3.pt --device auto --output diagnostics/v122-v123-comparison.json` |
| First 60 seconds of three recordings | `python -m diagnostics.compare_v122_v123 --data data/maestro --v122 checkpoints/piano-v12.2.pt --v123 checkpoints/piano-v12.3.pt --device auto --max-files 3 --seconds 60 --output diagnostics/v122-v123-comparison-quick.json` |

The command uses sorted filenames, identical audio and overlap settings, shared sustain references and the existing clip-boundary exclusions. Each model keeps its own learned thresholds and saved decoder profile, recorded in the report. It reports onset F1, onset-plus-offset note F1, onset/offset timing MAE, duration errors, repeated-note recall, pedal metrics and runtime. `duplicate_event_count` counts same-pitch event pairs within 60 ms; genuine fast repetitions can also contribute, so a lower count alone does not establish an improvement. Repeated-note recall covers reference notes in same-pitch sequences with consecutive starts within 120 ms and uses unique onset matching. Missing, wrong-version or untrained checkpoints are rejected. This quality comparison has not been run for V12.3.

## V12.2 model

```mermaid
flowchart TD
    A[16 kHz audio] --> B[Short STFT 2048 / CNN / 384]
    A --> C[Long STFT 8192 / CNN / 384]
    B --> D[Concatenate / Linear to 384]
    C --> D
    D --> E[Two-layer BiGRU / 224 per direction / LayerNorm 448]
    D --> F[Parallel residual CNN / 384 to 768 to 384]
    E --> G[Frame residual CNN / 448 to 896 to 448]
    G --> H[Linear heads / frame activity and velocity]
    E --> I[Concatenate 448 plus 384 / LayerNorm]
    F --> I
    I --> J[FAN 832 to 192 / FAN 192 to 192]
    J --> K[Onset CNN / Linear88]
    J --> L[Offset CNN / Linear88]
    J --> M[Pedal CNN / Three Linear1]
```

V12.2 follows the drawing's routing: the frame/velocity path uses only recurrent features; the shared FAN combines recurrent and parallel-CNN features. Each of the three event CNNs has its own temporal convolution, GroupNorm, GELU and dropout, followed by its own linear output heads. Pedal activity, pedal onset and pedal offset share the pedal CNN. The default budget is **9,988,582 parameters**, just 0.12% above V12.1.

V12.1 already had separate final linear heads. The new task-specific CNNs may help onset, offset and pedal learn different cues, but the shared FAN/backbone still receives their combined training gradients. The routing and widths also change, so a quality difference between versions cannot be attributed solely to separating the CNNs. Full training and matched validation are required before claiming an improvement.

The FFT windows, 20 ms hop, four-second context, 201-frame output, seven output names, sustain targets, loss components, learned thresholds, F1–F5 AvgF selection and 15-epoch LR patience continue. V12.2 starts fresh or from a compatible V12.2 initialization and saves separate `piano-v12.2` files with model version 12.2 / checkpoint format 17. Earlier checkpoints resume their own architectures.

See [V12.2 structure and parameter budget](docs/model-v122.md) and the [training-command table](#training-commands).

Verified on **2026-10-17**: **87 checks passed**, including exact parameter count, default-size CPU forward/backward/AdamW, task-CNN gradient isolation, frame-only routing, sustain, checkpoint resume, AvgF/LR behavior, app/overlap compatibility and the comparison metrics. Two optional CUDA checks were skipped. [V12.2 verification report](diagnostics/v122-verification.json).

### Compare trained V12.1 and V12.2

After both best checkpoints have completed at least one training epoch, run:

| Comparison | Command |
| --- | --- |
| All available validation recordings | `python -m diagnostics.compare_v121_v122 --data data/maestro --v121 checkpoints/piano-v12.1.pt --v122 checkpoints/piano-v12.2.pt --device auto --output diagnostics/v121-v122-comparison.json` |
| First 60 seconds of three recordings | `python -m diagnostics.compare_v121_v122 --data data/maestro --v121 checkpoints/piano-v12.1.pt --v122 checkpoints/piano-v12.2.pt --device auto --max-files 3 --seconds 60 --output diagnostics/v121-v122-comparison-quick.json` |

Both models receive the same recordings, sorted by filename, with V11 sustain-extended references. Shared defaults are two-second overlap, **Keep center**, minimum note duration 0.04 seconds and three-frame release persistence; `--overlap-blend weighted` or `equal` applies the chosen method to both. Each checkpoint uses its own learned note thresholds, recorded in the report, without validation recalibration. Missing, wrong-version and untrained checkpoints are rejected before inference.

The JSON reports pooled onset F1, onset-plus-offset note F1, onset-matched duration MAE/signed error/duration ratio, pedal activity F1, pedal interval/onset/offset F1 and per-recording/total analysis time. Note and pedal events at artificial excerpt boundaries use the existing boundary exclusions; pedal activity uses all clip frames. Runtime excludes model loading and metric calculations but includes first-use effects, audio loading and decoding. The report records settings, checkpoint hashes, boundary exclusions and metric definitions. The main `evaluate` command continues to report its existing note/frame metrics; pedal metrics are provided by this comparison tool.

This is a comparison of trained checkpoints. Routing, widths, data and optimization history can affect results alongside the separate CNNs. This recognition-quality comparison has not been run in this task; the command requires trained checkpoints.

## V12.1 model

```mermaid
flowchart TD
    A[16 kHz audio] --> B[Short STFT 2048 / CNN / 384]
    A --> C[Long STFT 8192 / CNN / 384]
    B --> D[Concatenate / project to 384]
    C --> D
    D --> E[Two-layer BiGRU / 256 per direction / LayerNorm]
    D --> F[Parallel residual CNN / 384 to 768 to 384]
    E --> G[Concatenate 512 plus 384 / project to 384]
    F --> G
    G --> H[Frame residual CNN / linear heads]
    H --> I[Frame activity and velocity]
    G --> J[Two FAN layers / 384 to 256 to 256]
    J --> K[Temporal CNN / 256 to 256 / linear heads]
    K --> L[Onset / offset / pedal activity, onset and offset]
```

The parallel GRU and CNN outputs are concatenated before both output paths. The default has **9,976,422 parameters**, only **0.15% fewer than V12**. Both STFTs keep V12's centered Hann windows, 128 ms / 512 ms local contexts, full linear spectra and 20 ms hop. Four seconds produces 201 frames in all seven heads.

The event width is 256 to accommodate the added parallel residual CNN and post-FAN CNN within the same parameter budget. It must be at least 16 and divisible by eight for GroupNorm, including one-frame inputs. Existing `--feature-width`, `--hidden-size`, `--gru-layers`, FFT, event-FAN and frame-residual options remain available.

V12.1 keeps sustain-extended note targets, the three pedal outputs, equal note weights, five-beta AvgF loss, matching loss reporting and 15-epoch LR patience. Fresh runs use random weights; initialize only from a compatible V12.1 checkpoint. V12 checkpoints resume as V12. Native inference, app selection, all three overlap methods and playback support V12.1. Version metadata is `12.1`, checkpoint format `16`.

See [V12.1 structure and parameter budget](docs/model-v121.md) and the [training-command table](#training-commands). Full training and recognition-quality comparisons follow separately; the architecture change does not establish faster epochs or higher accuracy.

Verified on **2026-10-17**: **80 checks passed**, including the exact budget, default-size CPU forward/backward/AdamW, gradients throughout both parallel paths and both output branches, sustain, save/load/resume, AvgF selection, LR timing, app/overlap behavior and older-version compatibility. Two optional CUDA checks were skipped. [V12.1 verification report](diagnostics/v121-verification.json).

## V12 model

```mermaid
flowchart TD
    A[16 kHz mono audio] --> B[Short STFT 2048 / CNN / 384 features]
    A --> C[Long STFT 8192 / CNN / 384 features]
    B --> D[Concatenate 768 / project to 384]
    C --> D
    D --> E[Two-layer bidirectional GRU / 256 per direction / LayerNorm]
    E --> F[Residual CNN / 512 to 1024 to 512]
    F --> G[Linear heads / frame activity and velocity]
    E --> H[Concatenate GRU and short CNN / 896 features]
    B --> H
    H --> I[LayerNorm / FAN 896 to 768 / LayerNorm / dropout]
    I --> J[FAN 768 to 768 / LayerNorm / dropout]
    J --> K[Linear heads / onset and offset / pedal activity, onset and offset]
```

The default V12 has **9,991,654 trainable parameters**. Its short and long FFT/CNN branches retain V11.1's complete linear spectra, fixed amplitude scaling and **128 ms / 512 ms** local contexts. They share a **20 ms** frame grid; four seconds produces **201 frames** for each of the seven heads. The two-layer BiGRU provides temporal context before the output paths split.

Frame activity and velocity read the residual CNN. Onset, offset and all three pedal outputs read the FAN branch, which also receives short-CNN features through a direct connection. FAN learns periodic and nonperiodic transformations of those per-frame features. The seven heads produce logits independently; the existing decoder combines note activity and events. There is no additional pedal GRU or V11 cross-head conditioning in V12.

| Component | Trainable parameters |
| --- | ---: |
| Short FFT CNN | 706,944 |
| Long FFT CNN | 2,476,416 |
| Fusion projection and normalization | 296,064 |
| Two-layer BiGRU and output normalization | 2,169,856 |
| Frame residual CNN | 3,150,336 |
| Frame and velocity heads | 90,288 |
| Two FAN layers and normalization | 964,096 |
| Onset, offset and three pedal heads | 137,651 |
| Three learned global thresholds | 3 |
| **Total** | **9,991,654** |

V12 keeps V11's sustain-extended targets, three supervised pedal outputs and sustain decoder. Best-model selection minimizes validation AvgF loss over **F1–F5**, using equal pitch weights and three gradient-trained global thresholds. Learning rates begin at **0.0003** for recognition and **0.003** for thresholds; 15 consecutive non-improving epochs halve both, with the existing absolute `1e-6` improvement tolerance. Early stopping remains disabled.

Start with random weights or a compatible V12 checkpoint. Earlier checkpoints retain their saved structures when resumed and cannot initialize V12. The [training-command table](#training-commands) includes separate V12 files and every previous version. See [V12 structure, options and sustain behavior](docs/model-v12.md). Full training and recognition-quality comparison remain separate; fewer recurrent layers do not establish a speed or accuracy improvement.

Verified on **2026-10-16**: **80 checks passed**, covering the exact budget, default-size CPU forward/backward and optimizer step, all branch gradients, sustain, checkpoints/resume, AvgF selection, 15-epoch LR timing, app/overlap compatibility and preserved commands. Two CUDA checks were skipped while the GPU was in use. Checkpoint saves also retry brief Windows file locks before reporting failure. [V12 verification report](diagnostics/v12-verification.json).

## V11.1 model

```text
16 kHz audio
  ├─ Short STFT 2048 → CNN → 384 ──┐
  └─ Long STFT 8192 → CNN → 384 ───┘
       → fuse to 384
           ├─ four-layer bidirectional GRU (224 each direction)
           │    → residual CNN → frame / onset / offset / velocity
           └─ pedal bidirectional GRU → activity / onset / offset
```

**9,929,470 parameters**, about 3.2% fewer than V11. The long FFT covers the same **512 ms** as the replaced FAN; the short FFT covers **128 ms**. Both branches retain their complete linear frequency spectra, with independent CNNs, a shared 20 ms hop and 201 output frames for four seconds. V11's sustain targets, seven heads, equal pitch weights, learned global thresholds and F1–F5 AvgF selection remain in use. V11.1 starts fresh; a V11 checkpoint resumes V11 rather than changing architecture. See [V11.1 structure and parameter breakdown](docs/model-v111.md) and the [training-command table](#training-commands).

### Why the previous training progressed slowly

The [local V11 audit](diagnostics/v111-training-audit.json), taken after epoch 149, found:

| Observation | Interpretation |
| --- | --- |
| Recognizer LR reached `0.000001` at epoch 135, 300× below its initial value. | Late updates were small. The saved rule reduced after seven bad epochs; V11.1 waits 15. |
| Scheduler used relative `1e-4` improvement; best saving used absolute `1e-6`. | Small saved improvements could fail to reset the scheduler. New schedulers share the absolute tolerance. Explicit patience overrides now survive resume. |
| Best AvgF was **0.284590** at epoch 100; epoch 149 was **0.285032**. | Recognition had plateaued. A slower LR schedule alone cannot guarantee renewed improvement. |
| Train frame BCE fell **0.534 → 0.064**, validation **0.454 → 0.136**. | Optimization is working; the remaining generalization gap needs attention to data and note-duration errors. Active training data is only **4.37 hours** across 60 recordings. |
| Median training **247 s**, validation **8.8 s** per epoch. GRUs took about **83%** of measured forward-stage time; FAN about **1.5%**. | Recurrence dominates compute. The Windows nightly PyTorch build uses native GRUs because of the existing cuDNN crash safeguard. Full-spectrum long FFT/CNN processing can also be costly. |

Three sampled validation windows also showed overly short decoded notes; this is a small diagnostic sample. Continuous onset/offset targets and duration diagnostics remain useful follow-up experiments. The audit found no broken optimizer or missing recognizer gradients. Threshold learning intentionally detaches recognizer probabilities; the supervised losses still train the recognizer.

V11.1 changes the input representation and LR schedule. Faster epochs or higher recognition accuracy have not been established. Training from scratch and comparison on the same validation recordings are required. Existing V11 checkpoints and the running training process are left intact.

Verified on **2026-10-15**: **70 checks passed**, with one old CUDA regression check skipped while user training was active; V11.1's default CUDA forward/backward/optimizer check passed separately. Includes exact LR timing, resume policies, compatibility, sustain, evaluation, app selection and overlap. [Verification report](diagnostics/v111-verification.json).

## V11 model

```mermaid
flowchart TD
    A[16 kHz mono audio] --> B[Short STFT 2048 / CNN / 384 features]
    A --> C[Raw Hann windows 8192 / FAN / temporal CNN / 384 features]
    B --> D[Concatenate 768 / project to 384]
    C --> D
    D --> E[Four-layer bidirectional GRU / 224 per direction]
    E --> F[Residual CNN / 448 to 896 to 448]
    F --> G[Frame / onset / offset / velocity]
    D --> H[Separate pedal BiGRU / 64 per direction]
    H --> I[Pedal activity / onset / offset]
    I --> G
```

The FAN receives **8192 raw samples / 512 ms**, matching the former long FFT context. The short STFT uses **2048 samples / 128 ms**. Both branches use centered Hann windows, constant padding and the existing **320-sample / 20 ms hop**; four seconds produces **201 frames in all seven heads**. The default model has **10,256,830 parameters**, with the residual CNN after the four-layer GRU, as shown above. There is no CQT branch in V11.

**Sustain targets:** a note released while the pedal is down remains active until pedal release, capped by the next onset of the same pitch. These complete-performance durations are used for training frame/offset targets, validation references, staff display and playback. The separate pedal branch has activity, onset and offset supervision. Its event decoder uses activity **0.50**, onset **0.30**, offset **0.20**, a **100 ms** activity-release fallback and **60 ms** minimum pedal intervals. Already extended V11 notes are played without applying pedal extension again; pedal intervals remain in the saved result.

**AvgF:** V11's three gradient-trained global note thresholds and minimum validation AvgF loss use the per-pitch mean of **F1, F2, F3, F4, F5**, with the existing smooth decisions, equal pitch weighting, unsupported-pitch penalty and threshold regularization. Reports retain decoded note precision, recall and onset/offset F1, and add `note_macro_f12345` plus per-pitch F4/F5/F12345. Older versions retain F0–F3. Existing `note_f_avg` keeps its historical F0–F4 definition; it does not select the V11 best checkpoint.

V11 starts with random weights and saves `piano-v11.pt`, `piano-v11.last.pt` and `piano-v11.history.jsonl`. Resume restores its saved architecture, optimizer, scheduler and random state. V10.1-to-V11 initialization is rejected because architecture and target meanings differ. Early stopping remains disabled; training completes all requested epochs. The desktop app and local Python web app accept V11 checkpoints. The browser-only Site/exporter remains limited to its supported V8.1/V9 models.

**Recommendations:** F1–F5 places more weight on recall, so monitor false positives and decoded note durations alongside AvgF. A useful next experiment is continuous onset/offset regression targets with timing interpolation; V11 currently retains two-frame event labels. Evaluate both engines on the same recordings using the same sustain-duration definition before drawing accuracy conclusions. The new structure requires full training; smoke tests establish execution and compatibility.

See [V11 architecture, parameter breakdown and options](docs/model-v11.md) and the [training-command table](#training-commands).

Verified on **2026-10-14**: **31 V11 checks and 41 regression checks passed**, including CUDA optimization, sustain targets and playback, F1–F5 calculations, exact resume state, best-model selection, all overlap modes, app discovery and the preserved README commands. [Verification report](diagnostics/v11-verification.json).

## V10.1 model

```mermaid
flowchart TD
    A[16 kHz mono audio] --> B[Short STFT 2048 / 1025 frequency bins]
    B --> C[CNN / 200 features]
    A --> D[CQT / 3 bins per semitone]
    D --> E[8 harmonic channels / CNN / 200 features]
    C --> F[Concatenate 400 / project to 200]
    E --> F
    F --> G[Three residual CNN blocks / 200 to 400 to 200]
    G --> H[Two-layer bidirectional GRU / 128 per direction]
    H --> I[Frame / onset / offset / velocity / pedal]
```

**Harmonic stacking belongs to the CQT branch.** The short branch uses the full linear STFT magnitude spectrum, with a 2048-sample Hann window (**128 ms**) and **7.8125 Hz** bin spacing; it has no mel filter or harmonic stack. Both branches keep a **320-sample / 20 ms hop**, centered constant padding and **201 output frames for four seconds**.

The CQT branch retains V10's fixed filters and harmonic ratios **0.5, 1, 2, 3, 4, 5, 6, 7**. The old 8192-sample long mel-FFT branch is removed. STFT frequency pooling uses factors 2, 2, 2, 8; CQT pooling uses 2, 2, 2, 2. Both retain 17 frequency positions before projecting to 200 features.

| Component | Trainable parameters |
| --- | ---: |
| Short STFT CNN encoder | 406,104 |
| CQT harmonic CNN encoder | 407,112 |
| Fusion projection and normalization | 80,600 |
| Three residual CNN blocks | 1,445,400 |
| Bidirectional GRU | 549,888 |
| Output heads, sequence normalization and offset refinement | 165,881 |
| Global thresholds | 3 |
| **Total** | **3,054,988** |

V10.1 retains the existing supervised losses, three gradient-trained global thresholds, equal key weights, deterministic validation windows, minimum validation AvgF loss selection and disabled early stopping. Use the [training-command table](#training-commands) for all versions. See [V10.1 structure and verification](docs/model-v101.md) for preprocessing, options and compatibility. It requires fresh training; recognition improvement has not yet been measured.

## V10 model

```mermaid
flowchart TD
    A[16 kHz mono audio] --> B[CQT / 3 bins per semitone]
    B --> C[8 harmonic channels / CNN / 200 features]
    A --> D[Long FFT 8192 / 256 mel bands / CNN / 200 features]
    C --> E[Concatenate 400 / project to 200]
    D --> E
    E --> F[Three residual CNN blocks / 200 to 400 to 200]
    F --> G[Two-layer bidirectional GRU / 128 per direction]
    G --> H[Frame / onset / offset / velocity / pedal]
```

The CQT uses fixed, variable-length Hann filters from **A0 (27.5 Hz)** to below **8 kHz**. Harmonic channels align energy at **0.5×, 1×, 2×, 3×, 4×, 5×, 6× and 7×** each candidate frequency; missing frequencies are zero. Both branches preserve the **320-sample / 20 ms hop** and centered constant padding. Four seconds produces **201 frames per head**. There is no per-window amplitude normalization.

| Component | Trainable parameters |
| --- | ---: |
| CQT harmonic CNN encoder | 407,112 |
| Long FFT CNN encoder | 386,904 |
| Fusion projection and normalization | 80,600 |
| Three residual CNN blocks | 1,445,400 |
| Bidirectional GRU | 549,888 |
| Output heads, sequence normalization and offset refinement | 165,881 |
| Three global thresholds | 3 |
| **Total** | **3,035,788** |

The fixed CQT and harmonic stack add no trainable parameters. CNN channels are 16, 32, 64 and 96; pooling reduces only frequency and keeps the highest piano bins. `--feature-width` defaults to 200 and must be at least 16 and divisible by eight; `--hidden-size` defaults to 128. Existing GRU, long FFT, release and backend options apply. V10 keeps the current supervision, gradient-trained global thresholds and validation selection. See [V10 structure and verification](docs/model-v10.md) for filter lengths, harmonic indexing and compatibility. The new representation needs fresh training; recognition improvement has not been measured.

## V9 model and checkpoint selection

```mermaid
flowchart TD
    A[16 kHz mono audio] --> B[Short FFT 2048 / 128 mel bands]
    A --> C[Long FFT 8192 / 256 mel bands]
    A --> D[Centered raw Hann windows 2048]
    B --> E[Short CNN / 384 features]
    C --> F[Long CNN / 384 features]
    D --> G[FAN / LayerNorm / temporal CNN / 384 features]
    E --> H[Concatenate 1152 / project to 384]
    F --> H
    G --> H
    H --> I[Three independent residual CNN blocks]
    I --> J[Two-layer bidirectional GRU / 192 per direction]
    J --> K[Frame / onset / offset / velocity / pedal]
```

All three branches use a **320-sample / 20 ms hop**, centered constant padding and the same frame grid. Four seconds of audio produces **201 frames** per head, including the FFT endpoint; inference excludes duplicated endpoints when stitching. The raw branch preserves waveform amplitude and learns cosine, sine and nonperiodic features using the existing [FAN layer](https://github.com/YihongDong/FAN).

Each residual block applies `384 → 768 → 384` temporal convolutions with kernel 3, padding 1, eight-group GroupNorm and dropout 0.2, adds its input directly, then applies GELU. The two-layer BiGRU uses dropout 0.2. Frame predictions depend on onsets; offset refinement uses frame, onset and pedal probabilities. Pedal is supervised separately from key releases.

| Component | Trainable parameters |
| --- | ---: |
| Short and long FFT CNN encoders | 1,770,432 |
| Raw FAN, normalization and temporal CNN | 1,034,304 |
| Concatenation projection and normalization | 443,520 |
| Three residual CNN blocks | 5,318,784 |
| Bidirectional GRU | 1,331,712 |
| Output heads, sequence normalization and offset refinement | 269,305 |
| Three global thresholds | 3 |
| **Total** | **10,168,060** |

Defaults are feature width 384, GRU hidden size 192, two GRU layers, long FFT 8192 and dropout 0.2. `--feature-width` must be at least 16 and divisible by eight for V9. `--hidden-size`, `--gru-layers`, `--long-fft`, `--release-frames` and `--rnn-backend` remain available. The temporal `--fourier-modes` and `--fourier-layers` options belong to V8.1.

V9 retains V8.1's supervised losses, equal key weights, deterministic validation windows, gradient-trained global thresholds and minimum validation AvgF loss selection. Early stopping is disabled. See [V9 structure and verification](docs/model-v9.md). Recognition quality needs full training and a separate comparison.

### Shared threshold and pitch metrics

Three global thresholds—frame, onset and offset—are learned by gradient descent on training targets and shared across all 88 keys. Validation evaluates the current values once per epoch.

For each key with reference notes, validation computes:

```text
F_beta = (1 + beta²) * TP / ((1 + beta²) * TP + FP + beta² * FN)
pitch F0123 = (F0 + F1 + F2 + F3) / 4
note_macro_f0123 = mean(pitch F0123 across keys with reference notes)
```

F0 is precision, F1 balances precision and recall, and F2/F3 give recall more weight. These names describe F-beta metrics. Every supported key contributes equally; undefined scores are zero. False positives on keys without references remain in the micro metrics and per-key reports.

## V8.1 model reference

V8.1 retains V8's two FFT/CNN branches, FAN fusion, two learned temporal Fourier blocks and two-layer bidirectional GRU. Its structure remains **10,012,924 parameters**. The explicit [V8.1 start](#training-commands) and [resume](#training-commands) commands remain available. See [V8/V8.1 structure, parameter budget and verification](docs/model-v8.md) for the full diagram and earlier trial records.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| Missing `.last.pt` | Check `checkpoints/` for the actual filename and version. A latest checkpoint exists only after a completed epoch; start a fresh run if none exists. |
| Older-to-V10 initialization rejected | Start V10 fresh or use a compatible V10 checkpoint with `--init-from`. Use the preserved V9/V8.1 commands for those models. |
| V8.1-to-V9 initialization rejected | Start V9 fresh or use a compatible V9 checkpoint with `--init-from`. Resume V8.1 through its own checkpoint. |
| A previous run stopped early | Restart/resume with the updated trainer. Early stopping is removed; `--epochs` sets the training length. |
| New recordings are absent | Restart/resume training and omit `--max-files`. The startup message reports the recording count. |
| CUDA runs out of memory | Reduce `--batch-size` to 2 or 1. |
| Training takes longer after a download | More recordings add batches. Inspect `train_seconds` and `validation_seconds` in the history before changing settings. |
| Playback feels sluggish with many notes | Use Piano Notes Studio (`studio/`); its sheet and piano roll draw in the browser engine and do not redraw the page while playing. |
| Recurrent backend fails on Windows nightly PyTorch | `--rnn-backend auto` uses native GPU recurrence on those builds. Native recurrence may be slower. |
| Cannot play the result | Analyze audio or load result JSON first, then use **Play result** in the fixed bottom playback bar. Restore samples with `download-piano` if needed. |
| `Glyph ... missing from font(s) DejaVu Sans` | A chart filename or label uses a character outside the font. The app uses installed CJK font fallbacks; restart after updating. On systems without a CJK font, install one such as Noto Sans CJK. This warning affects text display. |
| WAV format error | Convert the input to uncompressed 16-bit PCM WAV. |

## Older models

V14.2 uses the dual 2048/8192 log-mel frontend, four independent residual-CNN/GRU paths, offset/frame correction, and the v13.8.1 gain recipe. V14.2 normally accepts compatible V14.2 initialization. Use `--init-v14` for the validated V14 warm start into V14.2. V14.1 and V14 each require compatible initialization from their own architecture. Explicit V13.8 commands without a training profile retain V13.8 augmentation.

V13.7, V13.6, and V13.5 require compatible initialization from their own architectures. V13.4 shares a middle residual CNN between the pedal and offset BiGRUs. V13.3 restores dual FFTs and feeds each output CNN normalized GRU features. V13.2 uses one fixed 4096-sample FFT, and V13.1 retains three independent recurrent paths. V13 through V13.4 each require same-version initialization.

V12.10 and V12.9 require compatible same-version initialization. V12.9 uses only the long FFT. V12.8 and V12.7 require same-version initialization even though their weight shapes match. V12.6, V12.5, V12.4, V12.3, V12.2, V12.1, V12, V11.1, V11, V10.1, V10, and V9 accept fresh or compatible same-architecture initialization. V8.1 accepts compatible V8 and V8.1 checkpoints.

Resuming restores the saved architecture. V8 and V8.1 training continues as V8.1. [Start and resume commands](#training-commands)

| Version | Architecture | Default selection metric |
| --- | --- | --- |
| V12.10 (current) | `onsets-dual-stft-separate-cnn-sustain` | `avgf_loss` (minimum) |
| V13.7 | `onsets-single-stft-four-residual-four-gru-sustain` | `avgf_loss` (minimum) |
| V13.6 | `onsets-single-stft-four-gru-plain-cnn-sustain` | `avgf_loss` (minimum) |
| V13.5 | `onsets-single-stft-four-gru-no-bypass-sustain` | `avgf_loss` (minimum) |
| V13.4 | `onsets-dual-stft-four-gru-no-bypass-sustain` | `avgf_loss` (minimum) |
| V13.3 | `onsets-dual-stft-triple-gru-no-bypass-sustain` | `avgf_loss` (minimum) |
| V13.2 | `onsets-single-stft-triple-gru-sustain` | `avgf_loss` (minimum) |
| V13.1 | `onsets-dual-stft-triple-gru-sustain` | `avgf_loss` (minimum) |
| V13 | `onsets-dual-stft-dual-gru-sustain` | `avgf_loss` (minimum) |
| V12.9 | `onsets-long-stft-linear-heads-sustain` | `avgf_loss` (minimum) |
| V12.8 | `onsets-dual-stft-linear-heads-sustain-10ms` | `avgf_loss` (minimum) |
| V12.7 | `onsets-dual-stft-linear-heads-sustain` | `avgf_loss` (minimum) |
| V12.6 | `onsets-dual-stft-linear-heads-fan-sustain` | `avgf_loss` (minimum) |
| V12.5 | `onsets-dual-stft-linear-pregru-residual-fan-sustain` | `avgf_loss` (minimum) |
| V12.4 | `onsets-dual-stft-pregru-residual-fan-sustain` | `avgf_loss` (minimum) |
| V12.3 | `onsets-dual-stft-separate-fan-sustain-large` | `avgf_loss` (minimum) |
| V12.2 | `onsets-dual-stft-separate-fan-sustain` | `avgf_loss` (minimum) |
| V12.1 | `onsets-dual-stft-parallel-fan-sustain` | `avgf_loss` (minimum) |
| V12 | `onsets-dual-stft-split-fan-sustain` | `avgf_loss` (minimum) |
| V11.1 | `onsets-dual-stft-sustain-recurrent` | `avgf_loss` (minimum) |
| V11 | `onsets-stft-fan-sustain-recurrent` | `avgf_loss` (minimum) |
| V10.1 | `onsets-stft-cqt-harmonic-recurrent` | `avgf_loss` (minimum) |
| V10 | `onsets-cqt-harmonic-recurrent` | `avgf_loss` (minimum) |
| V9 | `onsets-triple-residual-recurrent` | `avgf_loss` (minimum) |
| V8.1 | `onsets-fourier-recurrent` | `avgf_loss` (minimum) |
| V8 (compatible checkpoints) | `onsets-fourier-recurrent` | `note_macro_f0123` |
| [V7](docs/model-versions.md#version-7) | `onsets-multires-balanced` | `note_macro_f03` |
| [V6](docs/model-versions.md#version-6) | `onsets-multires-global` | `note_f_avg` |
| [V5](docs/model-versions.md#version-5) | `onsets-recurrent-global` | `note_f_avg` |
| [V4](docs/model-versions.md#version-4) | `onsets-recurrent` | `note_f_avg` |
| [V3](docs/model-versions.md#version-3) | `onsets-calibrated` | `note_f_avg` |
| [V2](docs/model-versions.md#version-2) | `onsets` | `note_f_avg` |
| [Frame baseline](docs/model-versions.md#frame-model) | `frame` | Frame `f1` |

[Older training commands and experiment history](docs/model-versions.md) include transfers, register thresholds, validation calibration and saved trial comparisons.

## Project files and checks

| Path | Contents |
| --- | --- |
| `piano_ml/` | Models, training, data loading, decoding, evaluation and app code. |
| `studio/` | Piano Notes Studio desktop app: Python server (`piano_studio/`), React interface (`web/`), launcher (`launcher/`), training dashboard pages (`web/src/dashboard/`). |
| `data/maestro/` | Official CSV metadata, paired recordings and download manifests. |
| `checkpoints/` | Best/latest models and training history. |
| `assets/` | Sampled piano sound and playback runtime. |
| `diagnostics/` | Data verification and model trial reports. |
| `docs/` | Detailed V12.10, V13.4, V13.3, V13.2, V13.1, V13, V12.9, V12.8, V12.7, V12.6, V12.5, V12.4, V12.3, V12.2, V12.1, V12, V11.1, V11, V10.1, V10, V9, V8/V8.1 and older-version references. |
| `tests/` | Automated checks. |

Run the checks:

| Step | Command |
| --- | --- |
| 1 | `python -m unittest discover -s tests -v` |

Design references: [Onsets and Frames](https://arxiv.org/abs/1710.11153), [Piano Transcription with Pedals](https://arxiv.org/abs/2010.01815), [Fourier Analysis Networks](https://arxiv.org/abs/2410.02675) and [Fourier Neural Operators](https://arxiv.org/abs/2010.08895).

## V13.8 model

512 Slaney log-mel bands feed directly into four independent residual CNN paths, with no input linear projections. FFT4096, Hann window, constant padding, magnitude/2048, Slaney area normalization (27.5-8000 Hz), then log1p(10*mel). Hop320 gives 201 frames in four seconds. Four CNN512-1024-512 paths, BiGRU224/direction and output CNN448-288 retain V13.7 routing. Total: 21,850,182 parameters; frozen-threshold trainable: 21,850,179. Format34. Feature width controls mel bands. Explicit V13.8 training uses fixed 0.5 thresholds by default; fresh auto training now selects V14.2. Existing losses, sustain, triangular targets, scheduling and dataset remain. Start/resume commands above preserve older versions. Use batch 6 accumulation2 if batch 12 exceeds memory. Accuracy requires measurement.

Validation calibration: `python -m piano_ml evaluate --data data/maestro --checkpoint checkpoints/piano-v13.8.pt --split validation --full-recordings --tune-thresholds --selection-metric note_f1 --calibrate-output checkpoints/piano-v13.8-tuned.pt --device auto`.

Incremental benchmark: `python -m piano_ml compare --data data/maestro --checkpoints checkpoints/piano-v13.8.pt --device auto`. This updates all-models while reusing older results.


## V13.8.1 random-volume training

V13.8.1 is a training-policy revision of V13.8, not a different neural network. The architecture remains `onsets-single-logmel-four-residual-four-gru-sustain`, format 34, with **21,850,182 total parameters** (21,850,179 trainable with thresholds frozen). The 512-band Slaney log-mel frontend and four residual-CNN/BiGRU paths remain identical, including all seven heads, sustain targets, triangular events and 20 ms timing.

Every sampled four-second training clip gets a new uniform dB draw in **[-12,+6]**, equivalent to about 0.251x through 1.995x amplitude. Existing training used [-6,+3] dB. The new profile **replaces** that gain step, after the unchanged occasional room reflections and noise. One constant gain covers the whole clip; note timings, pitches, velocities and pedal targets remain unchanged. Recordings on disk are untouched.

Requested gain is `10**(dB/20)`. Applied gain is the smaller of that and `0.98/max(abs(audio))` for non-silent clips. This uses the entire augmented clip to preserve waveform shape without hard clipping. Actual boost can be lower than requested, or even become attenuation for already-loud clips. Silence stays silent. The epoch console and history record requested/applied min, mean and max gain, augmented clip count and peak-limited fraction. These statistics stay on CPU and add no model forward passes.

Use the V13.8.1 start/resume rows in the training command table: **100 initial / 50 additional epochs**, seed 42, fixed thresholds 0.5, batch 12/accumulation1, LR 0.0003, 32 clips per recording, equal pitch weights and existing augmentation. Best AvgF (F1-F5) and best-note files remain independent. LR halves after 15 consecutive non-improving epochs; early stopping remains disabled. Batch6/accumulation2 is a memory fallback.

Files are `piano-v13.8.1.pt`, `.best-note.pt`, `.last.pt` and `.history.jsonl`. Resume restores profile and range; changing either requires a separate fresh experiment. `--no-augment` conflicts with this profile. `--gain-db MIN MAX` supports custom finite ordered ranges; keep separate output names for experiments. Legacy commands and old checkpoints without profile metadata keep the old augmentation behavior. No inference-time random gain or automatic velocity division is added. The desktop's experimental quiet-normalization switches remain independent.

For a reproducible comparison, prepare a frozen dataset manifest once (this hashes dataset files):

```powershell
python -c "from pathlib import Path; from piano_ml.experiments import dataset_snapshot; from piano_ml.comparison import write_json; write_json(Path('checkpoints/v13.8.1-dataset.json'), dataset_snapshot('data/maestro'))"
```

Append `--dataset-manifest checkpoints/v13.8.1-dataset.json` to both a fresh V13.8 control command and the V13.8.1 command. Keep seed, training budget, all other settings and decoding identical. Resume restores the manifest. Historical runs with different data or budgets are descriptive comparisons. The new range and peak protection both change, so a difference is not evidence for gain range alone; an optional V13.8.1 run with `--gain-db -6 3` isolates the range while retaining peak protection.

### Quiet-audio stress evaluation

This diagnostic runs **only when explicitly requested**. It is separate from ordinary validation, checkpoint selection and full-recording benchmark rankings. At each level it attenuates the whole original recording, uses stored thresholds and disables quiet normalization. No thresholds are retuned. Positive gain levels are rejected to avoid mixing clipping distortion with volume robustness. Probabilities are cached with checkpoint/audio/MIDI fingerprints, attenuation, overlap, timing and processing settings. Re-running the same command reuses those arrays.

```powershell
python -m piano_ml evaluate --data data/maestro --checkpoint checkpoints/piano-v13.8.pt --split validation --full-recordings --volume-stress-db 0 -6 -12 -18 --context-seconds 1 --overlap-blend weighted --output diagnostics/volume-stress/v13.8.json --device auto
python -m piano_ml evaluate --data data/maestro --checkpoint checkpoints/piano-v13.8.1.pt --split validation --full-recordings --volume-stress-db 0 -6 -12 -18 --context-seconds 1 --overlap-blend weighted --output diagnostics/volume-stress/v13.8.1.json --device auto
```

JSON and CSV report note precision/recall/F1, onset F1, offset MAE, pedal activity/down/up metrics, stitched frame BCE and onset-target-weighted velocity MSE (without the training loss's 0.5 multiplier). Missing velocity predictions or onset support yield null. Cached runtime is the original inference time, not cache-loading time. Each command evaluates only its named checkpoint; other models are not rerun. Normal training validation remains unaugmented.

For the ordinary comparison website, add only the new model to an existing completed report:

```powershell
python -m piano_ml compare --data data/maestro --checkpoints checkpoints/piano-v13.8.1.pt --device auto
```

The command adds V13.8.1 to **All models**, preserving other models’ existing scores. The dashboard discovers V13.8.1 history and shows its profile and gain summary; the architecture explorer shows the same V13.8 computation with the saved V13.8.1 training settings.

Later experiments can test smooth within-clip gain envelopes, independent background noise and mild microphone EQ. Keep them separate initially. Whole-clip gain preserves signal-to-noise ratio and does not solve every soft note hidden under a louder chord. No quality improvement is assumed before evaluation.

## V14 dual log-mel model

V14 (`onsets-dual-logmel-four-residual-four-gru-sustain`, checkpoint format **35**) replaces V13.8.1's single 4096-sample frontend with **2048- and 8192-sample FFTs**. Each produces **512 Slaney log-mel bands**, concatenated short first into **1024 values per frame**. The same concatenated tensor enters all four task CNNs directly; there is no learned encoder or fusion projection before them.

```text
16 kHz mono audio
  ├─ STFT2048 → scaled magnitude → Slaney mel512 → log1p ─┐
  └─ STFT8192 → scaled magnitude → Slaney mel512 → log1p ─┴─ concat1024
                                                               │
                 ┌──────────────────┬──────────────────┬────────┴─────────┐
                 ↓                  ↓                  ↓                  ↓
              Frame CNN          Pedal CNN         Offset CNN         Onset CNN
           1024→1024→512      1024→1024→512     1024→1024→512     1024→1024→512
                 ↓                  ↓                  ↓                  ↓
            2-layer BiGRU     2-layer BiGRU      2-layer BiGRU      2-layer BiGRU
             224/direction     224/direction      224/direction      224/direction
                 ↓                  ↓                  ↓                  ↓
             Norm → CNN         Norm → CNN         Norm → CNN         Norm → CNN
               448→288            448→288            448→288            448→288
                 ↓                  ↓                  ↓                  ↓
           Frame / velocity    Pedal/down/up          Offset             Onset
```

Both FFTs use centered Hann windows, constant padding, float32 magnitude divided by their own `FFT size / 2`, Slaney area-normalized filters over **27.5–8000 Hz**, and `log1p(10 × mel)`. Their acoustic windows span **128 ms / 512 ms**. The hop stays **320 samples / 20 ms**; a four-second input produces **201 frames** in all seven outputs.

Each first CNN block reduces the input width internally. Its main path is `Conv1d1024→1024(k3,p1) → GroupNorm8 → GELU → Dropout0.2 → Conv1d1024→512(k3,p1) → GroupNorm8 → Dropout0.2`. A separate biased `Conv1d1024→512(k1)` projects the residual skip. The result is `GELU(main + skip)`. There is no bypass around a GRU. Additional `--residual-blocks` use ordinary `512→1024→512` residual blocks. Each task has independently parameterized CNNs, GRU, normalization and output processing; only the spectrograms are shared.

| Component | Parameters |
| --- | ---: |
| Four input-aware residual CNNs | 20,992,000 |
| Four BiGRUs and output normalizations | 7,594,496 |
| Four output CNNs | 1,551,744 |
| Seven linear heads | 102,595 |
| Threshold parameters | 3 |
| **Total** | **30,240,838** |

With thresholds frozen, **30,240,835 parameters** train. These are the counts for one pre-GRU block per task; custom widths and depths change the count. `--feature-width` controls each branch's mel count and the CNN output width, so the concatenated input is twice that width. Defaults remain feature **512**, hidden **224**, head **288**, two GRU layers and dropout **0.2**. Existing `--short-fft` and `--long-fft` controls default to **2048/8192**. The saved model configuration records both FFT sizes and both mel counts; V14 has no single `fft_size` or FAN configuration.

Use the V14 command-table rows for **100 initial epochs / 50 additional epochs**, with **batch 6 × accumulation 2**, seed 42, fixed thresholds 0.5, LR 0.0003, minimum validation **F1–F5 AvgF loss**, and separate best-note checkpoint saving. LR halves after 15 consecutive non-improving epochs; early stopping remains disabled. The existing dataset, equal pitch weights, four-second training windows and 32 sampled clips per recording per epoch remain unchanged.

V14 defaults to the existing **`v13.8.1` training profile**, independently of its **model version 14**. The explicit start command includes the profile and `--gain-db -12 6`: each clip gets one random gain, with the existing effects and 0.98 peak protection, unchanged velocity labels and gain statistics. Explicit `--training-profile legacy` remains a separate augmentation experiment. Resume restores the saved profile/range and threshold policy. Older model commands and resumes keep their original behavior. V14 starts randomly or initializes from compatible V14 weights only.

Files are `piano-v14.pt`, `piano-v14.best-note.pt`, `piano-v14.last.pt` and `piano-v14.history.jsonl`. The desktop app and architecture explorer recognize V14; all overlap methods, sustain decoding, quiet normalization, velocity correction and sampled playback remain available.

After training, tune thresholds on validation recordings and save a separate inference checkpoint:

```powershell
python -m piano_ml evaluate --data data/maestro --checkpoint checkpoints/piano-v14.pt --split validation --full-recordings --context-seconds 1 --overlap-blend weighted --tune-thresholds --calibrate-output checkpoints/piano-v14.tuned.pt --output diagnostics/v14-calibration.json --device auto
```

To add only V14 to **All models**, preserving prior scores:

```powershell
python -m piano_ml compare --data data/maestro --checkpoints checkpoints/piano-v14.pt --device auto
```

The existing quiet-input diagnostic also accepts V14:

```powershell
python -m piano_ml evaluate --data data/maestro --checkpoint checkpoints/piano-v14.pt --split validation --full-recordings --volume-stress-db 0 -6 -12 -18 --context-seconds 1 --overlap-blend weighted --output diagnostics/volume-stress/v14.json --device auto
```

No long training, dataset replacement or full benchmark is run while implementing this version. The extra FFT and larger first CNNs change memory and computation; accuracy and speed require measurement.

## V14.6 normalized projected skips and cosine schedule

V14.6 (`onsets-dual-logmel-normalized-skip-orthogonal-coordinated-four-gru-sustain`, checkpoint format **41**) restores V14.4's **`1024 -> 1024 -> 512`** task-CNN bottleneck and `512`-input BiGRUs, replacing V14.4's unnormalized biased `1x1` skip with a bias-free `Conv1d(1024, 512, 1, bias=False)` followed by `GroupNorm(8, 512)`. Both residual branches are zero-centered and scale-matched before `GELU(main + skip)`, keeping learned cross-FFT fusion and avoiding V14.5's raw `1024`-wide recurrent overfitting. Total parameter count is **30,761,974** (**30,761,971** trainable with frozen thresholds). See the [full V14.6 reference](docs/model-v146.md).

```text
STFT2048 -> log-mel512 --+     Four independent frame/pedal/offset/onset paths
STFT8192 -> log-mel512 --+->1024-> main CNN 1024->1024->512 + skip Conv1x1(no bias)->GN8
                                  -> BiGRU input512, hidden224/direction x2 -> LN448
                                  -> output CNN448->288 -> seven linear heads
                                  -> existing offset correction, then frame correction
```

Fresh V14.6 training defaults to **0.004** first-kernel-3 orthogonal filter regularization, **0.001** decoupled AdamW weight decay on `ndim >= 2` weight tensors (`0.0` on biases and normalization parameters), a **5-epoch linear warmup + cosine LR decay (`3e-4 -> 1e-5` over `--lr-horizon 100`)**, and **decoded `note_f_avg` primary checkpoint selection** alongside independent `.best-note.pt` (`note_f1`) and epoch-by-epoch `avgf_loss` logging. Earlier architectures retain their exact saved schedulers, metrics, decay and orthogonal coefficients.

## V14.5 identity residual CNNs

V14.5 retains V14.4's dual log-mel frontend and frame/offset coordination, but each first task CNN becomes **`1024 -> 1024 -> 1024`** with an **unmodified input shortcut**. Remove the learned kernel-1 residual projection and feed 1024 features into each main GRU. The GRUs still use 224 units per direction, two layers and 448-feature outputs. The model has **37,710,838 total / 37,710,835 frozen-threshold trainable parameters**, a 22.60% increase over V14.4. See the [full V14.5 reference](docs/model-v145.md) for exact routing, dimensions, budget and compatibility.

```text
STFT2048 -> log-mel512 --+     Four independent frame/pedal/offset/onset paths
STFT8192 -> log-mel512 --+->1024-> identity residual CNN1024->1024->1024
                                  -> BiGRU input1024, hidden224/direction x2 -> LN448
                                  -> output CNN448->288 -> seven linear heads
                                  -> existing offset correction, then frame correction
```

Each first block computes `GELU(X + CNN(X))`. The shortcut has no parameters, normalization or dropout; the complete block still applies the post-addition GELU. `feature_width=512` controls each FFT's mel count, while task width is twice that value. `--cnn-hidden-width` defaults to 1024; additional residual blocks use `1024 -> 2048 -> 1024`. Existing models retain their original projected skips and dimensions.

The same first-kernel-3 filter-diversity policy now defaults to **0.006 for V14.5**. V14.4 retains 0.003 and V14.3 retains 0.001. Keep once-per-update regularization, per-path RMS cosine diagnostics and unchanged validation scores. This is soft kernel regularization, not hard orthogonalization. A separate **V14.5 0.003 control** command appears in both training tables, using an independent output prefix and otherwise identical settings.

Use the frozen 370-recording manifest, 32 four-second clips per recording, seed 42, uniform sampling, fixed 0.5 thresholds, the existing gain profile and loss/decoder policies. The selected recipe is batch 16 × accumulation1, with preflight-only OOM fallbacks 8 × 2 then 4 × 4. Documented starts request 100 epochs; resumes request 50 additional epochs. Compatible V14.5 initialization only; regularization changes require a separate run. No data, long training or benchmark changes are made during implementation.

A bounded local RTX4050 Laptop6GB check completed two FP32 batch16 × accumulation1 updates in **6.218 seconds total**, with **1,566.8 MiB peak allocated / 1,670.0 MiB reserved**. It used synthetic inputs and the Windows native GRU backend; retain Colab memory preflight. See [the measurement](diagnostics/v145-gpu-smoke.json).

After training, benchmark only the new **primary** checkpoint into **All models** to compare against V14.4's existing primary result:

```powershell
python -m piano_ml compare --data data/maestro --checkpoints checkpoints/piano-v14.5.pt --device auto
```

Keep best-note comparisons separate and match checkpoint roles. For a separately calibrated inference checkpoint:

```powershell
python -m piano_ml evaluate --data data/maestro --checkpoint checkpoints/piano-v14.5.best-note.pt --split validation --full-recordings --context-seconds 1 --overlap-blend weighted --tune-thresholds --calibrate-output checkpoints/piano-v14.5.tuned.pt --output diagnostics/v145-calibration.json --device auto
```

V14.4's held-out baseline is note F1 **0.731278**, onset F1 **0.894575**, offset MAE **123.908 ms** and offset P90 **320.102 ms**. A promising provisional result requires +0.01 absolute note F1, onset decline at most 0.005 and non-worsening offset MAE/P90, using unrounded values. Report pedal-event F1, duration bias and runtime too. Comparing V14.5 to V14.4 changes both capacity and regularization; the same-architecture 0.003 control isolates the coefficient's effect. Larger models and stronger penalties do not guarantee recognition improvements.

## V14.4 restored CNNs and stronger orthogonal regularization

V14.4 preserves V14.3's dual log-mel frontend, four independent task paths and offset/frame correction stages. Restore each first task CNN to **`1024 -> 1024 -> 512`**, retaining the biased `1024 -> 512` kernel-1 skip. The model has **30,759,926 total parameters**, or **30,759,923 trainable** with thresholds frozen: an **18.13%** increase over V14.3. See the [complete V14.4 reference](docs/model-v144.md) for the diagram, budget and regularization equation.

`--orthogonal-weight` defaults to **0.003 for V14.4**; V14.3 keeps **0.001**. The penalty still selects only the first kernel-3 convolution in each task path and runs once per optimizer update. History separates raw penalty, weighted contribution and supervised loss, and, when regularization is enabled, adds end-of-epoch per-path penalty and RMS off-diagonal filter cosine snapshots. No additional audio forward pass is needed. Validation AvgF and note-F1 checkpoint selection exclude regularization.

The documented single fresh run uses **batch 16 × accumulation1**, 100 initial epochs, fixed 0.5 thresholds, the frozen dataset manifest, seed 42, uniform sampling and 32 four-second clips per recording. Preflight memory before the long run; use **8 × 2**, then **4 × 4** if necessary, preserving effective batch 16. Existing targets, losses, gain augmentation, decoding, overlap, normalization, velocity correction and playback are retained. Resume restores saved settings; coefficient changes require a separate compatible initialization run. Cross-version initialization, including V14.3 weights and `--init-v14`, is rejected.

```text
STFT2048 -> log-mel512 --+     Four independent frame/pedal/offset/onset paths
STFT8192 -> log-mel512 --+->1024-> projected residual CNN1024->1024->512
                                  -> BiGRU224/direction x2 -> LN448
                                  -> output CNN448->288 -> seven linear heads
                                  -> existing offset correction, then frame correction
```

A bounded local RTX4050 Laptop6GB check passed two FP32 batch16/accumulation1 AdamW updates in **5.017 seconds total**, with **1,402.0MiB peak allocated / 1,490.0MiB reserved**. It used the Windows native GRU backend; this does not establish Colab T4/cuDNN memory use or full-epoch runtime. See [the measurement](diagnostics/v144-gpu-smoke.json).

After training, add only this checkpoint to **All models**, preserving completed comparisons:

```powershell
python -m piano_ml compare --data data/maestro --checkpoints checkpoints/piano-v14.4.best-note.pt --device auto
```

Calibrate on validation recordings into a separate inference checkpoint:

```powershell
python -m piano_ml evaluate --data data/maestro --checkpoint checkpoints/piano-v14.4.best-note.pt --split validation --full-recordings --context-seconds 1 --overlap-blend weighted --tune-thresholds --calibrate-output checkpoints/piano-v14.4.tuned.pt --output diagnostics/v144-calibration.json --device auto
```

V14.3's completed held-out result is note F1 **0.7171**, onset F1 **0.8873**, offset MAE **133.7 ms** and offset P90 **347.3 ms**. Compare V14.4 using the same 16-recording protocol. A provisional target is +0.01 absolute note F1, onset decline no greater than 0.005 and non-worsening offset MAE/P90. Width and regularization change together, so this single run cannot isolate their individual effects. Implementation does not launch long training or a full benchmark.

## V14.3 narrower CNNs and orthogonal regularization

V14.3 keeps V14.2's dual log-mel frontend, four task GRUs and both duration-coordination stages. Each first task CNN changes from `1024 -> 1024 -> 512` to **`1024 -> 768 -> 512`**, retaining its biased `1024 -> 512` kernel-1 residual projection. It has **26,038,262 total / 26,038,259 trainable parameters** with thresholds frozen. The 20 ms grid and seven outputs remain unchanged. See the [complete V14.3 reference](docs/model-v143.md) for routing, parameter budget, loss equation and compatibility.

The training-only orthogonal penalty encourages different filter directions within each first task convolution. It does not force different tasks to learn orthogonal representations. `--orthogonal-weight 0.001` is the experimental default; `--orthogonal-weight 0` disables it for a controlled comparison. The exact per-filter normalization and selected layers are saved. Log raw and weighted penalty values separately from supervised loss; validation AvgF and decoded note F1 retain their checkpoint roles. The penalty runs once per optimizer update, independent of gradient accumulation, with no additional forward passes or inference work.

The table documents batch12/accumulation1, 100 initial/50 additional epochs, fixed 0.5 thresholds and the existing gain profile. Use6/2 as a memory fallback. All currently available training recordings contribute 32 sampled clips per epoch; dataset contents are unchanged. Resume restores the saved regularization policy and coefficient; changing the coefficient requires a separate compatible initialization experiment. Cross-version initialization and `--init-v14` are unsupported for V14.3 because the CNN shapes differ.

After training, add only this checkpoint to **All models**:

```powershell
python -m piano_ml compare --data data/maestro --checkpoints checkpoints/piano-v14.3.best-note.pt --device auto
```

Calibrate on validation recordings into a separate inference checkpoint:

```powershell
python -m piano_ml evaluate --data data/maestro --checkpoint checkpoints/piano-v14.3.best-note.pt --split validation --full-recordings --context-seconds 1 --overlap-blend weighted --tune-thresholds --calibrate-output checkpoints/piano-v14.3.tuned.pt --output diagnostics/v143-calibration.json --device auto
```

No long training or full benchmark is launched by implementation. Compare V14.3 with and without regularization to distinguish its effect from narrower CNNs; improved accuracy or runtime is not assumed.

## V14.2 coordinated duration model

V14.2 (`onsets-dual-logmel-coordinated-four-gru-sustain`, checkpoint format **37**) keeps V14's acoustic structure and adds two learned correction stages. It has **30,759,926 total parameters**, or **30,759,923 trainable** with its three thresholds frozen. This is a **1.72%** parameter increase over V14. The existing benchmark identifies note endings as a priority: V14's held-out onset MAE is 5.4 ms, compared with offset MAE 160.1 ms and P90 error 450.7 ms. These observations motivate the design; they do not demonstrate an improvement from V14.2.

```text
STFT2048 / log-mel512 ─┐
STFT8192 / log-mel512 ─┴─ concatenate1024
                          │
    ┌─────────────┬───────┴──────┬─────────────┐
    ↓             ↓              ↓             ↓
 Frame path    Pedal path    Offset path    Onset path
    ↓             ↓              ↓             ↓
 Raw frame     Activity /     Raw offset     Onset
 Velocity      down / up

Offset features288 + detached frame88/onset88/pedal3
    → CNN467→128 → Linear128→88 → add to raw offset logits

Raw frame88 + detached onset88/corrected-offset88/pedal3
    → 1-layer BiGRU128/direction → Norm256 → Linear256→88
    → add to raw frame logits
```

Each acoustic task path retains V14's projected residual CNN `1024→1024→512` with biased kernel-1 skip `1024→512`, two-layer BiGRU224/direction, LayerNorm448, output CNN448→288 and existing linear heads. The FFTs use centered Hann windows, constant padding, float32 magnitude divided by their own `FFT size / 2`, Slaney mel filters over 27.5–8000 Hz and `log1p(10 × mel)`. No learned projection precedes the four input CNNs. Hop320 is **20 ms**, with **201 frames** for a four-second input.

The offset correction CNN uses kernel3/padding1, GroupNorm8, GELU and dropout0.2. Its 467 inputs are the live offset features288 plus detached sigmoid frame88, onset88 and pedal activity/down/up3. The frame correction GRU receives raw-frame sigmoid88 with gradients and detached onset88, corrected-offset88 and pedal3. It has one bidirectional layer with 128 hidden units per direction, followed by LayerNorm256 and dropout0.2. Raw predictions are computed first, corrected offsets second and corrected frames last. Cross-task detachment prevents these correction losses from modifying the onset/pedal paths through the new cue connections.

| Component | Parameters |
| --- | ---: |
| Unchanged V14 acoustic model and thresholds | 30,240,838 |
| Offset correction | 191,064 |
| Frame correction | 328,024 |
| **Total** | **30,759,926** |

Only final `frame` and `offset` logits are replaced; onset, velocity and the three pedal outputs retain their existing task predictions. The seven public outputs, sustain-extended targets, triangular note-event labels, losses and decoder remain. Corrections are added to logits before shared inference applies sigmoid. No auxiliary loss or hard pedal extension is introduced. Both final correction linears start at zero. Their preceding layers intentionally receive zero gradients on the first update; the correction paths learn internally after those linears move.

The start/resume command-table rows request **100 initial / 50 additional epochs**, fixed thresholds **0.5/0.5/0.5**, LR 0.0003, **15 consecutive non-improving epochs** before halving LR, minimum validation **F1–F5 AvgF loss**, independent best-note saving and disabled early stopping. Keep the `v13.8.1` profile (−12 to +6 dB with 0.98 peak protection), equal pitch weights, four-second clips and 32 contributions per recording. Default commands use **batch 12 × accumulation1**; if a memory preflight fails, use **batch 6 × accumulation2** for both compared runs. The nonlinear per-batch reductions mean this is not numerically identical to a physical batch 12.

Fresh automatic training selects V14.2. Files are `piano-v14.2.pt`, `.best-note.pt`, `.last.pt` and `.history.jsonl`. Normal `--init-from` accepts compatible V14.2 checkpoints only. The explicit V14 warm-start exception copies matching acoustic weights into a new V14.2 experiment:

```powershell
python -m piano_ml train --data data/maestro --architecture onsets-dual-logmel-coordinated-four-gru-sustain --init-v14 checkpoints/piano-v14.best-note.pt --output checkpoints/piano-v14.2-warmstart.pt --training-profile v13.8.1 --gain-db -12 6 --fixed-thresholds 0.5 0.5 0.5 --epochs 100 --lr 0.0003 --selection-metric avgf_loss --lr-patience 15 --seconds 4 --windows-per-file 32 --window-sampling uniform --batch-size 12 --accumulation-steps 1 --seed 42 --augment --bass-sampling 0 --treble-sampling 0 --middle-sampling 0 --device auto
```

`--init-v14` is mutually exclusive with resume and ordinary initialization, requires matching frontend/task dimensions and initializes a fresh optimizer. The correction linears are zeroed, so initial evaluation probabilities match the source V14 exactly. Warm-start results must be identified separately from fresh architecture experiments. Older checkpoints resume their saved versions; existing weights are not rewritten. See the [full model reference](docs/model-v142.md) for configuration and verification details.

### Controlled V14 versus V14.2 training

Use the current frozen inventory `checkpoints/datasets/maestro-all-2026-11-15.json` for both fresh runs below. It includes all 370 training recordings and preserves the official held-out splits. The earlier `checkpoints/v14-sampling/dataset-manifest.json` is retained for the historical sampling experiment and does not match this expanded inventory.

| Fresh architecture control | Command |
| --- | --- |
| V14 baseline | `python -m piano_ml train --data data/maestro --architecture onsets-dual-logmel-four-residual-four-gru-sustain --output checkpoints/piano-v14-control-seed42.pt --dataset-manifest checkpoints/datasets/maestro-all-2026-11-15.json --training-profile v13.8.1 --gain-db -12 6 --fixed-thresholds 0.5 0.5 0.5 --epochs 100 --lr 0.0003 --selection-metric avgf_loss --lr-patience 15 --seconds 4 --windows-per-file 32 --window-sampling uniform --batch-size 12 --accumulation-steps 1 --seed 42 --positive-weight 5 --event-weight 10 --offset-loss-weight 1 --release-loss-weight 0.25 --edge-loss-weight 1 --middle-loss-weight 1 --augment --bass-sampling 0 --treble-sampling 0 --middle-sampling 0 --device auto` |
| V14.2 experiment | `python -m piano_ml train --data data/maestro --architecture onsets-dual-logmel-coordinated-four-gru-sustain --output checkpoints/piano-v14.2-control-seed42.pt --dataset-manifest checkpoints/datasets/maestro-all-2026-11-15.json --training-profile v13.8.1 --gain-db -12 6 --fixed-thresholds 0.5 0.5 0.5 --epochs 100 --lr 0.0003 --selection-metric avgf_loss --lr-patience 15 --seconds 4 --windows-per-file 32 --window-sampling uniform --batch-size 12 --accumulation-steps 1 --seed 42 --positive-weight 5 --event-weight 10 --offset-loss-weight 1 --release-loss-weight 0.25 --edge-loss-weight 1 --middle-loss-weight 1 --augment --bass-sampling 0 --treble-sampling 0 --middle-sampling 0 --device auto` |

Run them separately after the memory preflight. Identical deterministic uniform sampling, augmentation streams, seed, data, loss weights, training budget and batch settings make this a clearer architecture comparison than historical runs. New histories appear automatically in the comparison dashboard.

After training, benchmark only the two new best-note checkpoints; the command adds their results to **All models** while retaining previous models:

```powershell
python -m piano_ml compare --data data/maestro --checkpoints checkpoints/piano-v14-control-seed42.best-note.pt checkpoints/piano-v14.2-control-seed42.best-note.pt --device auto
```

This uses all 16 validation recordings, weighted overlap with one second of context per side, stored thresholds and the same held-out calibration protocol. Report note/onset F1, offset MAE/median/P90, signed duration bias, pedal activity/down/up F1 and runtime. A promising result requires **at least +0.01 absolute held-out note F1**, onset F1 decline no greater than **0.005**, and non-worsening offset MAE/P90. One seed remains provisional. Historical V14 versus V12.2 differs by only 0.0034 note F1, and V14.1 has fewer completed epochs; avoid attributing those differences solely to architecture.

For a separately calibrated inference artifact after choosing a model:

```powershell
python -m piano_ml evaluate --data data/maestro --checkpoint checkpoints/piano-v14.2.best-note.pt --split validation --full-recordings --context-seconds 1 --overlap-blend weighted --tune-thresholds --calibrate-output checkpoints/piano-v14.2.tuned.pt --output diagnostics/v142-calibration.json --device auto
```

To add only a standard V14.2 run to **All models**, use `python -m piano_ml compare --data data/maestro --checkpoints checkpoints/piano-v14.2.best-note.pt --device auto`. Existing overlap methods, quiet-section normalization, velocity correction and piano playback remain available. No long training, full benchmark or dataset change is performed while implementing this version; runtime and recognition require measurement.

Verification on 13 November 2026: **268 Python checks and 21 dashboard checks passed**. The bounded batch12 GPU check completed two synthetic optimizer updates in **3.477 seconds**, peaking at **1,145.8 MiB allocated / 1,282.0 MiB reserved** PyTorch memory. All trainable gradients were finite and nonzero after update 2. See [regression results](diagnostics/v142-checks.json), [GPU measurements](diagnostics/v142-gpu-smoke.json) and the [model reference](docs/model-v142.md). This is a short implementation check, not a full training-time or accuracy measurement.

## V14.1 single log-mel model

V14.1 (`onsets-single-logmel-projected-four-residual-four-gru-sustain`, checkpoint format **36**) replaces V14's two FFTs with **one fixed 4096-sample FFT**. It produces **1,024 Slaney log-mel bands**, preserving V14's CNN input dimensions and parameter count. The mel features are computed once and the exact same tensor enters all four task paths. There is no spectrogram concatenation or learned projection before the CNNs.

```text
16 kHz mono audio
    ↓
STFT4096 → magnitude/2048 → Slaney mel1024 → log1p(10 × mel)
    │
    ├─ Frame CNN1024→1024→512  → BiGRU224/direction → Norm → CNN448→288 → frame / velocity
    ├─ Pedal CNN1024→1024→512  → BiGRU224/direction → Norm → CNN448→288 → activity / down / up
    ├─ Offset CNN1024→1024→512 → BiGRU224/direction → Norm → CNN448→288 → offset
    └─ Onset CNN1024→1024→512  → BiGRU224/direction → Norm → CNN448→288 → onset
```

The frontend uses centered Hann windows, constant padding, float32 magnitude processing, Slaney area-normalized filters over **27.5–8000 Hz**, and `log1p(10 × mel)`. The FFT spans **256 ms**; the **320-sample / 20 ms hop** gives **201 aligned frames** for each seven-head output on a four-second clip.

Every first CNN uses `Conv1d1024→1024(k3,p1) → GroupNorm8 → GELU → Dropout0.2 → Conv1d1024→512(k3,p1) → GroupNorm8 → Dropout0.2`. Its biased kernel-1 skip projects **1024→512**, and the output is `GELU(main + skip)`. Additional depth blocks retain `512→1024→512` residual additions. Four independently parameterized two-layer bidirectional GRUs and their LayerNorms feed four independent output CNNs; no bypass passes around a GRU.

| Component | Parameters |
| --- | ---: |
| Four input-aware residual CNNs | 20,992,000 |
| Four BiGRUs and output normalizations | 7,594,496 |
| Four output CNNs | 1,551,744 |
| Seven linear heads | 102,595 |
| Threshold parameters | 3 |
| **Total** | **30,240,838** |

With thresholds frozen, **30,240,835 parameters** train. Defaults are feature width **512**, GRU hidden size **224 per direction**, head width **288**, two GRU layers, one pre-GRU residual block and dropout **0.2**. `--feature-width` controls the CNN output width and half the mel count: the saved `mel_bands` is always `2 × feature_width`. Configuration saves `fft_size=4096`; V14.1 has no short/long FFT fields or FAN options. Explicit `--short-fft` / `--long-fft` and invalid mel configurations are rejected.

The start/resume rows above use **100 initial / 50 additional epochs**, **batch 6 × accumulation 2**, and fixed frame/onset/offset thresholds **0.5/0.5/0.5**. V14.1 reuses the **`v13.8.1` training profile** independently of its model version: random clip gain **−12 to +6 dB**, existing effects, **0.98** peak protection, unchanged velocity labels and gain statistics. Resume restores the profile and thresholds. Explicit legacy augmentation or learnable thresholds remain separate experiments.

Training retains sustain-extended targets capped by repeated strikes, 40 ms triangular onset/offset targets, three pedal heads, the existing supervised losses, timing refinement and duplicate suppression. Minimum validation **F1–F5 AvgF loss** selects the primary checkpoint and schedules LR; decoded note F1 selects the independent best-note checkpoint. LR starts at **0.0003** and halves after **15 consecutive non-improving epochs**; early stopping remains disabled. The dataset, equal pitch weights, four-second clips and **32 sampled clips per recording per epoch** are unchanged.

Files are `piano-v14.1.pt`, `piano-v14.1.best-note.pt`, `piano-v14.1.last.pt` and `piano-v14.1.history.jsonl`. Fresh auto training selects V14.2. Initialization accepts compatible V14.1 checkpoints only, even though V14 shares downstream weight shapes; older checkpoints resume their own architecture. The desktop app, architecture explorer, dashboard, all overlap methods, quiet normalization, velocity correction and playback support this version.

After training, tune thresholds on validation recordings into a separate inference checkpoint:

```powershell
python -m piano_ml evaluate --data data/maestro --checkpoint checkpoints/piano-v14.1.pt --split validation --full-recordings --context-seconds 1 --overlap-blend weighted --tune-thresholds --calibrate-output checkpoints/piano-v14.1.tuned.pt --output diagnostics/v141-calibration.json --device auto
```

To benchmark **only V14.1** and add it to **All models** without rerunning older models:

```powershell
python -m piano_ml compare --data data/maestro --checkpoints checkpoints/piano-v14.1.pt --device auto
```

No dataset changes, long training or full benchmark are launched while implementing this version. The single FFT changes acoustic context while the CNNs and parameter count stay the same; recognition and runtime differences require measurement.

## V14 duration and sampling study

This study keeps V14's **dual 2048/8192 log-mel frontend, 30,240,838 parameters and 20 ms grid**. It adds optional inference release settings and a two-run clip-coverage experiment. Existing model versions, checkpoint files, default losses and the dataset stay unchanged; fresh automatic architecture selection now selects V14.2.

### Optional note-release controls

The original frame threshold supports note starts and also decides whether activity has stopped. `--release-threshold` supplies a separate, lower activity cutoff for ending a note; `--release-ms` supplies inactive-frame persistence in milliseconds. Missing settings preserve the original decoder. The release cutoff must not exceed the frame/start-support cutoff. A confirmed gap still ends at the first inactive frame, while accepted offset peaks and the next same-pitch strike retain their existing behavior. Sustained targets are not extended a second time.

These controls work in `predict`, `evaluate` and shared transcription APIs. A calibrated checkpoint stores `release_settings`; the desktop app restores and displays them when that checkpoint is selected. Result JSON records them under `inference_config.release_settings`. Old checkpoints and results retain legacy behavior. Probability-cache fingerprints exclude decoder settings and decoder-only code; changing decisions rescans probabilities rather than recalculating them. Historical cache provenance remains available to the explicit cached-study command.

```powershell
python -m piano_ml predict --audio recording.wav --checkpoint checkpoints/piano-v14.pt --release-threshold 0.35 --release-ms 100 --output result.json --device auto
```

The example values are experimental, not recommended universal cutoffs. To compare settings, keep the checkpoint, audio and all other analysis settings fixed.

### Cached duration study

The study freezes the source benchmark/settings/fingerprints, checks primary versus best-note recognizer identity, and verifies cached-array integrity and validation inputs before use. It runs **no model forward passes**. Per-note and per-recording diagnostics distinguish offset peaks, activity gaps, repeated strikes and recording ends, retain existing matching/censoring rules, and report timing bias plus bass, quiet-velocity and long-note groups with counts.

For each filename-alternating tuning fold, it runs the existing note-threshold search, tests release cutoffs equal to the selected frame cutoff or 0.10/0.20 lower, tests **60/100/160 ms**, then refines the note thresholds by ±0.05. The other fold supplies held-out counts. It uses the existing score tie-breaking, preferring legacy release behavior on remaining ties. Reports include paired recording-bootstrap uncertainty and distinguish cached inference timings from newly measured decoding time.

| Action | Command |
| --- | --- |
| Bounded cached smoke study | `python -m piano_ml decoder-study --comparison diagnostics/comparisons/all-models/comparison.json --run piano-v14 --data data/maestro --max-files 2 --smoke-seconds 8 --output-dir diagnostics/comparisons/v14-duration-smoke` |
| Full validation study and separate calibrated checkpoint | `python -m piano_ml decoder-study --comparison diagnostics/comparisons/all-models/comparison.json --run piano-v14 --data data/maestro --output-dir diagnostics/comparisons/v14-duration --calibrate-output checkpoints/piano-v14.duration-tuned.pt` |

A smoke report cannot choose a production winner or write a full-validation calibrated checkpoint. The full command tunes final release/threshold settings on all validation recordings only after reporting the two held-out folds. It protects source checkpoints and existing calibration outputs. JSON/CSV reports appear in the selected output directory, and the local dashboard discovers the labelled comparison report automatically. No other models are evaluated.

### Controlled clip-coverage experiment

Each condition uses **32 four-second clips per recording**. `--window-sampling uniform` draws independent starts; `--window-sampling stratified-jitter` divides the valid start-time range into 32 bins and draws one start from each. Jitter changes every epoch. This spreads clips across each recording, while it does not promise that every second appears in one epoch. Independent deterministic streams for window positions, room effects, noise and gain make the two conditions reproducible across worker counts and resume. Omission of the option keeps legacy sampling. Saved policies restore on resume and cannot be switched mid-run; use a fresh experiment.

Both prepared runs use **V14 explicitly**, random initialization, **seed 42, 100 epochs**, the same frozen dataset manifest, fixed thresholds **0.5/0.5/0.5**, gain profile **v13.8.1 / −12 to +6 dB**, equal pitch weights, frame positive weight **5**, event weight **10**, offset weight **1**, release loss weight **0.25**, LR **0.0003**, 15-epoch LR patience, disabled early stopping and independent AvgF-best/note-best checkpoints. Only the window policy differs. The original positive-weight experiment remains available through `--experiment positive-weight` or the existing omitted default.

| Action | Command |
| --- | --- |
| Bounded synthetic GPU preflight | `python -B -m diagnostics.v14_sampling_preflight` |
| Freeze data and prepare exactly two commands | `python -m piano_ml experiments --experiment window-sampling --comparison diagnostics/comparisons/all-models/comparison.json --run piano-v14 --data data/maestro --output-dir checkpoints/v14-sampling --batch-size 12 --accumulation-steps 1` |

The preflight checks one batch-12 optimizer update when the GPU is idle. Only CUDA out-of-memory triggers a fresh **batch 6 × accumulation 2** trial. If that pair is selected, prepare **both** runs with `--batch-size 6 --accumulation-steps 2`. A busy GPU produces a skip report, not evidence that a batch fits. Synthetic peak memory/runtime do not predict complete epoch performance.

Preparation writes `dataset-manifest.json`, `experiment-plan.json` and `commands.ps1.txt`. It fingerprints the fixed data but **does not start training**. Copy each prepared command to start the two long runs separately. Their filenames identify `uniform` and `stratified-jitter`; their histories appear automatically in the dashboard. Current V14 logs suggest approximately **17–22 hours combined**, excluding benchmarks, with actual time depending on the machine and load.

After both runs complete, benchmark only their best-note checkpoints into **All models**:

```powershell
python -m piano_ml compare --data data/maestro --checkpoints checkpoints/v14-sampling/piano-v14-uniform-seed42.best-note.pt checkpoints/v14-sampling/piano-v14-stratified-jitter-seed42.best-note.pt --device auto
```

Then run `decoder-study` on each run's cached probabilities with the same full-validation protocol:

```powershell
python -m piano_ml decoder-study --comparison diagnostics/comparisons/all-models/comparison.json --run piano-v14-uniform-seed42.best-note --data data/maestro --output-dir diagnostics/comparisons/v14-sampling-uniform
python -m piano_ml decoder-study --comparison diagnostics/comparisons/all-models/comparison.json --run piano-v14-stratified-jitter-seed42.best-note --data data/maestro --output-dir diagnostics/comparisons/v14-sampling-stratified
python -m piano_ml assess-experiments --experiment window-sampling --reports diagnostics/comparisons/v14-sampling-uniform/comparison.json diagnostics/comparisons/v14-sampling-stratified/comparison.json
```

Assessment checks the matched architecture, manifests, training budget, augmentation/loss settings and held-out protocol. A **≥0.01 absolute note-F1 gain**, onset-F1 decline no greater than **0.005**, and non-worsening offset MAE/P90 marks a **provisional** improvement. Missing metrics are not treated as zero. Otherwise keep the baseline. Quiet-note, bass, long-note and pedal results remain visible alongside the main scores. Single-seed results do not establish repeatability; further seeds are a separate follow-up.

After choosing the provisional winner, rerun its full cached study with a separate `--calibrate-output` filename to tune on all validation recordings. Evaluate that frozen inference checkpoint on the untouched test split **once**, without threshold tuning:

```powershell
python -m piano_ml evaluate --data data/maestro --checkpoint checkpoints/piano-v14.chosen-duration-tuned.pt --split test --full-recordings --context-seconds 1 --overlap-blend weighted --output diagnostics/v14-final-test.json --device auto
```

Existing historical benchmark rows remain intact. To explore manual release overrides with `compare`, use a different `--output-dir`; adding a separately named calibrated checkpoint to **All models** gives it its own entry and decoder provenance. Long training, full validation searches and final test evaluation are separately invoked commands.
