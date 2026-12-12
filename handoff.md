# Agent handoff — V16, V15.3, V15.2, V15.1, and V15

Updated 2026-12-04 (Asia/Kuala_Lumpur) for `C:\jj\AI`.

## Training and benchmark status

**V16** (`KeyQueryDualLogFreqCoordinatedPianoNet`) is implemented, verified, packaged, and ready for its fresh 100-epoch Colab run on the expanded 517-recording MAESTRO v3 manifest.

**V15.3** remains the strongest trained local checkpoint across all 27 runs. Fixing the hard-coded 40 ms minimum note floor to **20 ms** (`--min-note-seconds 0.02`, matching real MAESTRO staccato notes; 8.65% of benchmark reference notes are `< 40 ms`) raised V15.3's held-out note F1 by **+2.10 pts** and onset F1 by **+1.86 pts** with zero retraining. All three full-recording reports (`all-models`, `v15.3-4s-min20ms`, `v15.3-6s-crop-min20ms`) appear in the local dashboard's **Full-recording benchmarks** tab with the ByteDance reference overlay.

| Model / Protocol | Epochs trained / ckpt epoch | Overall / 100 | Stored note F1 | Held-out note F1 | Onset F1 | Note-end MAE / P90 (ms) | Pedal activity F1 | Inference (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ByteDance reference (10 s crop, no floor) | Official | 73.61 | 85.17% | 85.17% | 96.45% | 84.96 / — | 97.03% | 2,280.3 |
| **V15.3 (`v15.3-4s-min20ms`, 4 s weighted, 20 ms)** | 100 / 95 | **71.60** | **82.36%** | **82.69%** | **94.54%** | 91.29 / **145.9** | **95.93%** | **593.3** |
| V15.3 (`v15.3-6s-crop-min20ms`, 6 s crop, 2 s ctx, 20 ms) | 100 / 95 | 71.55 | 82.34% | 82.55% | 94.43% | **90.82** / 148.1 | 95.89% | 840.7 |
| V15.3 (`all-models`, 4 s weighted, 40 ms) | 100 / 95 | 70.18 | 79.54% | 80.59% | 92.68% | 94.03 / 160.7 | 95.93% | 593.3 |
| V15 (`all-models`, 4 s weighted, 40 ms) | 100 / 80 | 67.32 | 75.76% | 77.06% | 91.58% | 108.57 / 245.7 | 95.35% | 607.3 |
| V15.2 (`all-models`, 4 s weighted, 40 ms) | 71 / 69 | 66.66 | 74.19% | 76.12% | 90.90% | 110.08 / 252.5 | 95.46% | 490.5 |
| V14.4 (`all-models`, 4 s weighted, 40 ms) | 100 / 89 | 64.26 | 71.80% | 73.13% | 89.46% | 123.91 / 320.1 | 93.50% | 485.1 |
| V14.6 (`all-models`, 4 s weighted, 40 ms) | 100 / 80 | 63.84 | 71.58% | 72.92% | 89.34% | 128.91 / 334.9 | 93.86% | 658.6 |

- Reports: [Canonical all-models](diagnostics/comparisons/all-models/comparison.json) · [V15.3 4 s min-20ms](diagnostics/comparisons/v15.3-4s-min20ms/comparison.json) · [V15.3 6 s crop min-20ms](diagnostics/comparisons/v15.3-6s-crop-min20ms/comparison.json) · [ByteDance reference](diagnostics/comparisons/all-models/bytedance-reference.json).
- **4 s vs. 6 s takeaway:** For a model trained on 6 s windows, `4 s` weighted (`4 s + 2×1 s = 6.0 s` exact training input length) edged out `6 s` center-crop (`10.0 s` input) on both Note F1 (`82.69%` vs. `82.55%`) and Onset F1 (`94.54%` vs. `94.43%`) while running 1.4× faster (`593.3 s` vs. `840.7 s`). ByteDance remains **2.48 pts** ahead on Note F1 and **1.91 pts** ahead on Onset F1.

## V16 — shared frequency-attention encoder and 88 learned key queries

- **Architecture & budget:** `KeyQueryDualLogFreqCoordinatedPianoNet` (`onsets-dual-logfreq-freq-attention-key-query-coordinated-four-gru-sustain`), version **`16`**, checkpoint format **`45`**, with **13,483,982 total** / **13,483,979 trainable** parameters (`--cnn2d-channels 32 64 96 16`: stem 1 = 32 no-pool, stem 2 = 64 pool-once to 128 bands, attention width = 96, per-key readout = 16; 2 pre-norm frequency self-attention layers with 4 heads; 88 learned key queries + per-key FFN; per-task key readout `88×16 + 96 = 1504 → 512`). [V16 reference](docs/model-v16.md)
- **Harmonic bias & weight decay:** Per-head additive bias `(4, 88, 128)` parameterized as fixed `harmonic_prior` + zero-initialized learnable `key_bias_delta`. Heads 0–2 cover the fundamental and partials **2–8** (`-0.3` per partial step, Gaussian `σ = 1` semitone, soft `-3.5` floor so non-harmonic gradients stay active); head 3 starts open (`0.0`) for broadband hammer attacks and resonance. `position`, `key_queries`, and `key_bias_delta` are excluded from AdamW weight decay (`NO_DECAY_PARAMETER_NAMES`).
- **Recipe & defaults:** Keeps V15.3's reflect-padded `2048 / 4096` STFTs, `FrequencyBandNorm`, four BiGRUs, onset-velocity/offset/frame coordination, triangular pedal events, `--positive-weight 2 --event-weight 4`, `--release-loss-weight 0.25`, 6 s windows, `20 ms` hop, and **`0.02 s` default `min_note_seconds`** (legacy pre-V15.3 architectures retain `0.04 s`). No orthogonal penalty (`--orthogonal-weight` must be `0`). Measured FP16 per-sample VRAM scaling on CUDA is `616 MiB/sample` vs. V15.3's `791 MiB/sample` (`-22%`); default Colab recipe uses `--batch-size 8 --accumulation-steps 2` (safe on T4/L4), and Colab L4 can use `--batch-size 16 --accumulation-steps 1`.
- **Expanded dataset manifest:** [maestro-v16-2026-12-04.json](checkpoints/datasets/maestro-v16-2026-12-04.json) covers **517 training** (53.7% of MAESTRO v3's 962), **16 validation**, and **4 test** recordings (`455` V15.3 pairs + `62` new pairs from the 2026-12-04 download, preserving all V15.3 hashes).
- **Google Drive & local archives (`My Drive → PianoTraining`, folder `1o5uySbzt-Wtnhg4Ktb2dM-3GJFINNrGR`):**
  - Code archive: `C:\jj\AI\piano-code-v16.tar` (`108` entries, `2,662,400` bytes, SHA-256 `7e50e146c009c302232e3a92b5c7d3023103785cee7557f70146dba5700bd6ba`) — [piano-code-v16.tar](https://drive.google.com/file/d/1R4E1I-Gfpin3Ev6wSP8Xw4ST1YRqRCs0/view?usp=drivesdk).
  - Base data archive (475 pairs): `C:\jj\AI\data\maestro-data-v15.3.tar` (`952` members, `26,044,620,800` bytes) — [maestro-data-v15.3.tar](https://drive.google.com/file/d/1Rn2jCYyGgLYu_c3Ih1bUyyhTUySwBBoF/view?usp=drivesdk).
  - V16 supplemental data archive (62 new train pairs): `C:\jj\AI\data\maestro-data-v16-extra.tar` (`124` members, `3,670,886,400` bytes, SHA-256 `33ee3d6c…abe7b0`) — [maestro-data-v16-extra.tar](https://drive.google.com/file/d/1RhXWfzfU8e-SBDRBsA7_ycWmCT7U7y2J/view?usp=drivesdk).
  - Colab notebook: [PianoTraining-V16.ipynb](PianoTraining-V16.ipynb) — [Open V16 in Google Colab](https://colab.research.google.com/drive/1XmsLlsbUdoGK8iYKxccn0PQi_kS0Jk3K).
- **Commands & dashboard:** See [V16 Colab cells & 4 s / 6 s comparison commands](README.md#v16-frequency-attention-key-queries) and [release requirements](requirement.md). `/models` inspects `default-v16` (`69` nodes, `87` edges, zero layout overlaps); `/colab` serves all four V16 cells (setup, fresh start, resume, optional V15.3 control).

## V15.3 checkpoints and run settings

| Local checkpoint | Epoch | Role |
| --- | ---: | --- |
| [piano-v15.3-colab.pt](checkpoints/piano-v15.3-colab.pt) | 95 | Primary checkpoint selected by validation `note_f_avg`. Used in all V15.3 full-recording benchmarks. |
| [piano-v15.3-colab.best-note.pt](checkpoints/piano-v15.3-colab.best-note.pt) | 88 | Highest window-validation `note_f1`. |
| [piano-v15.3-colab.last.pt](checkpoints/piano-v15.3-colab.last.pt) | 100 | Final training state. The planned schedule is complete. |

- Recorded run settings: seed **186579**, FP16, batch **20**, accumulation **1**, 6 s windows, 20 windows/file, 100-epoch cosine LR `3e-4 → 1e-5`, `--positive-weight 2 --event-weight 4`, `--orthogonal-weight 0.002`. [100-epoch training history](checkpoints/piano-v15.3-colab.history.jsonl)
- Architecture: `RefinedDualLogFreq2DCNNCoordinatedPianoNet` (format `44`, `14,219,470` total / `14,219,467` trainable params, `32/48/64/96` 2D CNN channels, `2048/4096` reflect STFTs, `FrequencyBandNorm`, onset-aligned velocity + `onset_refine` BiGRU, triangular pedal events).
- Manifest & Drive archives: `checkpoints/datasets/maestro-v15.3-2026-12-03.json` (`455/16/4`), [piano-code-v15.3.tar](https://drive.google.com/file/d/1l2b1u1vXA1lI_PAjBdgdsl8XOXdHkU6_/view?usp=drivesdk), [PianoTraining-V15.3.ipynb](https://drive.google.com/file/d/1oMZ9uMTSwV9QkrqKYqAUTUfxRIqZomKq/view?usp=drivesdk).

## Technical reference and project layout

- The LaTeX edition documents V15.3's 49 equations and 16 figure panels: [V15.3 technical reference (PDF)](pdf/Piano-V15.3-Technical-Reference-LaTeX.pdf).
- Validation outputs, test logs, and standalone evaluation logs live under [Validation](diagnostics/validation/) · [Test outputs](diagnostics/tests/) · [Evaluation logs](diagnostics/evaluation/) · [Automated tests](tests/).
- Benchmark artifacts: [Benchmark artifacts](diagnostics/comparisons/) · [Working log](WORKING_LOG.md).

## V15.2, V15.1, V15, and V14.6 historical references

- **V15.2:** Opt-in `onsets-dual-logfreq-2d-cnn-coordinated-four-gru-linear-sustain` (format `43`, `14,268,894` params, `32/64/96/128` CNNs, linear readouts). `checkpoints/piano-v15.2-colab.last.pt` is epoch `71`; benchmarked epoch-69 checkpoint `checkpoints/piano-v15.2-colab.pt` scored `76.12%` held-out note F1. [V15.2 commands](README.md#v152-wider-cnns-and-linear-heads)
- **V15.1:** Two 12-epoch warm-start recipes from V15 epoch 80 testing release-loss weights `0.25` vs `0.35`. No local checkpoints trained. [V15.1 commands](README.md#v151-release-loss-experiment)
- **V15:** `DualLogFreq2DCNNCoordinatedPianoNet` (format `42`, `13,957,238` params, `32/48/64/96` 2D CNNs, `2048/8192` STFTs). Epoch 80 scored `77.06%` held-out note F1. [V15 guide](docs/model-v15.md)
- **V14.6:** `NormalizedSkipOrthogonalCoordinatedPianoNet` (format `41`, `30,761,974` params, 1D dual log-mel). Epoch 80 scored `72.92%` held-out note F1 (`V14.4` `73.13%`). [V14.6 guide](docs/model-v146.md)

## Colab workflow & release rules

- Follow [requirement.md](requirement.md): single-line `!python -u -m piano_ml train ...` commands (never `%%bash`, which buffers epoch logs until exit) and separate code / MAESTRO `.tar` archives.
- Local dashboard: `python web_app.py --training` serves live training curves and full-recording benchmarks at `/training`, architecture inspection at `/models`, and searchable Colab cells at `/colab`.
