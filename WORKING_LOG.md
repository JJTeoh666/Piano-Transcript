# Working Log

Track active and completed agent tasks in this workspace, including what is being worked on, all accessed/modified files, and completion status (`in_progress` or **done**).

---

## Archived Summary (2026-12-01 to 2026-12-04)

### 2026-12-01 — V14.6, Storage Cleanup, ByteDance Analysis & Model V15
- **Status:** **done**
- **V14.6 & Log Setup:** Diagnosed V14.5 regression vs. V14.4 (`71.79%` vs. `73.13%` held-out Note F1) and shipped **V14.6** (`NormalizedSkipOrthogonalCoordinatedPianoNet`, format `41`, `30,761,974` params, GroupNorm-aligned 1×1 skips, cosine LR + warmup, `note_f_avg` selection, `0.004` orthogonal penalty, `0.001` decoupled 2D-only AdamW decay, `piano-code-v14.6.tar`). Created `WORKING_LOG.md`.
- **Storage Cleanup:** Reclaimed **14.73 GB** (`88.44 → 73.71 GB`; `.git` `12.95 GB → 9.40 MB`) by removing leftover playback temps, old code/soundfont tarballs, superseded comparison folders, `__pycache__`, and unreachable git blobs.
- **ByteDance Gap Analysis & Model V15:** Compared V14.x against ByteDance (`Regress_onset_offset_frame_velocity_CRNN`), then implemented and verified **V15** (`DualLogFreq2DCNNCoordinatedPianoNet`, format `42`, `13,957,238` params, 4-stage 2D log-frequency CNN pyramids replacing 1D CNNs; `412/412` Python + `21/21` JS tests; `piano-code-v15.tar`, explicit `--batch-size 16 --accumulation-steps 1` README/Colab commands).

### 2026-12-02 — V15 Benchmark Review, V15.1/V15.2 & `/colab` Dashboard
- **Status:** **done**
- **V15 Review & V15.1:** Verified V15 epoch-80 leads all prior models (`77.06%` Note F1, `91.58%` Onset F1; beats V14.4/V14.6 on all 16 recordings; `4,217 / 6,795` ending errors from early `frame_gap`). Documented V15.1 12-epoch warm-start A/B release-weight commands (`0.25` vs. `0.35`).
- **Model V15.2:** Implemented format `43` (`14,268,894` params, wider `32/64/96/128` CNNs, linear BiGRU readouts, linear offset correction; `piano-code-v15.2.tar` uploaded to Drive `1eXFbTpKc1vsQGAwQbpT8ghqcJN0JrNxd`).
- **Colab Dashboard & Launch Fixes:** Added the read-only `/colab` page covering 45 versions, switched Colab recipes to single-line `!python -u` commands (fixing buffered `%%bash` output), and verified Colab L4 preflight (`batch 24 × 1` = `15,794 MiB`).

### 2026-12-03 — ByteDance Reference, Expanded MAESTRO Data, V15.3 (Items 5–7) & Repo Cleanup
- **Status:** **done**
- **ByteDance Benchmark Overlay:** Measured official ByteDance checkpoint on the same 16 MAESTRO validation recordings (**Overall `73.61`**, **Note F1 `85.17%`**, **Onset F1 `96.45%`**, **Offset MAE `84.96 ms`**, **Pedal F1 `97.03%`**, `2,280.3 s` on RTX 4050) and overlaid it across all 7 benchmark charts (`diagnostics/comparisons/all-models/bytedance-reference.json`).
- **Data & Release Policy:** Downloaded 85 new MAESTRO v3 training pairs (`455` train / `16` val / `4` test; frozen manifest `checkpoints/datasets/maestro-v15.3-2026-12-03.json`) and recorded `requirement.md` (single-line `!python` Colab commands + separate code and MAESTRO `.tar` archives).
- **Model V15.3 (Items 5–7):** Implemented `RefinedDualLogFreq2DCNNCoordinatedPianoNet` (format `44`, `14,219,470` params, `6 s` windows, `32/48/64/96` CNNs, `pad_mode="reflect"` `2048`/`4096` STFTs, `log1p(10000 * x)`, per-task FP32 `FrequencyBandNorm`, onset-aligned velocity + `onset_refine` BiGRU, triangular `pedal_onset`/`pedal_offset` targets, `--positive-weight 2 --event-weight 4`), updated `/colab`, `/models`, `handoff.md`, and synced `piano-code-v15.3.tar` + `PianoTraining-V15.3.ipynb` to Drive.
- **Cleanup & V15.3 PDFs:** Moved 27 root validation/test/evaluation logs into `diagnostics/{validation,tests,evaluation}/`, removed `graphify-out/` (`215 MB`), and generated the 31-page annotated V15.3 technical reference PDFs (`pdf/Piano-V15.3-Technical-Reference*.pdf`).

### 2026-12-04 — V15.3 Results, 20 ms Floor Fix & Model V16
- **Status:** **done**
- **V15.3 LaTeX PDF & Handoff:** Retypeset the V15.3 reference in LaTeX (`pdf/Piano-V15.3-Technical-Reference-LaTeX.pdf`, 33 pages) and refreshed `handoff.md` with V15.3 100-epoch results (`70.18` Overall, `80.59%` Note F1, `92.68%` Onset F1 at 40 ms floor).
- **20 ms Minimum Note Duration Fix & Comparisons:** Found hard-coded `min_note_seconds=0.04` silently discarded 2,039 valid staccato notes. Scoped `0.02 s` default to `REFINED_ARCHITECTURES` (fixing all 7 legacy-signature tests, `142/142` passing), added `piano_ml compare` override flags + sibling ByteDance overlays on the web dashboard, and benchmarked `v15.3-4s-min20ms` (**`71.60` Overall, `82.69%` Note F1, `94.54%` Onset F1, `91.29 ms` Offset MAE**) and `v15.3-6s-crop-min20ms` (`71.55` Overall, `82.55%` Note F1).
- **Dataset Expansion & Cleanup:** Expanded MAESTRO training set to **517** train / 16 val / 4 test recordings (`53.7%` of MAESTRO v3; manifest `checkpoints/datasets/maestro-v16-2026-12-04.json`), built unified `data/maestro-data-v16.tar` (`29.7 GB`, 1,076 members), and deleted superseded data tars, duplicate `data/maestro-v15.3/`, and 45 pre-V14 auxiliary checkpoints.
- **Model V16 Implementation, Audit & Math Fixes:** Implemented and audited `KeyQueryDualLogFreqCoordinatedPianoNet` (format `45`, `13,483,982` params): shared 2-block 2D stem → 128 frequency tokens → 2 frequency self-attention layers → 88 learned key queries with 8-partial harmonic prior (`decay=-0.3`, `floor=-3.5`, 3 guided heads + 1 open head) + zero-init `key_bias_delta` + `NO_DECAY_PARAMETER_NAMES`, per-task key readouts, and `6 s` windows. Updated docs, `handoff.md`, `PianoTraining-V16.ipynb` (`1oKAt2rfoF-CT7HvdFSDrga52_DytuejL`), and `piano-code-v16.tar` (`16s0syASRExVQU-kCApfvA-73_fpQUvnH`).

---

## 2026-12-05 — Create the V16 LaTeX technical reference PDF
- **Status:** **Done**
- **Summary:** Delivered `pdf/Piano-V16-Technical-Reference-LaTeX.pdf` (40 pages, 51 numbered equations with local symbol keys, 22 figures, 14 numbered tables, 46 bookmarks). Documented the implemented shared spectral encoder, harmonic prior plus learned delta, recurrent task branches, target losses, data, and decoding. Measured baselines are labeled, and full-recording V16 scores are pending in the local reports.
- **Verification:** Ran the default V16 model on six seconds, confirmed all seven finite output shapes and 13,483,982 parameters, and verified short-clip STFT fallback. Tested synthetic note and pedal examples through the real decoder. Ten of eleven targeted tests passed. The remaining README/Colab assertion expects the earlier split data archives while the current notebook uses the combined archive. Rendered and inspected every PDF page and verified the equation count, links, formatting and delivered file hash. Removed the temporary sources and page renders.
- **Files accessed:** `WORKING_LOG.md`, `README.md`, `handoff.md`, `requirement.md`, `docs/model-v16.md`, `docs/model-versions.md`, `PianoTraining-V16.ipynb`, `piano-code-v16.tar` metadata, `data/maestro-data-v16.tar` metadata and SHA sidecar, `pdf/Piano-V15.3-Technical-Reference-LaTeX.pdf`, both frozen manifests in `checkpoints/datasets/`, `data/maestro/maestro-v3.0.0.csv`, baseline reports under `diagnostics/comparisons/`, V16 tests in `tests/test_v16.py`, and the model, training, catalog, CLI, data, MIDI, augmentation, sampling, target, policy, inference, decoder, comparison, diagnostics and metric files under `piano_ml/`.
- **File created:** `pdf/Piano-V16-Technical-Reference-LaTeX.pdf`.

---

## 2026-12-05 — Inspect V16 Results & Review `v16.1_plan.md`
- **Status:** **done**
- **Summary:** Inspected completed V16 100-epoch training history (`checkpoints/piano-v16-colab.history.jsonl`), full-recording benchmark in `all-models/comparison.json`, all 16 cached V16 `.npz` probability files vs. `v15.3-4s-min20ms`, `v16.1_plan.md`, and ran physics + CUDA FP16 memory checks on the proposed V16.1 512-band / 256-token encoder:
  1. **V16 full-recording results (epoch 96, 4 s, 20 ms):** Overall **`72.39`** (only `1.22 pts` behind ByteDance's `73.61`), Held-out Note F1 **`83.32%`** (`+0.63` vs. `v15.3-4s-min20ms`'s `82.69%`), Offset MAE **`84.16 ms`** (**already beats ByteDance's `84.96 ms`!**), Offset P90 **`114.4 ms`** (`-31.5 ms` vs. V15.3), Pedal F1 **`96.06%`**, Runtime **`515.0 s`** (`4.43×` faster than ByteDance).
  2. **Key V16 diagnostic finding:** V16 **regressed on Onset F1 across every register** (`94.06%` vs. `v15.3-4s-min20ms`'s `94.54%`, `-0.48 pts`; Bass `-1.12 pts`, Treble `-0.65 pts`, Mid `-0.40 pts`, Low-Mid `-0.31 pts`), octave substitutions rose `+34%` (`85 → 114`), velocity val loss worsened `+14%` (`0.0022 → 0.0025`), and pedal val loss overfit after epoch 47 (`0.1193 → 0.1485`). Root cause: collapsing 4 encoders into one shared encoder lets sustain losses (`frame + release + offset + pedal = 91.4%` of total loss) drown out onset gradients (`8.6%`).
  3. **Audit of `v16.1_plan.md`:** (a) `LogFrequencyScale(4096, 512)` has `step < df (3.91 Hz)` on **230/512 bands (`44.9%`, everything below `353.4 Hz` / F4)**, creating 95 adjacent pairs with cosine similarity `> 0.95` — adding zero physical bass/low-mid resolution while costing `4×` attention FLOPs (`256²` vs. `128²`) and **`+46%` activation VRAM/sample** (`624 → 914 MiB/sample` on CUDA FP16); (b) `v16.1_plan.md` misses that V16 is already benchmarked in `all-models`, mixes 20 ms V16 with 40 ms V15.3 in its context table, and still lists the 7 already-fixed legacy-signature failures as expected.
  4. **Recommendations:** Prioritize **splitting a dedicated onset+velocity transient encoder (with spectral flux `Δ spec` + higher onset loss weight + quiet-note weighting)**, **`10 ms` hop (`hop=160`)**, and **weight EMA + EQ/pitch augmentation + stronger pedal regularization** over oversampling `4096` FFT to `512` bands / `256` tokens (or if pursuing 512 bands, pair it with `8192` FFT rather than `4096` FFT).
- **Files Accessed:**
  - `WORKING_LOG.md`, `handoff.md`, `v16.1_plan.md`
  - `diagnostics/comparisons/all-models/{comparison.json,summary.csv,bytedance-reference.json}`, `diagnostics/comparisons/v15.3-4s-min20ms/comparison.json`, and 16 V16 + 16 V15.3 `.json`/`.npz` cache pairs in `diagnostics/comparisons/all-models/cache/`
  - `checkpoints/piano-v16-colab.history.jsonl`, `checkpoints/piano-v16-colab.pt`
  - `piano_ml/model.py`
  - `<Artifact Directory Path>/scratch/{inspect_v16_results.py,diagnose_v16_vs_v153.py}`

---

## 2026-12-05 — Inspect Updated `v16.1_plan.md` (10 ms + 8192 FFT + Transient Stem + Losses + EMA)
- **Status:** **done**
- **Summary:** Reviewed updated `v16.1_plan.md` against `piano_ml/{model.py,training.py,policies.py,event_targets.py,decode.py,inference.py}` and identified 5 concrete implementation traps to fix before coding:
  1. **Zero-init before LayerNorm (`v16.1_plan.md:49`):** Zero-initializing `Linear(1024 → 512)` *before* `LayerNorm + GELU` hits `LayerNorm(0)` at init (degenerate gradient). Put the zero-init `Linear` *last* (`LayerNorm(1024) → GELU → Dropout → Linear(1024 → 512, zero-init)`).
  2. **Hard-coded `release_frames=3` & `HOP_LENGTH` at 10 ms (`model.py:2460,2464,2497,2502`):** `release_frames=3` drops release hysteresis from `60 ms` to `30 ms` at `hop=160` (must default to `6` frames = `60 ms`); base `V14.__init__` hard-codes `HOP_LENGTH` in 3 places and must allow `160` via a class attribute.
  3. **EMA warmup & buffers (`v16.1_plan.md:66`):** Doing EMA on *all buffers* breaks integer `num_batches_tracked` (`int64`) and double-smooths `FrequencyBandNorm` running stats — EMA floating-point parameters only and `copy_()` buffers directly; add standard warmup `min(decay, (1+step)/(10+step))` so early-epoch EMA validation doesn't lag raw weights by ~10 epochs.
  4. **Quiet-note weighting trap (`v16.1_plan.md:61`, `event_targets.py:42`):** `targets["velocity"] == 0` on all negative frames (`targets["onset"] == 0`), so weighting must be gated to `pos = targets["onset"] > 0`, normalized over positive frames only (with empty-batch guard), leaving negative frames at `1.0`.
  5. **10 ms + 6 s L4 VRAM & runtime reality (`v16.1_plan.md:93-96`):** At `601` frames (`2×` V16), `bs=24` will OOM on 22 GB L4 (`~29–32 GB`), so `bs=12, accum=2` (`~16–18 GB`) will be the real L4 default, and 100 epochs will take `~24–26 h` (`~850–950 s/ep` vs. V16's `425 s/ep`). Also verified `inference_context = 0.5 s` (`8,000` samples) safely covers `long_fft = 8192` half-window (`4,096` samples), and noted remaining stale benchmark / legacy-test notes on lines 4–15 and 112.
- **Files Accessed:**
  - `WORKING_LOG.md`, `v16.1_plan.md`
  - `piano_ml/{model.py,training.py,policies.py,event_targets.py,decode.py,inference.py}`
  - `checkpoints/piano-v16-colab.history.jsonl`

---

## 2026-12-05 — Patch Fixes into `v16.1_plan.md`
- **Status:** **done**
- **Summary:** Patched all 5 technical fixes and updated benchmark context directly into `v16.1_plan.md` (real V16 vs. V15.3 20 ms vs. ByteDance context, `LayerNorm(1024) → GELU → Dropout → Linear(1024 → 512, zero-init)` fusion order & param count `≈ 14,029,630`, base-class `HOP_LENGTH` + `release_frames = 6` at 10 ms, positive-only quiet-note weighting & silent-clip guard, float-params-only EMA + warmup + direct buffer copy + `ema_updates` in `.last.pt`, realistic L4 `--batch-size 12 --accumulation-steps 2` primary config, and updated test checklist without the stale 7-legacy-failures note).
- **Files Accessed:**
  - `WORKING_LOG.md`, `v16.1_plan.md`

---

## 2026-12-05 — Implement V16.1 (10 ms grid, 8192 long FFT, transient onset branch, loss/EMA upgrades)
- **Status:** **Done** (code tar needs manual Drive upload)
- **Plan:** `v16.1_plan.md`
- **Summary:** `TransientKeyQueryPianoNet` (V16.1, format 46, 14,029,630 params): hop 160 via new `default_hop_length` class attribute on the V14 base, long FFT 8192, release_frames 6, ±50 ms triangles (`policies.py`), `V161TransientStem` (zero-init fusion) added to the onset branch, pedal dropout 0.35. Losses: onset weight 2.5, normalized quiet-onset weighting, velocity BCE (V16.1-only, older versions byte-identical). New `piano_ml/ema.py` (params-only EMA, warmup, buffers copied); validation/.pt/.best-note.pt use EMA, .last.pt keeps raw+EMA. CLI: `--model-version 16.1`, `--onset-loss-weight`, `--quiet-onset-weight`, `--velocity-loss`, `--pedal-dropout`, `--ema-decay`. App label "V8.1 to V16.1", prefers piano-v16.1*.pt. Web Colab page/README/notebook/inspector/catalog updated.
- **Measured (RTX 4050, cuDNN, bf16, per 6 s sample):** V16 0.58 GB, V16.1@20 ms 0.66 GB, V16.1@10 ms 1.31 GB → bs12 ≈16 GB, bs24 ≈32 GB; step ≈2.3× V16. Colab recipe bs 12 × acc 2.
- **Verification:** `tests/test_v161.py` 19/19; full suite 1099 tests, only failures were my new test's typo and the catalog 10 ms frame-count assertion (both fixed and re-run green); the 7 old legacy-signature failures no longer occur. GPU smoke start + resume (EMA restored), 20 s `transcribe_audio` at 10 ms. Screenshots: `diagnostics/v161-colab-commands.jpg`, `diagnostics/v161-architecture-explorer.jpg`, `diagnostics/v161-desktop-app.png`.
- **Drive:** notebook `PianoTraining-V16.1.ipynb` id `1DfEUSCEgBsbx7mQ49uemp9_iHXS7wuTC`. `piano-code-v16.1.tar` (2,713,600 bytes, SHA-256 `f573326e…be534ac`) NOT uploaded: Drive connector refused file references this session.
- **Files:** model.py, training.py, policies.py, ema.py (new), __main__.py, inference.py, orthogonal.py, augmentation.py, architecture_inspect.py, architecture_catalog.py, app.py, README.md, docs/model-v161.md (new), docs/model-v16.md, docs/model-versions.md, PianoTraining-V16.1.ipynb (new), piano-code-v16.1.tar (new), tests/test_v161.py (new), tests/test_v16.py, tests/test_v15_app.py, tests/test_architecture_catalog.py.

---

## 2026-12-05 — Summarize Older Working Log Entries (2026-12-01 to 2026-12-04)
- **Status:** **done**
- **Summary:** Compacted all `2026-12-01` through `2026-12-04` entries in `WORKING_LOG.md` into an archived per-day summary (preserving model versions/formats/params, benchmarks, dataset manifests, cleanup savings, PDFs, and Drive IDs) while keeping all `2026-12-05` entries intact.
- **Files Accessed / Modified:** `WORKING_LOG.md`

---

## 2026-12-05 — Sheet Music window (quantized grand staff + MusicXML export)
- **Status:** **Done**
- **Plan:** `C:\Users\jjteo\.claude\plans\i-want-to-change-eager-blossom-of-a392a78e-e2c0-4cdb-a148-bd3c6e3dcd02.md` — new `piano_ml/sheet/` package (analyze key/tempo, quantize, arrange hands/voices/measures, spelling, matplotlib engraver, MusicXML), new `piano_ml/sheet_window.py` Tk window opened from a "Sheet music…" button in `piano_ml/app.py`.
- **Files accessed:** `WORKING_LOG.md`, `.claude/launch.json`, `web_app.py`, `piano_ml/web.py`, `piano_ml/score.py`, `piano_ml/app.py`, `piano_ml/viewer.py`, `piano_ml/inference.py`, `piano_ml/decode.py`, `piano_ml/midi.py`, `piano_ml/__main__.py`.
- **Summary:** New `piano_ml/sheet/` package: key (Krumhansl–Kessler) + tempo/downbeat suggestion, grid quantization (8th/16th/16th+triplets, pickup bars), hand split, two-voice split for held notes, barline ties, meter-aware duration splitting, beat beaming, key-aware spelling with per-measure accidentals, matplotlib engraver (key/time signatures, beams, flags, rests, ties, triplets, ledger lines, optional note names/pedal/dynamics) and MusicXML 4.0 export. `piano_ml/sheet_window.py` adds a separate Tk window opened from a new **Sheet music…** button; Staff tab unchanged. README section added.
- **Verification:** `tests/test_sheet_music.py` 18/18; full suite 1135 tests OK (5 skipped). Launched the real app and opened the window on a synthetic D-major piece and a MAESTRO excerpt; screenshots `diagnostics/sheet-music-window-synthetic.png`, `diagnostics/sheet-music-window-maestro.png`, `diagnostics/sheet-music-button.png`.
- **Files created/edited:** `piano_ml/sheet/{__init__,model,analyze,quantize,arrange,spelling,engrave,musicxml}.py`, `piano_ml/sheet_window.py`, `tests/test_sheet_music.py`, `piano_ml/app.py`, `README.md`, three diagnostics screenshots; read `data/maestro/2004/*.midi` and `diagnostics/bytedance-desktop-result.json` for testing.

---

## 2026-12-05 — Staff tab uses the engraved score (rests, key/time, MusicXML, MuseScore)
- **Status:** **Done**
- **Summary:** Replace the time-grid Staff tab drawing with the `piano_ml/sheet` engraver; move tempo/key/time/grid/hand-split/downbeat controls into the Staff tab; keep buttons for the full Sheet music window, Export MusicXML and Open in MuseScore; keep playback cursor/page follow/click-to-seek.
- **Files accessed:** `WORKING_LOG.md`, `piano_ml/app.py`, `piano_ml/score.py`, `piano_ml/sheet/engrave.py`, `piano_ml/sheet_window.py`, `piano_ml/sheet/{model,arrange,musicxml}.py`, `tests/test_app_performance.py`, `tests/test_sheet_music.py`, `README.md`; created `piano_ml/sheet/musescore.py`.
- **Changes:** Staff tab draws the `piano_ml/sheet` engraved score (2 systems/page, page width follows the tab size and zoom) with tempo/key/time/downbeat/grid/hand-split/min-note controls, auto-detect, note names/pedal/dynamics; cursor follows playback inside systems, page follow, click-to-seek. Buttons: Show sheet… (full-page window seeded with Staff settings), Export MusicXML…, Open in MuseScore. Score now starts at the first note: leading silent bars skipped, off-beat start becomes pickup measure 0 (`implicit="yes"`). Header "Sheet music…" button moved into the Staff tab. Printed metronome rounded.
- **Verification:** sheet tests 23/23, full suite 1141 OK (5 skipped). Screenshots `diagnostics/staff-tab-engraved-synthetic.png`, `diagnostics/staff-tab-engraved-maestro.png`; MuseScore 4 CLI render of the export `diagnostics/musescore-import-synthetic.png`.

---

## 2026-12-05 — Audit & Suggestions for Tempo, Key, and Time Signature Prediction
- **Status:** **done**
- **Summary:** Audited `piano_ml/sheet/analyze.py` and its integration in `piano_ml/app.py`, `piano_ml/sheet_window.py`, and `piano_ml/sheet/quantize.py`, and benchmarked it on local MAESTRO MIDIs. Identified core root causes: (1) global phase-coherent resultant `_resultant()` suffers from both rubato phase cancellation (`2–8%` beat fit across all 20 MAESTRO val/test pieces) and first-harmonic subdivision cancellation (steady 8ths/16ths/triplets cancel at the beat period); (2) time signature is not predicted at all (`suggest()` uses the UI dropdown as a fixed input and hard-codes `periods * 2` in `detect_tempo`); (3) `detect_keys()` uses Krumhansl–Kessler on a flat global duration histogram (`73.3%` on 60 key-titled MAESTRO pieces vs. `83.3%` with Albrecht–Shanahan + bass/edge weighting alone) and ignores sustain pedals, harmonic anchors, and modulations; (4) static single-BPM quantization breaks down on expressive rubato piano. Delivered a phased improvement plan covering symbolic upgrades, beat-tracked quantization, and optional neural beat/downbeat tracking.
- **Files accessed:** `WORKING_LOG.md`, `piano_ml/sheet/analyze.py`, `piano_ml/sheet/model.py`, `piano_ml/sheet/quantize.py`, `piano_ml/sheet/__init__.py`, `piano_ml/sheet/spelling.py`, `piano_ml/sheet/arrange.py`, `piano_ml/sheet_window.py`, `piano_ml/app.py`, `tests/test_sheet_music.py`, `requirements.txt`, `diagnostics/bytedance-desktop-result.json`, `data/maestro/maestro-v3.0.0.csv` (and local MAESTRO MIDIs read-only)

---

## 2026-12-06 — Suggest Optimizations for Pedal-Extended Long Notes in Sheet Music
- **Status:** **done**
- **Summary:** Diagnosed why notes inside sustain pedal intervals appear as cluttered tied/multi-voice long notes (e.g. `♩ ⁀ ♪ ⁀ 𝅗𝅥 | ⁀ ♪`): the transcription models predict sustain-extended sounding durations (`extend_sustain_notes` in `midi.py`), while `quantize.py` and `arrange.py` (`split_voices`) ignore `pedals` completely and treat pedal-sustained tails (including syncopated/legato-pedal overhang past barlines) as finger-held polyphony. Suggested a clean 5-part post-`split_hands` / pre-`split_voices` optimization in `piano_ml/sheet/arrange.py` (tag pedal-sustained endings, trim legato-pedal barline overhang, collapse unplayable/arpeggio pedal-held notes to single-voice next-onset duration, snap remaining sustained durations to tie-free metrical values, and couple to the Pedal marks toggle).
- **Files accessed:** `WORKING_LOG.md`, `piano_ml/sheet/quantize.py`, `piano_ml/sheet/arrange.py`, `piano_ml/decode.py`, `piano_ml/midi.py`

---

## 2026-12-05 — Improve tempo / downbeat / time-signature / key suggestions for the score
- **Status:** **Done**
- **Summary:** Address review findings: global-phase tempo cancellation, first-harmonic subdivision trap, rigid constant-BPM quantization, no time-signature prediction, Krumhansl–Kessler key errors, pedal ignored, raw-r confidence. Plan: local multi-harmonic tempogram + beat tracking, tempo-map quantization, meter/downbeat detection, corpus key profiles with pedal/bass/edge weighting and margin confidence; evaluate on local MAESTRO.
- **Files accessed:** `WORKING_LOG.md`, `piano_ml/sheet/{analyze,quantize,model,arrange,musicxml}.py`, `piano_ml/midi.py`, `piano_ml/app.py`, `piano_ml/sheet_window.py`, `tests/test_sheet_music.py`, `README.md`, `data/maestro/maestro-v3.0.0.csv` + 537 local MAESTRO MIDI (read only).
- **Changes:** `analyze.py` rewritten: local 8 s ACF tempogram + tatum-multiple beat level + DP beat tracker on local tempo curve; subdivision vote (simple/compound), per-beat accents (loudness, bass, length, harmonic change) → meter (2/3/4, 6/8 vs 3/4 eighth-level check) and downbeat; key from pedal-extended, bass/opening/ending-weighted pitch classes with Temperley+KK profiles, softmax probability (T=0.08 fitted). `model.py` `TimeMap` + `ScoreSettings.beat_times` (follow tracked beats; BPM picks beat level ×2/×3/×3:2, other BPM = constant). Quantizer/Score/cursor use the map; MusicXML writes per-bar `<sound tempo>`. Staff tab + sheet window: auto-detect sets meter, "Follow tempo changes" checkbox, key alternatives with %.
- **Evaluation (diagnostics/sheet-analysis-before-after.json):** synthetic 84 pieces: beat F1 0.475→0.873, downbeat 17%→89%, meter family 71%→94%, tempo within 6% (octave-tolerant) 67%→94%; MAESTRO 323 titled keys 77.4%→86.7% (held-out half 86.3%); grid error 0.0425→0.0241 beats; notation on 90 pieces: residual 35→18 ms, ties/note 0.17→0.10. Harness scripts in session scratchpad `eval/` (not in repo).
- **Verification:** sheet tests 28/28; full suite 1146 OK (5 skipped). Screenshot `diagnostics/staff-tab-tempo-following.png`; MuseScore CLI imported a tempo-following export.

---

## 2026-12-05 — Add sheet-analysis benchmark scripts to the repo
- **Status:** **Done**
- **Summary:** Move the before/after evaluation harness (MAESTRO cache, synthetic generator, suggestion/key/grid metrics, notation metrics, previous analyzer) from the session scratchpad into `benchmarks/sheet_analysis/` with repo-relative paths and one command to rerun.
- **Files accessed:** `WORKING_LOG.md`, scratchpad `eval/{cache,synth,run,notation,old_analyze}.py`, `.gitignore`, `README.md`, `diagnostics/sheet-analysis-before-after.json`
- **Created:** `benchmarks/__init__.py`, `benchmarks/sheet_analysis/{__init__,__main__,maestro,synth,previous_analyzer}.py`, `tests/test_sheet_benchmark.py`; `.gitignore` adds `benchmarks/sheet_analysis/.cache/` (91 MB MAESTRO pickle).
- **Verification:** `python -m benchmarks.sheet_analysis` (86 s) reproduces the earlier numbers exactly and rewrote `diagnostics/sheet-analysis-before-after.json`; `--quick` 15 s; `tests/test_sheet_benchmark.py` 3/3.

---

## 2026-12-06 — Shorter note values under the sustain pedal
- **Status:** **Done**
- **Summary:** Notes struck under the pedal were written with their full sounding length (held half notes, ties, second voices). Write them only up to the next onset in the same hand, capped at the pedal release and bar line; setting `pedal_simplify` with a checkbox in the Staff tab and sheet window.
- **Files accessed:** `WORKING_LOG.md`, `piano_ml/sheet/{arrange,quantize,model,musicxml,musescore}.py`, `benchmarks/sheet_analysis/synth.py`, `piano_ml/app.py`, `piano_ml/sheet_window.py`, `tests/test_sheet_music.py`
- **Changes:** `arrange.pedal_simplify` (cut held notes at the next onset in the hand / pedal release / bar line; fill gaps only up to half a beat), `ScoreSettings.pedal_simplify`, "Short notes under pedal" checkbox in `app.py` and `sheet_window.py`, README note, new test in `tests/test_sheet_music.py`.
- **Evaluation:** 40 pedalled MAESTRO 90 s excerpts: staves with a 2nd voice 30.2%→14.6%, ties/head 0.123→0.091, half-or-longer 2.8%→1.7%, visible rests/bar 3.26→2.67. Screenshot `diagnostics/staff-pedal-short-notes-before-after.png` (Nocturne in C# minor, before top / after bottom).
- **Verification:** `tests.test_sheet_music` 29/29, sheet + app performance + benchmark tests 42/42; full suite 1150 OK (5 skipped).

---

## 2026-12-06 — Pedal notation refinements from the pasted review
- **Status:** **Done**
- **Summary:** Extend `arrange.pedal_simplify`: syncopated pedal (pressed up to a beat after the strike) counts; left-hand bass anchor (lowest sounding note on a strong beat, all notes over it within an octave) stays held as one untied value; notes ending in silence take the end within half a beat with the fewest tied pieces. Evaluate on sustain-extended MAESTRO notes (what the models output).
- **Files accessed:** `WORKING_LOG.md`, `piano_ml/sheet/arrange.py`, `piano_ml/midi.py`, `tests/test_sheet_music.py`, `README.md`, `diagnostics/staff-pedal-short-notes-before-after.png`, scratchpad `pedal_eval.py`, `pedalshot.py`
- **Evaluation:** 40 pedalled MAESTRO 90 s excerpts, sustain-extended: off / previous rule / now — ties per head 0.219 / 0.114 / 0.092, bar-line ties 0.083 / 0.027 / 0.016, staves with a 2nd voice 62.5% / 15.4% / 11.3%.
- **Verification:** `tests.test_sheet_music` 31/31 (2 new), full suite 1152 OK (5 skipped); before/after screenshot of the Staff tab on a sustain-extended Nocturne.

---

## 2026-12-06 — Deep Review of Post-Upgrade Sheet Pipeline & SOTA Comparison
- **Status:** **done**
- **Summary:** Reviewed the user's upgraded `piano_ml/sheet/{analyze,arrange,quantize,model}.py`, `diagnostics/sheet-analysis-before-after.json`, and `diagnostics/staff-pedal-short-notes-before-after.png` (Chopin Nocturne in C# minor), and researched SOTA MIDI-to-score / audio-to-score approaches (`Beat This!`, `PM2S`, Nakamura merged-output HMM, Foscarin rhythm-tree quantization & `PKSpell`, Beyer & Dai 2024 seq2seq Transformer, MuseScore `importmidi`, and the `ASAP` benchmark). Identified why the heuristic pipeline hits a ceiling (tempo octave errors `59.5%` exact vs `94%` octave-tolerant; global fixed downbeat phase `index % per_bar`; `±25%` tempo clamp failing on rubato/fermatas; independent onset/offset rounding creating `♩ ⁀ ♪. 𝄿` outside pedals; greedy C4 hand split; static pitch spelling) and provided a concrete, priority-ordered roadmap combining pretrained neural trackers (`Beat This!` / `PM2S`) with rhythm-complexity quantization, offset regularization, and ASAP evaluation.
- **Files accessed:** `WORKING_LOG.md`, `piano_ml/sheet/analyze.py`, `piano_ml/sheet/arrange.py`, `piano_ml/sheet/quantize.py`, `piano_ml/sheet/model.py`, `diagnostics/sheet-analysis-before-after.json`, `diagnostics/staff-pedal-short-notes-before-after.png`

---

## 2026-12-06 — Prioritize triplets in the staff rhythm
- **Status:** **Done**
- **Summary:** Triplets are not recognized. Investigate the triplet decision in `quantize.py` (only active with the "16th + triplets" grid, strict evidence), make triplets the preferred reading per beat with neighbour context, and enable it by default / from auto-detect. Measure with a synthetic triplet benchmark.
- **Files accessed:** `WORKING_LOG.md`, `piano_ml/sheet/{quantize,arrange,analyze,model}.py`, `piano_ml/app.py`, `piano_ml/sheet_window.py`, `piano_ml/midi.py`, `tests/test_sheet_music.py`, `tests/test_sheet_benchmark.py`, `benchmarks/sheet_analysis/{__main__,synth,maestro}.py`, `README.md`, `diagnostics/sheet-analysis-before-after.json`; created `benchmarks/sheet_analysis/triplets.py`, `diagnostics/staff-triplets-before-after.png`, `diagnostics/staff-nocturne-cleanup-before-after.png`; created then deleted `benchmarks/sheet_analysis/hands.py` (Viterbi hand split did not beat the greedy one); scratchpad eval scripts.
- **Also (from the second pasted review, symbolic option):** note-end cleanup for all notes (`arrange.simplify_ends`, `ScoreSettings.simplify_durations`), bar re-sync Viterbi (`analyze.realign_bars`), wider local tempo (`LOCAL_TEMPO_RANGE` 0.6-1.7, `LOCAL_TEMPO_SIGMA` 0.45), `COMPOUND_SHARE` 0.55 → 0.9. Tried and rejected with numbers: tempo prior centre 90/98 (meter family 94% → 89%), beat smoothing (MAESTRO grid error 0.023 → 0.034), Viterbi hand split (87.2% vs greedy 87.3% on a synthetic hand set). Neural backends (Beat This!, PM2S) and ASAP not done: need downloads.
- **Evaluation:** triplet benchmark (60 pieces, uneven triplets): true beats triplets 98.5%, duple 98.5% (default 16th grid 0%); auto-detect limited by half/double tempo. Main benchmark: beat F1 0.868, downbeat 91.7% (was 89.3%), meter 69%, family 94%, tempo 61.9%, MAESTRO grid 0.0233, notation residual 16.5 ms, ties/note 0.042. Fermata set: downbeats 41.7% → 78.3%. Tempo-change set: beat F1 0.61 → 0.72.
- **Verification:** `tests.test_sheet_music` 37/37, sheet + app + benchmark tests 51/51; full suite 1159 OK (5 skipped).

---

## 2026-12-06 — Prototype Beat This! neural beat/downbeat backend
- **Status:** **Done**
- **Summary:** Optional audio beat + downbeat tracker (CPJKU Beat This!, ISMIR 2024) feeding the staff suggestions when the recording is available; keep the NumPy analyzer as fallback. Benchmark against the current analyzer on rendered audio with known beats.
- **Files accessed:** `WORKING_LOG.md`, `piano_ml/sheet/{analyze,neural_beats}.py` (neural_beats created), `piano_ml/app.py`, `piano_ml/synthesis.py`, `piano_ml/soundfont.py`, `benchmarks/sheet_analysis/{__main__,synth,triplets,maestro}.py`, `benchmarks/sheet_analysis/neural.py` (created), `tests/test_neural_beats.py` (created), `README.md`, `diagnostics/sheet-analysis-neural.json` (created), `diagnostics/staff-beat-this-option.png` (created); installed site-packages `beat_this` 1.1.0, einops, soxr, rotary-embedding-torch, soundfile; checkpoints `~/.cache/torch/hub/checkpoints/beat_this-{final0,small0}.ckpt` (77.3 MB, 8.1 MB), approved by the user
- **Design (after 5 variants):** analyzer picks beat level + meter; model beats split/merged to it, -15 ms latency; model downbeats define bars (`regular_bars`, `choose_downbeats`); fallback to analyzer when pulse ratio not 1/4..4 or bar consistency < 70%; `analyze.finish_suggestion` factored out of `suggest`. App: "Neural beats (Beat This!)" checkbox, worker thread + queue polling (an `after` call from the worker thread silently failed).
- **Evaluation:** synthetic downbeats 91.7→94.0%, fermata 76.7→86.7%, tempo change 70→76.7%, beat F1 0.868→0.859, triplets equal; MAESTRO 30 excerpts: model bars used 6, residual 19.2→20.4 ms (metric favours onset-snapped beats).
- **Verification:** `tests/test_neural_beats.py` 4/4; full suite 1163 OK (5 skipped); app screenshot `diagnostics/staff-beat-this-option.png`.

---

## 2026-12-06 — Audit Claude's Latest Sheet Pipeline + Neural vs Non-Neural Assessment
- **Status:** **done**
- **Summary:** Inspected Claude's `piano_ml/sheet/neural_beats.py`, `diagnostics/sheet-analysis-neural.json`, `diagnostics/staff-beat-this-option.png`, and `diagnostics/staff-nocturne-cleanup-before-after.png`. Diagnosed why results are still not good enough: (1) `Beat This!` is an audio-only general-genre (pop/drums) beat tracker, and Claude's `bar_consistency < 0.7` guard falls back to NumPy on 24/30 MAESTRO excerpts, overrides its tempo level with NumPy's (preserving 2× octave errors like `125 BPM` on Chopin's Nocturne), and uses hard peaks minus fixed `15 ms` instead of fusing continuous probabilities with note onsets; (2) real piano rubato/fermatas still cause whole-bar empty rests and double-time notation. Answered the neural vs. non-neural question honestly: non-neural DSP/HMM hits a hard ceiling (~55–70%) on expressive solo piano beat/downbeat/meter/note-value transcription, whereas symbolic piano-score neural models (`PM2S`, `MIDI2ScoreTransformer`) are purpose-built for `(expressive MIDI) → (published score)`, while non-neural rules remain best for engraving cleanup and steady/pop music. Recommended benchmarking against ASAP annotations (which overlap directly with MAESTRO) and trying `PM2S` / `MIDI2ScoreTransformer` (plus optional non-neural & UX quick wins).
- **Files accessed:** `WORKING_LOG.md`, `piano_ml/sheet/neural_beats.py`, `diagnostics/sheet-analysis-neural.json`, `diagnostics/staff-beat-this-option.png`, `diagnostics/staff-nocturne-cleanup-before-after.png`, `piano_ml/sheet/quantize.py`, `piano_ml/sheet/arrange.py`

---

## 2026-12-06 — ASAP real-score benchmark (Step 1 of the pasted review)
- **Status:** **Done**
- **Summary:** Build a benchmark that scores the staff analyzer (NumPy, Beat This!) against human ASAP annotations (beats, downbeats, time signatures) on the MAESTRO performances already in `data/maestro/`, before trying PM2S / MIDI2ScoreTransformer.
- **Files accessed:** `WORKING_LOG.md`, `benchmarks/sheet_analysis/{maestro,neural,__main__}.py`, `piano_ml/sheet/{analyze,neural_beats,spelling}.py`, `data/maestro/` (MIDI + wav), `README.md`, `tests/test_sheet_benchmark.py` (ASAP test added); created `benchmarks/sheet_analysis/asap.py`, `diagnostics/sheet-analysis-asap.json`; downloaded `data/asap/{metadata.csv,asap_annotations.json}` (0.4 + 44.9 MB, approved by the user; `data/` is git-ignored); Beat This! cache in `benchmarks/sheet_analysis/.cache/`.
- **Alignment:** ASAP `start` column is only approximate (55 of 271 local pieces); offset searched within ±5 s for the most beats on onsets, then a soft score for the exact peak. 267 kept, median 98% of beats within 30 ms of an onset.
- **Evaluation (267 pieces, first 90 s), numpy / app Beat This! / raw Beat This!:** right pulse 29% / 30% / 93% (numpy x2 on 18%), beat F1 0.55 / 0.58 / 0.92, downbeat F1 0.39 / 0.52 / 0.84, meter ok 55% / 58% / 73%, quarter tempo 40% / 41% / n.a., key signature 78%. Caveat: Beat This! training data includes ASAP. Chopin Nocturnes are not in the matched set.
- **Verification:** `tests.test_sheet_benchmark` 5/5 (unittest; pytest not installed).

---

## 2026-12-06 — Fix the Beat This! wrapper (use the model's beats and bars)
- **Status:** **Done**
- **Summary:** `neural_beats.suggest_from_audio` forces the model onto the onset analyzer's beat level and falls back on most real pieces; on ASAP that loses beat F1 0.92 → 0.58. Use the model's own beats and downbeats, decide only simple vs compound notation from the notes, drop the fallbacks that discard good tracking, and re-measure on ASAP and the synthetic sets.
- **Files accessed:** `WORKING_LOG.md`, `piano_ml/sheet/neural_beats.py` (rewritten wrapper; removed `match_level`, `regular_bars`, `bar_consistency`, fallback flags), `piano_ml/sheet/analyze.py` (read), `piano_ml/sheet/engrave.py`, `piano_ml/sheet/model.py`, `piano_ml/sheet/__init__.py`, `piano_ml/sheet_window.py` (read), `tests/test_neural_beats.py` (rewritten), `benchmarks/sheet_analysis/{asap,neural,triplets,synth,maestro}.py` (read/run), `diagnostics/sheet-analysis-asap.json`, `diagnostics/sheet-analysis-neural.json` (regenerated), `diagnostics/staff-beat-this-wrapper-fix.png` (created), `README.md`; scratchpad scripts `variants.py`, `diag.py`, `density.py`, `lag.py`, `latsnap.py`, `trip.py`, `render.py`.
- **Design:** model beats = written beats, model downbeats as weight-10 accents in `analyze.realign_bars` (via `finish_suggestion(extra_accents=...)`); beats per bar from model bars (analyzer bar length when every beat is a downbeat); compound from `analyze.subdivision`; split beats < 55 BPM with >= 5 onsets each. Tried and rejected: onset snapping 30-70 ms (ASAP beat F1 0.86 → 0.84), bar-consistency fallback 0.5/0.7 (0.82/0.78), `regular_bars` re-spacing (pulse 83% vs 93%: inserted beats in irregular model bars), latency 6 ms (measured on ASAP, no gain).
- **Evaluation:** ASAP 267, app option before → after: pulse 30% → 91%, beat F1 0.58 → 0.90, downbeat F1 0.52 → 0.83, meter 58% → 75%, quarter tempo 41% → 60% (Chopin 23% → 77%). Synthetic (rendered) before → after: downbeats 94.0 → 95.2%, fermata 86.7 → 93.3%, tempo change 76.7 → 100%, beat F1 0.859 → 0.817, quarter tempo 59.5 → 46.4%, meter 71.4 → 61.9%, triplets 64.7 → 55.7%; MAESTRO notation residual 20.4 → 29.4 ms.
- **Verification:** full suite 1166 OK (5 skipped), incl. `tests.test_neural_beats` 6/6 and `tests.test_sheet_benchmark` 5/5; staff render `diagnostics/staff-beat-this-wrapper-fix.png` (Ballade No. 1: analyzer 162 BPM 3/4, fixed 41 BPM 2/4, ASAP 41 BPM 4/4).

---

## 2026-12-06 — Prototype PM2S (symbolic performance-MIDI-to-score) backend
- **Status:** **Done**
- **Summary:** Try PM2S (Liu et al., ISMIR 2022) on the transcribed notes: beats, downbeats, time signature, key, hand parts. Compare with the onset analyzer and Beat This! on the ASAP real-score benchmark and the synthetic sets.
- **Files accessed:** `WORKING_LOG.md`, `.gitignore` (added `third_party/`); downloaded (approved by the user) `third_party/PM2S/` (GitHub zip, MIT) with checkpoints `pm2s/_model_state_dicts/{beat,quantisation,hand_part,key_signature,time_signature}/*.pth` (392 MB, Zenodo 10520196, CC-BY-4.0), `pip install pretty_midi`; read `third_party/PM2S/pm2s/{pm2s.py,constants.py,features/*.py,io/midi_read.py}`, `dev/metadata/metadata.csv`; created `piano_ml/sheet/pm2s_backend.py`, `tests/test_pm2s_backend.py`, `diagnostics/staff-pm2s-option.png`; edited `piano_ml/sheet/neural_beats.py` (factored out `suggest_from_beats`, keys + split_slow args), `benchmarks/sheet_analysis/{asap,neural}.py` (PM2S trackers, PM2S validation-split summary, caches `.cache/pm2s-*.pkl`), `README.md`; regenerated `diagnostics/sheet-analysis-{asap,neural}.json`; scratchpad `hybrid.py`, `keys.py`, `render_pm2s.py`.
- **Evaluation:** ASAP 267 (PM2S valid split 38) numpy / Beat This! / PM2S: pulse 29 / 91 / 85% (13 / 92 / 89%), beat F1 0.55 / 0.90 / 0.83, downbeat F1 0.39 / 0.83 / 0.59, quarter tempo 40 / 60 / 60%, key signature 78 / 78 / 94% (63 / 63 / 76%); PM2S Liszt pulse 18%. Beat This! + PM2S key: key 95% (76%), beats unchanged; + PM2S 3/4-4/4: meter ok 75 → 61% (rejected). MAESTRO outside ASAP (170, title keys): key signature numpy 61%, PM2S 84%. Synthetic numpy / Beat This! / PM2S: beat F1 0.868 / 0.817 / 0.815, downbeats 91.7 / 95.2 / 79.8%, triplets 64.7 / 55.7 / 59.7%; MAESTRO notation residual 19.2 / 29.4 / 21.2 ms, ties 0.049 / 0.037 / 0.025.
- **Verification:** full suite 1170 OK (5 skipped), incl. `tests.test_pm2s_backend` 4/4 (model run included); staff render `diagnostics/staff-pm2s-option.png` (Ballade No. 1: PM2S G minor, correct; analyzer C minor; PM2S 81 BPM vs true 41).
- **Not done:** app option (no UI change), hand-part and quantisation models not evaluated; PM2S tested on reference MIDI, not on the app's transcriptions.

---

## 2026-12-07 — Wire PM2S into the app
- **Status:** **Done**
- **Summary:** Add a PM2S option next to Auto-detect in the staff controls: from the notes alone it gives beats, bar lines and key signature; with Beat This! also on and the recording available, Beat This! beats/bars + PM2S key signature (the best combination on ASAP). Run in the background like Beat This!.
- **Files accessed:** `WORKING_LOG.md`, `piano_ml/app.py` (checkbox "Neural key & beats (PM2S)", `_start_neural_detect(beat_this, pm2s)`, `_neural_label`), `piano_ml/sheet/pm2s_backend.py` (`model_keys`, `suggest_combined`), `piano_ml/sheet/analyze.py` (`KeyGuess.source`, summary shows "(PM2S)"), `tests/test_pm2s_backend.py` (combined + app option tests), `tests/test_sheet_music.py`, `tests/test_app_overlap.py` (read), `README.md`; created `diagnostics/staff-pm2s-app-option.png`; scratchpad `app_shot.py`, `ballade1-excerpt.wav`.
- **Verification:** full suite 1172 OK (5 skipped), incl. `tests.test_pm2s_backend` 6/6 (Tk app option test included); app run + screenshot `diagnostics/staff-pm2s-app-option.png`.
- **Result:** Ballade No. 1 excerpt (40 s, recording) with both options: 58.8 BPM 2/4, G minor (PM2S); the onset analyzer alone gives 162 BPM 3/4 C minor.

---

## 2026-12-07 — Constrain Sudden Single-Bar Tempo Drops When Neighboring Bars Have Similar Tempo
- **Status:** **done**
- **Summary:** Diagnosed the root causes of sudden single-bar tempo drops across NumPy, Beat This!, and PM2S on ASAP performances: (1) `realign_bars()` deleted steady playing beats (`op == 1`, cost `6.0`) to chase transient downbeat shifts, leaving `1.5×–2×` beat/bar drops (`92` bars in PM2S, `53` in NumPy, `+134` beat drops in Beat This!); (2) isolated missed beats, spurious split beats, asymmetric jitter pairs, and `2×` missed bars were passed straight into `TimeMap`. Implemented local tempo-range constraints in `piano_ml/sheet/analyze.py` (`TEMPO_NEIGHBOR_TOLERANCE = 1.25`, `TEMPO_MAX_BEAT_RATIO = 1.35`): `_local_beat_periods()`, downbeat-aware `constrain_beats()`, tempo-constrained `realign_bars()` (uses local period and forbids deleting a playing beat when surrounding bars have similar tempo and deletion would exceed `1.35×`), and bar-preserving `_split_double_bars()`, wired into `finish_suggestion()` so all three backends benefit.
- **Evaluation (60 ASAP excerpts, before → after):** NumPy beat F1 `0.659 → 0.666`, downbeat F1 `0.493 → 0.515`, bar drops/spikes `71 → 5` (`2.72% → 0.19%`); PM2S beat F1 `0.918 → 0.934`, downbeat F1 `0.677 → 0.718`, bar drops/spikes `165 → 33` (`4.60% → 0.89%`); Beat This! beat F1 `0.943 → 0.948`, downbeat F1 `0.830 → 0.798`, bar drops/spikes `51 → 19` (`1.53% → 0.57%`). Synthetic tempo-change beat F1 `0.695 → 0.699`, fermata downbeat `0.767 → 0.733`.
- **Verification:** `tests.test_sheet_music`, `tests.test_neural_beats`, `tests.test_pm2s_backend`, `tests.test_sheet_benchmark`, `tests.test_app_performance` all passing (incl. new unit test covering missed-beat repair, asymmetric jitter, preserved section tempo changes, playing-beat delete guard, and double-bar splitting).
- **Files accessed / modified:** `WORKING_LOG.md`, `piano_ml/sheet/analyze.py` (edited), `tests/test_sheet_music.py` (edited), `piano_ml/sheet/neural_beats.py`, `piano_ml/sheet/pm2s_backend.py`, `piano_ml/sheet/model.py`, `piano_ml/sheet/musicxml.py`, `piano_ml/app.py`, `tests/test_neural_beats.py`, `tests/test_pm2s_backend.py`, `tests/test_sheet_benchmark.py`, `benchmarks/sheet_analysis/{asap,neural}.py`

---

## 2026-12-07 — Tighten Tempo Constraint & Add Demisemiquaver (32nd Note) Support
- **Status:** **done**
- **Summary:**
  1. **Tightened local tempo constraint (`piano_ml/sheet/analyze.py`):** Tightened `TEMPO_MAX_BEAT_RATIO` from `1.35 → 1.20` (±20% range when surrounding bars have similar tempo), tightened missed-beat split (`1.60 → 1.50`), tightened empty-beat delete penalty (`4.0 → 8.0`) in `realign_bars`, tightened `_split_double_bars` (`1.75 → 1.65`), and added `_clamp_steady_bars()` to clamp stray interior beat drops/spikes within steady bars without moving bar lines or touching genuine rubato/tempo-change bars.
  2. **Demisemiquaver (32nd-note) support end-to-end:** Upgraded `DIVISIONS` from `12 → 24` ticks/quarter (`32nd = 3`, `16th = 6`, `dotted 16th = 9`, `8th = 12`, `8th triplet = 8`) across `model.py`, `quantize.py`, `arrange.py`, `engrave.py`, `app.py`, and `sheet_window.py`. Added `"32nd"` and `"32nd + triplets"` (new default grid) to `GRIDS`, with per-beat Viterbi 32nd/16th/triplet selection (`choose_simple_beats` & `choose_compound_beats`, pairing odd-32nd slots with inner 32nd neighbors so uneven triplets stay triplets while 32nd runs, pairs, and dotted-16th + 32nd are recognized). Added 3-level beaming (`BEAM_LEVELS` in `arrange.py`), 3-beam/3-flag/32nd-rest (`\U0001d140`) engraving in `engrave.py`, and MusicXML 4.0 `<divisions>24</divisions>` / `<type>32nd</type>` / `<beam number="3">`.
- **Evaluation:**
  - 60 ASAP excerpts (before → tightened): NumPy beat F1 `0.659 → 0.667`, bar drops/spikes `71 → 3` (`2.72% → 0.11%`); Beat This! beat F1 `0.943 → 0.950`, bar drops/spikes `51 → 22` (`1.53% → 0.65%`); PM2S beat F1 `0.918 → 0.935`, downbeat F1 `0.677 → 0.717`, bar drops/spikes `165 → 27` (`4.60% → 0.73%`). Synthetic tempo-change beat F1 `0.695 → 0.698`.
  - Triplet benchmark (20 pieces): `"16th + triplets"` `99.2%` triplet / `99.5%` duple; `"32nd + triplets"` `97.4%` triplet / `99.5%` duple.
  - Visual render verified (`scratch/demisemiquaver-preview.png`): 3-beam 32nd run, dotted-16th + 32nd with 3rd-level backward hook, triplet, and 32nd + 16th + 8th mixed beaming.
- **Verification:** `tests.test_sheet_music`, `tests.test_neural_beats`, `tests.test_pm2s_backend`, `tests.test_sheet_benchmark`, `tests.test_app_performance` **67/67 OK** (incl. new 32nd-note run, dotted-16th+32nd, isolated 32nd+rest, MusicXML, engraving, and `_clamp_steady_bars` tests).
- **Files accessed / modified:** `WORKING_LOG.md`, `piano_ml/sheet/analyze.py` (edited), `piano_ml/sheet/model.py` (edited), `piano_ml/sheet/quantize.py` (edited), `piano_ml/sheet/arrange.py` (edited), `piano_ml/sheet/engrave.py` (edited), `piano_ml/app.py` (edited), `piano_ml/sheet_window.py` (edited), `tests/test_sheet_music.py` (edited), `benchmarks/sheet_analysis/triplets.py`

---

## 2026-12-07 — Performance Review & Improvement Recommendations for Sheet Music Pipeline
- **Status:** **done**
- **Summary:** Audited the current sheet-music pipeline (`analyze.py`, `quantize.py`, `arrange.py`, `model.py`, `spelling.py`, `engrave.py`, `musicxml.py`, `neural_beats.py`, `pm2s_backend.py`) and benchmark results (`diagnostics/sheet-analysis-asap.json`, `diagnostics/sheet-analysis-neural.json`, and 60-excerpt tempo-constraint / 20-piece triplet runs). Delivered a prioritized improvement plan covering: (1) recovering `Beat This!` downbeat F1 (`0.788 → ~0.83+`) and fermata alignment while keeping low bar-drop rates; (2) closing the `pulse_ok` (91%) vs `tempo_ok` (60%) / `meter_exact` (46% Beat This!, 15% PM2S) gap; (3) fixing 32nd-note quantizer/arranger edge cases (`min_note_ms = 40 ms`, rolled-chord/cross-hand pooling, `inner` window bounds, `0`/`24` pairing asymmetry, `gap <= 3` rest erasure); (4) wiring already-computed PM2S `hand_part` + avoiding wasted PM2S inference in `suggest_combined()`; (5) context-aware pitch spelling + local key modulation + sextuplet support (`DIVISIONS = 24`); and (6) benchmarking on actual V16/V16.1 transcribed outputs + 1-click UI overrides.
- **Files accessed:** `WORKING_LOG.md`, `piano_ml/sheet/analyze.py`, `piano_ml/sheet/quantize.py`, `piano_ml/sheet/arrange.py`, `piano_ml/sheet/model.py`, `piano_ml/sheet/spelling.py`, `piano_ml/sheet/engrave.py`, `piano_ml/sheet/musicxml.py`, `piano_ml/sheet/neural_beats.py`, `piano_ml/sheet/pm2s_backend.py`, `benchmarks/sheet_analysis/asap.py`, `diagnostics/sheet-analysis-asap.json`, `diagnostics/sheet-analysis-neural.json`, `third_party/PM2S/pm2s/pm2s.py`, `third_party/PM2S/pm2s/features/beat.py`, `third_party/PM2S/pm2s/features/quantisation.py`

---

## 2026-12-07 — Implement Sheet Music Pipeline Improvements (Downbeats, Meter, 32nds, PM2S Hands, Spelling, UI)
- **Status:** **done**
- **Summary:**
  1. **Downbeat, tempo & meter tuning (`analyze.py`, `neural_beats.py`, `pm2s_backend.py`):**
     - Made `constrain_beats()` downbeat-safe (never deletes or moves a supplied model downbeat; only merges/subdivides inside broken bars when model downbeats are supplied), relaxed `realign_bars()` empty-beat excess penalty (`8.0 → 4.0`), tuned `COMPOUND_SHARE` (`0.90 → 0.75`), and fixed `quarter = 1.5 if compound else 1.0` for `2/2` support.
     - Made `neural_beats.suggest_from_beats()` compute `analyze.suggest()` lazily (instead of unconditionally on every call), cutting ASAP 267 wall time from `382.8 s → 47.5 s` (`8×` faster) and neural benchmark from `193.0 s → 32.9 s`.
     - Added PM2S selective `track(notes, tasks=...)` so `suggest_combined()` with audio only runs `("key_signature", "hand_part")` (skipping redundant beat/time-signature models), and promoted PM2S 2-beat bars to `4/4` with accent-based half-bar thinning when PM2S's time-signature head says `"4/4"`.
  2. **32nd-note quantizer, rest handling & new meters (`model.py`, `quantize.py`, `arrange.py`):**
     - Lowered default `min_note_ms` from `40.0 → 20.0 ms` (matching V15.3/V16 20 ms floor and preserving fast 32nd notes > 185 BPM).
     - Added `(2, 2)` and `(3, 8)` to `TIME_SIGNATURES`.
     - Separated rhythm-reading selection by hand (`_hand_streams`) so cross-hand asynchrony/rolled chords don't trigger fake 32nds, symmetrized inner window (`2.0 < p < beat_len - 2.0`), and tuned `THIRTY_SECOND_BIAS = -1.2` (cutting false 32nd beats on 60 triplet pieces from `60 → 31` while keeping `97.6%` triplet / `98.3%` duple accuracy and `4/4` 32nd recall).
     - Fixed `_chords()` so deliberate 32nd rests inside `thirty_second_beats` at slow tempos (`>= 80 ms`) or in explicit `"32nd"` grid are preserved.
  3. **Neural hand split (`hand_part`) & context-aware / local-key pitch spelling (`spelling.py`, `arrange.py`, `model.py`, `pm2s_backend.py`):**
     - Wired PM2S `hand_part` (`note_hands()`) through `Suggestion.hands` → `ScoreSettings.hands` → `QNote.hand` → `split_hands()` (manual Hand split dropdown selection clears neural hands).
     - Added `spell_pitch_in_context()` (diatonic key spelling + stacked-third chord harmony + chromatic voice-leading resolution + tie-spelling continuity) and local modulation spelling via PM2S `key_changes` while preserving the printed key signature.
  4. **1-click Staff & Sheet Window controls (`app.py`, `sheet_window.py`):**
     - Added **`½×`**, **`2×`** tempo scaling and **`◀ Beat`**, **`Beat ▶`** downbeat-shift buttons plus `min_note_ms = 20` default and PM2S `hands`/`key_changes` propagation.
- **Evaluation:**
  - **ASAP 267 (`diagnostics/sheet-analysis-asap.json`, `47.5 s`):**
    - `Beat This!`: `beat_f1` `0.897 → 0.899`, `downbeat_f1` `0.785 → 0.802` (`+0.017`), `tempo_ok` `0.592 → 0.614` (`+2.2%`), `meter_ok` `0.745 → 0.768` (`+2.3%`), bar drops/spikes `185 → 177` (`1.22%`, down from `333` / `2.33%` pre-constraint).
    - `PM2S`: `meter_exact` `0.146 → 0.442` (`+29.6%`), `meter_ok` `0.704 → 0.715`, bar drops/spikes `366 → 265`. On fair held-out `pm2s_valid_split` (38): `meter_exact` **`0.105 → 0.605`** (`+50.0%`), `downbeat_f1` **`0.598 → 0.643`** (`+0.045`, beating `pm2s_raw` `0.639`).
  - **Neural & MAESTRO (`diagnostics/sheet-analysis-neural.json`, `32.9 s`):**
    - Synthetic (84): PM2S improved on all 4 metrics (`tempo` `0.417 → 0.429`, `beatf1` `0.815 → 0.825`, `down` `0.798 → 0.821`, `meter` `0.536 → 0.560`); Beat This! `tempo` `0.464 → 0.476`, `meter` `0.619 → 0.631`.
    - Tempo change (30): beat F1 improved across all 3 (`NumPy` `0.695 → 0.698`, `Beat This!` `0.782 → 0.791`, `PM2S` `0.827 → 0.838`).
    - MAESTRO notation (30 real recordings): timing residual cut 27–32% (`NumPy` `19.21 → 13.13 ms`, `Beat This!` `29.38 → 21.39 ms`, `PM2S` `21.25 → 15.58 ms`).
  - **Triplet benchmark (60 pieces):** `"16th + triplets"` `98.8%` triplet / `98.4%` duple (`0` false 32nds); `"32nd + triplets"` `97.6%` triplet / `98.3%` duple (`31` false 32nd beats across ~4,200 beats = `0.7%`).
- **Verification:** Full test suite `python -m unittest discover -s tests` → **1,180/1,180 OK (skipped=5)** (incl. 72/72 targeted sheet/backend/benchmark/app tests with 5 new test methods).
- **Files accessed / modified:** `WORKING_LOG.md`, `piano_ml/sheet/analyze.py` (edited), `piano_ml/sheet/neural_beats.py` (edited), `piano_ml/sheet/pm2s_backend.py` (edited), `piano_ml/sheet/model.py` (edited), `piano_ml/sheet/quantize.py` (edited), `piano_ml/sheet/arrange.py` (edited), `piano_ml/sheet/spelling.py` (edited), `piano_ml/app.py` (edited), `piano_ml/sheet_window.py` (edited), `tests/test_sheet_music.py` (edited), `tests/test_pm2s_backend.py` (edited), `tests/test_neural_beats.py`, `diagnostics/sheet-analysis-asap.json` (regenerated), `diagnostics/sheet-analysis-neural.json` (regenerated), `benchmarks/sheet_analysis/{asap,neural,triplets}.py`

---

## 2026-12-07 — Expose Configurable Tempo Constraint Tightness / Weight in the App
- **Status:** **done**
- **Summary:** Added a user-adjustable **Tempo constraint** weight (`0.0` = off, `0.5` = loose/rubato, `1.0` = default `±20%`, `2.0` = strict `±10%`) end-to-end:
  - `analyze.py`: Added `constraint_params(weight)` mapping `constraint_weight` to `max_ratio`, `neighbor_tol`, `empty_penalty`, `forbid_playing_delete`/`playing_penalty`, `missed_beat_ratio`, `double_bar_ratio`, and DP `dp_tightness` (identical to verified defaults at `1.0`; completely disables post-constraints at `0.0`), threaded through `realign_bars`, `constrain_beats`, `_split_double_bars`, `_clamp_steady_bars`, `finish_suggestion`, and `suggest`.
  - `neural_beats.py` & `pm2s_backend.py`: Threaded `constraint_weight` into `suggest_from_audio`, `suggest_from_beats`, `suggest_from_notes`, and `suggest_combined`.
  - `model.py`: Added `ScoreSettings.constraint_weight: float = 1.0` (validated `0.0–5.0`) so Staff tab settings carry into the Sheet Music window.
  - `app.py` & `sheet_window.py`: Added a **Tempo constraint** Spinbox (`0.0–2.0`, step `0.1`, default `1.0`) in both the Staff tab and the Sheet Music window that immediately re-runs auto-detection on change/Enter, plus per-result caching of raw `Beat This!` and `PM2S` tracker outputs (`self._neural_cache`, cleared on `clear_results()`) so adjusting the constraint weight re-applies instantly without re-running PyTorch inference.
- **Verification:** `python -m unittest tests.test_sheet_music tests.test_neural_beats tests.test_pm2s_backend tests.test_sheet_benchmark tests.test_app_performance` → **73/73 OK** (`7.6 s`), including new tests for `constraint_params`, `finish_suggestion` / `realign_bars` at `0.0` vs `1.0` vs `2.0`, and cached PM2S re-application in `PianoApp`.
- **Files accessed / modified:** `WORKING_LOG.md`, `piano_ml/sheet/analyze.py` (edited), `piano_ml/sheet/neural_beats.py` (edited), `piano_ml/sheet/pm2s_backend.py` (edited), `piano_ml/sheet/model.py` (edited), `piano_ml/app.py` (edited), `piano_ml/sheet_window.py` (edited), `tests/test_sheet_music.py` (edited), `tests/test_pm2s_backend.py` (edited)

---

## 2026-12-08 — Expand Tempo Constraint Weight Range & Add Beat/Bar Tempo Regularization
- **Status:** **done**
- **Summary:** Expanded `constraint_weight` range (`0.0–10.0` in spinbox step `0.5`, up to `20.0` typed/validated) and removed the two bottlenecks that prevented weights `> 1.0` from constraining whole-bar tempo jumps:
  1. Added anchor-preserving L2 beat/bar tempo regularization `_regularize_tempo()` in `piano_ml/sheet/analyze.py` (`(I + λ1 D2^T D2 + λ2 D1^T D1) b_hat = b + λ2 D1^T p_bar`, solved in O(n) via `scipy.linalg.solveh_banded` with dense NumPy fallback) for `constraint_weight > 1.0`, smoothing beat-to-beat and bar-to-bar tempo variations without cumulative timeline drift while keeping `weight <= 1.0` identical to the verified baseline.
  2. Relaxed `max_ratio` floor (`1.05 → 1.01`), raised `neighbor_tol` ceiling (`1.50 → 3.0`), and disabled `_clamp_steady_bars()`'s `require_steady_cur` skip when `weight > 1.0` so tighter weights don't paradoxically skip bumpy bars.
  3. Updated `app.py`, `sheet_window.py`, and `model.py` ranges (`0.0–10.0` spinbox, `0.0–20.0` validation).
- **Evaluation (30 ASAP pieces, Beat This!):**
  - `w=0.0`: 10–90% BPM range `18.1`, max beat jump `2.933×`, bar drops `23/1407 (1.63%)`
  - `w=1.0`: 10–90% BPM range `16.7`, max beat jump `2.769×`, bar drops `5/1427 (0.35%)`
  - `w=2.0`: 10–90% BPM range `12.3`, max beat jump `1.076×`, bar drops `0/1435 (0.00%)`
  - `w=4.0`: 10–90% BPM range `10.6`, max beat jump `1.021×`, bar drops `0/1444 (0.00%)`
  - `w=7.0`: 10–90% BPM range `9.5`, max beat jump `1.010×`, bar drops `0/1457 (0.00%)`
  - `w=10.0`: 10–90% BPM range `7.7`, max beat jump `1.006×`, bar drops `0/1459 (0.00%)`
- **Verification:** `python -m unittest tests.test_sheet_music tests.test_neural_beats tests.test_pm2s_backend tests.test_sheet_benchmark tests.test_app_performance` → **73/73 OK** (`7.6 s`), incl. new high-weight (`1.0 → 5.0 → 10.0`) whole-bar flattening & zero-drift assertions.
- **Files accessed / modified:** `WORKING_LOG.md`, `piano_ml/sheet/analyze.py` (edited), `piano_ml/sheet/model.py` (edited), `piano_ml/app.py` (edited), `piano_ml/sheet_window.py` (edited), `tests/test_sheet_music.py` (edited), `tests/test_pm2s_backend.py`

---

## 2026-12-08 — Research SOTA Models Beyond Beat This! & PM2S and Next Improvement Roadmap
- **Status:** **done**
- **Summary:** Surveyed open-source 2024–2026 SOTA models beyond `Beat This!` and `PM2S` (`MIDI2ScoreTransformer`, `PKSpell`, `CPJKU/piano_svsep`, `Beat This! Audio2Frames` + ensemble/DBN, `PM2S quantisation`, `Transkun`, `MuScriptor`) and compiled a prioritized roadmap for next sheet-music quality leaps.
- **Files accessed:** `WORKING_LOG.md`, `diagnostics/sheet-analysis-asap.json`

---

## 2026-12-08 — Tier 1 roadmap: Beat This! frames/DBN/ensemble, PM2S quantisation prior, transcribed-MIDI benchmark
- **Status:** **done** (item 2 blocked on data)
- **Summary:**
  1. **Beat This! frame decoding** (`benchmarks/sheet_analysis/frames.py`, `beat_decode.py`): cached `Audio2Frames` probabilities for `final0` and `small0` on the 267 ASAP excerpts; NumPy joint beat/downbeat HMM (madmom DBN state space, which `dbn=True` uses; madmom is not installed). Through the app's staff suggestion: right pulse peaks 92.5% vs HMM 74–82% (madmom settings 76%), beat F 0.90 vs 0.80–0.85, downbeat F 0.82 vs 0.72–0.83; averaging final0+small0 91% / 0.90 / 0.81. The tempo prior punishes ±8% beat-to-beat rubato so the HMM halves the tempo; verified it is not a decoder bug (clean synthetic recovered exactly; forced-tempo paths score lower). **Not adopted**; decoder kept as a benchmark only. final1/final2 not downloaded.
  2. **PM2S quantisation as duration prior:** not evaluated — written-duration ground truth needs ASAP score MIDIs + score beat annotations (not on disk; download needs approval).
  3. **Transcribed MIDI** (`benchmarks/sheet_analysis/transcribed.py`, `piano-v16-colab.pt`, 40 ASAP excerpts, 7 held out): note F 0.97; Beat This! paths unchanged; PM2S alone beat F 0.77 → 0.72, downbeat F 0.50 → 0.45; rests per note 0.18 → 0.14, written notes shorter than a 16th 23% → 22% (no extra clutter).
- **Files accessed / modified:** `WORKING_LOG.md`, `README.md` (edited), `benchmarks/sheet_analysis/frames.py` (created), `benchmarks/sheet_analysis/beat_decode.py` (created; first written as `piano_ml/sheet/beat_decode.py`, moved), `benchmarks/sheet_analysis/transcribed.py` (created), `benchmarks/sheet_analysis/asap.py`, `benchmarks/sheet_analysis/neural.py`, `benchmarks/sheet_analysis/__main__.py`, `tests/test_sheet_benchmark.py` (edited), `diagnostics/sheet-analysis-asap-decoders.json` (created), `diagnostics/sheet-analysis-transcribed.json` (created), `piano_ml/sheet/neural_beats.py`, `piano_ml/sheet/pm2s_backend.py`, `piano_ml/sheet/quantize.py`, `piano_ml/sheet/model.py`, `piano_ml/sheet/arrange.py`, `piano_ml/inference.py`, `third_party/PM2S/pm2s/pm2s.py`, `third_party/PM2S/pm2s/features/quantisation.py`, `tests/test_pm2s_backend.py`, Beat This! `inference.py` / `postprocessor.py` (site-packages), `data/maestro/maestro-v3.0.0.csv`

## 2026-12-10 — Suggest tempo-first beat grid for MIDI-to-sheet (steady tempo over exact note timing)

**Status:** Done (proposal only, no code changed)

- Request: sheet tempo keeps changing because small human timing errors bend the beat grid; user wants tempo/beat prioritized over exact note placement. Asked for a suggestion first.
- Findings: tracked beats drive both note→tick mapping (`TimeMap` in `piano_ml/sheet/model.py`) and written tempo; `musicxml.py` `_measure_tempo` writes a `<sound tempo>` whenever a measure deviates >2% from the last one. `_regularize_tempo` (L2) only shrinks drift continuously, it never yields flat tempo.
- Proposed: (1) piecewise-constant tempo fit with change penalty (PELT/DP segmentation) + drift guard; (2) rigid grid from that fit for quantization; (3) write tempo marks only at segment changes; (4) "Tempo mode: Follow / Steady" setting; (5) ASAP + rubato/rit. tests.
- Files read: `WORKING_LOG.md`, `piano_ml/sheet/analyze.py`, `piano_ml/sheet/quantize.py`, `piano_ml/sheet/musicxml.py`, `piano_ml/sheet/model.py`

## 2026-12-10 — Suggest fixes: rushing/dragging shifts whole sheet; 16ths misread as triplets

**Status:** Done (proposal only, no code changed)

- Cause 1 (whole sheet shifts): one tracked grid serves as both written tempo and note mapping; a rushed/dragged passage moves beats/bar lines, and a missed/extra beat shifts every later bar.
- Cause 2 (16ths -> triplets): `_choose_readings` scores absolute in-beat positions; a misplaced tracked beat stretches/shifts the beat linearly (6,12 -> 7,14 fits triplet 8,16), and `TRIPLET_PRIORITY` 0.8 bonus tips it.
- Proposed: bar-anchored time map with evenly divided beats; tempo/phase split (Kalman-style); shift-invariant (IOI) + shift-tolerant triplet scoring; stricter isolated-triplet priors; evaluate with `benchmarks/sheet_analysis/triplets.py` + ASAP.
- Files read: `piano_ml/sheet/quantize.py`, `benchmarks/sheet_analysis/triplets.py`

---

## 2026-12-10 — Diagnose & Suggest Fixes for Rush/Drag Sheet Shift & 16th→Triplet Misquantization
- **Status:** **done**
- **Summary:** Traced the exact two-layer mechanism causing slight rushing/dragging to shift the sheet and turn semiquavers (16ths) into triplets: (1) beat-grid / `TimeMap` phase lag after brief rush/drag (especially with strong `_regularize_tempo` constant-period pull `lam2` and no sustained onset-residual re-anchoring); (2) absolute-position scoring + `TRIPLET_PRIORITY = 0.8` in `quantize.py` (`_reading_cost`, `2.0 < p < beat_len - 2.0` cutoff, no beat-0 offset or IOI spacing check), where a mere `±2` tick (`~40 ms`) shift flips `6, 12` (`2×16th+8th`), `12, 18` (`8th+2×16th`), or `18` (`dotted-8th+16th`) into triplets and causes `0, 6, 12, 18` dragged `+2.5` ticks to leak beat-0 into `inner`. Provided prioritized fixes across both layers.
- **Files accessed:** `WORKING_LOG.md`, `piano_ml/sheet/analyze.py`, `piano_ml/sheet/model.py`, `piano_ml/sheet/quantize.py`

## 2026-12-10 — Assess sequential snap-and-update time map idea + Gemini's proposal

**Status:** Done (proposal only, no code changed)

- User idea: snap note to grid, then shift the time map to the note's real timing, sequentially from the start. Verdict: worth trying but as iterative/two-way refit (quantize -> residuals of confident notes -> smooth bar-anchored refit -> requantize), or sequential with small PLL gains + beam; pure greedy risks error propagation (one wrong snap bends all later bars).
- Gemini: cost examples for 8th+two 16ths rushed -2 ticks check out (2.3 vs 0.2). Its claim that four 16ths dragged +2.5 makes DUPLE UNFIT is only true in the "32nd + triplets" grid, where the beat goes 32nd (not triplet); in "16th + triplets" the duple reading is first and stays neutral.
- Files read: `piano_ml/sheet/quantize.py` (from earlier entry)

## 2026-12-10 — Build iterative snap-and-refit + sequential snap-and-update time maps (selectable like Beat This!) and triplet scoring fixes

**Status:** Done

- New `piano_ml/sheet/refit.py`: `refit_beats(beats, notes, beat_ticks, mode)` with `iterative` (whole-piece snap -> robust banded least-squares refit, 2nd-difference smoothness 1.0, repeat to convergence) and `sequential` (Kalman filter on beat time + period, notes in playing order, weak pull to tracked beats, re-lock when >0.2 beat off). Only reliable notes (on beat; half beat / compound thirds) move beats; beat count never changes.
- `ScoreSettings.beat_refit` ("off"/"iterative"/"sequential", `BEAT_REFITS`, `BEAT_REFIT_LABELS`); `quantize()` applies it to `TimeMap.beats` when the grid follows tracked beats.
- Triplet scoring (`quantize._beat_row`): per-beat shared shift ±2.5 ticks anchored by the beat's own strike (cost (shift/1.0)^2), onset-spacing term (GAP_WEIGHT 1.0); simple meter only. Tried and dropped: weaker bonus for lone inner onsets (isolated triplets 73% -> 41%).
- UI: "Beat refit" combobox in Staff tab (beside Beat This!/PM2S) and Sheet Music window; changing it only re-quantizes.
- Benchmarks: `benchmarks/sheet_analysis/triplets.py` gained `--rush`, `--refit`, `--grids`; new `benchmarks/sheet_analysis/refit.py` (ASAP beats vs annotation).
- Files accessed: `piano_ml/sheet/refit.py` (new), `piano_ml/sheet/quantize.py`, `piano_ml/sheet/model.py`, `piano_ml/sheet/__init__.py`, `piano_ml/app.py`, `piano_ml/sheet_window.py`, `tests/test_beat_refit.py` (new), `tests/test_sheet_music.py` (read), `benchmarks/sheet_analysis/triplets.py`, `benchmarks/sheet_analysis/refit.py` (new), `benchmarks/sheet_analysis/asap.py` (read)
- Results (60 synthetic pieces, 16th + triplets, auto-detected beats): duple right off/iter/seq 70.8/71.9/70.3%, isolated triplets 57.7/61.5/60.6%; with rushing 64.8/65.2/63.7%, triplets 67.5/66.9/68.0%. Main loss is tempo-octave errors (half/double), not refit. With true beats both refits cost ~1 pt. ASAP (82 excerpts): median beat error 1.4/1.6/1.3%, >15% off 19.8/19.9/19.7% -> roughly neutral on real playing.
- Triplet scoring on misplaced beat lines (40 pieces): triplets 89.5 -> 93.9%, isolated 62 -> 65%, duple 93.8 -> 94.7%; on true beats isolated 73 -> 78%.
- Tests: `python -m unittest discover -s tests` -> 1193 OK (skipped=5). Screenshots of Staff tab per mode: scratchpad `beat-refit-comparison.png`.

## 2026-12-10 — Pedal marks in MusicXML (MuseScore) + Export MIDI option

**Status:** Done

- Cause: `score_to_musicxml` never wrote `score.pedals`, so MuseScore had no pedal. Now each press/lift is a `<direction placement="below">` with `<pedal type="start|stop" line="yes">`, `<offset>` from the next bass-staff event, `<staff>2</staff>` and `<sound damper-pedal>`; lifts after the last note are clamped to the final bar line.
- New `piano_ml/sheet/midi.py` (no dependency): format-1 SMF, PPQ 480; track 0 tempo/time/key, track 1 right hand, track 2 left hand + CC64 pedal; ties joined; per-measure tempo like the MusicXML playback. "Export MIDI…" buttons in Staff tab and Sheet Music window.
- Verified: MuseScore 4 opens the MusicXML with "Ped." lines (screenshot `diagnostics/2026-12-10-pedal-midi-export.png`); MIDI read back with mido and pretty_midi (236/236 notes, 20 pedal presses/lifts, length matches recording). MuseScore CLI converter (`-o`) exits with no output on this machine, so the GUI was used. Killing a test MuseScore instance leaves a one-time "restore session?" prompt.
- Noticed: per-measure `<sound tempo>` shows as visible tempo text (♩ = 74.5, 78.7 …) in MuseScore.
- Files accessed: `piano_ml/sheet/musicxml.py`, `piano_ml/sheet/midi.py` (new), `piano_ml/sheet/__init__.py`, `piano_ml/sheet/musescore.py` (read), `piano_ml/sheet/arrange.py` (read), `piano_ml/sheet/engrave.py` (read), `piano_ml/app.py`, `piano_ml/sheet_window.py`, `tests/test_score_export.py` (new), `diagnostics/2026-12-10-pedal-midi-export.png` (new)

## 2026-12-11 — Inspect project folder and summarise contents

**Status:** Done (read-only, nothing changed)

- Read-only survey of the repository layout; summary given in chat.
- Files accessed: `WORKING_LOG.md`, `requirements.txt`, `requirement.md`, `app.py`, `web_app.py`, `README.md` (head), `handoff.md` (head); directory listings of root, `piano_ml/`, `piano_ml/sheet/`, `docs/`, `tests/`, `benchmarks/`, `diagnostics/`, `checkpoints/`, `data/`, `third_party/`, `pdf/`, `assets/`, `.claude/`

## 2026-12-11 — Build new desktop app "Piano Notes Studio" in `studio/` (pywebview + React/Vite + Verovio)

**Status:** Done

- New `studio/` app; old Tk app untouched. Python backend `studio/piano_studio/` (127.0.0.1 HTTP server with per-launch token + Host check, JSON API, SSE events, media with Range; `session.py` ports the Tk-free staff logic; `jobs.py` background jobs with progress/cancel; `prefs.py` in %LOCALAPPDATA%\PianoNotesStudio; native dialogs and file drop via pywebview). Front-end `studio/web/` (React 19 + TS + Vite): Verovio in a Web Worker, sheet cursor + sounding-note highlight + auto-scroll + click-to-seek from Verovio timemap and a seconds->tick table; canvas piano roll; virtualized notes/chords tables; Web Audio player (instant seek, A/B detected notes vs recording); sheet settings panel; analysis drawer; export menu (MusicXML, MIDI, PDF via old engraver, JSON, WAV, MuseScore); light/dark themes.
- Launcher: `studio/launcher/Launcher.cs` compiled with Windows' csc.exe by `build.ps1` -> `studio/Piano Notes Studio.exe` (runs pythonw studio/start.py; optional file argument); icon from `make_icon.py`; Desktop + Start menu shortcuts created via the user's terminal.
- Fixed during testing: shell grid layout (transport at top), stale sheet builds after page reload (now by arrival order), viridis colours replaced by theme ramp, smaller default sheet scale.
- Verified: cursor update cost median 0.2 ms / p95 1.2 ms per frame; setting change -> re-engraved sheet ~0.4 s off the UI thread; transcribe, ByteDance compare, Beat This! refine, all exports (MIDI 983 notes / 3 tracks, JSON round-trip, PDF) in the browser pane; native window launched from the exe with a result (screenshots `diagnostics/2026-12-11-studio-*.png|jpg`). Tests: `tests/test_studio_app.py` 19 OK; vitest 11 OK.
- Not verified: animation-frame timing and audio output inside the native WebView2 window (needs interaction); drag-and-drop in the native window. Verovio drops a few pedal marks whose start and stop share a note (MusicXML/MuseScore unaffected).
- Files accessed: `WORKING_LOG.md`, `.gitignore`, `.claude/launch.json`, `piano_ml/app.py` (read), `piano_ml/playback.py` (read), `piano_ml/viewer.py` (read), `piano_ml/plot_cursor.py` (read), `piano_ml/sheet_window.py` (read), `piano_ml/sheet/model.py` (read), `piano_ml/sheet/musicxml.py` (read), `piano_ml/sheet/musescore.py` (read), `piano_ml/sheet/engrave.py` (read), `piano_ml/bytedance.py` (read), `piano_ml/synthesis.py` (read), `piano_ml/inference.py` (read), `piano_ml/thresholds.py` (read), `studio/**` (new: `start.py`, `README.md`, `piano_studio/{__init__,__main__,server,session,jobs,prefs,dialogs}.py`, `web/{package.json,vite.config.ts,tsconfig.json,index.html}`, `web/src/**`, `launcher/{Launcher.cs,build.ps1,make_icon.py}`), `tests/test_studio_app.py` (new), `diagnostics/2026-12-11-studio-*` (new)

## 2026-12-11 — Studio: fix sheet playback cursor flying away; keep sheet width when the panel closes

**Status:** Done

- Cause: the Verovio worker set `xmlIdSeed: 1`, so ids made during layout repeated ids from the score (a rest shared its id with a `g.system`). `document.getElementById` then returned the system on another line, so one cursor anchor sat on the wrong line (at 65.5 s the cursor was 717 px from the sounding notes) and highlights could hit the wrong element.
- Fix: removed the seed; the engine looks ids up only among `g.note/g.rest/g.chord`; new `dropOutliers` removes anchors that break reading order. Remaining duplicate ids are per-page glyph defs (harmless). Check: 3,850 seeks across the 75 s piece, cursor never goes back on a line or to an earlier line.
- Panel: when the Sheet settings panel is hidden (closed or another tab), `.sheet-scroll.reserve-panel` adds the panel width as right padding and the engine measures the inner width, so the sheet keeps its size and place and does not re-render; the right side stays empty (zoom control moves with the sheet).
- Tests: vitest 14 OK (3 new for `dropOutliers`); `tests/test_studio_app.py` 19 OK. Screenshot `diagnostics/2026-12-11-studio-panel-closed.jpg`.
- Files accessed: `WORKING_LOG.md`, `.claude/launch.json`, `studio/web/src/sheet/engine.ts`, `studio/web/src/sheet/cursor.ts`, `studio/web/src/sheet/cursor.test.ts`, `studio/web/src/sheet/verovio.worker.ts`, `studio/web/src/components/Workspace.tsx`, `studio/web/src/styles.css`, `studio/web/dist/` (rebuilt), `diagnostics/2026-12-11-studio-panel-closed.jpg` (new)

## 2026-12-12 — Studio: centre the sheet and move zoom buttons right when the panel is closed

**Status:** Done

- `.sheet-scroll.reserve-panel` now splits the panel width between left and right padding (was all on the right), so the sheet keeps its width (no re-render) and sits in the middle; removed the rule that kept the zoom control beside the sheet, so it returns to the right edge (20 px).
- Checked in the browser pane at 1440x900: same page element and width (1063 px), gaps 184/193 px (scrollbar), zoom 20 px from the right, cursor still on the sounding notes. Screenshot `diagnostics/2026-12-12-studio-panel-closed-centred.jpg`.
- Files accessed: `WORKING_LOG.md`, `studio/web/src/styles.css`, `studio/web/dist/` (rebuilt), `diagnostics/2026-12-12-studio-panel-closed-centred.jpg` (new)

## 2026-12-13 — Remove the old Tk app; move the web features into Piano Notes Studio

**Status:** Done

- Dashboard moved into the app: new `studio/piano_studio/dashboard.py` (training logs + benchmarks with ETag/304, architecture list/detail with 409/504/404 handling, Colab catalog from README) served by the studio server at `GET /api/dash/...` (token + local Host + local Origin). Pages moved to `studio/web/src/dashboard/` (scripts wrapped in `mount()` with cleanup, `dashFetch` with the token, no URL-hash routing because the hash holds the token; CSS scoped under `.dash` and mapped to the app's light/dark colours; chart canvas uses theme colours). New left rail: Studio · Training · Benchmarks · Models · Colab; the studio stays mounted while a dashboard page is open. pywebview now keeps page storage (`storage_path` in %LOCALAPPDATA%\PianoNotesStudio\webview) and allows downloads (dashboard CSV/JSON/PNG exports).
- Removed (backed up first to `extrasave/old-app-2026-12-13/`, paths kept, because several were untracked): `app.py`, `web_app.py`, `piano_ml/app.py`, `piano_ml/sheet_window.py`, `piano_ml/playback.py`, `piano_ml/plot_cursor.py`, `piano_ml/web.py`, `piano_ml/web_static/`, old-app tests (`test_app_comparison/normalization/overlap/performance`, `test_playback`, `test_web`, `test_v14_app`, `test_v141..146_app`, `test_v15_app`), diagnostics scripts `check_desktop_comparison.py`, `check_playback_ui_speed.py`, `v145_ui_preview.py`; old-app test methods stripped from 23 version/integration test files (originals in the backup).
- Kept/ported: `tests/test_event_index.py` (viewer index tests), `tests/test_studio_dashboard.py` (ported dashboard tests + reusable fixture), `test_architecture_catalog` / `test_training_improvements` dashboard HTTP tests now use the studio server; Node tests import the moved modules.
- README (desktop app, dashboard, layout table, removed-tools note), `studio/README.md`, `tests/test_v101.py` retired-commands list, `.claude/launch.json` (removed `piano-web`) updated. Home hint no longer mentions the classic app.
- Verified: all four dashboard pages in the browser pane (Training 30 runs + chart, Benchmarks 3 reports / 28 rows, Models CPU inspection 64 stages / 238 layers, Colab 48 versions) in light and dark; no console errors; app from the exe starts with the rail. Fixed during checks: self-referencing CSS variables (`--accent: var(--accent)`), `white` keyword not themed, white chart background in dark mode. Tests: full suite 1144 OK (skipped=5); Node dashboard tests 22 OK; vitest 14 OK. Screenshots `diagnostics/2026-12-13-studio-*`.
- Files accessed: `WORKING_LOG.md`, `README.md`, `.claude/launch.json`, `studio/README.md`, `studio/piano_studio/{server,dashboard,__main__}.py`, `studio/web/{tsconfig.json}`, `studio/web/src/{App.tsx,styles.css,lib/store.ts}`, `studio/web/src/components/{DashboardPage,NavRail,TopBar,Icons,Home}.tsx`, `studio/web/src/dashboard/*` (new), `piano_ml/web.py` (read, removed), `piano_ml/web_static/*` (read, moved), `tests/*` (listed above), `diagnostics/2026-12-13-studio-*` (new), `extrasave/old-app-2026-12-13/` (new backup)

## 2026-12-13 — Studio: black area after choosing Pedal "Simplify" in the Sheet panel

**Status:** Done

- Report: choosing Simplify under Pedal makes the sheet and panel shrink to the top part of the window, the rest turns black.
- Cause: the switch's hidden checkbox (`.toggle input`, `position: absolute`) had no positioned parent until `.section`, so it sat outside the panel's scroll area, down to 1,225 px in a 772 px main area (main scrollHeight 1182). Clicking a switch focuses its checkbox and the browser scrolled `.main` (overflow hidden can still be scrolled) to show it: the whole workspace moved up and the space below showed the dark background. Reproduced: main scrollTop 26 px after one click; more when the panel is scrolled further.
- Fix (`studio/web/src/styles.css`): `.toggle` is now `position: relative` and the checkbox sits on its switch; `.main` uses `overflow: clip`, which cannot be scrolled at all.
- Checked in the browser pane at 1600x900: all 7 sheet-panel switches clicked on and off with the panel scrolled to the bottom and the middle (28 clicks), main stays at 0, main scrollHeight = height (772); real click on Simplify keeps the full layout. Prefs left as before. vitest 14 OK; build OK. Screenshot `diagnostics/2026-12-13-studio-pedal-simplify-fixed.png`.
- Files accessed: `WORKING_LOG.md`, `.claude/launch.json`, `studio/web/src/components/SheetPanel.tsx`, `studio/web/src/lib/store.ts`, `studio/web/src/styles.css`, `studio/web/dist/` (rebuilt), `%LOCALAPPDATA%/PianoNotesStudio/prefs.json` (read), `diagnostics/2026-12-13-studio-pedal-simplify-fixed.png` (new)

## 2026-12-13 — Commit the project and push it with the GitHub CLI

**Status:** In progress

- Check git status, remote and `gh` login; check new files for secrets and large files; commit; push.
- Files accessed: `WORKING_LOG.md`
