# Validation trends and training review — 31 October 2026

Analyzed 15 model histories, 1,608 completed epochs, V12 through V13.5. V13.6 is deliberately excluded; no V12.8 history exists. Logs and checkpoints were read only. No model training, inference, calibration, dataset change, or algorithm change was performed.

[Interactive comparison](comparison.html) | [Overview](validation-overview.png) | [Individual model trends](validation-per-model.png) | [Summary CSV](summary.csv) | [Epoch CSV](epochs.csv)

## How to read the charts

- Faint lines show raw logged epochs; bold lines show a causal exponential moving average with span 5 (alpha 1/3). Dots mark raw minima. Smoothed values never select checkpoints.
- The individual-model figure uses identical vertical scales. The overview frame-BCE panel intentionally zooms to 0.065–0.18 to reveal later differences.
- The interactive chart can select versions, metric, maximum epoch, smoothing, or logged elapsed hours. Hours sum recorded epoch_seconds; they exclude setup, interruptions and other unlogged time.
- Each file contains one continuous epoch sequence and one seed. Snapshots record hashes/byte counts; no incomplete lines were encountered.

## Metrics and comparability

`validation.loss` is the unweighted frame binary cross-entropy averaged equally across validation batches. `validation.frame_bce` is the same BCE weighted by the number of frame/key elements. A smaller last batch can make loss and frame_bce differ. Prefer frame_bce for comparisons across batch sizes. Neither is the full multi-head training objective.

`validation.avgf_loss` controls checkpoint selection and scheduling. It is a smooth per-pitch surrogate over frame/onset/offset outputs, with beta values 1–5, unsupported-pitch activity penalties and a threshold-prior penalty. It is not decoded note F1 or a note-duration score. With learned thresholds it can improve through threshold updates even if recognizer predictions are unchanged.

The recognizer is optimized with weighted frame/onset/offset BCE, release, velocity and pedal losses. The threshold objective uses detached recognizer probabilities, so it updates thresholds rather than directly training recognition weights. When thresholds are frozen, that contribution is zero. Consequently optimizing the training objective does not guarantee that each decrease in AvgF matches better decoded note durations.

V12–V12.2 use binary two-frame onset/offset targets. V12.3 onward uses triangular targets; their AvgF values must not be treated as one shared ranking. From V13.1 onward the examined runs use fixed 0.5/0.5/0.5 thresholds. Earlier runs learn thresholds. Charts separate event policies and use dashed curves for fixed-threshold runs.

V13.1–V13.5 have identical saved validation signatures and seed 42. Earlier signatures differ. Identical signatures verify the recorded validation settings, not historical file contents. Training-data replacements, physical batches, architecture sizes, and training budgets also differ. The checkpoints do not preserve full historical training-file manifests, so architecture effects cannot be isolated retrospectively. Latest checkpoint metadata is not a complete audit of settings at every historical epoch.

## All models

Lower losses are better; higher decoded note F1 is better. Note F1 here requires pitch, onset and offset matching. Max note F1 is an observation in history; its weights may not have been saved.

| Version | Epochs | Minimum validation loss | Minimum frame BCE | Best AvgF (epoch) | Note F1 at AvgF best | Highest logged note F1 (epoch) | AvgF at epoch 50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| V12 | 300 | 0.1033 | 0.1033 | 0.2367 (169) | 0.5338 | 0.5578 (243) | 0.2534 |
| V12.1 | 61 | 0.1116 | 0.1116 | 0.2387 (60) | 0.4308 | 0.4425 (54) | 0.2467 |
| V12.2 | 220 | 0.0876 | 0.0876 | 0.2139 (182) | 0.6053 | 0.6209 (211) | 0.2351 |
| V12.3 | 100 | 0.0920 | 0.0911 | 0.2778 (94) | 0.5092 | 0.5543 (93) | 0.2844 |
| V12.4 | 100 | 0.0895 | 0.0889 | 0.2843 (95) | 0.5695 | 0.5778 (99) | 0.2962 |
| V12.5 | 100 | 0.1021 | 0.0977 | 0.2918 (86) | 0.5326 | 0.5527 (96) | 0.2988 |
| V12.6 | 110 | 0.0859 | 0.0854 | 0.2793 (109) | 0.5470 | 0.5631 (105) | 0.2910 |
| V12.7 | 100 | 0.0849 | 0.0842 | 0.2791 (80) | 0.5229 | 0.5467 (86) | 0.2876 |
| V12.9 | 100 | 0.0927 | 0.0924 | 0.3058 (97) | 0.3569 | 0.3649 (100) | 0.3138 |
| V13 | 100 | 0.0843 | 0.0837 | 0.2797 (77) | 0.5320 | 0.5713 (94) | 0.2933 |
| V13.1 | 100 | 0.0873 | 0.0863 | 0.2807 (77) | 0.5816 | 0.6251 (86) | 0.2886 |
| V13.2 | 50 | 0.1071 | 0.1050 | 0.2938 (45) | 0.5495 | 0.5619 (43) | 0.2947 |
| V13.3 | 67 | 0.0942 | 0.0923 | 0.2841 (59) | 0.5451 | 0.5846 (66) | 0.2886 |
| V13.4 | 50 | 0.0999 | 0.0980 | 0.2816 (48) | 0.5643 | 0.5815 (45) | 0.2862 |
| V13.5 | 50 | 0.1030 | 0.1012 | 0.2854 (45) | 0.5268 | 0.5539 (47) | 0.2905 |

## Findings

1. **Selection and audible note quality are not fully aligned.** V13.1 selects epoch 77 (AvgF 0.28067, note F1 0.5816), but epoch 86 achieves note F1 0.6251 with worse AvgF 0.2861. V13 shows a similar difference: selected epoch 77 note F1 0.5320, versus maximum 0.5713 at epoch 94. This is expected when selecting a smooth pitch surrogate while evaluating decoded notes and durations; it is not evidence of a checkpoint-saving bug.
2. **Duration/offset accuracy deserves attention.** At V13.1's selected epoch, onset-only F1 is 0.7946 versus onset-plus-offset note F1 0.5816; V13.5 has 0.7588 versus 0.5268. These gaps indicate many onset matches fail the additional offset requirement. They do not identify the specific cause or prove errors are exclusively in the offset head.
3. **Current fixed-threshold models favor recall over precision.** V13.5 ends with frame precision 0.5878 and recall 0.8691; V13.4 is similar. Positive frame weighting is 5 and beta values 1–5 emphasize recall. Higher frame thresholds may reduce false activity, but all three thresholds should be tuned against decoded notes on held-out validation audio.
4. **Newer models have unequal training budgets.** V13.2/V13.4/V13.5 have 50 epochs and V13.3 has 67; V13.1 has 100 and V12.2 has 220. At epoch 50, fixed-threshold V13.4 has AvgF 0.2862, V13.1 0.2886, V13.3 0.2886, V13.5 0.2905 and V13.2 0.2947. V13.4 therefore looks promising at that budget; these data do not establish a final architecture winner.
5. **V12.9 is weak in these runs.** Its best AvgF is 0.3058 and highest note F1 0.3649. Returning the short branch is a plausible hypothesis to investigate, but different data and seeds prevent attributing the deficit solely to its long-only FFT.
6. **Longer training can plateau.** V12 reaches minimum AvgF at epoch 169 and finishes at epoch 300 with LR 1e-6 and slightly worse AvgF. V12.2's final training frame BCE is 0.0195 versus validation 0.0929. This is consistent with diminishing returns/generalization limits, though augmentation and train/eval conditions differ.

## Recommended experiments, in priority order

1. **Create a controlled benchmark first.** Evaluate existing best checkpoints using the same complete validation recordings, overlap mode, thresholds/threshold-tuning budget and decoder conventions. Report frame BCE, onset F1, onset-plus-offset note F1, offset timing/duration errors and pedal metrics. Preserve test recordings for the final selected setup. Historical window metrics alone cannot establish the best architecture.
2. **Keep two future checkpoints.** Retain minimum AvgF as requested, and additionally save maximum validation decoded note F1, with the corresponding thresholds and settings. This addresses the observed selection mismatch without discarding the current experiment. Past epoch-86 V13.1 weights cannot be reconstructed from the log.
3. **Tune the three global thresholds on validation audio.** Keep prediction weights fixed, calibrate frame/onset/offset thresholds against duration-aware note F1, save a separate tuned inference artifact, and compare before/after. Do not tune on test data. Fixed 0.5 training thresholds need not be optimal inference thresholds.
4. **Match training budgets before expanding.** Give V13.2–V13.5 a comparable 100-epoch budget or match optimizer updates/audio exposure, using frozen data and seeds. V13.5's final train/validation frame BCE is 0.0968/0.1064, so its history alone does not suggest the same large generalization gap seen in V12.2. More epochs may help, but must be judged on validation progress.
5. **Diagnose endings separately.** Add per-head validation losses, onset/offset timing-error distributions, duration bias and pedal-event metrics. Inspect held versus repeated notes and pedal transitions on complete recordings; four-second boundary handling can hide or confound duration errors.
6. **Try one loss-weight change at a time after calibration.** If false activity remains high, compare frame positive_weight 5 versus 2 with identical data, seed, budget and tuned decoding. If ending errors dominate, then test offset/release weights while monitoring short-note and repeated-strike recall. Avoid changing architecture, data and losses simultaneously.

The current scheduler already halves LR after 15 consecutive non-improving AvgF epochs (absolute 1e-6 tolerance), with minimum LR 1e-6 and no early stopping. V13.2/V13.4/V13.5 have no recorded LR reductions yet. Small new minima reset patience, so a visually slow plateau can still retain LR 0.0003. The logs do not demonstrate a scheduler bug; changing its monitor or tolerance should be a separate experiment.

No larger parameter budget is justified by these histories alone. The first priorities are comparable evaluation, checkpoint alignment with decoded-note quality, threshold calibration, and offset/duration diagnosis.

## Sources and audit

- Local implementation: piano_ml/training.py (frame accumulators, multi-head losses, selection and scheduling), piano_ml/avgf.py (soft pitch objective), piano_ml/learned_thresholds.py (detached recognizer probabilities during threshold training), piano_ml/calibration.py and piano_ml/metrics.py (decoded matching).
- [PyTorch ReduceLROnPlateau documentation](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.ReduceLROnPlateau.html): monitored metric, patience, threshold and LR-floor semantics.
- [scikit-learn threshold-tuning example](https://scikit-learn.org/stable/auto_examples/model_selection/plot_tuned_decision_threshold.html): fixed 0.5 is not necessarily optimal; tune for the actual decision metric.
- [Held-out threshold calibration guidance](https://scikit-learn.org/1.6/modules/generated/sklearn.model_selection.TunedThresholdClassifierCV.html): calibration must be separated from model-fitting data.

analysis.json contains every extracted point, checkpoint configuration, validation signatures, snapshot hashes and parse diagnostics. Reproduce with `python diagnostics/compare_v12_v13_logs.py`; this refreshes charts/CSV/JSON/HTML from logs available at the time. The written interpretation is the dated snapshot in this report.
