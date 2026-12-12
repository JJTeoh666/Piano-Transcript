"""Explicit fixed cutoffs, reproducible controls and one-pass reference reporting."""

import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader

from piano_ml.__main__ import main
from piano_ml.data import MaestroWindows, collate_windows
from piano_ml.inference import load_model
from piano_ml.model import DualGRUSustainPianoNet, V13_ARCHITECTURE
from piano_ml.policies import default_event_policy
from piano_ml.thresholds import Thresholds
from piano_ml.training import score, train, train_epoch
from tests import test_v13_pipeline as v13


class FixedThresholdTrainingTest(unittest.TestCase):
    setUp = v13.V13PipelineTest.setUp
    tearDown = v13.V13PipelineTest.tearDown
    records = v13.V13PipelineTest.records

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def options(self, output, **changes):
        return v13.V13PipelineTest.options(self, output, **{
            "fixed_thresholds": None, "initial_thresholds": None,
            "reference_thresholds": None, **changes})

    def run_training(self, output, **changes):
        with redirect_stdout(io.StringIO()):
            train(self.options(output, **changes))
        return torch.load(output.with_name(output.stem + ".last.pt"), weights_only=True)

    def assert_thresholds(self, saved, expected):
        model = DualGRUSustainPianoNet(**{
            key: value for key, value in saved["model_config"].items() if key != "architecture"})
        model.load_state_dict(saved["model"])
        actual = model.learned_thresholds().summary()
        np.testing.assert_allclose(list(actual.values()), expected, rtol=0, atol=1e-6)

    def test_explicit_fixed_values_stay_fixed_with_zero_threshold_loss(self):
        output = self.root / "fixed.pt"
        values = [.2, .55, .8]
        saved = self.run_training(output, fixed_thresholds=values,
                                  batch_size=6, accumulation_steps=2, windows_per_file=7)
        self.assert_thresholds(saved, values)
        config = saved["training_config"]
        self.assertEqual(config["fixed_thresholds"], values)
        self.assertEqual(config["reference_thresholds"], values)
        self.assertTrue(config["freeze_thresholds"])
        self.assertEqual([group.get("name") for group in saved["optimizer"]["param_groups"]], ["recognizer"])
        metrics = saved["training_metrics"]
        self.assertEqual((metrics["microbatches"], metrics["samples"], metrics["optimizer_steps"]), (3, 14, 2))
        self.assertEqual(metrics["loss_components"]["threshold"], 0)
        record = self.records(output)[0]
        self.assertEqual(record["threshold_loss"], 0)
        self.assertAlmostEqual(sum(record["train_loss_components"].values()), record["train_loss"], places=6)
        reference = record["validation"]["reference"]
        np.testing.assert_allclose(list(reference["thresholds"].values()), values, atol=1e-6)
        self.assertIn("note_f1", reference)
        self.assertIn("onset_f1", reference)
        self.assertTrue(np.isfinite(record["train_frame_bce"]))
        self.assertTrue(np.isfinite(record["validation"]["frame_bce"]))

    def test_initial_thresholds_allow_same_seed_recognizer_control(self):
        values = [.3, .5, .7]
        captured = []

        def inspect_then_train(model, *args, **kwargs):
            captured.append({"weights": {key: value.detach().clone()
                                        for key, value in model.state_dict().items()
                                        if not key.startswith("threshold_module.")},
                             "thresholds": list(model.learned_thresholds().summary().values()),
                             "trainable": model.threshold_module.raw.requires_grad})
            return train_epoch(model, *args, **kwargs)

        with patch("piano_ml.training.train_epoch", side_effect=inspect_then_train):
            fixed = self.run_training(self.root / "control-fixed.pt", fixed_thresholds=values, seed=123)
            learned = self.run_training(self.root / "control-learned.pt", initial_thresholds=values, seed=123)
        self.assertEqual(len(captured), 2)
        self.assertFalse(captured[0]["trainable"])
        self.assertTrue(captured[1]["trainable"])
        np.testing.assert_allclose(captured[0]["thresholds"], values, atol=1e-6)
        np.testing.assert_allclose(captured[1]["thresholds"], values, atol=1e-6)
        for key in captured[0]["weights"]:
            torch.testing.assert_close(captured[0]["weights"][key], captured[1]["weights"][key], rtol=0, atol=0)
        self.assert_thresholds(fixed, values)
        self.assertGreater(learned["training_metrics"]["loss_components"]["threshold"], 0)
        self.assertEqual(len(learned["optimizer"]["param_groups"]), 2)

    def test_same_fixed_mode_resume_restores_optimizer_scheduler_and_comparison(self):
        output = self.root / "resume-fixed.pt"
        values = [.25, .5, .75]
        first = self.run_training(output, fixed_thresholds=values)
        latest = self.root / "resume-fixed.last.pt"
        resumed = self.run_training(output, architecture="auto", resume=str(latest),
                                    lr=None, fixed_thresholds=None)
        self.assertEqual(resumed["epoch"], 2)
        self.assertEqual(resumed["validation_signature"], first["validation_signature"])
        self.assertEqual(resumed["model_config"], first["model_config"])
        self.assertEqual(resumed["training_config"]["fixed_thresholds"], values)
        self.assertEqual(resumed["training_config"]["reference_thresholds"], values)
        self.assertEqual(resumed["scheduler"]["last_epoch"], first["scheduler"]["last_epoch"] + 1)
        first_id = resumed["optimizer"]["param_groups"][0]["params"][0]
        self.assertEqual(float(resumed["optimizer"]["state"][first_id]["step"]), 2)
        self.assert_thresholds(resumed, values)
        self.assertEqual(len(self.records(output)), 2)

    def test_fixed_mode_keeps_avgf_selection_exact_lr_patience_and_requested_epochs(self):
        output = self.root / "fixed-plateau.pt"
        values = [.5] * 16 + [.4, .45]
        with patch("piano_ml.training.score", side_effect=v13.V13PipelineTest.score_sequence(self, values)):
            saved = self.run_training(output, fixed_thresholds=[.5, .5, .5], epochs=len(values))
        history = self.records(output)
        self.assertEqual(len(history), 18)
        self.assertTrue(all(row["lr"] == 1e-3 for row in history[:15]))
        self.assertTrue(all(row["lr"] == .5e-3 for row in history[15:]))
        self.assertTrue(all(row["threshold_lr"] == 0 for row in history))
        best = torch.load(output, weights_only=True)
        self.assertEqual((best["epoch"], best["best_score"], saved["epoch"]), (17, .4, 18))
        self.assertEqual((saved["selection_metric"], saved["selection_mode"]), ("avgf_loss", "min"))
        self.assertFalse(saved["training_config"]["early_stopping"])
        self.assert_thresholds(saved, [.5, .5, .5])

    def test_changed_fixed_values_or_mode_require_explicit_optimizer_reset(self):
        output = self.root / "mode-fixed.pt"
        self.run_training(output, fixed_thresholds=[.25, .5, .75])
        latest = self.root / "mode-fixed.last.pt"
        for changes in ({"fixed_thresholds": [.35, .5, .75]}, {"freeze_thresholds": False}):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "reset.optimizer"):
                with redirect_stdout(io.StringIO()):
                    train(self.options(output, architecture="auto", resume=str(latest), **changes))
        learned_output = self.root / "mode-learned.pt"
        self.run_training(learned_output)
        learned_latest = self.root / "mode-learned.last.pt"
        with self.assertRaisesRegex(ValueError, "reset.optimizer"):
            with redirect_stdout(io.StringIO()):
                train(self.options(learned_output, architecture="auto", resume=str(learned_latest),
                                   fixed_thresholds=[.3, .5, .7]))
        reset = self.run_training(self.root / "mode-reset.pt", architecture="auto",
                                  resume=str(learned_latest), fixed_thresholds=[.3, .5, .7],
                                  reset_optimizer=True)
        self.assert_thresholds(reset, [.3, .5, .7])
        self.assertEqual(reset["training_config"]["fixed_thresholds"], [.3, .5, .7])
        self.assertEqual(len(reset["optimizer"]["param_groups"]), 1)
        state_id = reset["optimizer"]["param_groups"][0]["params"][0]
        self.assertEqual(float(reset["optimizer"]["state"][state_id]["step"]), 1)

    def test_fixed_flags_validate_ranges_counts_and_conflicting_modes(self):
        for values in ([.05, .5, .7], [.2, .5, .95], [0., .5, .7], [float("nan"), .5, .7],
                       [.2, float("inf"), .7], [.2, .5], [.2, .5, .7, .8]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                with redirect_stdout(io.StringIO()):
                    train(self.options(self.root / "invalid.pt", fixed_thresholds=values))
        for changes in ({"initial_thresholds": [.3, .5, .7]}, {"freeze_thresholds": False},
                        {"thresholds_only": True}, {"threshold_calibration": "validation"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                with redirect_stdout(io.StringIO()):
                    train(self.options(self.root / "invalid.pt", fixed_thresholds=[.2, .5, .7], **changes))
        output = self.root / "initial-source.pt"
        self.run_training(output)
        with self.assertRaises(ValueError):
            with redirect_stdout(io.StringIO()):
                train(self.options(output, architecture="auto", resume=str(self.root / "initial-source.last.pt"),
                                   initial_thresholds=[.3, .5, .7]))

    def test_reference_thresholds_use_existing_predictions_and_preserve_primary_metrics(self):
        model = DualGRUSustainPianoNet(feature_width=16, hidden_size=8, head_width=16, gru_layers=1)
        model.event_policy = default_event_policy(V13_ARCHITECTURE)
        dataset = MaestroWindows(self.root, "validation", seconds=1, windows_per_file=2,
                                 multi_target=True, note_duration="sustain_extended", pedal_events=True,
                                 event_target_mode="triangular", hop_length=320)
        loader = DataLoader(dataset, batch_size=1, collate_fn=collate_windows)
        calls = []
        hook = model.register_forward_hook(lambda *args: calls.append(1))
        current, reference = Thresholds(.7, .65, .6), Thresholds(.2, .4, .8)
        report = score(model, loader, torch.device("cpu"), selection_metric="avgf_loss",
                       threshold_configs=[current], reference_thresholds=reference)
        self.assertEqual(len(calls), 2)
        ordinary = score(model, loader, torch.device("cpu"), selection_metric="avgf_loss",
                         threshold_configs=[current])
        hook.remove()
        for field in ("avgf_loss", "frame_bce", "loss", "note_f1", "onset_f1", "f1"):
            self.assertAlmostEqual(report[field], ordinary[field], places=12)
        np.testing.assert_allclose(list(report["reference"]["thresholds"].values()), [.2, .4, .8], atol=1e-6)
        self.assertIn("note_f1", report["reference"])
        self.assertIn("onset_f1", report["reference"])
        self.assertNotIn("reference", ordinary)

    def test_reference_thresholds_are_persisted_for_learned_training(self):
        output = self.root / "reference.pt"
        reference = [.2, .4, .8]
        saved = self.run_training(output, reference_thresholds=reference)
        self.assertEqual(saved["training_config"]["reference_thresholds"], reference)
        self.assertIn("reference", saved["validation"])
        self.assertEqual(saved["validation"]["reference"], self.records(output)[0]["validation"]["reference"])
        self.assertEqual(len(saved["optimizer"]["param_groups"]), 2)

    def test_legacy_freeze_retains_random_current_values(self):
        captured = []

        def inspect_then_train(model, *args, **kwargs):
            captured.append(model.threshold_module.raw.detach().clone())
            return train_epoch(model, *args, **kwargs)

        with patch("piano_ml.training.train_epoch", side_effect=inspect_then_train):
            saved = self.run_training(self.root / "legacy-freeze.pt", freeze_thresholds=True)
        torch.testing.assert_close(saved["model"]["threshold_module.raw"], captured[0], rtol=0, atol=0)
        self.assertFalse(saved["training_config"].get("fixed_thresholds"))
        actual = load_model(self.root / "legacy-freeze.last.pt", torch.device("cpu")).learned_thresholds().summary()
        self.assertTrue(all(.35 <= value <= .65 for value in actual.values()))
        self.assertTrue(any(abs(value - .5) > .001 for value in actual.values()))

    def test_new_threshold_experiments_do_not_overwrite_existing_training_files(self):
        output = self.root / "existing.pt"
        self.run_training(output)
        original = output.read_bytes()
        latest = self.root / "existing.last.pt"
        original_latest = latest.read_bytes()
        for flag in ("fixed_thresholds", "initial_thresholds", "reference_thresholds"):
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "output already exists"):
                with redirect_stdout(io.StringIO()):
                    train(self.options(output, **{flag: [.5, .5, .5]}))
        self.assertEqual(output.read_bytes(), original)
        self.assertEqual(latest.read_bytes(), original_latest)
        output.unlink()
        with self.assertRaisesRegex(ValueError, "output already exists"), redirect_stdout(io.StringIO()):
            train(self.options(output, fixed_thresholds=[.5, .5, .5]))
        self.assertEqual(latest.read_bytes(), original_latest)

    def test_resume_rejects_corrupt_fixed_value_metadata(self):
        output = self.root / "fixed-metadata.pt"
        saved = self.run_training(output, fixed_thresholds=[.5, .5, .5])
        latest = self.root / "fixed-metadata.last.pt"
        saved["training_config"]["fixed_thresholds"] = [.6, .5, .5]
        torch.save(saved, latest)
        with self.assertRaisesRegex(ValueError, "metadata differs"), redirect_stdout(io.StringIO()):
            train(self.options(output, architecture="auto", resume=str(latest)))

    def test_inference_calibrated_checkpoint_is_not_a_training_resume(self):
        model = DualGRUSustainPianoNet(feature_width=16, hidden_size=8, head_width=16, gru_layers=1)
        source = self.root / "calibrated.pt"
        torch.save({"model": model.state_dict(), "model_config": model.config,
                    "checkpoint_purpose": "inference_calibrated"}, source)
        with self.assertRaisesRegex(ValueError, "(?i)(calibrat|inference)"):
            with redirect_stdout(io.StringIO()):
                train(self.options(self.root / "invalid.pt", architecture="auto", resume=str(source)))

    def test_cli_accepts_explicit_values_and_preserves_legacy_defaults(self):
        for flag, attr in (("--fixed-thresholds", "fixed_thresholds"),
                           ("--initial-thresholds", "initial_thresholds"),
                           ("--reference-thresholds", "reference_thresholds")):
            with self.subTest(flag=flag), patch("sys.argv", ["piano_ml", "train", "--architecture", V13_ARCHITECTURE,
                                                           flag, ".2", ".5", ".8"]), \
                    patch("piano_ml.__main__.train") as run:
                main()
            self.assertEqual(getattr(run.call_args.args[0], attr), [.2, .5, .8])
        with patch("sys.argv", ["piano_ml", "train"]), patch("piano_ml.__main__.train") as run:
            main()
        self.assertIsNone(run.call_args.args[0].fixed_thresholds)
        self.assertIsNone(run.call_args.args[0].initial_thresholds)
        self.assertIsNone(run.call_args.args[0].reference_thresholds)
        self.assertIsNone(run.call_args.args[0].freeze_thresholds)
        with patch("sys.argv", ["piano_ml", "train", "--fixed-thresholds", ".2", ".5"]), \
                redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main()


if __name__ == "__main__":
    unittest.main()
