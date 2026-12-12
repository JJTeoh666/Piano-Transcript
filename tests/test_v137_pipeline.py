"""V13.7 training, event-policy, checkpoint and desktop integration."""

import csv
import hashlib
import io
import json
import os
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from piano_ml.__main__ import main
from piano_ml.data import MaestroWindows
from piano_ml.evaluation import evaluate
from piano_ml.inference import load_model, transcribe_audio
from piano_ml.model import (SingleSTFTIndependentCNNFourGRUSustainPianoNet, DirectLinearHeadFANSustainPianoNet,
                            LongSTFTDirectCNNHeadSustainPianoNet, V129_ARCHITECTURE,
                            DirectCNNHeadSustainPianoNet, DirectCNNHead10msSustainPianoNet, V127_ARCHITECTURE, V128_ARCHITECTURE,
                            V126_ARCHITECTURE, V137_ARCHITECTURE, build_model)
from piano_ml.policies import default_event_policy
from piano_ml.training import LOSS_COMPONENTS, train, training_loss_components
from tests import test_v123_pipeline as v123
from tests import test_fixed_threshold_training as fixed
from tests import test_threshold_evaluation as tuning


class V137PipelineTest(unittest.TestCase):
    setUp = v123.V123PipelineTest.setUp
    tearDown = v123.V123PipelineTest.tearDown
    records = v123.V123PipelineTest.records
    score_sequence = v123.V123PipelineTest.score_sequence
    setUpClass = classmethod(lambda cls: torch.set_num_threads(2))
    test_min_avgf_selection_fifteen_bad_epochs_and_no_early_stopping = v123.V123PipelineTest.test_min_avgf_selection_fifteen_bad_epochs_and_no_early_stopping
    test_accumulation_counts_partial_group_and_resume = v123.V123PipelineTest.test_accumulation_counts_partial_group_and_resume

    @staticmethod
    def compatible_model(**options):
        options.pop("event_width", None)
        options.pop("event_fan_layers", None)
        options.setdefault("head_width", 16)
        return SingleSTFTIndependentCNNFourGRUSustainPianoNet(**options)

    def options(self, output, **changes):
        return v123.V123PipelineTest.options(self, output, **{
            "architecture": V137_ARCHITECTURE, "event_width": None, "event_fan_layers": None,
            "head_width": 16, **changes})

    def test_explicit_v137_fresh_training_and_auto_resume(self):
        output = self.root / "new.pt"
        with redirect_stdout(io.StringIO()):
            train(self.options(output, architecture=V137_ARCHITECTURE, feature_width=None, hidden_size=None,
                               head_width=None, gru_layers=None, fixed_thresholds=[.5,.5,.5]))
        latest = output.with_name("new.last.pt")
        saved = torch.load(latest, weights_only=True)
        self.assertEqual((saved["model_version"], saved["format_version"]), ("13.7", 32))
        config = saved["model_config"]
        for key, value in dict(feature_width=512, hidden_size=224, head_width=288,
                               fft_size=4096, hop_length=320, gru_layers=2).items():
            self.assertEqual(config[key], value)
        for name in ("short_fft", "long_fft", "event_width", "event_fan_layers"):
            self.assertNotIn(name, config)
        self.assertEqual(saved["model"]["fusion.0.weight"].shape, (512,512))
        self.assertEqual(saved["model"]["encoder.projection.0.weight"].shape, (512,2049))
        with redirect_stdout(io.StringIO()):
            train(self.options(output, architecture="auto", resume=str(latest), feature_width=None,
                               hidden_size=None, head_width=None, gru_layers=None))
        resumed = torch.load(latest, weights_only=True)
        self.assertEqual(resumed["model_config"], config)
        self.assertGreater(resumed["epoch"], saved["epoch"])
        history = [json.loads(line) for line in output.with_name("new.history.jsonl").read_text().splitlines()]
        self.assertTrue(history[-1]["train_frame_bce"] >= 0)

    def test_compatible_initialization_and_dimension_mismatch_guard(self):
        source = SingleSTFTIndependentCNNFourGRUSustainPianoNet(feature_width=16, hidden_size=8,
                                                        head_width=16, gru_layers=1)
        checkpoint = self.root / "compatible.pt"
        torch.save({"model": source.state_dict(), "model_config": source.config,
                    "event_policy": default_event_policy(V137_ARCHITECTURE)}, checkpoint)
        output = self.root / "initialized.pt"
        with redirect_stdout(io.StringIO()) as console:
            train(self.options(output, init_from=str(checkpoint), feature_width=None,
                               hidden_size=None, head_width=None, gru_layers=None,
                               fixed_thresholds=[.5, .5, .5]))
        self.assertIn("Transferred complete recognizer", console.getvalue())
        saved = torch.load(output.with_name("initialized.last.pt"), weights_only=True)
        self.assertEqual(saved["model_config"], source.config)
        self.assertEqual((saved["model_version"], saved["format_version"]), ("13.7", 32))
        with self.assertRaisesRegex(ValueError, "matching model dimensions"):
            train(self.options(self.root / "bad-dimensions.pt", init_from=str(checkpoint), head_width=24))

    def test_rejects_fft_and_fan_options_and_cross_version_initialization(self):
        for option in ("short_fft", "long_fft", "fan_window", "event_width", "event_fan_layers"):
            with self.subTest(option=option), self.assertRaises(ValueError):
                train(self.options(self.root / "bad.pt", **{option: 4096}))
        from piano_ml.model import SingleSTFTFourGRUSustainPianoNet
        old = SingleSTFTFourGRUSustainPianoNet(feature_width=16, hidden_size=8, head_width=16, gru_layers=1)
        checkpoint = self.root / "old.pt"
        torch.save({"model": old.state_dict(), "model_config": old.config}, checkpoint)
        with self.assertRaisesRegex(ValueError, "V13.7.*version-isolated"):
            train(self.options(self.root / "bad.pt", init_from=str(checkpoint)))

    def test_independent_primary_note_best_ties_resume_and_loss_history(self):
        output = self.root / "independent.pt"

        def sequence(values):
            values = iter(values)
            def score(model, *args, **kwargs):
                avgf, note = next(values)
                thresholds = model.learned_thresholds()
                return dict(loss=.1, frame_bce=.1, f1=.2, note_f1=note,
                            note_f_avg=.2, avgf_loss=avgf, onset_f1=.2,
                            precision=.2, recall=.2, threshold=thresholds.frame,
                            thresholds=thresholds.to_dict())
            return score

        with patch("piano_ml.training.score", side_effect=sequence(
                [(.3, .5), (.2, .4), (.25, .7), (.26, .7000001)])), redirect_stdout(io.StringIO()):
            train(self.options(output, epochs=4, fixed_thresholds=[.5, .5, .5]))
        primary = torch.load(output, weights_only=True)
        secondary = torch.load(self.root / "independent.best-note.pt", weights_only=True)
        latest = torch.load(self.root / "independent.last.pt", weights_only=True)
        self.assertEqual((primary["epoch"], secondary["epoch"], latest["epoch"]), (2, 3, 4))
        self.assertEqual(secondary["checkpoint_role"], "best_note_f1")
        self.assertEqual(secondary["model_config"]["architecture"], V137_ARCHITECTURE)
        self.assertEqual(latest["note_tracking"]["best_note_epoch"], 3)
        history = self.records(output)
        self.assertEqual([row["note_checkpoint_improved"] for row in history], [True, False, True, False])
        for row in history:
            self.assertEqual(row["model_version"], "13.7")
            self.assertGreaterEqual(row["train_frame_bce"], 0)
            self.assertEqual(set(row["train_loss_components"]), set(LOSS_COMPONENTS))
            self.assertAlmostEqual(sum(row["train_loss_components"].values()), row["train_loss"], places=6)
        with patch("piano_ml.training.score", side_effect=sequence([(.27, .6)])), redirect_stdout(io.StringIO()):
            train(self.options(output, epochs=1, architecture="auto",
                               resume=str(self.root / "independent.last.pt")))
        resumed = torch.load(self.root / "independent.last.pt", weights_only=True)
        self.assertEqual(resumed["note_tracking"], latest["note_tracking"])
        self.assertEqual(resumed["scheduler"]["last_epoch"], latest["scheduler"]["last_epoch"] + 1)

    def test_history_and_benchmark_discover_v137_without_model_load(self):
        from piano_ml.training_logs import TrainingLogIndex
        checkpoints = self.root / "checkpoints"
        checkpoints.mkdir()
        (checkpoints / "piano-v13.7.history.jsonl").write_text(json.dumps({
            "epoch": 1, "model_version": "13.7", "validation": {"avgf_loss": .4},
            "threshold_policy": "fixed"}) + "\n", encoding="utf-8")
        (checkpoints / "piano-v13.7.pt").touch()
        with patch("torch.load", side_effect=AssertionError("discovery must not load models")):
            runs = TrainingLogIndex(self.root).snapshot()["runs"]
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0]["version"], "13.7")
        discovered_checkpoint = checkpoints / (runs[0]["name"] + ".pt")
        self.assertEqual(discovered_checkpoint, checkpoints / "piano-v13.7.pt")
        self.assertTrue(discovered_checkpoint.is_file())

class V137FixedTrainingTest(unittest.TestCase):
    """The selected V13.7 workflow keeps fixed cutoffs through training and resume."""

    setUp = V137PipelineTest.setUp
    tearDown = V137PipelineTest.tearDown
    records = V137PipelineTest.records
    setUpClass = classmethod(lambda cls: torch.set_num_threads(2))
    run_training = fixed.FixedThresholdTrainingTest.run_training

    def options(self, output, **changes):
        return V137PipelineTest.options(self, output, **{
            "fixed_thresholds": None, "initial_thresholds": None,
            "reference_thresholds": None, **changes})

    def assert_thresholds(self, saved, expected):
        model = build_model(saved["model_config"])
        model.load_state_dict(saved["model"])
        actual = model.learned_thresholds().summary()
        np.testing.assert_allclose(list(actual.values()), expected, rtol=0, atol=1e-6)

    test_explicit_fixed_values_stay_fixed_with_zero_threshold_loss = (
        fixed.FixedThresholdTrainingTest.test_explicit_fixed_values_stay_fixed_with_zero_threshold_loss)
    test_initial_thresholds_allow_same_seed_recognizer_control = (
        fixed.FixedThresholdTrainingTest.test_initial_thresholds_allow_same_seed_recognizer_control)
    test_same_fixed_mode_resume_restores_optimizer_scheduler_and_comparison = (
        fixed.FixedThresholdTrainingTest.test_same_fixed_mode_resume_restores_optimizer_scheduler_and_comparison)
    test_fixed_mode_keeps_avgf_selection_exact_lr_patience_and_requested_epochs = (
        fixed.FixedThresholdTrainingTest.test_fixed_mode_keeps_avgf_selection_exact_lr_patience_and_requested_epochs)
    test_changed_fixed_values_or_mode_require_explicit_optimizer_reset = (
        fixed.FixedThresholdTrainingTest.test_changed_fixed_values_or_mode_require_explicit_optimizer_reset)

    def test_validation_tuning_retains_v137_and_final_test_uses_saved_cutoffs(self):
        model = SingleSTFTIndependentCNNFourGRUSustainPianoNet(feature_width=16, hidden_size=8, head_width=16, gru_layers=1)
        from piano_ml.thresholds import Thresholds
        model.threshold_module.initialize(Thresholds(.5, .5, .5))
        source = self.root / "fixed-source.pt"
        torch.save({"model": model.state_dict(), "model_config": model.config,
                    "event_policy": default_event_policy(V137_ARCHITECTURE),
                    "model_version": "13.7", "format_version": 32,
                    "sample_rate": 16000, "hop_length": 320, "note_duration": "sustain_extended"}, source)
        args = tuning.ThresholdEvaluationTest.args(self, source)
        with patch.object(SingleSTFTIndependentCNNFourGRUSustainPianoNet, "forward", autospec=True,
                          side_effect=lambda current, waves: tuning.ThresholdEvaluationTest.forward(self, current, waves)) as forward, \
                redirect_stdout(io.StringIO()):
            result = evaluate(args)
        self.assertEqual(forward.call_count, 1)
        self.assertEqual((result["selection_metric"], result["note_f1"]), ("note_f1", 1.))
        self.assertAlmostEqual(result["thresholds"]["offset"], .8)
        calibrated = torch.load(args.calibrate_output, weights_only=True)
        self.assertEqual((calibrated["model_version"], calibrated["format_version"]), ("13.7", 32))
        self.assertEqual(calibrated["model_config"]["architecture"], V137_ARCHITECTURE)
        self.assertEqual(load_model(args.calibrate_output, torch.device("cpu")).model_version, "13.7")
        args.checkpoint, args.split = args.calibrate_output, "test"
        args.tune_thresholds, args.calibrate_output = False, None
        args.calibration_values = None
        args.selection_metric = "note_f1"
        with redirect_stdout(io.StringIO()):
            report = evaluate(args)
        self.assertEqual(len(report["threshold_curve"]), 1)
        self.assertAlmostEqual(report["thresholds"]["offset"], .8, places=6)

    probabilities = staticmethod(tuning.ThresholdEvaluationTest.probabilities)



if __name__ == "__main__":
    unittest.main()
