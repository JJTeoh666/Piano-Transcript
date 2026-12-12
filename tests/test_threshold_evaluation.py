"""Held-out decoded-note threshold tuning and inference-only checkpoints."""

import hashlib
import io
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np
import torch

from piano_ml.evaluation import evaluate, _tuning_grid
from piano_ml.avgf import avgf_accumulators
from piano_ml.inference import load_model
from piano_ml.model import DualGRUSustainPianoNet, V13_ARCHITECTURE
from piano_ml.policies import default_event_policy
from piano_ml.thresholds import Thresholds
from tests import test_v11_pipeline as v11


class ThresholdEvaluationTest(unittest.TestCase):
    setUp = v11.V11PipelineTest.setUp
    tearDown = v11.V11PipelineTest.tearDown

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def checkpoint(self):
        model = DualGRUSustainPianoNet(feature_width=16, hidden_size=8, head_width=16, gru_layers=1)
        model.threshold_module.initialize(Thresholds(.5, .5, .5))
        path = self.root / "source.pt"
        torch.save({"model": model.state_dict(), "model_config": model.config,
                    "event_policy": default_event_policy(V13_ARCHITECTURE),
                    "model_version": "13", "format_version": 25,
                    "sample_rate": 16000, "hop_length": 320,
                    "note_duration": "sustain_extended", "avgf_betas": [1, 2, 3, 4, 5],
                    "epoch": 7, "optimizer": {"saved": True}, "scheduler": {"saved": True},
                    "rng": {"saved": True}, "validation_signature": "old", "validation": {"note_f1": 0.},
                    "best_score": .4, "best_f1": .7, "stale_epochs": 3,
                    "optimizer_steps_total": 17, "training_metrics": {"loss": 1.},
                    "training_config": {"freeze_thresholds": True}}, path)
        return path

    def args(self, checkpoint, **changes):
        options = dict(data=str(self.root), checkpoint=str(checkpoint), split="validation",
                       threshold=None, thresholds=None, frame_threshold=None, onset_threshold=None,
                       offset_threshold=None, frame_thresholds=None, onset_thresholds=None, offset_thresholds=None,
                       selection_metric="auto", full_recordings=False, min_note_seconds=None,
                       seconds=1., max_files=None, windows_per_file=1, batch_size=1, workers=0,
                       device="cpu", calibrate_output=str(self.root / "calibrated.pt"), output=None,
                       tune_thresholds=True, calibration_values=[.5, .8])
        return Namespace(**{**options, **changes})

    @staticmethod
    def probabilities(frames=51, pitch=60):
        outputs = {head: np.full((frames, 1 if head.startswith("pedal") else 88), .001, np.float32)
                   for head in ("frame", "onset", "offset", "velocity", "pedal", "pedal_onset", "pedal_offset")}
        column = pitch - 21
        outputs["frame"][5:40, column] = .9
        outputs["onset"][4:7, column] = [.45, .9, .45]
        outputs["offset"][14:17, column] = [.3, .6, .3]  # Premature release accepted at .5.
        outputs["offset"][39:42, column] = [.45, .9, .45]  # Correct sustained ending at .8 s.
        outputs["velocity"][:] = .7
        return outputs

    def forward(self, model, waves):
        outputs = self.probabilities(waves.shape[1] // 320 + 1)
        return {head: torch.logit(torch.from_numpy(values)).to(waves.device)[None].expand(len(waves), -1, -1)
                for head, values in outputs.items()}

    def test_window_tuning_uses_duration_aware_note_score_without_extra_forwards(self):
        source = self.checkpoint()
        original_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        args = self.args(source)
        with patch.object(DualGRUSustainPianoNet, "forward", autospec=True, side_effect=self.forward) as forward, \
                patch("piano_ml.training.avgf_accumulators", side_effect=AssertionError("Tuning must not calculate AvgF")), \
                redirect_stdout(io.StringIO()):
            result = evaluate(args)
        self.assertEqual(forward.call_count, 1)
        self.assertEqual(result["selection_metric"], "note_f1")
        self.assertNotIn("avgf_loss", result)
        self.assertEqual(result["note_f1"], 1.)
        tuning = result["threshold_tuning"]
        self.assertEqual(tuning["candidate_count"], 8)
        self.assertEqual(tuning["baseline"]["onset_f1"], 1.)
        self.assertEqual(tuning["baseline"]["note_f1"], 0.)
        self.assertEqual(tuning["selected"]["note_f1"], 1.)
        self.assertAlmostEqual(result["thresholds"]["offset"], .8)
        self.assertEqual(tuning["validation_files"], ["validation.wav"])
        self.assertEqual((tuning["sample_rate"], tuning["hop_length"]), (16000, 320))
        self.assertEqual(tuning["event_decoder"]["profile"], "triangular_peaks_v1")
        self.assertEqual(tuning["source_epoch"], 7)
        self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), original_hash)
        calibrated = torch.load(args.calibrate_output, weights_only=True)
        self.assertEqual(calibrated["checkpoint_purpose"], "inference_calibrated")
        self.assertEqual((calibrated["selection_metric"], calibrated["selection_mode"]), ("note_f1", "max"))
        for name in ("epoch", "optimizer", "scheduler", "rng", "validation_signature", "validation",
                     "best_score", "best_f1", "stale_epochs", "optimizer_steps_total", "training_metrics"):
            self.assertNotIn(name, calibrated)
        self.assertEqual(calibrated["calibration"]["source_epoch"], 7)
        self.assertEqual(calibrated["model_config"]["architecture"], V13_ARCHITECTURE)
        self.assertEqual((calibrated["format_version"], calibrated["model_version"]), (25, "13"))
        before = torch.load(source, weights_only=True)
        for name, values in before["model"].items():
            if not name.startswith("threshold_module."):
                torch.testing.assert_close(values, calibrated["model"][name], atol=0, rtol=0)
        loaded = load_model(args.calibrate_output, torch.device("cpu"))
        self.assertAlmostEqual(loaded.decoding_thresholds.offset, .8, places=6)

    def test_full_recording_tuning_preserves_one_inference_pass_and_current_baseline(self):
        source = self.checkpoint()
        args = self.args(source, full_recordings=True, calibration_values=[.8])
        with patch("piano_ml.evaluation.predict_probabilities", return_value=(1., self.probabilities(50))) as prediction, \
                patch("piano_ml.evaluation.avgf_accumulators", side_effect=AssertionError("Tuning must not calculate AvgF")), \
                redirect_stdout(io.StringIO()):
            result = evaluate(args)
        prediction.assert_called_once()
        self.assertEqual(result["mode"], "full_recordings")
        self.assertNotIn("avgf_loss", result)
        self.assertEqual(result["threshold_tuning"]["candidate_count"], 8)
        self.assertEqual(result["threshold_tuning"]["inference_config"], {
            "chunk_seconds": 4., "context_seconds": .5, "overlap_seconds": 1., "overlap_blend": "crop"})
        self.assertEqual(result["threshold_tuning"]["baseline"]["thresholds"], Thresholds().to_dict())
        self.assertEqual(result["threshold_tuning"]["baseline"]["note_f1"], 0.)
        self.assertEqual(result["note_f1"], 1.)
        self.assertEqual(result["thresholds"]["offset"], .8)

    def test_final_test_evaluation_keeps_calibrated_thresholds_without_search(self):
        source = self.checkpoint()
        args = self.args(source)
        with patch.object(DualGRUSustainPianoNet, "forward", autospec=True, side_effect=self.forward), \
                redirect_stdout(io.StringIO()):
            evaluate(args)
        final_args = self.args(args.calibrate_output, split="test", tune_thresholds=False,
                               calibration_values=None, calibrate_output=None, selection_metric="note_f1")
        with patch.object(DualGRUSustainPianoNet, "forward", autospec=True, side_effect=self.forward) as forward, \
                patch("piano_ml.training.avgf_accumulators", wraps=avgf_accumulators) as avgf, \
                redirect_stdout(io.StringIO()):
            result = evaluate(final_args)
        self.assertEqual(forward.call_count, 1)
        avgf.assert_called_once()
        self.assertIn("avgf_loss", result)
        self.assertEqual(len(result["threshold_curve"]), 1)
        self.assertNotIn("threshold_tuning", result)
        self.assertAlmostEqual(result["thresholds"]["offset"], .8, places=6)

    def test_tuning_rejects_leakage_overwrite_and_conflicting_objectives_or_overrides(self):
        source = self.checkpoint()
        invalid = [({"split": "test"}, "requires --split validation"),
                   ({"split": "train"}, "requires --split validation"),
                   ({"calibrate_output": str(source)}, "different path"),
                   ({"calibrate_output": None}, "requires a separate"),
                   ({"selection_metric": "avgf_loss"}, "onset-plus-offset note_f1"),
                   ({"selection_metric": "onset_f1"}, "onset-plus-offset note_f1"),
                   ({"threshold": .5}, "omit threshold overrides"),
                   ({"thresholds": [.5]}, "omit threshold overrides"),
                   ({"onset_threshold": .5}, "omit threshold overrides"),
                   ({"offset_thresholds": [.5]}, "omit threshold overrides"),
                   ({"calibration_values": []}, "Calibration values"),
                   ({"calibration_values": [.05]}, "Calibration values"),
                   ({"calibration_values": [.95]}, "Calibration values"),
                   ({"calibration_values": [float("nan")]}, "Calibration values"),
                   ({"tune_thresholds": False}, "requires --tune-thresholds")]
        for changes, message in invalid:
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, message), redirect_stdout(io.StringIO()):
                evaluate(self.args(source, **changes))

    def test_legacy_calibration_also_rejects_source_overwrite(self):
        source = self.checkpoint()
        with self.assertRaisesRegex(ValueError, "different path"):
            evaluate(self.args(source, tune_thresholds=False, calibration_values=None,
                               calibrate_output=str(source)))

    def test_default_grid_includes_each_current_value_and_rejects_register_thresholds(self):
        source = self.checkpoint()
        model = load_model(source, torch.device("cpu"))
        grid, axes = _tuning_grid(self.args(source, calibration_values=None), model)
        self.assertEqual(len(grid), 729)
        self.assertIn(model.decoding_thresholds, grid)
        for head, values in axes.items():
            self.assertIn(getattr(model.decoding_thresholds, head), values)
            self.assertEqual(len(values), 9)
        custom, _ = _tuning_grid(self.args(source, calibration_values=[.123456]), model)
        self.assertTrue(any(threshold.offset == .123456 for threshold in custom))
        model.threshold_module.scope = "register"
        with self.assertRaisesRegex(ValueError, "three global learned thresholds"):
            _tuning_grid(self.args(source), model)

    def test_output_collisions_are_rejected_before_model_loading_or_source_mutation(self):
        source = self.checkpoint()
        before = hashlib.sha256(source.read_bytes()).hexdigest()
        report = self.root / "report.json"
        calibrated = self.root / "calibrated.pt"
        cases = ({"output": str(source)},
                 {"output": str(calibrated)},
                 {"pitch_output": str(source)},
                 {"output": str(report), "pitch_output": str(report)},
                 {"output": str(report), "calibrate_output": str(self.root / "report.pitches.csv")},
                 {"pitch_output": str(calibrated)})
        for changes in cases:
            with self.subTest(changes=changes), \
                    patch("piano_ml.evaluation.load_model") as load, \
                    self.assertRaisesRegex(ValueError, "different path"):
                evaluate(self.args(source, **changes))
            load.assert_not_called()
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), before)


if __name__ == "__main__":
    unittest.main()
