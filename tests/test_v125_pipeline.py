"""V12.5 training, event-policy, checkpoint and desktop integration."""

import csv
import io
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
from piano_ml.model import (PreGRUFANSustainPianoNet, LinearPreGRUFANSustainPianoNet,
                            V124_ARCHITECTURE, V125_ARCHITECTURE, build_model)
from piano_ml.policies import default_event_policy
from piano_ml.training import LOSS_COMPONENTS, train
from tests import test_v123_pipeline as v123


class V125PipelineTest(unittest.TestCase):
    setUp = v123.V123PipelineTest.setUp
    tearDown = v123.V123PipelineTest.tearDown
    records = v123.V123PipelineTest.records
    score_sequence = v123.V123PipelineTest.score_sequence
    test_min_avgf_selection_fifteen_bad_epochs_and_no_early_stopping = (
        v123.V123PipelineTest.test_min_avgf_selection_fifteen_bad_epochs_and_no_early_stopping)
    test_accumulation_counts_partial_group_and_resume = (
        v123.V123PipelineTest.test_accumulation_counts_partial_group_and_resume)
    test_missing_old_event_metadata_preserves_legacy_on_load_and_resume = (
        v123.V123PipelineTest.test_missing_old_event_metadata_preserves_legacy_on_load_and_resume)

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def options(self, output, **changes):
        return v123.V123PipelineTest.options(
            self, output, **{"architecture": V125_ARCHITECTURE, **changes})

    def test_fresh_explicit_v125_defaults_policy_metrics_and_exact_resume(self):
        previous = Path.cwd()
        console = io.StringIO()
        try:
            os.chdir(self.root)
            args = self.options(None, architecture=V125_ARCHITECTURE, feature_width=None,
                                hidden_size=None, gru_layers=None, lr=None,
                                event_width=None, event_fan_layers=None,
                                batch_size=3, accumulation_steps=2)
            args.output = None
            with patch("piano_ml.training.MaestroWindows", wraps=MaestroWindows) as datasets, redirect_stdout(console):
                train(args)
        finally:
            os.chdir(previous)
        best = self.root / "checkpoints/piano-v12.5.pt"
        latest = self.root / "checkpoints/piano-v12.5.last.pt"
        self.assertTrue(best.is_file())
        saved = torch.load(latest, weights_only=True)
        self.assertEqual((saved["format_version"], saved["model_version"]), (20, "12.5"))
        expected = dict(architecture=V125_ARCHITECTURE, feature_width=608, hidden_size=304,
                        event_width=304, gru_layers=2, event_fan_layers=2,
                        short_fft=2048, long_fft=8192, residual_blocks=1)
        for key, value in expected.items():
            self.assertEqual(saved["model_config"][key], value, key)
        self.assertNotIn("fan_window", saved["model_config"])
        self.assertNotIn("pedal_hidden_size", saved["model_config"])
        self.assertEqual(saved["note_duration"], "sustain_extended")
        self.assertEqual(saved["avgf_betas"], [1, 2, 3, 4, 5])
        policy = default_event_policy(V125_ARCHITECTURE)
        config = saved["training_config"]
        self.assertEqual(saved["event_policy"], policy)
        self.assertEqual(config["event_policy"], policy)
        self.assertEqual(config["threshold_objective"], "pitch_f12345")
        self.assertEqual(config["note_duration"], "sustain_extended")
        self.assertTrue(config["pedal_events"])
        self.assertFalse(config["early_stopping"])
        self.assertEqual(config["lr_patience"], 15)
        self.assertEqual((config["batch_size"], config["accumulation_steps"], config["effective_batch_size"]), (3, 2, 6))
        self.assertEqual([group["lr"] for group in saved["optimizer"]["param_groups"]], [.0003, .003])
        self.assertEqual((saved["selection_metric"], saved["selection_mode"]), ("avgf_loss", "min"))
        self.assertEqual(saved["validation"]["avgf_betas"], [1, 2, 3, 4, 5])
        self.assertEqual(saved["optimizer_steps_total"], 1)
        for call in datasets.call_args_list:
            for key, value in dict(note_duration="sustain_extended", pedal_events=True,
                                   event_target_mode="triangular", event_target_half_width=.04).items():
                self.assertEqual(call.kwargs[key], value)
        record = self.records(best)[0]
        self.assertEqual(set(record["train_loss_components"]), set(LOSS_COMPONENTS))
        self.assertAlmostEqual(sum(record["train_loss_components"].values()), record["train_loss"], places=6)
        self.assertEqual(record["train_loss_components"], saved["training_metrics"]["loss_components"])
        self.assertEqual(record["train_frame_bce"], saved["training_metrics"]["frame_bce"])
        self.assertEqual(record["event_policy"], policy)
        self.assertEqual(record["optimizer_steps"], 1)
        self.assertIn("Training V12.5", console.getvalue())
        loaded = load_model(latest, torch.device("cpu"))
        recreated = build_model(saved["model_config"]).eval()
        recreated.load_state_dict(saved["model"])
        with torch.no_grad():
            audio = torch.randn(1, 16001) * .1
            first, second = loaded(audio), recreated(audio)
        self.assertEqual(len(first), 7)
        for head in first:
            torch.testing.assert_close(first[head], second[head], atol=0, rtol=0)
        with redirect_stdout(console):
            train(self.options(best, architecture="auto", resume=str(latest), lr=None,
                               hidden_size=None, gru_layers=None, feature_width=None,
                               event_width=None, event_fan_layers=None,
                               batch_size=3, accumulation_steps=None))
        resumed = torch.load(latest, weights_only=True)
        self.assertEqual(resumed["epoch"], 2)
        self.assertEqual(resumed["model_config"], saved["model_config"])
        self.assertEqual(resumed["validation_signature"], saved["validation_signature"])
        self.assertEqual(resumed["event_policy"], policy)
        self.assertEqual(resumed["training_config"]["accumulation_steps"], 2)
        self.assertEqual(resumed["optimizer_steps_total"], 2)
        self.assertEqual(resumed["scheduler"]["last_epoch"], saved["scheduler"]["last_epoch"] + 1)
        threshold_id = resumed["optimizer"]["param_groups"][1]["params"][0]
        self.assertEqual(float(resumed["optimizer"]["state"][threshold_id]["step"]), 2)
        self.assertEqual(len(self.records(best)), 2)
        result = transcribe_audio(self.root / "test.wav", latest, device="cpu", overlap_blend="equal")
        self.assertEqual(result["model_version"], "12.5")
        self.assertEqual(result["note_duration"], "sustain_extended")
        self.assertEqual(result["avgf_betas"], [1, 2, 3, 4, 5])
        self.assertEqual(result["inference_config"]["overlap_blend"], "equal")
        self.assertEqual(result["event_policy"], policy)
        self.assertEqual(result["event_decoder"]["profile"], "triangular_peaks_v1")

    def test_cli_initialization_and_v124_resume_remain_separate(self):
        with patch("sys.argv", ["piano_ml", "train", "--architecture", V125_ARCHITECTURE,
                                "--event-width", "32", "--event-fan-layers", "1",
                                "--residual-blocks", "2", "--short-fft", "1024", "--long-fft", "4096",
                                "--batch-size", "3", "--accumulation-steps", "2"]), \
                patch("piano_ml.__main__.train") as run:
            main()
        args = run.call_args.args[0]
        self.assertEqual((args.event_width, args.event_fan_layers, args.residual_blocks), (32, 1, 2))
        self.assertEqual((args.short_fft, args.long_fft, args.batch_size, args.accumulation_steps), (1024, 4096, 3, 2))
        for changes, message in (({"fan_window": 8192}, "fan-window"), ({"hidden_size": 0}, "GRU"),
                                 ({"gru_layers": 0}, "GRU"), ({"event_width": 0}, "event"),
                                 ({"event_width": 12}, "event"), ({"event_fan_layers": 0}, "event|FAN"),
                                 ({"accumulation_steps": 0}, "accumulation")):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, message):
                train(self.options(self.root / "invalid.pt", **changes))
        source = self.root / "source.pt"
        old = PreGRUFANSustainPianoNet(feature_width=16, hidden_size=8, gru_layers=1,
                                             event_width=16, event_fan_layers=1)
        torch.save({"model": old.state_dict(), "model_config": old.config}, source)
        with self.assertRaisesRegex(ValueError, "V12.5"):
            train(self.options(self.root / "invalid.pt", init_from=str(source)))
        fresh = LinearPreGRUFANSustainPianoNet(feature_width=16, hidden_size=8, gru_layers=1,
                                       event_width=32, event_fan_layers=1)
        torch.save({"model": fresh.state_dict(), "model_config": fresh.config}, source)
        with self.assertRaisesRegex(ValueError, "V12.5"):
            train(self.options(self.root / "invalid-dimensions.pt", init_from=str(source),
                               event_width=64, event_fan_layers=None))
        with redirect_stdout(io.StringIO()):
            train(self.options(self.root / "initialized.pt", init_from=str(source), hidden_size=None,
                               feature_width=None, gru_layers=None, event_width=None, event_fan_layers=None))
            train(self.options(self.root / "old-v124.pt", architecture=V124_ARCHITECTURE))
            train(self.options(self.root / "old-v124.pt", architecture="auto",
                               resume=str(self.root / "old-v124.last.pt"), lr=None, hidden_size=None,
                               feature_width=None, gru_layers=None, event_width=None, event_fan_layers=None))
        self.assertEqual(torch.load(self.root / "initialized.last.pt", weights_only=True)["model_config"], fresh.config)
        legacy = torch.load(self.root / "old-v124.last.pt", weights_only=True)
        self.assertEqual((legacy["model_version"], legacy["model_config"]["architecture"], legacy["epoch"]),
                         ("12.4", V124_ARCHITECTURE, 2))

    def test_sustain_targets_and_all_pedal_heads_contribute(self):
        with patch.object(v123, "LargeSeparateFANSustainPianoNet", LinearPreGRUFANSustainPianoNet):
            v123.V123PipelineTest.test_sustain_targets_and_all_pedal_heads_contribute(self)

    def test_all_overlap_methods_preserve_seven_heads_zero_overlap_and_cancellation(self):
        with patch.object(v123, "LargeSeparateFANSustainPianoNet", LinearPreGRUFANSustainPianoNet):
            v123.V123PipelineTest.test_all_overlap_methods_preserve_seven_heads_zero_overlap_and_cancellation(self)

    def test_window_full_evaluation_csv_and_calibrated_checkpoint(self):
        model = LinearPreGRUFANSustainPianoNet(feature_width=16, hidden_size=8, gru_layers=1,
                                       event_width=16, event_fan_layers=1)
        source = self.root / "source.pt"
        policy = default_event_policy(V125_ARCHITECTURE)
        torch.save({"model": model.state_dict(), "model_config": model.config, "event_policy": policy}, source)
        args = Namespace(data=str(self.root), checkpoint=str(source), split="validation", threshold=None,
                         thresholds=None, frame_threshold=.55, selection_metric="auto", full_recordings=False,
                         min_note_seconds=None, seconds=1, max_files=None, windows_per_file=1, batch_size=1,
                         workers=0, device="cpu", calibrate_output=str(self.root / "calibrated.pt"),
                         output=str(self.root / "report.json"))
        for full in (False, True):
            args.full_recordings = full
            with redirect_stdout(io.StringIO()):
                report = evaluate(args)
            self.assertEqual(report["model_version"], "12.5")
            self.assertEqual(report["note_duration"], "sustain_extended")
            self.assertEqual((report["selection_metric"], report["selection_mode"]), ("avgf_loss", "min"))
            self.assertEqual(report["avgf_betas"], [1, 2, 3, 4, 5])
            self.assertTrue(np.isfinite(report["avgf_loss"]))
            self.assertIn("note_macro_f12345", report)
            self.assertEqual(report["event_policy"], policy)
            self.assertEqual(report["event_decoder"]["profile"], "triangular_peaks_v1")
            self.assertEqual(report["mode"], "full_recordings" if full else "interior_windows")
        with (self.root / "report.pitches.csv").open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            self.assertTrue({"f4", "f5", "f12345", "in_macro_f12345"}.issubset(reader.fieldnames))
            self.assertEqual(len(list(reader)), 88)
        saved = torch.load(args.calibrate_output, weights_only=True)
        self.assertEqual(saved["format_version"], 20)
        self.assertEqual(saved["event_policy"], policy)
        self.assertEqual(saved["note_duration"], "sustain_extended")
        self.assertEqual(load_model(args.calibrate_output, torch.device("cpu")).model_version, "12.5")

if __name__ == "__main__":
    unittest.main()
