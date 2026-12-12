"""V12.9 training, event-policy, checkpoint and desktop integration."""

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
from piano_ml.model import (LongSTFTDirectCNNHeadSustainPianoNet, DirectLinearHeadFANSustainPianoNet,
                            DirectCNNHeadSustainPianoNet, DirectCNNHead10msSustainPianoNet, V127_ARCHITECTURE, V128_ARCHITECTURE,
                            V126_ARCHITECTURE, V129_ARCHITECTURE, build_model)
from piano_ml.policies import default_event_policy
from piano_ml.training import LOSS_COMPONENTS, train, training_loss_components
from tests import test_v123_pipeline as v123


class V129PipelineTest(unittest.TestCase):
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

    @staticmethod
    def compatible_model(**options):
        # Shared sustain/overlap fixtures pass options used only by older FAN models.
        options.pop("event_width", None)
        options.pop("event_fan_layers", None)
        return LongSTFTDirectCNNHeadSustainPianoNet(**options)

    def options(self, output, **changes):
        return v123.V123PipelineTest.options(
            self, output, **{"architecture": V129_ARCHITECTURE, "event_width": None, "event_fan_layers": None, **changes})

    def test_explicit_v129_defaults_policy_metrics_and_exact_resume(self):
        previous = Path.cwd()
        console = io.StringIO()
        try:
            os.chdir(self.root)
            args = self.options(None, architecture=V129_ARCHITECTURE, feature_width=None,
                                hidden_size=None, gru_layers=None, lr=None,
                                event_width=None, event_fan_layers=None,
                                batch_size=6, accumulation_steps=2)
            args.output = None
            with patch("piano_ml.training.MaestroWindows", wraps=MaestroWindows) as datasets, redirect_stdout(console):
                train(args)
        finally:
            os.chdir(previous)
        best = self.root / "checkpoints/piano-v12.9.pt"
        latest = self.root / "checkpoints/piano-v12.9.last.pt"
        self.assertTrue(best.is_file())
        saved = torch.load(latest, weights_only=True)
        self.assertEqual((saved["format_version"], saved["model_version"]), (24, "12.9"))
        expected = dict(architecture=V129_ARCHITECTURE, feature_width=680, hidden_size=340, gru_layers=2,
                        long_fft=8192, residual_blocks=1, hop_length=320, release_frames=3)
        for key, value in expected.items():
            self.assertEqual(saved["model_config"][key], value, key)
        self.assertEqual(saved["model"]["frame_head.weight"].shape, (88, 680))
        self.assertEqual(saved["model"]["velocity_head.weight"].shape, (88, 680))
        for head in ("onset_head", "offset_head"):
            self.assertEqual(saved["model"][f"{head}.weight"].shape, (88, 1360))
        for head in ("pedal_head", "pedal_onset_head", "pedal_offset_head"):
            self.assertEqual(saved["model"][f"{head}.weight"].shape, (1, 1360))
        self.assertFalse(any(name.startswith(("frame_cnn.", "onset_cnn.", "offset_cnn.", "pedal_cnn.", "event_fan.", "event_skip."))
                             for name in saved["model"]))
        self.assertNotIn("short_fft", saved["model_config"])
        self.assertFalse(any(name.startswith(("short_stft.", "short_encoder.")) for name in saved["model"]))
        self.assertEqual(saved["model"]["fusion.0.weight"].shape, (680, 680))
        self.assertNotIn("event_width", saved["model_config"])
        self.assertNotIn("event_fan_layers", saved["model_config"])
        self.assertNotIn("fan_window", saved["model_config"])
        self.assertNotIn("pedal_hidden_size", saved["model_config"])
        self.assertEqual(saved["note_duration"], "sustain_extended")
        self.assertEqual(saved["avgf_betas"], [1, 2, 3, 4, 5])
        policy = default_event_policy(V129_ARCHITECTURE)
        config = saved["training_config"]
        self.assertEqual(saved["event_policy"], policy)
        self.assertEqual((saved["sample_rate"], saved["hop_length"]), (16000, 320))
        self.assertEqual(config["event_policy"], policy)
        self.assertEqual((config["sample_rate"], config["hop_length"]), (16000, 320))
        self.assertEqual(config["threshold_objective"], "pitch_f12345")
        self.assertEqual(config["note_duration"], "sustain_extended")
        self.assertTrue(config["pedal_events"])
        self.assertFalse(config["early_stopping"])
        self.assertEqual(config["lr_patience"], 15)
        self.assertEqual((config["batch_size"], config["accumulation_steps"], config["effective_batch_size"]), (6, 2, 12))
        self.assertEqual([group["lr"] for group in saved["optimizer"]["param_groups"]], [.0003, .003])
        self.assertEqual((saved["selection_metric"], saved["selection_mode"]), ("avgf_loss", "min"))
        self.assertEqual(saved["validation"]["avgf_betas"], [1, 2, 3, 4, 5])
        self.assertEqual((saved["validation"]["sample_rate"], saved["validation"]["hop_length"]),
                         (16000, 320))
        self.assertEqual(saved["optimizer_steps_total"], 1)
        for call in datasets.call_args_list:
            for key, value in dict(note_duration="sustain_extended", pedal_events=True,
                                   event_target_mode="triangular", event_target_half_width=.04, hop_length=320).items():
                self.assertEqual(call.kwargs[key], value)
        record = self.records(best)[0]
        self.assertEqual(set(record["train_loss_components"]), set(LOSS_COMPONENTS))
        self.assertAlmostEqual(sum(record["train_loss_components"].values()), record["train_loss"], places=6)
        self.assertEqual(record["train_loss_components"], saved["training_metrics"]["loss_components"])
        self.assertEqual(record["train_frame_bce"], saved["training_metrics"]["frame_bce"])
        self.assertEqual(record["event_policy"], policy)
        self.assertEqual((record["sample_rate"], record["hop_length"]), (16000, 320))
        self.assertEqual(record["optimizer_steps"], 1)
        self.assertIn("Training V12.9", console.getvalue())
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
                               batch_size=6, accumulation_steps=None))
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
        self.assertEqual(result["model_version"], "12.9")
        self.assertEqual(result["note_duration"], "sustain_extended")
        self.assertEqual(result["avgf_betas"], [1, 2, 3, 4, 5])
        self.assertEqual(result["inference_config"]["overlap_blend"], "equal")
        self.assertEqual(result["inference_config"]["hop_length"], 320)
        self.assertEqual(result["event_policy"], policy)
        self.assertEqual(result["event_decoder"]["profile"], "triangular_peaks_v1")

    def test_cli_initialization_and_v126_resume_remain_separate(self):
        with patch("sys.argv", ["piano_ml", "train", "--architecture", V129_ARCHITECTURE,
                                "--residual-blocks", "2", "--short-fft", "1024", "--long-fft", "4096",
                                "--batch-size", "6", "--accumulation-steps", "2"]), \
                patch("piano_ml.__main__.train") as run:
            main()
        args = run.call_args.args[0]
        self.assertIsNone(args.event_width)
        self.assertIsNone(args.event_fan_layers)
        self.assertEqual((args.residual_blocks, args.short_fft, args.long_fft, args.batch_size,
                          args.accumulation_steps), (2, 1024, 4096, 6, 2))
        for changes, message in (({"short_fft": 2048}, "V12.9.*short-fft"),
                                 ({"fan_window": 8192}, "V12.9.*fan-window"),
                                 ({"event_width": 16}, "V12.9.*event-width"),
                                 ({"event_fan_layers": 1}, "V12.9.*event-fan-layers"),
                                 ({"hidden_size": 0}, "GRU"), ({"gru_layers": 0}, "GRU"),
                                 ({"accumulation_steps": 0}, "accumulation")):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, message):
                train(self.options(self.root / "invalid.pt", **changes))
        source = self.root / "source.pt"
        old = DirectLinearHeadFANSustainPianoNet(feature_width=16, hidden_size=8, gru_layers=1,
                                                event_width=16, event_fan_layers=1)
        torch.save({"model": old.state_dict(), "model_config": old.config}, source)
        with self.assertRaisesRegex(ValueError, "V12.9"):
            train(self.options(self.root / "invalid.pt", init_from=str(source)))
        fresh = LongSTFTDirectCNNHeadSustainPianoNet(feature_width=24, hidden_size=8, gru_layers=1)
        torch.save({"model": fresh.state_dict(), "model_config": fresh.config}, source)
        with self.assertRaisesRegex(ValueError, "V12.9"):
            train(self.options(self.root / "invalid-dimensions.pt", init_from=str(source),
                               feature_width=32))
        with redirect_stdout(io.StringIO()):
            train(self.options(self.root / "initialized.pt", init_from=str(source), hidden_size=None,
                               feature_width=None, gru_layers=None))
            train(self.options(self.root / "old-v126.pt", architecture=V126_ARCHITECTURE,
                               event_width=16, event_fan_layers=1))
            train(self.options(self.root / "old-v126.pt", architecture="auto",
                               resume=str(self.root / "old-v126.last.pt"), lr=None, hidden_size=None,
                               feature_width=None, gru_layers=None, event_width=None, event_fan_layers=None))
        self.assertEqual(torch.load(self.root / "initialized.last.pt", weights_only=True)["model_config"], fresh.config)
        legacy = torch.load(self.root / "old-v126.last.pt", weights_only=True)
        self.assertEqual((legacy["model_version"], legacy["model_config"]["architecture"], legacy["epoch"]),
                         ("12.6", V126_ARCHITECTURE, 2))
        self.assertEqual(legacy["model_config"]["event_width"], 16)
        self.assertEqual(legacy["model_config"]["event_fan_layers"], 1)

    def test_fan_options_rejected_on_resume_and_cli_keeps_older_options(self):
        output = self.root / "no-fan.pt"
        with redirect_stdout(io.StringIO()):
            train(self.options(output))
        latest = self.root / "no-fan.last.pt"
        for name, value in (("short_fft", 2048), ("event_width", 16), ("event_fan_layers", 1), ("fan_window", 8192)):
            with self.subTest(option=name), self.assertRaisesRegex(ValueError, "V12.9.*" + name.replace("_", "-")):
                train(self.options(output, architecture="auto", resume=str(latest), **{name: value}))
        with patch("sys.argv", ["piano_ml", "train", "--architecture", V126_ARCHITECTURE,
                                "--event-width", "32", "--event-fan-layers", "1"]), \
                patch("piano_ml.__main__.train") as run:
            main()
        self.assertEqual((run.call_args.args[0].event_width, run.call_args.args[0].event_fan_layers), (32, 1))

    def test_batch_six_accumulation_two_partial_group_and_resume(self):
        output = self.root / "six-by-two.pt"
        with redirect_stdout(io.StringIO()):
            train(self.options(output, batch_size=6, accumulation_steps=2, windows_per_file=7))
        latest = self.root / "six-by-two.last.pt"
        saved = torch.load(latest, weights_only=True)
        metrics = saved["training_metrics"]
        # Two recordings yield fourteen windows: batches 6/6/2, updates of twelve/two.
        self.assertEqual((metrics["samples"], metrics["microbatches"], metrics["optimizer_steps"]),
                         (14, 3, 2))
        self.assertEqual(saved["optimizer_steps_total"], 2)
        self.assertEqual(saved["training_config"]["effective_batch_size"], 12)
        self.assertAlmostEqual(sum(metrics["loss_components"].values()), metrics["total_loss"], places=6)
        with redirect_stdout(io.StringIO()):
            train(self.options(output, architecture="auto", resume=str(latest), batch_size=6,
                               accumulation_steps=None, windows_per_file=7, feature_width=None,
                               hidden_size=None, gru_layers=None, event_width=None,
                               event_fan_layers=None, lr=None))
        resumed = torch.load(latest, weights_only=True)
        self.assertEqual(resumed["epoch"], 2)
        self.assertEqual(resumed["optimizer_steps_total"], 4)
        self.assertEqual(resumed["training_config"]["accumulation_steps"], 2)
        self.assertEqual(resumed["training_config"]["effective_batch_size"], 12)

    def test_sustain_targets_and_all_pedal_heads_contribute(self):
        with patch.object(v123, "LargeSeparateFANSustainPianoNet", self.compatible_model):
            v123.V123PipelineTest.test_sustain_targets_and_all_pedal_heads_contribute(self)

    def test_all_overlap_methods_keep_20ms_seven_heads_and_cancellation(self):
        with patch.object(v123, "LargeSeparateFANSustainPianoNet", self.compatible_model):
            v123.V123PipelineTest.test_all_overlap_methods_preserve_seven_heads_zero_overlap_and_cancellation(self)

    def test_window_full_evaluation_csv_and_calibrated_checkpoint(self):
        model = LongSTFTDirectCNNHeadSustainPianoNet(feature_width=16, hidden_size=8, gru_layers=1)
        source = self.root / "source.pt"
        policy = default_event_policy(V129_ARCHITECTURE)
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
            self.assertEqual(report["model_version"], "12.9")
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
        self.assertEqual(saved["format_version"], 24)
        self.assertEqual(saved["event_policy"], policy)
        self.assertEqual(saved["note_duration"], "sustain_extended")
        self.assertEqual(load_model(args.calibrate_output, torch.device("cpu")).model_version, "12.9")

    def test_v127_v128_initialization_is_rejected_and_legacy_signature_is_unchanged(self):
        source = self.root / "v127.pt"
        model = DirectCNNHeadSustainPianoNet(feature_width=16, hidden_size=8, gru_layers=1)
        torch.save({"model_config": model.config, "model": model.state_dict()}, source)
        with self.assertRaisesRegex(ValueError, "V12.9.*version-isolated"):
            train(self.options(self.root / "invalid.pt", init_from=str(source)))
        model_10ms = DirectCNNHead10msSustainPianoNet(feature_width=16, hidden_size=8, gru_layers=1)
        torch.save({"model_config": model_10ms.config, "model": model_10ms.state_dict()}, source)
        with self.assertRaisesRegex(ValueError, "V12.9.*version-isolated"):
            train(self.options(self.root / "invalid-10ms.pt", init_from=str(source)))
        output = self.root / "legacy.pt"
        with redirect_stdout(io.StringIO()):
            train(self.options(output, architecture=V127_ARCHITECTURE))
        saved = torch.load(self.root / "legacy.last.pt", weights_only=True)
        settings = {"files": ["validation.wav"], "seconds": 1., "windows": 1,
                    "metric": "avgf_loss", "threshold_grid": "learned_global", "minimum": .04,
                    "release_frames": 3, "calibration_values": [],
                    "avgf": {"temperature": .1, "regularization": .05,
                             "prior": saved["model"]["threshold_module.prior"].tolist(),
                             "aggregation": "all_validation_frames", "pitch_weights": "equal"},
                    "note_duration": "sustain_extended", "pedal_events": True,
                    "avgf_betas": [1, 2, 3, 4, 5],
                    "event_policy": default_event_policy(V127_ARCHITECTURE)}
        signature = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
        self.assertEqual(saved["validation_signature"], signature)
        self.assertEqual(saved["hop_length"], 320)
        self.assertNotIn("hop_length", saved["model_config"])
        self.assertNotIn("hop_length", self.records(output)[0])
        with self.assertRaisesRegex(ValueError, "V12.7.*version-isolated"):
            new = LongSTFTDirectCNNHeadSustainPianoNet(feature_width=16, hidden_size=8, gru_layers=1)
            torch.save({"model_config": new.config, "model": new.state_dict()}, source)
            train(self.options(self.root / "reverse-invalid.pt", architecture=V127_ARCHITECTURE,
                               init_from=str(source)))



if __name__ == "__main__":
    unittest.main()
