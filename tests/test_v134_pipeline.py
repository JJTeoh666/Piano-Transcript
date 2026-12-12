"""V13.4 training, event-policy, checkpoint and desktop integration."""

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
from piano_ml.model import (FourGRUNoBypassSustainPianoNet, DirectLinearHeadFANSustainPianoNet,
                            LongSTFTDirectCNNHeadSustainPianoNet, V129_ARCHITECTURE,
                            DirectCNNHeadSustainPianoNet, DirectCNNHead10msSustainPianoNet, V127_ARCHITECTURE, V128_ARCHITECTURE,
                            V126_ARCHITECTURE, V134_ARCHITECTURE, build_model)
from piano_ml.policies import default_event_policy
from piano_ml.training import LOSS_COMPONENTS, train, training_loss_components
from tests import test_v123_pipeline as v123
from tests import test_fixed_threshold_training as fixed
from tests import test_threshold_evaluation as tuning


class V134PipelineTest(unittest.TestCase):
    setUp = v123.V123PipelineTest.setUp
    tearDown = v123.V123PipelineTest.tearDown
    records = v123.V123PipelineTest.records
    score_sequence = v123.V123PipelineTest.score_sequence
    test_min_avgf_selection_fifteen_bad_epochs_and_no_early_stopping = (
        v123.V123PipelineTest.test_min_avgf_selection_fifteen_bad_epochs_and_no_early_stopping)
    test_accumulation_counts_partial_group_and_resume = (
        v123.V123PipelineTest.test_accumulation_counts_partial_group_and_resume)

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    @staticmethod
    def compatible_model(**options):
        # Shared sustain/overlap fixtures pass options used only by older FAN models.
        options.pop("event_width", None)
        options.pop("event_fan_layers", None)
        options.setdefault("head_width", 16)
        return FourGRUNoBypassSustainPianoNet(**options)

    def options(self, output, **changes):
        options = {"architecture": V134_ARCHITECTURE, "event_width": None,
                   "event_fan_layers": None, "head_width": 16, **changes}
        architecture = options["architecture"]
        if architecture == "auto" and options.get("resume"):
            architecture = torch.load(options["resume"], weights_only=True).get("model_config", {}).get("architecture")
        if architecture not in (V134_ARCHITECTURE, "auto"):
            options["head_width"] = None
        return v123.V123PipelineTest.options(self, output, **options)

    def test_fresh_auto_defaults_policy_metrics_and_exact_resume(self):
        previous = Path.cwd()
        console = io.StringIO()
        try:
            os.chdir(self.root)
            args = self.options(None, architecture="auto", feature_width=None,
                                hidden_size=None, gru_layers=None, lr=None,
                                event_width=None, event_fan_layers=None,
                                batch_size=12, accumulation_steps=1, head_width=None)
            args.output = None
            with patch("piano_ml.training.DEFAULT_ARCHITECTURE", V134_ARCHITECTURE), patch("piano_ml.training.MaestroWindows", wraps=MaestroWindows) as datasets, redirect_stdout(console):
                train(args)
        finally:
            os.chdir(previous)
        best = self.root / "checkpoints/piano-v13.4.pt"
        latest = self.root / "checkpoints/piano-v13.4.last.pt"
        self.assertTrue(best.is_file())
        saved = torch.load(latest, weights_only=True)
        self.assertEqual((saved["format_version"], saved["model_version"]), (29, "13.4"))
        expected = dict(architecture=V134_ARCHITECTURE, feature_width=512, hidden_size=192, gru_layers=2,
                        short_fft=2048, long_fft=8192, residual_blocks=1, head_width=288, hop_length=320, release_frames=3)
        for key, value in expected.items():
            self.assertEqual(saved["model_config"][key], value, key)
        self.assertEqual(saved["model"]["frame_head.weight"].shape, (88, 288))
        self.assertEqual(saved["model"]["velocity_head.weight"].shape, (88, 288))
        for head in ("onset_head", "offset_head"):
            self.assertEqual(saved["model"][f"{head}.weight"].shape, (88, 288))
        for head in ("pedal_head", "pedal_onset_head", "pedal_offset_head"):
            self.assertEqual(saved["model"][f"{head}.weight"].shape, (1, 288))
        self.assertFalse(any(name.startswith(("event_fan.", "event_skip."))
                             for name in saved["model"]))
        self.assertEqual(saved["model_config"]["short_fft"], 2048)
        self.assertTrue(any(name.startswith("short_encoder.") for name in saved["model"]))
        self.assertEqual(saved["model"]["fusion.0.weight"].shape, (512, 1024))
        self.assertNotIn("event_width", saved["model_config"])
        self.assertNotIn("event_fan_layers", saved["model_config"])
        self.assertNotIn("fan_window", saved["model_config"])
        self.assertNotIn("pedal_hidden_size", saved["model_config"])
        self.assertNotIn("fft_size", saved["model_config"])
        for head in ("frame", "onset", "offset", "pedal"):
            self.assertEqual(saved["model"][head + "_cnn.0.weight"].shape, (288, 384, 3))
        for head in ("frame", "pedal", "offset", "onset"):
            self.assertEqual(saved["model"][head + "_temporal.weight_ih_l0"].shape, (576, 512))
            self.assertEqual(saved["model"][head + "_norm.weight"].shape, (384,))
        self.assertFalse(any(key.startswith(("duration_temporal.", "duration_norm."))
                             for key in saved["model"]))
        self.assertEqual(saved["note_duration"], "sustain_extended")
        self.assertEqual(saved["avgf_betas"], [1, 2, 3, 4, 5])
        policy = default_event_policy(V134_ARCHITECTURE)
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
        self.assertEqual((config["batch_size"], config["accumulation_steps"], config["effective_batch_size"]), (12, 1, 12))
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
        self.assertIn("Training V13.4", console.getvalue())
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
                               batch_size=12, accumulation_steps=None, head_width=None))
        resumed = torch.load(latest, weights_only=True)
        self.assertEqual(resumed["epoch"], 2)
        self.assertEqual(resumed["model_config"], saved["model_config"])
        self.assertEqual(resumed["validation_signature"], saved["validation_signature"])
        self.assertEqual(resumed["event_policy"], policy)
        self.assertEqual(resumed["training_config"]["accumulation_steps"], 1)
        self.assertEqual(resumed["optimizer_steps_total"], 2)
        self.assertEqual(resumed["scheduler"]["last_epoch"], saved["scheduler"]["last_epoch"] + 1)
        threshold_id = resumed["optimizer"]["param_groups"][1]["params"][0]
        self.assertEqual(float(resumed["optimizer"]["state"][threshold_id]["step"]), 2)
        self.assertEqual(len(self.records(best)), 2)
        result = transcribe_audio(self.root / "test.wav", latest, device="cpu", overlap_blend="equal")
        self.assertEqual(result["model_version"], "13.4")
        self.assertEqual(result["note_duration"], "sustain_extended")
        self.assertEqual(result["avgf_betas"], [1, 2, 3, 4, 5])
        self.assertEqual(result["inference_config"]["overlap_blend"], "equal")
        self.assertEqual(result["inference_config"]["hop_length"], 320)
        self.assertEqual(result["event_policy"], policy)
        self.assertEqual(result["event_decoder"]["profile"], "triangular_peaks_v1")

    def test_cli_initialization_and_v126_resume_remain_separate(self):
        with patch("sys.argv", ["piano_ml", "train", "--architecture", V134_ARCHITECTURE,
                                "--residual-blocks", "2", "--short-fft", "1024", "--long-fft", "4096",
                                "--batch-size", "12", "--accumulation-steps", "1"]), \
                patch("piano_ml.__main__.train") as run:
            main()
        args = run.call_args.args[0]
        self.assertIsNone(args.event_width)
        self.assertIsNone(args.event_fan_layers)
        self.assertEqual((args.residual_blocks, args.short_fft, args.long_fft, args.batch_size,
                          args.accumulation_steps), (2, 1024, 4096, 12, 1))
        for changes, message in (({"fan_window": 8192}, "V13.*fan-window"),
                                 ({"event_width": 16}, "V13.*event-width"),
                                 ({"event_fan_layers": 1}, "V13.*event-fan-layers"),
                                 ({"hidden_size": 0}, "GRU"), ({"gru_layers": 0}, "GRU"),
                                 ({"accumulation_steps": 0}, "accumulation")):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, message):
                train(self.options(self.root / "invalid.pt", **changes))
        source = self.root / "source.pt"
        old = DirectLinearHeadFANSustainPianoNet(feature_width=16, hidden_size=8, gru_layers=1,
                                                event_width=16, event_fan_layers=1)
        torch.save({"model": old.state_dict(), "model_config": old.config}, source)
        with self.assertRaisesRegex(ValueError, "V13"):
            train(self.options(self.root / "invalid.pt", init_from=str(source)))
        fresh = FourGRUNoBypassSustainPianoNet(feature_width=24, hidden_size=8, gru_layers=1, head_width=16)
        torch.save({"model": fresh.state_dict(), "model_config": fresh.config}, source)
        with self.assertRaisesRegex(ValueError, "V13"):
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
        for name, value in (("event_width", 16), ("event_fan_layers", 1), ("fan_window", 8192)):
            with self.subTest(option=name), self.assertRaisesRegex(ValueError, "V13.*" + name.replace("_", "-")):
                train(self.options(output, architecture="auto", resume=str(latest), **{name: value}))
        with patch("sys.argv", ["piano_ml", "train", "--architecture", V126_ARCHITECTURE,
                                "--event-width", "32", "--event-fan-layers", "1"]), \
                patch("piano_ml.__main__.train") as run:
            main()
        self.assertEqual((run.call_args.args[0].event_width, run.call_args.args[0].event_fan_layers), (32, 1))

    def test_batch_twelve_accumulation_one_partial_batch_and_resume(self):
        output = self.root / "twelve-by-one.pt"
        with redirect_stdout(io.StringIO()):
            train(self.options(output, batch_size=12, accumulation_steps=1, windows_per_file=7))
        latest = self.root / "twelve-by-one.last.pt"
        saved = torch.load(latest, weights_only=True)
        metrics = saved["training_metrics"]
        # Two recordings yield fourteen windows: batches 12/2, each producing one update.
        self.assertEqual((metrics["samples"], metrics["microbatches"], metrics["optimizer_steps"]),
                         (14, 2, 2))
        self.assertEqual(saved["optimizer_steps_total"], 2)
        self.assertEqual(saved["training_config"]["effective_batch_size"], 12)
        self.assertAlmostEqual(sum(metrics["loss_components"].values()), metrics["total_loss"], places=6)
        with redirect_stdout(io.StringIO()):
            train(self.options(output, architecture="auto", resume=str(latest), batch_size=12,
                               accumulation_steps=None, windows_per_file=7, feature_width=None,
                               hidden_size=None, gru_layers=None, event_width=None,
                               event_fan_layers=None, lr=None))
        resumed = torch.load(latest, weights_only=True)
        self.assertEqual(resumed["epoch"], 2)
        self.assertEqual(resumed["optimizer_steps_total"], 4)
        self.assertEqual(resumed["training_config"]["accumulation_steps"], 1)
        self.assertEqual(resumed["training_config"]["effective_batch_size"], 12)

    def test_sustain_targets_and_all_pedal_heads_contribute(self):
        with patch.object(v123, "LargeSeparateFANSustainPianoNet", self.compatible_model):
            v123.V123PipelineTest.test_sustain_targets_and_all_pedal_heads_contribute(self)

    def test_all_overlap_methods_keep_20ms_seven_heads_and_cancellation(self):
        with patch.object(v123, "LargeSeparateFANSustainPianoNet", self.compatible_model):
            v123.V123PipelineTest.test_all_overlap_methods_preserve_seven_heads_zero_overlap_and_cancellation(self)

    def test_window_full_evaluation_csv_and_calibrated_checkpoint(self):
        model = FourGRUNoBypassSustainPianoNet(feature_width=16, hidden_size=8, gru_layers=1)
        source = self.root / "source.pt"
        policy = default_event_policy(V134_ARCHITECTURE)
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
            self.assertEqual(report["model_version"], "13.4")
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
        self.assertEqual(saved["format_version"], 29)
        self.assertEqual(saved["event_policy"], policy)
        self.assertEqual(saved["note_duration"], "sustain_extended")
        self.assertEqual(load_model(args.calibrate_output, torch.device("cpu")).model_version, "13.4")

    def test_v127_v128_initialization_is_rejected_and_legacy_signature_is_unchanged(self):
        source = self.root / "v127.pt"
        model = DirectCNNHeadSustainPianoNet(feature_width=16, hidden_size=8, gru_layers=1)
        torch.save({"model_config": model.config, "model": model.state_dict()}, source)
        with self.assertRaisesRegex(ValueError, "V13.*version-isolated"):
            train(self.options(self.root / "invalid.pt", init_from=str(source)))
        model_10ms = DirectCNNHead10msSustainPianoNet(feature_width=16, hidden_size=8, gru_layers=1)
        torch.save({"model_config": model_10ms.config, "model": model_10ms.state_dict()}, source)
        with self.assertRaisesRegex(ValueError, "V13.*version-isolated"):
            train(self.options(self.root / "invalid-10ms.pt", init_from=str(source)))
        single = LongSTFTDirectCNNHeadSustainPianoNet(feature_width=16, hidden_size=8, gru_layers=1)
        torch.save({"model_config": single.config, "model": single.state_dict()}, source)
        with self.assertRaisesRegex(ValueError, "V13.*version-isolated"):
            train(self.options(self.root / "invalid-long-only.pt", init_from=str(source)))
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
            new = FourGRUNoBypassSustainPianoNet(feature_width=16, hidden_size=8, gru_layers=1)
            torch.save({"model_config": new.config, "model": new.state_dict()}, source)
            train(self.options(self.root / "reverse-invalid.pt", architecture=V127_ARCHITECTURE,
                               init_from=str(source)))

    def test_head_width_cli_saved_dimensions_four_grus_and_three_residual_depths(self):
        with patch("sys.argv", ["piano_ml", "train", "--architecture", V134_ARCHITECTURE,
                                "--head-width", "32", "--gru-layers", "3", "--residual-blocks", "2"]), \
                patch("piano_ml.__main__.train") as run:
            main()
        self.assertEqual((run.call_args.args[0].head_width, run.call_args.args[0].gru_layers,
                          run.call_args.args[0].residual_blocks), (32, 3, 2))
        output = self.root / "custom-head.pt"
        with redirect_stdout(io.StringIO()):
            train(self.options(output, head_width=32, gru_layers=3, residual_blocks=2))
        latest = self.root / "custom-head.last.pt"
        saved = torch.load(latest, weights_only=True)
        model = load_model(latest, torch.device("cpu"))
        self.assertEqual(model.config["head_width"], 32)
        self.assertEqual(tuple(len(getattr(model, path + "_residual")) for path in ("frame", "duration", "onset")), (2, 2, 2))
        self.assertEqual(tuple(getattr(model, path + "_temporal").num_layers
                               for path in ("frame", "pedal", "offset", "onset")), (3, 3, 3, 3))
        for name in ("frame", "onset", "offset", "pedal"):
            self.assertEqual(model.state_dict()[name + "_cnn.0.weight"].shape, (32, 16, 3))
        with self.assertRaisesRegex(ValueError, "head-width differs"):
            train(self.options(output, resume=str(latest), architecture="auto", head_width=64))
        with redirect_stdout(io.StringIO()):
            train(self.options(output, resume=str(latest), architecture="auto", head_width=None))
        resumed = torch.load(latest, weights_only=True)
        self.assertEqual(resumed["model_config"], saved["model_config"])
        self.assertEqual(resumed["validation_signature"], saved["validation_signature"])
        self.assertEqual(resumed["epoch"], 2)

    def test_head_width_validation_initialization_and_older_option_rejection(self):
        for value in (0, 12, 17):
            with self.subTest(width=value), self.assertRaisesRegex(ValueError, "head width"):
                train(self.options(self.root / "invalid.pt", head_width=value))
        for architecture in (V127_ARCHITECTURE, V128_ARCHITECTURE, V129_ARCHITECTURE):
            args = self.options(self.root / "invalid.pt", architecture=architecture)
            args.head_width = 32
            with self.subTest(architecture=architecture), self.assertRaisesRegex(ValueError, "head-width is specific"):
                train(args)
        model = FourGRUNoBypassSustainPianoNet(feature_width=16, hidden_size=8, gru_layers=1, head_width=32)
        source = self.root / "source-head.pt"
        torch.save({"model": model.state_dict(), "model_config": model.config}, source)
        with self.assertRaisesRegex(ValueError, "V13.4 initialization requires matching"):
            train(self.options(self.root / "invalid.pt", init_from=str(source), head_width=64))
        with redirect_stdout(io.StringIO()):
            train(self.options(self.root / "initialized-head.pt", init_from=str(source),
                               head_width=None, feature_width=None, hidden_size=None, gru_layers=None))
        initialized = torch.load(self.root / "initialized-head.last.pt", weights_only=True)
        self.assertEqual(initialized["model_config"], model.config)

    def test_v13_initialization_is_rejected_in_both_directions(self):
        from piano_ml.model import V13_ARCHITECTURE, DualGRUSustainPianoNet
        for source_class, target_architecture, label in (
                (DualGRUSustainPianoNet, V134_ARCHITECTURE, "V13.4"),
                (FourGRUNoBypassSustainPianoNet, V13_ARCHITECTURE, "V13")):
            source = self.root / (label + "-cross-version.pt")
            model = source_class(feature_width=16, hidden_size=8, gru_layers=1, head_width=16)
            torch.save({"model_config": model.config, "model": model.state_dict()}, source)
            args = self.options(self.root / "cross-version-invalid.pt", architecture=target_architecture,
                                init_from=str(source))
            with self.subTest(target=target_architecture), self.assertRaisesRegex(ValueError, label + ".*version-isolated"):
                train(args)


    def test_dual_fft_overrides_are_saved_and_restored(self):
        output = self.root / "custom-ffts.pt"
        with redirect_stdout(io.StringIO()):
            train(self.options(output, short_fft=1024, long_fft=4096, head_width=24))
        latest = self.root / "custom-ffts.last.pt"
        with redirect_stdout(io.StringIO()):
            train(self.options(output, architecture="auto", resume=str(latest),
                               feature_width=None, hidden_size=None, gru_layers=None,
                               head_width=None, short_fft=None, long_fft=None))
        saved = torch.load(latest, weights_only=True)
        self.assertEqual((saved["model_version"], saved["epoch"]), ("13.4", 2))
        self.assertEqual((saved["model_config"]["short_fft"], saved["model_config"]["long_fft"]),
                         (1024, 4096))
        self.assertNotIn("fft_size", saved["model_config"])
        self.assertEqual(saved["model"]["frame_cnn.0.weight"].shape, (24, 16, 3))

    def test_v131_v132_v133_cross_initialization_and_old_resume_remain_isolated(self):
        from piano_ml.model import (TripleGRUSustainPianoNet, SingleSTFTTripleGRUSustainPianoNet,
                                    TripleGRUNoBypassSustainPianoNet,
                                    V131_ARCHITECTURE, V132_ARCHITECTURE, V133_ARCHITECTURE)
        for old_class, old_arch, version in ((TripleGRUSustainPianoNet, V131_ARCHITECTURE, "13.1"),
                                             (SingleSTFTTripleGRUSustainPianoNet, V132_ARCHITECTURE, "13.2"),
                                             (TripleGRUNoBypassSustainPianoNet, V133_ARCHITECTURE, "13.3")):
            old = old_class(feature_width=16, hidden_size=8, head_width=16, gru_layers=1)
            source = self.root / (version + "-source.pt")
            torch.save({"model": old.state_dict(), "model_config": old.config}, source)
            with self.assertRaisesRegex(ValueError, "V13.4.*version-isolated"):
                train(self.options(self.root / "bad.pt", init_from=str(source)))
            new = FourGRUNoBypassSustainPianoNet(feature_width=16, hidden_size=8, head_width=16, gru_layers=1)
            torch.save({"model": new.state_dict(), "model_config": new.config}, source)
            with self.assertRaisesRegex(ValueError, "version-isolated"):
                train(self.options(self.root / "bad-old.pt", architecture=old_arch, init_from=str(source)))
            output = self.root / ("old-v" + version + ".pt")
            latest = output.with_name(output.stem + ".last.pt")
            with redirect_stdout(io.StringIO()):
                train(self.options(output, architecture=old_arch))
                train(self.options(output, architecture="auto", resume=str(latest),
                                   feature_width=None, hidden_size=None, gru_layers=None, head_width=None))
            saved = torch.load(latest, weights_only=True)
            self.assertEqual((saved["model_version"], saved["model_config"]["architecture"], saved["epoch"]),
                             (version, old_arch, 2))
            self.assertEqual(saved["model"]["frame_cnn.0.weight"].shape[1], 16 if version == "13.3" else 32)
            if version == "13.3":
                self.assertTrue(any(key.startswith("duration_temporal.") for key in saved["model"]))
                self.assertFalse(any(key.startswith("pedal_temporal.") for key in saved["model"]))
            if version == "13.2":
                self.assertEqual(saved["model_config"]["fft_size"], 4096)
            else:
                self.assertEqual(saved["model_config"]["short_fft"], 2048)
                self.assertEqual(saved["model_config"]["long_fft"], 8192)



class V134FixedTrainingTest(unittest.TestCase):
    """The selected V13.4 workflow keeps fixed cutoffs through training and resume."""

    setUp = V134PipelineTest.setUp
    tearDown = V134PipelineTest.tearDown
    records = V134PipelineTest.records
    setUpClass = classmethod(lambda cls: torch.set_num_threads(2))
    run_training = fixed.FixedThresholdTrainingTest.run_training

    def options(self, output, **changes):
        return V134PipelineTest.options(self, output, **{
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

    def test_validation_tuning_retains_v134_and_final_test_uses_saved_cutoffs(self):
        model = FourGRUNoBypassSustainPianoNet(feature_width=16, hidden_size=8, head_width=16, gru_layers=1)
        from piano_ml.thresholds import Thresholds
        model.threshold_module.initialize(Thresholds(.5, .5, .5))
        source = self.root / "fixed-source.pt"
        torch.save({"model": model.state_dict(), "model_config": model.config,
                    "event_policy": default_event_policy(V134_ARCHITECTURE),
                    "model_version": "13.4", "format_version": 29,
                    "sample_rate": 16000, "hop_length": 320, "note_duration": "sustain_extended"}, source)
        args = tuning.ThresholdEvaluationTest.args(self, source)
        with patch.object(FourGRUNoBypassSustainPianoNet, "forward", autospec=True,
                          side_effect=lambda current, waves: tuning.ThresholdEvaluationTest.forward(self, current, waves)) as forward, \
                redirect_stdout(io.StringIO()):
            result = evaluate(args)
        self.assertEqual(forward.call_count, 1)
        self.assertEqual((result["selection_metric"], result["note_f1"]), ("note_f1", 1.))
        self.assertAlmostEqual(result["thresholds"]["offset"], .8)
        calibrated = torch.load(args.calibrate_output, weights_only=True)
        self.assertEqual((calibrated["model_version"], calibrated["format_version"]), ("13.4", 29))
        self.assertEqual(calibrated["model_config"]["architecture"], V134_ARCHITECTURE)
        self.assertEqual(load_model(args.calibrate_output, torch.device("cpu")).model_version, "13.4")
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
