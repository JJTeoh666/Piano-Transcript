"""V15 fresh training, saved precision, resume, and initialization compatibility."""

import unittest
from unittest.mock import patch

import torch

from piano_ml.__main__ import main
from piano_ml.inference import inference_chunk_seconds, load_model
from piano_ml.model import V15_ARCHITECTURE, V153_ARCHITECTURE, V146_ARCHITECTURE
from piano_ml.training import resolve_amp
from tests import test_v142_pipeline as fixtures


class V15TrainingTest(unittest.TestCase):
    setUp = fixtures.V142PipelineTest.setUp
    tearDown = fixtures.V142PipelineTest.tearDown
    run_training = fixtures.V142PipelineTest.run_training

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def options(self, output, **changes):
        defaults = dict(architecture="auto", freq_bins=32, cnn2d_channels=[8, 8, 16, 16],
                        seconds=.16, lr_horizon=10, rnn_backend="native")
        return fixtures.V142PipelineTest.options(self, output, **{**defaults, **changes})

    def test_cli_resolves_architecture_and_saved_dimension_options(self):
        class CapturedConfig(Exception):
            pass

        cli = ["piano_ml", "train", "--device", "cpu"]
        for extra, bins, channels in (([], 256, (32, 48, 64, 96)),
                                      (["--architecture", V15_ARCHITECTURE, "--freq-bins", "64",
                                        "--cnn2d-channels", "8", "16", "16", "24", "--amp", "none"],
                                       64, (8, 16, 16, 24))):
            with self.subTest(extra=extra), patch("sys.argv", cli + extra), patch(
                    "piano_ml.training.build_model", side_effect=CapturedConfig) as construct:
                with self.assertRaises(CapturedConfig):
                    main()
                config = construct.call_args.args[0]
                self.assertEqual((config["architecture"], config["freq_bins"], config["cnn2d_channels"]),
                                 (V15_ARCHITECTURE, bins, channels))
                self.assertEqual((config["feature_width"], config["hidden_size"], config["gru_layers"]),
                                 (512, 224, 2))
                self.assertNotIn("cnn_hidden_width", config)
                self.assertNotIn("residual_blocks", config)

    def test_model_round_trip_and_precision_guards(self):
        out = self.root / "v15.pt"
        saved = self.run_training(out, batch_size=None)
        config = saved["training_config"]
        self.assertEqual((saved["format_version"], saved["model_version"]), (42, "15"))
        self.assertEqual((config["amp"], config["batch_size"], config["accumulation_steps"]), ("none", 16, 1))
        self.assertEqual((config["lr_schedule"], config["selection_metric"], config["weight_decay"]), ("cosine", "note_f_avg", .001))
        self.assertEqual(config["orthogonal_regularization"]["weight"], .002)
        self.assertEqual(config["fixed_thresholds"], [.5, .5, .5])
        self.assertEqual(load_model(out, torch.device("cpu")).config, saved["model_config"])
        latest = str(self.root / "v15.last.pt")
        resumed = self.run_training(out, resume=latest, freq_bins=None, cnn2d_channels=None, batch_size=None)
        self.assertEqual(resumed["model_config"], saved["model_config"])
        self.assertEqual(resumed["epoch"], 2)
        self.assertEqual(resumed["training_config"]["batch_size"], 16)
        for changes in ({"cnn2d_channels": (8, 8, 16, 24)}, {"freq_bins": 16}, {"amp": "bf16"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.run_training(out, resume=latest, **changes)
        initialized = self.run_training(self.root / "copied.pt", init_from=str(out))
        self.assertEqual(initialized["training_config"]["initialization"]["mode"], "compatible_checkpoint")
        with self.assertRaisesRegex(ValueError, "version-isolated"):
            self.run_training(self.root / "legacy.pt", architecture=V146_ARCHITECTURE, init_from=str(out))

    def test_v153_starts_fresh_and_resumes_with_six_second_windows(self):
        out = self.root / "v15.3.pt"
        saved = self.run_training(out, model_version="15.3", seconds=None, cnn2d_channels=None, lr_horizon=100)
        self.assertEqual((saved["epoch"], saved["format_version"], saved["model_version"]), (1, 44, "15.3"))
        self.assertEqual(saved["model_config"]["architecture"], V153_ARCHITECTURE)
        self.assertEqual(tuple(saved["model_config"]["cnn2d_channels"]), (32, 48, 64, 96))
        self.assertEqual((saved["model_config"]["short_fft"], saved["model_config"]["long_fft"]), (2048, 4096))
        self.assertEqual(saved["event_policy"]["pedal_event_target_mode"], "triangular")
        self.assertEqual((saved["training_config"]["positive_weight"], saved["training_config"]["event_weight"]), (2.0, 4.0))
        self.assertEqual(saved["training_config"]["initialization"]["mode"], "random")
        self.assertEqual((saved["training_config"]["seconds"], saved["training_config"]["lr_horizon"]), (6, 100))
        self.assertEqual(inference_chunk_seconds(load_model(out, torch.device("cpu"))), 6)
        latest = str(out.with_suffix(".last.pt"))
        resumed = self.run_training(out, resume=latest, seconds=None, cnn2d_channels=None, lr_horizon=None)
        self.assertEqual((resumed["epoch"], resumed["model_version"]), (2, "15.3"))
        self.assertEqual(resumed["training_config"]["seconds"], 6)
        self.assertEqual((resumed["training_config"]["positive_weight"], resumed["training_config"]["event_weight"]), (2.0, 4.0))

    def test_precision_resolution_and_bf16_training(self):
        self.assertEqual(resolve_amp("auto", torch.device("cpu"), V15_ARCHITECTURE), "none")
        with patch("torch.cuda.device"), patch("torch.cuda.is_bf16_supported", return_value=True):
            self.assertEqual(resolve_amp("auto", torch.device("cuda"), V15_ARCHITECTURE), "bf16")
            self.assertEqual(resolve_amp("auto", torch.device("cuda"), V146_ARCHITECTURE), "none")
        with patch("torch.cuda.device"), patch("torch.cuda.is_bf16_supported", return_value=False):
            self.assertEqual(resolve_amp("auto", torch.device("cuda"), V15_ARCHITECTURE), "fp16")
        with self.assertRaisesRegex(ValueError, "CUDA"):
            resolve_amp("auto", torch.device("cpu"), V15_ARCHITECTURE, saved_mode="fp16")
        saved = self.run_training(self.root / "bf16.pt", amp="bf16", batch_size=1, accumulation_steps=2)
        self.assertEqual(saved["training_config"]["amp"], "bf16")
        self.assertEqual(saved["training_metrics"]["optimizer_steps"], 1)
        self.assertTrue(torch.isfinite(torch.tensor(saved["training_metrics"]["total_loss"])))

    @unittest.skipUnless(torch.cuda.is_available(), "FP16 gradient scaling requires CUDA")
    def test_fp16_scaler_checkpoint_resume(self):
        out = self.root / "scaled.pt"
        options = dict(device="cuda", batch_size=1, accumulation_steps=2)
        saved = self.run_training(out, amp="fp16", **options)
        self.assertEqual(saved["training_config"]["amp"], "fp16")
        self.assertGreater(saved["scaler"]["scale"], 0)
        with patch.object(torch.amp.GradScaler, "load_state_dict", autospec=True,
                          side_effect=torch.amp.GradScaler.load_state_dict) as restore:
            resumed = self.run_training(out, amp="auto", resume=str(self.root / "scaled.last.pt"), **options)
        restore.assert_called_once()
        self.assertEqual(restore.call_args.args[1], saved["scaler"])
        self.assertEqual((resumed["epoch"], resumed["training_config"]["amp"]), (2, "fp16"))


class V15PreflightTest(unittest.TestCase):
    def test_oom_fallback_and_experimental_eight_second_capacity(self):
        import json
        from types import SimpleNamespace
        from diagnostics import v15_gpu_smoke

        def fake_run(cmd, **_kwargs):
            sec, bs = int(cmd[-4]), int(cmd[-3])
            if sec == 4 and bs in (16, 8):
                payload = dict(seconds=sec, frames=201, batch_size=bs, accumulation_steps=16 // bs,
                               precision="bf16", step_seconds=[], status="cuda_oom",
                               peak_allocated_mib=5300.0, peak_reserved_mib=5440.0)
            elif sec == 4 and bs == 4:
                payload = dict(seconds=sec, frames=201, batch_size=4, accumulation_steps=4,
                               precision="bf16", step_seconds=[1.25, 1.21], status="passed",
                               peak_allocated_mib=3980.0, peak_reserved_mib=4120.0)
            else:
                payload = dict(seconds=sec, frames=401, batch_size=bs, accumulation_steps=16 // bs,
                               precision="bf16", step_seconds=[], status="cuda_oom",
                               peak_allocated_mib=5100.0, peak_reserved_mib=5440.0)
            return SimpleNamespace(stdout=json.dumps(payload) + "\n")

        obs = dict(device="Test GPU", utilization_percent=1, memory_used_mib=256, total_memory_mib=6144)
        with patch("diagnostics.v15_gpu_smoke.gpu_observation", return_value=obs), \
             patch("torch.cuda.is_available", return_value=True), \
             patch("diagnostics.v15_gpu_smoke.subprocess.run", side_effect=fake_run):
            report = v15_gpu_smoke.run_preflight("auto")
        self.assertEqual(report["status"], "passed")
        self.assertEqual([t["batch_size"] for t in report["windows"][0]["trials"]], [16, 8, 4])
        self.assertEqual(report["windows"][0]["selected"]["physical_batch_size"], 4)
        self.assertEqual(report["windows"][1]["status"], "cuda_oom")
        self.assertTrue(report["windows"][1]["experimental"])
        self.assertEqual(len(report["successful_configurations"]), 1)

