"""V15.2 readout routing, checkpoint integration, and synthetic preflight selection."""

from argparse import Namespace
from contextlib import ExitStack, redirect_stdout
import io
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from diagnostics import v15_gpu_smoke
from piano_ml.architecture_catalog import ARCHITECTURES
from piano_ml.architecture_inspect import inspect_architecture
from piano_ml.evaluation import evaluate
from piano_ml.inference import load_model, transcribe_audio
from piano_ml.model import V15_ARCHITECTURE, V152_ARCHITECTURE, build_model
from piano_ml.policies import default_event_policy
from tests import test_v142_model, test_v15_training


class V152ModelTest(unittest.TestCase):
    head_paths = {"frame": "frame", "velocity": "frame", "onset": "onset", "offset": "offset",
                  "pedal": "pedal", "pedal_onset": "pedal", "pedal_offset": "pedal"}
    paths = test_v142_model.V142ModelTest.paths
    assert_gradients = test_v142_model.V142ModelTest.assert_gradients

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    @staticmethod
    def small():
        return build_model(dict(architecture=V152_ARCHITECTURE, freq_bins=32, cnn2d_channels=[8, 8, 16, 24],
            feature_width=16, hidden_size=8, gru_layers=1, frame_refine_hidden=8, dropout=0.,
            rnn_backend="native")).eval()

    def test_readouts_and_corrections_use_exact_recurrent_states(self):
        model = self.small()
        for head in (model.offset_refine_head, model.frame_refine_head):
            self.assertEqual(torch.count_nonzero(head.weight).item(), 0)
            self.assertEqual(torch.count_nonzero(head.bias).item(), 0)
            with torch.no_grad():
                head.weight.normal_(std=.02)
        self.assertFalse(any(isinstance(module, nn.Conv1d) for module in model.modules()))

        inputs, outputs = {}, {}
        with ExitStack() as hooks:
            names = [path + "_temporal" for path in self.paths]
            names += [head + "_head" for head in self.head_paths]
            names += ["offset_refine_head", "frame_refine_temporal", "frame_refine_head"]
            for name in names:
                def capture(_module, args, output, key=name):
                    inputs[key] = args[0]
                    outputs[key] = output[0] if isinstance(output, tuple) else output

                hooks.enter_context(getattr(model, name).register_forward_hook(capture))
            result = model(torch.randn(1, 3201) * .05)

        for head, path in self.head_paths.items():
            self.assertIsInstance(getattr(model, head + "_head"), nn.Linear)
            self.assertIs(inputs[head + "_head"], outputs[path + "_temporal"])
        self.assertIs(inputs["frame_refine_head"], outputs["frame_refine_temporal"])
        pedal = torch.cat([outputs[name + "_head"].sigmoid().detach()
                           for name in ("pedal", "pedal_onset", "pedal_offset")], dim=-1)
        frame = outputs["frame_head"].sigmoid()
        onset = outputs["onset_head"].sigmoid().detach()
        offset_input = torch.cat((outputs["offset_temporal"], frame.detach(), onset, pedal), dim=-1)
        frame_input = torch.cat((frame, onset, result["offset"].sigmoid().detach(), pedal), dim=-1)
        torch.testing.assert_close(inputs["offset_refine_head"], offset_input, rtol=0, atol=0)
        torch.testing.assert_close(inputs["frame_refine_temporal"], frame_input, rtol=0, atol=0)
        for head in ("offset", "frame"):
            torch.testing.assert_close(result[head], outputs[head + "_head"] + outputs[head + "_refine_head"],
                                       rtol=0, atol=0)

    def test_detached_cross_task_cues(self):
        model = self.small()
        with torch.no_grad():
            model.offset_refine_head.weight.normal_(std=.02)
            model.frame_refine_head.weight.normal_(std=.02)
        wave = torch.randn(1, 3201) * .05
        for head, active in self.head_paths.items():
            with self.subTest(head=head):
                model.zero_grad(set_to_none=True)
                model(wave)[head].square().mean().backward()
                for path in self.paths:
                    for suffix in ("_residual", "_temporal"):
                        self.assert_gradients(getattr(model, path + suffix), path == active)
                self.assert_gradients(model.offset_refine_head, head == "offset")
                self.assert_gradients(model.frame_refine_temporal, head == "frame")
                self.assert_gradients(model.frame_refine_head, head == "frame")

    def test_default_architecture_shapes_and_parameter_budget(self):
        self.assertEqual(ARCHITECTURES["15.2"], V152_ARCHITECTURE)
        detail = inspect_architecture({"kind": "defaults", "model_config": {"architecture": V152_ARCHITECTURE}})
        graph = {node["id"]: node for node in detail["graph"]}
        self.assertEqual((detail["version"], detail["format_version"], detail["interval_ms"]), ("15.2", 43, 20))
        self.assertEqual((detail["total_parameters"], detail["configured_trainable_parameters"]), (14_268_894, 14_268_891))
        self.assertEqual(detail["config"]["cnn2d_channels"], [32, 64, 96, 128])
        for stage, channels in enumerate(detail["config"]["cnn2d_channels"]):
            self.assertEqual(graph[f"frame_residual.stages.{stage}"]["shape"], [1, channels, 128 >> stage, 201])
        self.assertIn("2048 → 512", graph["frame_residual.projection"]["label"])
        for head, path in self.head_paths.items():
            self.assertEqual(detail["output_shapes"][head], [1, 201, 1 if path == "pedal" else 88])
            self.assertEqual(graph[head + "_head"]["parents"], [path + "_temporal"])
        self.assertEqual(graph["offset_refine_input"]["shape"], [1, 201, 627])
        self.assertEqual(graph["offset_refine_head"]["parents"], ["offset_refine_input"])
        self.assertIn("627 → 88", graph["offset_refine_head"]["operation"])
        self.assertEqual(graph["frame_refine_head"]["parents"], ["frame_refine_temporal"])
        self.assertIn("256 → 88", graph["frame_refine_head"]["operation"])
        self.assertNotIn("offset_refine_cnn", graph)


class V152CheckpointTest(unittest.TestCase):
    setUp = test_v15_training.V15TrainingTest.setUp
    tearDown = test_v15_training.V15TrainingTest.tearDown
    run_training = test_v15_training.V15TrainingTest.run_training

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def options(self, output, **changes):
        return test_v15_training.V15TrainingTest.options(self, output, **{
            "architecture": V152_ARCHITECTURE, "head_width": None, "offset_refine_width": None,
            "batch_size": 2, "accumulation_steps": 2, **changes})

    def test_synthetic_save_load_resume_and_version_isolation(self):
        out = self.root / "linear.pt"
        saved = self.run_training(out)
        self.assertEqual((saved["model_version"], saved["format_version"]), ("15.2", 43))
        self.assertEqual(saved["event_policy"], default_event_policy(V15_ARCHITECTURE))
        config = saved["training_config"]
        self.assertEqual(config["selection_metric"], "note_f_avg")
        self.assertEqual(config["training_profile"], "v13.8.1")
        self.assertEqual(config["lr_schedule"], "cosine")
        self.assertEqual(config["release_loss_weight"], .25)
        self.assertEqual(config["fixed_thresholds"], [.5, .5, .5])
        self.assertEqual(config["orthogonal_regularization"]["weight"], .002)
        self.assertEqual(load_model(out, torch.device("cpu")).config, saved["model_config"])
        latest = out.with_suffix(".last.pt")
        resumed = self.run_training(out, architecture="auto", resume=str(latest), batch_size=None,
                                    accumulation_steps=None, cnn2d_channels=None, freq_bins=None)
        self.assertEqual(resumed["epoch"], 2)
        self.assertEqual(resumed["model_config"], saved["model_config"])
        self.assertEqual(resumed["training_config"]["effective_batch_size"], 4)
        predicted = transcribe_audio(self.root / "validation.wav", out, device="cpu")
        self.assertEqual((predicted["model_version"], predicted["hop_length"]), ("15.2", 320))
        with redirect_stdout(io.StringIO()):
            report = evaluate(Namespace(data=str(self.root), checkpoint=str(out), split="validation",
                threshold=None, thresholds=None, selection_metric="auto", full_recordings=True,
                min_note_seconds=None, seconds=1, max_files=1, windows_per_file=1, batch_size=1,
                workers=0, device="cpu", calibrate_output=None, output=None))
        self.assertEqual((report["model_version"], report["selection_metric"], report["hop_length"]),
                         ("15.2", "note_f_avg", 320))
        with self.assertRaisesRegex(ValueError, "version-isolated"):
            self.run_training(self.root / "v15.pt", architecture=V15_ARCHITECTURE, init_from=str(latest))
        with self.assertRaisesRegex(ValueError, "differs from the resumed V15.2"):
            self.run_training(out, resume=str(latest), cnn2d_channels=(8, 8, 16, 32))


class V152PreflightTest(unittest.TestCase):
    def test_effective_batch_24_and_single_window_with_oom_fallback(self):
        calls = []

        def fake_run(command, **_kwargs):
            seconds, batch_size = map(int, command[command.index("--trial") + 1:command.index("--amp")])
            self.assertEqual(command[command.index("--architecture") + 1], V152_ARCHITECTURE)
            self.assertEqual(command[command.index("--effective-batch-size") + 1], "24")
            calls.append((seconds, batch_size))
            passed = batch_size <= 8
            result = dict(status="passed" if passed else "cuda_oom", batch_size=batch_size,
                          accumulation_steps=24 // batch_size, precision="fp16", step_seconds=[1., 1.],
                          peak_allocated_mib=2200., peak_reserved_mib=2400.)
            return SimpleNamespace(stdout=json.dumps(result))

        observation = dict(device="Test GPU", utilization_percent=0, memory_used_mib=100, total_memory_mib=6144)
        with patch.object(v15_gpu_smoke, "gpu_observation", return_value=observation), \
                patch("torch.cuda.is_available", return_value=True), \
                patch.object(v15_gpu_smoke.subprocess, "run", side_effect=fake_run):
            report = v15_gpu_smoke.run_preflight("fp16", V152_ARCHITECTURE, effective_batch_size=24, seconds=4)

        self.assertEqual(calls, [(4, 24), (4, 12), (4, 8)])
        self.assertEqual((report["model_version"], report["status"], report["effective_batch_size"]), ("15.2", "passed", 24))
        selected = report["windows"][0]["selected"]
        self.assertEqual((selected["seconds"], selected["physical_batch_size"], selected["accumulation_steps"]), (4, 8, 3))
