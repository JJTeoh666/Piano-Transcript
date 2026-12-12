"""V15.3 reflect frontend, per-band normalization, onset-velocity coordination, and pedal triangles."""

from contextlib import ExitStack
import unittest

import numpy as np
import torch

from piano_ml.architecture_catalog import ARCHITECTURES
from piano_ml.architecture_inspect import inspect_architecture
from piano_ml.decode import decode_pedal_events
from piano_ml.event_targets import build_pedal_event_targets
from piano_ml.midi import Pedal
from piano_ml.model import (RefinedDualLogFreq2DCNNCoordinatedPianoNet, V153_ARCHITECTURE,
                            V153_MODEL_VERSION, build_model, checkpoint_format_version)
from piano_ml.policies import default_event_policy
from piano_ml.training import training_loss_components
from tests import test_v142_model


class V153ModelAndTargetsTest(unittest.TestCase):
    paths = test_v142_model.V142ModelTest.paths
    heads = test_v142_model.V142ModelTest.heads
    assert_gradients = test_v142_model.V142ModelTest.assert_gradients

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    @staticmethod
    def small(**changes):
        options = dict(freq_bins=32, cnn2d_channels=(8, 16, 16, 24), feature_width=16,
                       head_width=16, hidden_size=8, gru_layers=1, dropout=0.,
                       rnn_backend="native", onset_refine_hidden=8,
                       offset_refine_width=16, frame_refine_hidden=8)
        return RefinedDualLogFreq2DCNNCoordinatedPianoNet(**{**options, **changes})

    def test_parameter_budget_reflect_frontend_and_band_norm(self):
        model = RefinedDualLogFreq2DCNNCoordinatedPianoNet()
        count = test_v142_model.V142ModelTest.count
        self.assertEqual((model.architecture, model.model_version), (V153_ARCHITECTURE, V153_MODEL_VERSION))
        self.assertEqual(checkpoint_format_version(V153_ARCHITECTURE), 44)
        self.assertEqual((model.config["short_fft"], model.config["long_fft"]), (2048, 4096))
        self.assertEqual((model.short_stft.pad_mode, model.long_stft.pad_mode), ("reflect", "reflect"))
        for path in self.paths:
            encoder = getattr(model, path + "_residual")
            self.assertEqual(count(encoder.freq_norm), 1024)
            self.assertTrue(all(p.ndim == 1 for p in encoder.freq_norm.parameters()))
        self.assertEqual(count(model.onset_refine_temporal, model.onset_refine_norm, model.onset_refine_head), 258136)
        model.threshold_module.requires_grad_(False)
        self.assertEqual(count(model), 14_219_470)
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 14_219_467)

        model.eval()
        for samples in (1, 319, 3201, 64000):
            with torch.no_grad():
                out = model(torch.randn(1, samples) * .05)
            for head, logits in out.items():
                self.assertEqual(logits.shape, (1, samples // 320 + 1, 1 if head.startswith("pedal") else 88))
                self.assertTrue(torch.isfinite(logits).all())

    def test_onset_velocity_coordination_and_gradient_isolation(self):
        model = self.small().eval()
        for head in (model.onset_refine_head, model.offset_refine_head, model.frame_refine_head):
            self.assertEqual(torch.count_nonzero(head.weight).item(), 0)
            self.assertEqual(torch.count_nonzero(head.bias).item(), 0)
            with torch.no_grad():
                head.weight.normal_(std=.02)

        seen = {}
        with ExitStack() as stack:
            for name in self.heads:
                stack.enter_context(getattr(model, name + "_head").register_forward_hook(
                    lambda _m, args, out, key=name: seen.update({key + "_in": args[0], key: out})))
            stack.enter_context(model.onset_cnn.register_forward_hook(
                lambda _m, _a, out: seen.update({"onset_features": out.transpose(1, 2)})))
            stack.enter_context(model.offset_cnn.register_forward_hook(
                lambda _m, _a, out: seen.update({"offset_features": out.transpose(1, 2)})))
            for name in ("onset_refine_temporal", "offset_refine_cnn", "frame_refine_temporal"):
                stack.enter_context(getattr(model, name).register_forward_pre_hook(
                    lambda _m, args, key=name: seen.update({key + "_in": args[0]})))
            for name in ("onset_refine_head", "offset_refine_head", "frame_refine_head"):
                stack.enter_context(getattr(model, name).register_forward_hook(
                    lambda _m, _a, out, key=name: seen.update({key: out})))
            result = model(torch.randn(1, 3201) * .05)

        torch.testing.assert_close(seen["velocity_in"], seen["onset_features"], rtol=0, atol=0)
        raw_onset_prob = seen["onset"].sigmoid()
        expected_onset_in = torch.cat(
            (raw_onset_prob, torch.sqrt(raw_onset_prob + 1e-6) * seen["velocity"].sigmoid().detach()), dim=-1)
        torch.testing.assert_close(seen["onset_refine_temporal_in"], expected_onset_in, rtol=0, atol=0)
        torch.testing.assert_close(result["onset"], seen["onset"] + seen["onset_refine_head"], rtol=0, atol=0)
        onset_cue = result["onset"].sigmoid().detach()
        pedal_cue = torch.cat([seen[k].sigmoid().detach() for k in ("pedal", "pedal_onset", "pedal_offset")], dim=-1)
        expected_offset_in = torch.cat(
            (seen["offset_features"], seen["frame"].sigmoid().detach(), onset_cue, pedal_cue), dim=-1)
        torch.testing.assert_close(seen["offset_refine_cnn_in"].transpose(1, 2), expected_offset_in, rtol=0, atol=0)
        expected_frame_in = torch.cat(
            (seen["frame"].sigmoid(), onset_cue, result["offset"].sigmoid().detach(), pedal_cue), dim=-1)
        torch.testing.assert_close(seen["frame_refine_temporal_in"], expected_frame_in, rtol=0, atol=0)

        for head in self.heads:
            model.zero_grad(set_to_none=True)
            model(torch.randn(1, 3201) * .05)[head].square().mean().backward()
            active = "onset" if head in ("onset", "velocity") else "pedal" if head.startswith("pedal") else head
            with self.subTest(head=head):
                for path in self.paths:
                    for suffix in ("_residual", "_temporal", "_norm", "_cnn"):
                        self.assert_gradients(getattr(model, path + suffix), path == active)
                for other in self.heads:
                    self.assert_gradients(getattr(model, other + "_head"), other == head)
                for module in (model.onset_refine_temporal, model.onset_refine_norm, model.onset_refine_head):
                    self.assert_gradients(module, head == "onset")
                for module in (model.offset_refine_cnn, model.offset_refine_head):
                    self.assert_gradients(module, head == "offset")
                for module in (model.frame_refine_temporal, model.frame_refine_norm, model.frame_refine_head):
                    self.assert_gradients(module, head == "frame")

    def test_triangular_pedal_targets_loss_and_subframe_decoding(self):
        policy = default_event_policy(V153_ARCHITECTURE)
        self.assertEqual(policy["pedal_event_target_mode"], "triangular")
        times = np.arange(51, dtype=np.float64) * .02
        pedal = Pedal(.205, .615)
        targets = build_pedal_event_targets(times, [pedal], event_target_mode="triangular", event_target_half_width=.04)
        activity = ((times >= pedal.start) & (times < pedal.end)).astype(np.float32)[:, None]
        decoded = decode_pedal_events(activity, 1.0, targets["pedal_onset"], targets["pedal_offset"],
                                      interpolate_events=True)
        self.assertEqual(decoded, [{"start": .205, "end": .615}])

        outputs = {h: torch.zeros(1, 51, 1 if h.startswith("pedal") else 88, requires_grad=True) for h in self.heads}
        torch_targets = {
            "frame": torch.zeros(1, 51, 88),
            "onset": torch.zeros(1, 51, 88),
            "offset": torch.zeros(1, 51, 88),
            "velocity": torch.zeros(1, 51, 88),
            "pedal": torch.from_numpy(activity)[None],
            "pedal_onset": torch.from_numpy(targets["pedal_onset"])[None],
            "pedal_offset": torch.from_numpy(targets["pedal_offset"])[None],
        }
        components = training_loss_components(outputs, torch_targets, positive_weight=2.0, event_weight=4.0,
                                              offset_loss_weight=1.0, release_loss_weight=.25,
                                              event_target_mode="triangular", pedal_event_target_mode="triangular")
        sum(components.values()).backward()
        self.assertTrue(all(t.grad is not None and torch.isfinite(t.grad).all() for t in outputs.values()))

    def test_architecture_inspector_reflects_v153_graph_and_defaults(self):
        self.assertEqual(ARCHITECTURES["15.3"], V153_ARCHITECTURE)
        detail = inspect_architecture({"kind": "defaults", "version": "15.3",
                                       "model_config": {"architecture": V153_ARCHITECTURE}})
        self.assertEqual((detail["version"], detail["format_version"]), ("15.3", 44))
        self.assertEqual(detail["total_parameters"], 14_219_470)
        self.assertEqual(detail["training_config"]["positive_weight"], 2.0)
        self.assertEqual(detail["training_config"]["event_weight"], 4.0)
        self.assertEqual(detail["timing_notes"]["training_window_seconds"], 6)
        self.assertEqual([p["fft_size"] for p in detail["preprocessing"]], [2048, 4096])
        self.assertEqual([p["padding"] for p in detail["preprocessing"]], ["reflect", "reflect"])
        graph = {node["id"]: node for node in detail["graph"]}
        self.assertEqual(graph["velocity_head"]["parents"], ["onset_cnn"])
        self.assertEqual(graph["corrected_onset"]["parents"], ["onset_head", "onset_refine_head"])
        self.assertEqual(graph["onset_cue"]["parents"], ["corrected_onset"])
        self.assertIn("frame_residual.freq_norm", graph)


if __name__ == "__main__":
    unittest.main()
