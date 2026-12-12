"""V14.2's residual coordination, exact budget and detached task evidence."""

import io
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from piano_ml.model import (V15_ARCHITECTURE, DEFAULT_ARCHITECTURE, FIVE_SCORE_ARCHITECTURES,
    V14_ARCHITECTURE, V142_ARCHITECTURE, V144_ARCHITECTURE, V145_ARCHITECTURE, V146_ARCHITECTURE, CoordinatedDualLogMelFourGRUSustainPianoNet,
    DualLogMelIndependentCNNFourGRUSustainPianoNet,
    SingleLogMelProjectedCNNFourGRUSustainPianoNet, build_model, model_config,
    checkpoint_format_version, default_selection_metric)
from piano_ml.timing import model_hop_length


class V142ModelTest(unittest.TestCase):
    paths = ("frame", "pedal", "offset", "onset")
    heads = ("frame", "velocity", "onset", "offset", "pedal", "pedal_onset", "pedal_offset")

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    @staticmethod
    def small(**changes):
        options = dict(feature_width=16, hidden_size=8, head_width=16,
                       gru_layers=1, dropout=0., rnn_backend="native",
                       offset_refine_width=16, frame_refine_hidden=8)
        return CoordinatedDualLogMelFourGRUSustainPianoNet(**{**options, **changes})

    @staticmethod
    def count(*modules):
        return sum(parameter.numel() for module in modules for parameter in module.parameters())

    def assert_gradients(self, module, active):
        parameters = list(module.parameters())
        if active:
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters))
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in parameters), 0)
        else:
            self.assertTrue(all(p.grad is None for p in parameters))

    def test_default_budget_alignment_backward_and_optimizer(self):
        model = CoordinatedDualLogMelFourGRUSustainPianoNet(rnn_backend="native")
        self.assertEqual(self.count(model), 30759926)
        self.assertEqual(self.count(model.offset_refine_cnn, model.offset_refine_head), 191064)
        self.assertEqual(self.count(model.frame_refine_temporal, model.frame_refine_norm,
                                    model.frame_refine_head), 328024)
        self.assertEqual(DEFAULT_ARCHITECTURE, V15_ARCHITECTURE)
        self.assertEqual(model.model_version, "14.2")
        self.assertEqual(checkpoint_format_version(model.architecture), 37)
        self.assertEqual(default_selection_metric(model.architecture), "avgf_loss")
        self.assertIn(model.architecture, FIVE_SCORE_ARCHITECTURES)
        self.assertEqual(model_hop_length(model), 320)
        model.threshold_module.requires_grad_(False)
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 30759923)
        output = model(torch.randn(1, 64000) * .05)
        self.assertEqual(set(output), set(self.heads))
        for head, logits in output.items():
            self.assertEqual(logits.shape, (1, 201, 1 if head.startswith("pedal") else 88))
        sum(F.binary_cross_entropy_with_logits(logits, torch.full_like(logits, .3))
            for logits in output.values()).backward()
        for name, parameter in model.named_parameters():
            if name.startswith("threshold_module."):
                self.assertIsNone(parameter.grad)
            else:
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        before = model.frame_refine_head.weight.detach().clone()
        torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=.0003).step()
        self.assertFalse(torch.equal(before, model.frame_refine_head.weight))

    def test_matching_v14_warm_start_exactly_preserves_every_prediction(self):
        source = DualLogMelIndependentCNNFourGRUSustainPianoNet(feature_width=16,
            hidden_size=8, head_width=16, gru_layers=1, dropout=0., rnn_backend="native").eval()
        model = self.small().eval()
        with torch.no_grad():
            model.offset_refine_head.weight.normal_()
            model.frame_refine_head.weight.normal_()
        model.initialize_from_v14(source)
        for head in (model.offset_refine_head, model.frame_refine_head):
            self.assertEqual(float(head.weight.detach().abs().sum()), 0)
            self.assertEqual(float(head.bias.detach().abs().sum()), 0)
        for samples in (1, 3201, 64000):
            wave = torch.randn(1, samples) * .05
            with torch.no_grad():
                expected, actual = source(wave), model(wave)
            for head in self.heads:
                torch.testing.assert_close(expected[head], actual[head], atol=0, rtol=0)
        source_state = source.state_dict()
        for key, value in source_state.items():
            torch.testing.assert_close(model.state_dict()[key], value, atol=0, rtol=0)

    def test_exact_correction_inputs_and_residual_equations(self):
        model = self.small().eval()
        with torch.no_grad():
            for head in (model.offset_refine_head, model.frame_refine_head):
                head.weight.normal_(std=.02)
        seen, hooks = {}, []
        for key in self.heads:
            hooks.append(getattr(model, key + "_head").register_forward_hook(
                lambda module, args, result, key=key: seen.__setitem__(key, result)))
        hooks.append(model.offset_cnn.register_forward_hook(
            lambda module, args, result: seen.__setitem__("offset_features", result.transpose(1, 2))))
        for key in ("offset_refine_cnn", "frame_refine_temporal"):
            hooks.append(getattr(model, key).register_forward_pre_hook(
                lambda module, args, key=key: seen.__setitem__(key + "_input", args[0])))
        for key in ("offset_refine_head", "frame_refine_head"):
            hooks.append(getattr(model, key).register_forward_hook(
                lambda module, args, result, key=key: seen.__setitem__(key, result)))
        output = model(torch.randn(1, 3201) * .05)
        for hook in hooks:
            hook.remove()
        pedal = torch.cat([seen[name].sigmoid().detach()
                           for name in ("pedal", "pedal_onset", "pedal_offset")], dim=-1)
        expected_offset_input = torch.cat((seen["offset_features"], seen["frame"].sigmoid().detach(),
                                          seen["onset"].sigmoid().detach(), pedal), dim=-1)
        torch.testing.assert_close(seen["offset_refine_cnn_input"].transpose(1, 2),
                                   expected_offset_input, atol=0, rtol=0)
        torch.testing.assert_close(output["offset"], seen["offset"] + seen["offset_refine_head"], atol=0, rtol=0)
        expected_frame_input = torch.cat((seen["frame"].sigmoid(), seen["onset"].sigmoid().detach(),
                                         output["offset"].sigmoid().detach(), pedal), dim=-1)
        torch.testing.assert_close(seen["frame_refine_temporal_input"], expected_frame_input, atol=0, rtol=0)
        torch.testing.assert_close(output["frame"], seen["frame"] + seen["frame_refine_head"], atol=0, rtol=0)
        self.assertEqual(seen["frame_refine_temporal_input"].shape[-1], 267)

    def test_detached_cues_preserve_task_path_gradient_isolation(self):
        model = self.small().eval()
        with torch.no_grad():
            model.offset_refine_head.weight.normal_(std=.02)
            model.frame_refine_head.weight.normal_(std=.02)
        for head in self.heads:
            model.zero_grad(set_to_none=True)
            model(torch.randn(1, 3201) * .05)[head].square().mean().backward()
            active = "frame" if head in ("frame", "velocity") else "pedal" if head.startswith("pedal") else head
            with self.subTest(head=head):
                for path in self.paths:
                    for suffix in ("_residual", "_temporal", "_norm", "_cnn"):
                        self.assert_gradients(getattr(model, path + suffix), path == active)
                for other in self.heads:
                    self.assert_gradients(getattr(model, other + "_head"), other == head)
                for module in (model.offset_refine_cnn, model.offset_refine_head):
                    self.assert_gradients(module, head == "offset")
                for module in (model.frame_refine_temporal, model.frame_refine_norm, model.frame_refine_head):
                    self.assert_gradients(module, head == "frame")

    def test_zero_init_internal_gradients_activate_after_second_step(self):
        model = self.small()
        model.threshold_module.requires_grad_(False)
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=.0003)
        internal = (model.offset_refine_cnn, model.frame_refine_temporal, model.frame_refine_norm)
        for step in range(2):
            optimizer.zero_grad(set_to_none=True)
            output = model(torch.randn(2, 3201) * .05)
            sum(F.binary_cross_entropy_with_logits(values, torch.rand_like(values))
                for values in output.values()).backward()
            for name, parameter in model.named_parameters():
                if not name.startswith("threshold_module."):
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                    if step:
                        self.assertGreater(float(parameter.grad.abs().sum()), 0, name)
            for module in internal:
                size = sum(float(p.grad.abs().sum()) for p in module.parameters())
                self.assertGreater(size, 0) if step else self.assertEqual(size, 0)
            optimizer.step()

    def test_frontend_shared_once_and_short_odd_alignment(self):
        model = self.small().eval()
        seen, hooks = {}, []
        for name in ("short_stft", "long_stft", "short_mel", "long_mel"):
            seen[name] = []
            hooks.append(getattr(model, name).register_forward_hook(
                lambda module, args, result, key=name: seen[key].append(result)))
        for path in self.paths:
            hooks.append(getattr(model, path + "_residual").register_forward_pre_hook(
                lambda module, args, key=path: seen.__setitem__(key, args[0])))
        model(torch.randn(1, 3201) * .05)
        for hook in hooks:
            hook.remove()
        for name in ("short_stft", "long_stft", "short_mel", "long_mel"):
            self.assertEqual(len(seen[name]), 1, name)
        expected = torch.cat((torch.log1p(10 * seen["short_mel"][0]),
                              torch.log1p(10 * seen["long_mel"][0])), dim=1).transpose(1, 2)
        torch.testing.assert_close(seen["frame"], expected, atol=0, rtol=0)
        for path in self.paths:
            self.assertIs(seen[path], seen["frame"])
        for samples in (1, 159, 319, 320, 321, 16001):
            with torch.no_grad():
                output = model(torch.randn(1, samples) * .05)
            for name, values in output.items():
                self.assertEqual(values.shape, (1, samples // 320 + 1, 1 if name.startswith("pedal") else 88))
                self.assertTrue(torch.isfinite(values).all())

    def test_custom_dimensions_roundtrip_and_older_model_unchanged(self):
        model = self.small(feature_width=24, hidden_size=16, head_width=32,
            offset_refine_width=24, frame_refine_hidden=12, gru_layers=3, residual_blocks=2).eval()
        self.assertEqual(model.offset_refine_cnn[0].in_channels, 211)
        self.assertEqual(model.frame_refine_norm.normalized_shape, (24,))
        buffer = io.BytesIO()
        torch.save({"model_config": model_config(model), "model": model.state_dict()}, buffer)
        buffer.seek(0)
        saved = torch.load(buffer, weights_only=True)
        restored = build_model(saved["model_config"]).eval()
        restored.load_state_dict(saved["model"], strict=True)
        wave = torch.randn(1, 3201) * .05
        with torch.no_grad():
            expected, actual = model(wave), restored(wave)
        for head in self.heads:
            torch.testing.assert_close(expected[head], actual[head], atol=0, rtol=0)
        older = DualLogMelIndependentCNNFourGRUSustainPianoNet(feature_width=16,
            hidden_size=8, head_width=16, gru_layers=1, dropout=0.).eval()
        with torch.no_grad():
            before = older(wave)
            self.small()(wave)
            after = older(wave)
        self.assertEqual(older.architecture, V14_ARCHITECTURE)
        self.assertFalse(any(key.startswith(model.correction_prefixes) for key in older.state_dict()))
        for head in self.heads:
            torch.testing.assert_close(before[head], after[head], atol=0, rtol=0)

    def test_warm_start_and_configuration_guards(self):
        model = self.small()
        wrong_version = SingleLogMelProjectedCNNFourGRUSustainPianoNet(feature_width=16,
            hidden_size=8, head_width=16, gru_layers=1, dropout=0., rnn_backend="native")
        with self.assertRaisesRegex(ValueError, "original V14"):
            model.initialize_from_v14(wrong_version)
        wrong_dimensions = DualLogMelIndependentCNNFourGRUSustainPianoNet(feature_width=24,
            hidden_size=8, head_width=16, gru_layers=1, dropout=0., rnn_backend="native")
        with self.assertRaisesRegex(ValueError, "feature_width"):
            model.initialize_from_v14(wrong_dimensions)
        for changes in ({"offset_refine_width": 8}, {"offset_refine_width": 17},
                        {"offset_refine_width": True}, {"frame_refine_hidden": 2},
                        {"frame_refine_hidden": 10}, {"frame_refine_hidden": True},
                        {"coordination_policy": "other"}, {"hop_length": 160}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.small(**changes)
        for name in ("event_width", "event_fan_layers", "fan_window", "fft_size"):
            with self.assertRaises(TypeError):
                self.small(**{name: 16})


if __name__ == "__main__":
    unittest.main()
