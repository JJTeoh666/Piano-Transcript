"""V14.1's single wide-mel routing, projected residuals and exact parameter budget."""

import io
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from piano_ml.model import (V15_ARCHITECTURE, V14_ARCHITECTURE, V141_ARCHITECTURE, V142_ARCHITECTURE, V144_ARCHITECTURE, V145_ARCHITECTURE, V146_ARCHITECTURE, DEFAULT_ARCHITECTURE,
    SingleLogMelProjectedCNNFourGRUSustainPianoNet, DualLogMelIndependentCNNFourGRUSustainPianoNet,
    InputProjectedResidualTemporalCNN, ResidualTemporalCNN, FOUR_SCORE_ARCHITECTURES,
    FIVE_SCORE_ARCHITECTURES, build_model, model_config, checkpoint_format_version,
    default_selection_metric)
from piano_ml.timing import model_hop_length, validate_checkpoint_timing


class V141ModelTest(unittest.TestCase):
    paths = ("frame", "pedal", "offset", "onset")
    heads = ("frame", "velocity", "onset", "offset", "pedal", "pedal_onset", "pedal_offset")

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    @staticmethod
    def small(**changes):
        options = dict(feature_width=16, hidden_size=8, head_width=16,
                       gru_layers=1, dropout=0., rnn_backend="native")
        return SingleLogMelProjectedCNNFourGRUSustainPianoNet(**{**options, **changes})

    def assert_gradients(self, module, active=True):
        parameters = list(module.parameters())
        if active:
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters))
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in parameters), 0)
        else:
            self.assertTrue(all(p.grad is None for p in parameters))

    def test_default_count_alignment_backward_and_optimizer(self):
        model = SingleLogMelProjectedCNNFourGRUSustainPianoNet(rnn_backend="native")
        self.assertEqual(sum(p.numel() for p in model.parameters()), 30240838)
        self.assertEqual(DEFAULT_ARCHITECTURE, V15_ARCHITECTURE)
        self.assertEqual(model.model_version, "14.1")
        self.assertEqual(model.config["fft_size"], 4096)
        self.assertEqual(model.config["mel_bands"], 1024)
        self.assertEqual(model.mel.fb.shape, (2049, 1024))
        self.assertEqual(checkpoint_format_version(model.architecture), 36)
        self.assertEqual(default_selection_metric(model.architecture), "avgf_loss")
        self.assertIn(model.architecture, FIVE_SCORE_ARCHITECTURES)
        self.assertNotIn(model.architecture, FOUR_SCORE_ARCHITECTURES)
        self.assertEqual(model_hop_length(model), 320)
        model.threshold_module.requires_grad_(False)
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 30240835)
        outputs = model(torch.randn(1, 64000) * .05)
        self.assertEqual(set(outputs), set(self.heads))
        for head, values in outputs.items():
            self.assertEqual(values.shape, (1, 201, 1 if head.startswith("pedal") else 88))
            self.assertTrue(torch.isfinite(values).all())
        sum(F.binary_cross_entropy_with_logits(value, torch.full_like(value, .3))
            for value in outputs.values()).backward()
        for name, parameter in model.named_parameters():
            if name.startswith("threshold_module."):
                self.assertIsNone(parameter.grad)
            else:
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                self.assertGreater(float(parameter.grad.abs().sum()), 0, name)
        before = model.onset_residual[0].skip.weight.detach().clone()
        torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=.0003).step()
        self.assertFalse(torch.equal(before, model.onset_residual[0].skip.weight))

    def test_spectrum_computed_once_exact_direct_features_and_gru_only_heads(self):
        model = self.small().eval()
        observed, hooks = {}, []
        for name in ("stft", "mel"):
            observed[name] = []
            hooks.append(getattr(model, name).register_forward_hook(
                lambda module, args, result, key=name: observed[key].append(result)))
        hooks.append(model.mel.register_forward_pre_hook(
            lambda module, args: observed.__setitem__("mel_input", args[0])))
        for path in self.paths:
            for suffix in ("_residual", "_cnn"):
                hooks.append(getattr(model, path + suffix).register_forward_pre_hook(
                    lambda module, args, key=path + suffix: observed.__setitem__(key + "_input", args[0])))
            hooks.append(getattr(model, path + "_norm").register_forward_hook(
                lambda module, args, result, key=path: observed.__setitem__(key + "_norm", result)))
        outputs = model(torch.randn(2, 3201) * .05)
        for hook in hooks:
            hook.remove()
        for name in ("stft", "mel"):
            self.assertEqual(len(observed[name]), 1, name)
        torch.testing.assert_close(observed["mel_input"], observed["stft"][0] / 2048, rtol=0, atol=0)
        expected = torch.log1p(10 * observed["mel"][0]).transpose(1, 2)
        first = observed["frame_residual_input"]
        torch.testing.assert_close(first, expected, atol=0, rtol=0)
        self.assertEqual(first.shape, (2, 11, 32))
        for path in self.paths:
            self.assertIs(first, observed[path + "_residual_input"])
            torch.testing.assert_close(observed[path + "_cnn_input"], observed[path + "_norm"].transpose(1, 2), atol=0, rtol=0)
        self.assertEqual(set(outputs), set(self.heads))
        for name in ("encoder", "fusion", "short_stft", "long_stft", "short_mel", "long_mel", "duration_residual", "duration_temporal"):
            self.assertFalse(hasattr(model, name), name)
        self.assertEqual(sum(isinstance(module, nn.Linear) for module in model.modules()), 7)

    def test_projected_residual_formula_and_both_routes(self):
        model = self.small().eval()
        features = torch.randn(2, 11, 32, requires_grad=True)
        for path in self.paths:
            block = getattr(model, path + "_residual")[0]
            self.assertIsInstance(block, InputProjectedResidualTemporalCNN)
            channels_first = features.transpose(1, 2)
            expected = F.gelu(block.convolution(channels_first) + block.skip(channels_first)).transpose(1, 2)
            torch.testing.assert_close(block(features), expected, rtol=0, atol=0)
            zero = block.convolution.register_forward_hook(lambda module, args, result: torch.zeros_like(result))
            torch.testing.assert_close(block(features), F.gelu(block.skip(channels_first)).transpose(1, 2), rtol=0, atol=0)
            zero.remove()
            zero = block.skip.register_forward_hook(lambda module, args, result: torch.zeros_like(result))
            torch.testing.assert_close(block(features), F.gelu(block.convolution(channels_first)).transpose(1, 2), rtol=0, atol=0)
            zero.remove()
            block(features).square().mean().backward()
            self.assert_gradients(block)
        self.assertEqual(features.grad.shape, features.shape)
        self.assertTrue(torch.isfinite(features.grad).all())

    def test_independent_paths_and_per_head_gradient_isolation(self):
        model = self.small().eval()
        for suffix in ("_residual", "_temporal", "_norm", "_cnn"):
            groups = [set(id(p) for p in getattr(model, path + suffix).parameters()) for path in self.paths]
            self.assertTrue(all(groups[a].isdisjoint(groups[b]) for a in range(4) for b in range(a + 1, 4)))
        wave = torch.randn(1, 3201) * .05
        for head in self.heads:
            model.zero_grad(set_to_none=True)
            model(wave)[head].square().mean().backward()
            active = "frame" if head in ("frame", "velocity") else "pedal" if head.startswith("pedal") else head
            with self.subTest(head=head):
                for path in self.paths:
                    for suffix in ("_residual", "_temporal", "_norm", "_cnn"):
                        self.assert_gradients(getattr(model, path + suffix), path == active)
                for other in self.heads:
                    self.assert_gradients(getattr(model, other + "_head"), other == head)

    def test_single_fft_affects_predictions_and_normalized_gru_only_context(self):
        model = self.small().eval()
        wave = torch.randn(1, 3201) * .05
        with torch.no_grad():
            baseline = model(wave)
        for name in ("mel",):
            zero = getattr(model, name).register_forward_hook(lambda module, args, result: torch.zeros_like(result))
            with torch.no_grad():
                changed = model(wave)
            zero.remove()
            for head in self.heads:
                self.assertFalse(torch.equal(baseline[head], changed[head]), (name, head))
        for path in self.paths:
            zero = getattr(model, path + "_norm").register_forward_hook(lambda module, args, result: torch.zeros_like(result))
            with torch.no_grad():
                a, b = model(wave), model(wave.flip(-1))
            zero.remove()
            affected = ("frame", "velocity") if path == "frame" else ("pedal", "pedal_onset", "pedal_offset") if path == "pedal" else (path,)
            for head in affected:
                torch.testing.assert_close(a[head], b[head], rtol=0, atol=0)

    def test_spectral_scaling_precision_and_short_odd_alignment(self):
        model = self.small().eval()
        time = torch.arange(32000) / 16000
        wave = (.2 * torch.sin(2 * torch.pi * 437.5 * time))[None]
        for method, bins, peak in ((model.spectrum, 2049, 112),):
            spectrum = method(wave)
            self.assertEqual(spectrum.shape, (1, bins, 101))
            self.assertAlmostEqual(float(spectrum[0, peak, 50]), .1, places=5)
            torch.testing.assert_close(method(wave * 3), spectrum * 3, atol=1e-6, rtol=1e-3)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                self.assertEqual(method(wave).dtype, torch.float32)
                self.assertEqual(model.frontend(wave).dtype, torch.float32)
        for name in ("mel",):
            mel = getattr(model, name)
            self.assertTrue((mel.fb.amax(dim=0) > 0).all())
            self.assertEqual(mel.mel_scale, "slaney")
            self.assertEqual(mel.norm, "slaney")
        for samples in (1, 159, 160, 319, 320, 321, 16001):
            with torch.no_grad():
                outputs = model(torch.randn(1, samples) * .05)
            for head, values in outputs.items():
                self.assertEqual(values.shape, (1, samples // 320 + 1, 1 if head.startswith("pedal") else 88))
                self.assertTrue(torch.isfinite(values).all())

    def test_custom_dimensions_depths_config_roundtrip_and_old_model_unchanged(self):
        model = self.small(feature_width=24, hidden_size=16, head_width=32, gru_layers=3,
                           residual_blocks=2).eval()
        self.assertEqual(model.config["mel_bands"], 48)
        self.assertEqual(model.config["fft_size"], 4096)
        for field in ("short_fft", "long_fft", "short_mels", "long_mels"):
            self.assertNotIn(field, model.config)
        for path in self.paths:
            blocks = getattr(model, path + "_residual")
            self.assertEqual(len(blocks), 2)
            self.assertIsInstance(blocks[0], InputProjectedResidualTemporalCNN)
            self.assertIsInstance(blocks[1], ResidualTemporalCNN)
            self.assertEqual(blocks[0].skip.weight.shape, (24, 48, 1))
            self.assertEqual(getattr(model, path + "_temporal").num_layers, 3)
        buffer = io.BytesIO()
        torch.save({"model_config": model_config(model), "model": model.state_dict()}, buffer)
        buffer.seek(0)
        saved = torch.load(buffer, weights_only=True)
        restored = build_model(saved["model_config"]).eval()
        restored.load_state_dict(saved["model"], strict=True)
        wave = torch.randn(1, 3201) * .05
        with torch.no_grad():
            a, b = model(wave), restored(wave)
        for head in self.heads:
            torch.testing.assert_close(a[head], b[head], atol=0, rtol=0)
        old = DualLogMelIndependentCNNFourGRUSustainPianoNet(feature_width=16, hidden_size=8,
                                                       head_width=16, gru_layers=1, dropout=0.).eval()
        with torch.no_grad():
            baseline = old(wave)
            self.small()(wave)
            after = old(wave)
        self.assertIsInstance(old.frame_residual[0], InputProjectedResidualTemporalCNN)
        self.assertEqual(old.config["short_fft"], 2048)
        self.assertEqual(old.config["long_fft"], 8192)
        self.assertEqual(old.model_version, "14")
        for head in self.heads:
            torch.testing.assert_close(baseline[head], after[head], atol=0, rtol=0)

    def test_invalid_dimensions_fft_mel_and_timing(self):
        invalid = ({"feature_width": 17}, {"head_width": 12}, {"head_width": 17},
                   {"hidden_size": 10}, {"gru_layers": 0}, {"gru_layers": True},
                   {"residual_blocks": 0}, {"residual_blocks": True}, {"fft_size": 2048},
                   {"fft_size": True}, {"mel_bands": 16}, {"mel_bands": True}, {"hop_length": 160},
                   {"release_frames": 1}, {"note_duration": "key_release"},
                   {"rnn_backend": "other"}, {"dropout": 1.}, {"feature_width": 2048})
        for options in invalid:
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.small(**options)
        for name in ("short_fft", "long_fft", "short_mels", "long_mels", "event_width", "event_fan_layers", "fan_window"):
            with self.assertRaises(TypeError):
                self.small(**{name: 16})
        model = self.small()
        for metadata in ({"hop_length": 160}, {"sample_rate": 44100}):
            with self.assertRaises(ValueError):
                validate_checkpoint_timing(metadata, model)


if __name__ == "__main__":
    unittest.main()
