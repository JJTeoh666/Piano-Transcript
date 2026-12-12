"""V13.6's exact budget and GRU-only output context."""

import io
import unittest

import torch

from piano_ml import model as models
from piano_ml.model import (DualGRUSustainPianoNet, TripleGRUNoBypassSustainPianoNet, SingleSTFTPlainCNNFourGRUSustainPianoNet,
                            DirectCNNHead10msSustainPianoNet, V136_ARCHITECTURE,
                            build_model, model_config)
from piano_ml.timing import model_hop_length, validate_checkpoint_timing
from tests import test_v127_model as v127


class V136ModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    @staticmethod
    def small(**changes):
        options = dict(feature_width=16, hidden_size=8, head_width=16,
                       gru_layers=1, dropout=0., rnn_backend="native")
        return SingleSTFTPlainCNNFourGRUSustainPianoNet(**{**options, **changes})

    assert_gradients = v127.V127ModelTest.assert_gradients

    def test_exact_budget_default_four_second_gradients_and_optimizer(self):
        torch.manual_seed(134)
        model = SingleSTFTPlainCNNFourGRUSustainPianoNet(rnn_backend="native")
        self.assertEqual(model.architecture, models.V136_ARCHITECTURE)
        self.assertEqual(model.model_version, "13.6")
        self.assertEqual(models.checkpoint_format_version(V136_ARCHITECTURE), 31)
        self.assertEqual(models.default_selection_metric(V136_ARCHITECTURE), "avgf_loss")
        self.assertEqual(model.threshold_module.betas, (1, 2, 3, 4, 5))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 20014150)
        self.assertEqual(model.config["fft_size"], 4096)
        self.assertFalse(any(name.startswith(("short_", "long_")) for name in model.state_dict()))
        outputs = model(torch.randn(1, 64000) * .1)
        self.assertEqual(len(outputs), 7)
        for head, values in outputs.items():
            self.assertEqual(values.shape, (1, 201, 1 if head.startswith("pedal") else 88))
        v127.V127ModelTest.objective(model, outputs).backward()
        for name, parameter in model.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
                self.assertGreater(float(parameter.grad.abs().sum()), 0)
        for path in ("frame", "pedal", "offset", "onset"):
            gru = getattr(model, path + "_temporal")
            self.assertTrue(gru.bidirectional)
            self.assertEqual((gru.num_layers, gru.hidden_size), (2, 224))
            for layer in range(2):
                self.assertGreater(float(getattr(gru, f"weight_hh_l{layer}_reverse").grad.abs().sum()), 0)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0003)
        parameters = [getattr(model, path + "_temporal").weight_ih_l0
                      for path in ("frame", "pedal", "offset", "onset")]
        before = [p.detach().clone() for p in parameters]
        optimizer.step()
        self.assertTrue(all(not torch.equal(a, b) for a, b in zip(before, parameters)))
        model.threshold_module.requires_grad_(False)
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 20014147)

    def test_output_cnns_receive_only_designated_normalized_gru_context(self):
        model = self.small(feature_width=24, hidden_size=16, head_width=32).eval()
        observed = {}
        def remember(name, *, inputs=False):
            def hook(module, args, result=None):
                observed[name] = args[0] if inputs else result
            return hook
        residuals = ("frame", "duration", "onset")
        paths = ("frame", "pedal", "offset", "onset")
        heads = ("frame", "velocity", "onset", "offset", "pedal", "pedal_onset", "pedal_offset")
        hooks = []
        for path in residuals:
            module = getattr(model, path + "_residual")
            hooks += [module.register_forward_hook(remember(path + "_residual")),
                      module.register_forward_pre_hook(remember(path + "_residual_input", inputs=True))]
        for path in paths:
            hooks.append(getattr(model, path + "_norm").register_forward_hook(remember(path + "_norm")))
            hooks.append(getattr(model, path + "_temporal").register_forward_pre_hook(
                remember(path + "_temporal_input", inputs=True)))
            hooks += [getattr(model, path + "_cnn").register_forward_pre_hook(
                remember(path + "_cnn_input", inputs=True)),
                getattr(model, path + "_cnn").register_forward_hook(remember(path + "_cnn"))]
        for head in heads:
            hooks.append(getattr(model, head + "_head").register_forward_pre_hook(
                remember(head + "_head_input", inputs=True)))
        outputs = model(torch.randn(1, 3201) * .1)
        for hook in hooks: hook.remove()
        for residual in residuals:
            self.assertIs(observed[residual + "_residual_input"], observed["frame_residual_input"])
        for path in paths:
            residual = "duration" if path in ("pedal", "offset") else path
            self.assertIs(observed[residual + "_residual"], observed[path + "_temporal_input"])
            context = observed[path + "_norm"].transpose(1, 2)
            self.assertEqual(context.shape, (1, 32, 11))
            torch.testing.assert_close(observed[path + "_cnn_input"], context, rtol=0, atol=0)
        self.assertIs(observed["pedal_temporal_input"], observed["offset_temporal_input"])
        self.assertIs(observed["frame_head_input"], observed["velocity_head_input"])
        for head in heads:
            cnn = "frame" if head in ("frame", "velocity") else "pedal" if head.startswith("pedal") else head
            torch.testing.assert_close(observed[head + "_head_input"], observed[cnn + "_cnn"].transpose(1, 2), rtol=0, atol=0)
            torch.testing.assert_close(outputs[head], getattr(model, head + "_head")(observed[head + "_head_input"]), rtol=0, atol=0)

    def test_middle_cnn_runs_once_and_shares_exact_tensor_even_with_dropout(self):
        model = self.small(gru_layers=2, dropout=.5)
        for training in (False, True):
            model.train(training)
            observed = {"middle": [], "pedal": [], "offset": []}
            hooks = [model.duration_residual.register_forward_hook(
                lambda module, args, result: observed["middle"].append(result)),
                model.pedal_temporal.register_forward_pre_hook(
                    lambda module, args: observed["pedal"].append(args[0])),
                model.offset_temporal.register_forward_pre_hook(
                    lambda module, args: observed["offset"].append(args[0]))]
            model(torch.randn(2, 3201) * .1)
            for hook in hooks: hook.remove()
            with self.subTest(training=training):
                self.assertEqual(len(observed["middle"]), 1)
                self.assertEqual(len(observed["pedal"]), 1)
                self.assertEqual(len(observed["offset"]), 1)
                self.assertIs(observed["middle"][0], observed["pedal"][0])
                self.assertIs(observed["middle"][0], observed["offset"][0])

    def test_independent_parameters_and_per_head_gradients(self):
        model = self.small().eval()
        residuals = ("frame", "duration", "onset")
        paths = ("frame", "pedal", "offset", "onset")
        for suffix, names in (("_residual", residuals), ("_temporal", paths), ("_norm", paths), ("_cnn", paths)):
            groups = [set(id(p) for p in getattr(model, name + suffix).parameters()) for name in names]
            self.assertTrue(all(groups[a].isdisjoint(groups[b]) for a in range(len(groups)) for b in range(a + 1, len(groups))))
        heads = ("frame", "velocity", "onset", "offset", "pedal", "pedal_onset", "pedal_offset")
        wave = torch.randn(1, 3200) * .1
        for head in heads:
            model.zero_grad(set_to_none=True)
            model(wave)[head].square().mean().backward()
            active_path = "frame" if head in ("frame", "velocity") else "pedal" if head.startswith("pedal") else head
            active_residual = "duration" if active_path in ("pedal", "offset") else active_path
            with self.subTest(head=head):
                for name in ("encoder", "fusion"):
                    self.assert_gradients(getattr(model, name), active=True)
                for residual in residuals:
                    self.assert_gradients(getattr(model, residual + "_residual"), active=residual == active_residual)
                for path in paths:
                    for suffix in ("_temporal", "_norm", "_cnn"):
                        self.assert_gradients(getattr(model, path + suffix), active=path == active_path)
                for other in heads:
                    self.assert_gradients(getattr(model, other + "_head"), active=other == head)

    def test_zero_normalized_gru_context_removes_waveform_influence(self):
        model = self.small(gru_layers=2).eval()
        waves = [torch.randn(1, 3201) * .1 for _ in range(2)]
        affected = {"frame": {"frame", "velocity"}, "onset": {"onset"},
                    "offset": {"offset"}, "pedal": {"pedal", "pedal_onset", "pedal_offset"}}
        for path, heads in affected.items():
            captured = []
            def capture(module, args): captured.append(args[0].detach().clone())
            zero = getattr(model, path + "_norm").register_forward_hook(
                lambda module, args, result: torch.zeros_like(result))
            hook = getattr(model, path + "_cnn").register_forward_pre_hook(capture)
            with torch.no_grad(): first, second = (model(wave) for wave in waves)
            zero.remove()
            hook.remove()
            self.assertEqual(len(captured), 2)
            for context in captured:
                self.assertEqual(context.shape, (1, 16, 11))
                self.assertEqual(float(context.abs().sum()), 0)
            for head in first:
                with self.subTest(zeroed_path=path, head=head):
                    if head in heads: torch.testing.assert_close(first[head], second[head], rtol=0, atol=0)
                    else: self.assertFalse(torch.equal(first[head], second[head]))

    def test_each_gru_reaches_only_its_own_heads(self):
        model = self.small().eval()
        wave = torch.randn(1, 3201) * .1
        with torch.no_grad(): original = model(wave)
        for path, heads in (("frame", {"frame", "velocity"}), ("onset", {"onset"}),
                            ("offset", {"offset"}), ("pedal", {"pedal", "pedal_onset", "pedal_offset"})):
            hook = getattr(model, path + "_temporal").register_forward_hook(
                lambda module, args, result: (torch.zeros_like(result[0]), result[1]))
            with torch.no_grad(): altered = model(wave)
            hook.remove()
            for head in original:
                if head in heads: self.assertFalse(torch.equal(original[head], altered[head]), (path, head))
                else: torch.testing.assert_close(original[head], altered[head], rtol=0, atol=0)

    def test_plain_cnns_have_no_identity_additions(self):
        model = self.small().eval()
        features = torch.randn(1, 11, 16, requires_grad=True)
        for path in ("frame", "duration", "onset"):
            block = getattr(model, path + "_residual")[0]
            self.assertIsInstance(block, models.PlainTemporalCNN)
            expected = torch.nn.functional.gelu(block.convolution(features.transpose(1, 2)).transpose(1, 2))
            torch.testing.assert_close(block(features), expected, rtol=0, atol=0)
            zero = block.convolution.register_forward_hook(
                lambda module, args, result: torch.zeros_like(result))
            result = block(features)
            zero.remove()
            torch.testing.assert_close(result, torch.zeros_like(features), rtol=0, atol=0)
            self.assertFalse(result.requires_grad)

    def test_full_spectra_amplitude_and_short_odd_inputs(self):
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
        for samples in (1, 159, 160, 319, 320, 321, 16001):
            with torch.no_grad():
                outputs = model(torch.randn(1, samples) * .1)
            for head, values in outputs.items():
                self.assertEqual(values.shape, (1, samples // 320 + 1, 1 if head.startswith("pedal") else 88))
                self.assertTrue(torch.isfinite(values).all())

    def test_custom_dimensions_depths_and_checkpoint_roundtrip(self):
        model = self.small(feature_width=24, hidden_size=16, head_width=32, gru_layers=3,
                           residual_blocks=2, fft_size=4096).eval()
        for path in ("frame", "duration", "onset"):
            self.assertEqual(len(getattr(model, path + "_residual")), 2)
        for path in ("frame", "pedal", "offset", "onset"):
            self.assertEqual(getattr(model, path + "_temporal").num_layers, 3)
        for name in ("frame", "onset", "offset", "pedal"):
            self.assertEqual(getattr(model, name + "_cnn")[0].weight.shape, (32, 32, 3))
        buffer = io.BytesIO()
        torch.save({"model": model.state_dict(), "model_config": model_config(model),
                    "sample_rate": 16000, "hop_length": 320}, buffer)
        buffer.seek(0)
        saved = torch.load(buffer, weights_only=True)
        restored = build_model(saved["model_config"]).eval()
        restored.load_state_dict(saved["model"], strict=True)
        validate_checkpoint_timing(saved, restored)
        with torch.no_grad():
            wave = torch.randn(1, 3201) * .1
            first, second = model(wave), restored(wave)
        for head in first:
            torch.testing.assert_close(first[head], second[head], rtol=0, atol=0)
        self.assertFalse(hasattr(model, "duration_temporal"))
        self.assertFalse(hasattr(model, "duration_norm"))
        for absent in ("event_width", "event_fan_layers", "fan_window", "short_fft", "long_fft"):
            self.assertNotIn(absent, model.config)
            self.assertFalse(any("fan" in name for name in model.state_dict()))

    def test_v135_keeps_its_original_residual_computation(self):
        import hashlib
        import json
        from pathlib import Path
        options = dict(feature_width=16, hidden_size=8, head_width=16, gru_layers=1, dropout=0.)
        torch.manual_seed(136)
        old = models.SingleSTFTFourGRUSustainPianoNet(**options).eval()
        wave = torch.randn(1, 3201) * .1
        with torch.no_grad(): before = old(wave)
        expected = json.loads(Path("diagnostics/v136-v135-before.json").read_text(encoding="utf-8"))
        self.assertEqual({head: hashlib.sha256(value.numpy().tobytes()).hexdigest()
                          for head, value in before.items()}, expected)
        torch.manual_seed(136)
        new = self.small().eval()
        self.assertFalse(any(isinstance(module, models.ResidualTemporalCNN) for module in new.modules()))
        self.assertEqual(sum(isinstance(module, models.PlainTemporalCNN) for module in new.modules()), 3)
        for key, value in old.state_dict().items():
            torch.testing.assert_close(value, new.state_dict()[key], rtol=0, atol=0)
        with torch.no_grad():
            altered = new(wave)
            after = old(wave)
        for head in before:
            torch.testing.assert_close(before[head], after[head], rtol=0, atol=0)
            self.assertFalse(torch.equal(before[head], altered[head]))

    def test_invalid_options_fixed_timing_and_older_model_isolation(self):
        for options in ({"feature_width": 17}, {"head_width": 12}, {"head_width": 17},
                        {"hidden_size": 10}, {"gru_layers": 0}, {"gru_layers": True},
                        {"residual_blocks": 0}, {"residual_blocks": True}, {"fft_size": 8192},
                        {"fft_size": True}, {"hop_length": 160}, {"release_frames": 1},
                        {"note_duration": "key_release"}, {"rnn_backend": "other"}, {"dropout": 1.}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.small(**options)
        for name in ("event_width", "event_fan_layers", "fan_window", "short_fft", "long_fft"):
            with self.assertRaises(TypeError):
                self.small(**{name: 16})
        model = self.small()
        for metadata in ({"hop_length": 160}, {"sample_rate": 44100},
                         {"training_config": {"hop_length": 160}}):
            with self.assertRaises(ValueError):
                validate_checkpoint_timing(metadata, model)
        wave = torch.randn(1, 3201) * .1
        for old in (TripleGRUNoBypassSustainPianoNet(feature_width=16, hidden_size=8, head_width=16,
                                                    gru_layers=1, dropout=0).eval(),
                    DualGRUSustainPianoNet(feature_width=16, hidden_size=8, head_width=16,
                                         gru_layers=1, dropout=0).eval(),
                    DirectCNNHead10msSustainPianoNet(feature_width=16, hidden_size=8,
                                                    gru_layers=1, dropout=0).eval()):
            expected_hop = 160 if isinstance(old, DirectCNNHead10msSustainPianoNet) else 320
            with torch.no_grad():
                before = old(wave)
                model(wave)
                after = old(wave)
            self.assertEqual(model_hop_length(old), expected_hop)
            self.assertEqual(models.HOP_LENGTH, 320)
            for head in before:
                torch.testing.assert_close(before[head], after[head], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
