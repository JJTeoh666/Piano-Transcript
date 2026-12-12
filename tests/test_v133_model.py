"""V13.3's exact budget and GRU-only output context."""

import io
import unittest

import torch

from piano_ml import model as models
from piano_ml.model import (DualGRUSustainPianoNet, TripleGRUNoBypassSustainPianoNet,
                            DirectCNNHead10msSustainPianoNet, V133_ARCHITECTURE,
                            build_model, model_config)
from piano_ml.timing import model_hop_length, validate_checkpoint_timing
from tests import test_v127_model as v127


class V133ModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    @staticmethod
    def small(**changes):
        options = dict(feature_width=16, hidden_size=8, head_width=16,
                       gru_layers=1, dropout=0., rnn_backend="native")
        return TripleGRUNoBypassSustainPianoNet(**{**options, **changes})

    assert_gradients = v127.V127ModelTest.assert_gradients

    def test_exact_budget_default_four_second_gradients_and_optimizer(self):
        torch.manual_seed(133)
        model = TripleGRUNoBypassSustainPianoNet(rnn_backend="native")
        self.assertEqual(model.architecture, models.V133_ARCHITECTURE)
        self.assertEqual(model.model_version, "13.3")
        self.assertEqual(models.checkpoint_format_version(V133_ARCHITECTURE), 28)
        self.assertEqual(models.default_selection_metric(V133_ARCHITECTURE), "avgf_loss")
        self.assertEqual(model.threshold_module.betas, (1, 2, 3, 4, 5))
        expected = {"short_encoder": 526336, "long_encoder": 2099200, "fusion": 525824,
                    "frame_residual": 3150336, "duration_residual": 3150336,
                    "onset_residual": 3150336, "frame_temporal": 1897728,
                    "duration_temporal": 1897728, "onset_temporal": 1897728,
                    "frame_norm": 896, "duration_norm": 896, "onset_norm": 896,
                    "frame_cnn": 387936, "onset_cnn": 387936, "offset_cnn": 387936,
                    "pedal_cnn": 387936, "frame_head": 25432, "velocity_head": 25432,
                    "onset_head": 25432, "offset_head": 25432, "pedal_head": 289,
                    "pedal_onset_head": 289, "pedal_offset_head": 289, "threshold_module": 3}
        self.assertEqual(sum(expected.values()), 19952582)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 19952582)
        for name, count in expected.items():
            self.assertEqual(sum(p.numel() for p in getattr(model, name).parameters()), count, name)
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
        for path in ("frame", "duration", "onset"):
            gru = getattr(model, path + "_temporal")
            self.assertTrue(gru.bidirectional)
            self.assertEqual((gru.num_layers, gru.hidden_size), (2, 224))
            for layer in range(2):
                self.assertGreater(float(getattr(gru, f"weight_hh_l{layer}_reverse").grad.abs().sum()), 0)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0003)
        parameters = [getattr(model, path + "_temporal").weight_ih_l0
                      for path in ("frame", "duration", "onset")]
        before = [p.detach().clone() for p in parameters]
        optimizer.step()
        self.assertTrue(all(not torch.equal(a, b) for a, b in zip(before, parameters)))
        model.threshold_module.requires_grad_(False)
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 19952579)

    def test_output_cnns_receive_only_designated_normalized_gru_context(self):
        model = self.small(feature_width=24, hidden_size=16, head_width=32).eval()
        observed = {}

        def remember(name, *, inputs=False):
            def hook(module, args, result=None):
                observed[name] = args[0] if inputs else result
            return hook

        paths = ("frame", "duration", "onset")
        heads = ("frame", "velocity", "onset", "offset", "pedal", "pedal_onset", "pedal_offset")
        hooks = []
        for path in paths:
            for suffix in ("_residual", "_norm"):
                hooks.append(getattr(model, path + suffix).register_forward_hook(remember(path + suffix)))
            for suffix in ("_residual", "_temporal"):
                hooks.append(getattr(model, path + suffix).register_forward_pre_hook(
                    remember(path + suffix + "_input", inputs=True)))
        for head in ("frame", "onset", "offset", "pedal"):
            hooks.append(getattr(model, head + "_cnn").register_forward_pre_hook(
                remember(head + "_cnn_input", inputs=True)))
            hooks.append(getattr(model, head + "_cnn").register_forward_hook(remember(head + "_cnn")))
        for head in heads:
            hooks.append(getattr(model, head + "_head").register_forward_pre_hook(
                remember(head + "_head_input", inputs=True)))
        outputs = model(torch.randn(1, 3201) * .1)
        for hook in hooks:
            hook.remove()
        for path in paths:
            self.assertIs(observed[path + "_residual_input"], observed["frame_residual_input"])
            self.assertIs(observed[path + "_residual"], observed[path + "_temporal_input"])
            context = observed[path + "_norm"].transpose(1, 2)
            self.assertEqual(context.shape, (1, 32, 11))
            cnn_names = ("offset", "pedal") if path == "duration" else (path,)
            for name in cnn_names:
                torch.testing.assert_close(observed[name + "_cnn_input"], context, rtol=0, atol=0)
        self.assertIs(observed["offset_cnn_input"], observed["pedal_cnn_input"])
        self.assertIs(observed["frame_head_input"], observed["velocity_head_input"])
        for head in heads:
            cnn = "frame" if head in ("frame", "velocity") else "pedal" if head.startswith("pedal") else head
            torch.testing.assert_close(observed[head + "_head_input"], observed[cnn + "_cnn"].transpose(1, 2), rtol=0, atol=0)
            torch.testing.assert_close(outputs[head], getattr(model, head + "_head")(observed[head + "_head_input"]), rtol=0, atol=0)

    def test_independent_parameters_and_per_head_gradients(self):
        model = self.small().eval()
        paths = ("frame", "duration", "onset")
        for suffix in ("_residual", "_temporal", "_norm"):
            groups = [set(id(p) for p in getattr(model, path + suffix).parameters()) for path in paths]
            self.assertTrue(all(groups[a].isdisjoint(groups[b]) for a in range(3) for b in range(a + 1, 3)))
        cnns = ("frame", "onset", "offset", "pedal")
        cnn_ids = [set(id(p) for p in getattr(model, name + "_cnn").parameters()) for name in cnns]
        self.assertTrue(all(cnn_ids[a].isdisjoint(cnn_ids[b]) for a in range(4) for b in range(a + 1, 4)))
        heads = ("frame", "velocity", "onset", "offset", "pedal", "pedal_onset", "pedal_offset")
        wave = torch.randn(1, 3200) * .1
        for head in heads:
            model.zero_grad(set_to_none=True)
            model(wave)[head].square().mean().backward()
            active_path = "frame" if head in ("frame", "velocity") else "onset" if head == "onset" else "duration"
            active_cnn = "frame" if head in ("frame", "velocity") else "pedal" if head.startswith("pedal") else head
            with self.subTest(head=head):
                for name in ("short_encoder", "long_encoder", "fusion"):
                    self.assert_gradients(getattr(model, name), active=True)
                for path in paths:
                    for suffix in ("_residual", "_temporal", "_norm"):
                        self.assert_gradients(getattr(model, path + suffix), active=path == active_path)
                for cnn in cnns:
                    self.assert_gradients(getattr(model, cnn + "_cnn"), active=cnn == active_cnn)
                for other in heads:
                    self.assert_gradients(getattr(model, other + "_head"), active=other == head)

    def test_zero_normalized_gru_context_removes_waveform_influence(self):
        model = self.small(gru_layers=2).eval()
        waves = [torch.randn(1, 3201) * .1 for _ in range(2)]
        affected = {"frame": {"frame", "velocity"}, "onset": {"onset"},
                    "duration": {"offset", "pedal", "pedal_onset", "pedal_offset"}}
        for path, heads in affected.items():
            captured = []
            def capture(module, args):
                captured.append(args[0].detach().clone())
            zero = getattr(model, path + "_norm").register_forward_hook(
                lambda module, args, result: torch.zeros_like(result))
            cnns = ("offset", "pedal") if path == "duration" else (path,)
            hooks = [getattr(model, cnn + "_cnn").register_forward_pre_hook(capture)
                     for cnn in cnns]
            with torch.no_grad():
                first, second = (model(wave) for wave in waves)
            zero.remove()
            for hook in hooks:
                hook.remove()
            self.assertTrue(captured)
            for context in captured:
                self.assertEqual(context.shape, (1, 16, 11))
                self.assertEqual(float(context.abs().sum()), 0)
            for head in first:
                with self.subTest(zeroed_path=path, head=head):
                    if head in heads:
                        torch.testing.assert_close(first[head], second[head], rtol=0, atol=0)
                    else:
                        self.assertFalse(torch.equal(first[head], second[head]))

    def test_each_gru_reaches_only_its_own_heads(self):
        model = self.small().eval()
        wave = torch.randn(1, 3201) * .1
        with torch.no_grad():
            original = model(wave)
        for path, heads in (("frame", {"frame", "velocity"}), ("onset", {"onset"}),
                            ("duration", {"offset", "pedal", "pedal_onset", "pedal_offset"})):
            hook = getattr(model, path + "_temporal").register_forward_hook(
                lambda module, args, result: (torch.zeros_like(result[0]), result[1]))
            with torch.no_grad():
                altered = model(wave)
            hook.remove()
            for head in original:
                if head in heads:
                    self.assertFalse(torch.equal(original[head], altered[head]), (path, head))
                else:
                    torch.testing.assert_close(original[head], altered[head], rtol=0, atol=0)

    def test_internal_residual_additions_are_preserved(self):
        model = self.small().eval()
        features = torch.randn(1, 11, 16, requires_grad=True)
        for path in ("frame", "duration", "onset"):
            block = getattr(model, path + "_residual")[0]
            zero = block.convolution.register_forward_hook(
                lambda module, args, result: torch.zeros_like(result))
            result = block(features)
            zero.remove()
            torch.testing.assert_close(result, torch.nn.functional.gelu(features), rtol=0, atol=0)
            gradient = torch.autograd.grad(result.square().mean(), features)[0]
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(float(gradient.abs().sum()), 0)

    def test_full_spectra_amplitude_and_short_odd_inputs(self):
        model = self.small().eval()
        time = torch.arange(32000) / 16000
        wave = (.2 * torch.sin(2 * torch.pi * 437.5 * time))[None]
        for method, bins, peak in ((model.short_spectrum, 1025, 56), (model.long_spectrum, 4097, 224)):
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
                           residual_blocks=2, short_fft=1024, long_fft=4096).eval()
        for path in ("frame", "duration", "onset"):
            self.assertEqual(len(getattr(model, path + "_residual")), 2)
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
        for absent in ("event_width", "event_fan_layers", "fan_window", "fft_size"):
            self.assertNotIn(absent, model.config)
            self.assertFalse(any("fan" in name for name in model.state_dict()))

    def test_invalid_options_fixed_timing_and_older_model_isolation(self):
        for options in ({"feature_width": 17}, {"head_width": 12}, {"head_width": 17},
                        {"hidden_size": 10}, {"gru_layers": 0}, {"gru_layers": True},
                        {"residual_blocks": 0}, {"residual_blocks": True}, {"long_fft": 1024},
                        {"short_fft": 3000}, {"hop_length": 160}, {"release_frames": 1},
                        {"note_duration": "key_release"}, {"rnn_backend": "other"}, {"dropout": 1.}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.small(**options)
        for name in ("event_width", "event_fan_layers", "fan_window", "fft_size"):
            with self.assertRaises(TypeError):
                self.small(**{name: 16})
        model = self.small()
        for metadata in ({"hop_length": 160}, {"sample_rate": 44100},
                         {"training_config": {"hop_length": 160}}):
            with self.assertRaises(ValueError):
                validate_checkpoint_timing(metadata, model)
        wave = torch.randn(1, 3201) * .1
        for old in (DualGRUSustainPianoNet(feature_width=16, hidden_size=8, head_width=16,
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
