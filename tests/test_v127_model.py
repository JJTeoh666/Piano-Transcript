"""V12.7 direct CNN event features, FAN-free configuration and legacy graphs."""

import io
import unittest

import torch
from torch import nn

from piano_ml.model import (DEFAULT_ARCHITECTURE, FIVE_SCORE_ARCHITECTURES,
                            V127_ARCHITECTURE, DirectCNNHeadSustainPianoNet,
                            DirectLinearHeadFANSustainPianoNet,
                            LinearPreGRUFANSustainPianoNet, FourierAnalysisLayer,
                            LinearSpectralEncoder, build_model,
                            checkpoint_format_version, default_selection_metric,
                            model_config)
from tests import test_v124_model as v124
from tests import test_v125_model as v125


class V127ModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    @staticmethod
    def small(**options):
        config = dict(feature_width=16, hidden_size=8, gru_layers=1,
                      dropout=0, rnn_backend="native")
        config.update(options)
        return DirectCNNHeadSustainPianoNet(**config)

    objective = staticmethod(v124.V124ModelTest.objective)
    assert_gradients = v125.V125ModelTest.assert_gradients
    test_spectrum_amplitude_context_alignment_and_mixed_precision = (
        v124.V124ModelTest.test_spectrum_amplitude_context_alignment_and_mixed_precision)
    test_linear_encoders_process_frames_independently = (
        v125.V125ModelTest.test_linear_encoders_process_frames_independently)

    def test_default_budget_alignment_all_gradients_and_optimizer(self):
        torch.manual_seed(127)
        model = DirectCNNHeadSustainPianoNet(rnn_backend="native")
        self.assertEqual(model.architecture, V127_ARCHITECTURE)
        self.assertEqual(model.model_version, "12.7")
        self.assertIn(V127_ARCHITECTURE, FIVE_SCORE_ARCHITECTURES)
        self.assertEqual(default_selection_metric(V127_ARCHITECTURE), "avgf_loss")
        self.assertEqual(checkpoint_format_version(V127_ARCHITECTURE), 22)
        self.assertEqual(model.threshold_module.betas, (1, 2, 3, 4, 5))
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 20058318)
        expected = {"short_encoder": 699040, "long_encoder": 2788000,
                    "fusion": 926840, "pre_gru_residual": 5554920,
                    "parallel_residual": 5554920, "temporal": 4169760,
                    "sequence_norm": 1360, "frame_head": 59928,
                    "velocity_head": 59928, "onset_head": 119768,
                    "offset_head": 119768, "pedal_head": 1361,
                    "pedal_onset_head": 1361, "pedal_offset_head": 1361,
                    "threshold_module": 3}
        for name, count in expected.items():
            self.assertEqual(sum(parameter.numel() for parameter in getattr(model, name).parameters()),
                             count, name)
        for absent in ("event_fan", "event_skip", "frame_cnn", "onset_cnn", "offset_cnn", "pedal_cnn"):
            self.assertFalse(hasattr(model, absent))
            self.assertFalse(any(key.startswith(absent + ".") for key in model.state_dict()))
        self.assertFalse(any(isinstance(module, FourierAnalysisLayer) for module in model.modules()))
        for absent in ("event_width", "event_fan_layers", "fan_window"):
            self.assertNotIn(absent, model_config(model))
        for encoder, bins in ((model.short_encoder, 1025), (model.long_encoder, 4097)):
            self.assertIsInstance(encoder, LinearSpectralEncoder)
            self.assertEqual([type(layer) for layer in encoder.projection],
                             [nn.Linear, nn.LayerNorm, nn.GELU, nn.Dropout])
            self.assertEqual(encoder.projection[0].in_features, bins)
            self.assertEqual(encoder.projection[0].out_features, 680)
        self.assertEqual(model.temporal.hidden_size, 340)
        self.assertEqual(model.temporal.num_layers, 2)
        self.assertTrue(model.temporal.bidirectional)
        observed = {}

        def remember(name):
            def hook(module, args):
                observed[name] = tuple(args[0].shape)
            return hook

        names = ("short_encoder", "long_encoder", "temporal", "parallel_residual",
                 "frame_head", "velocity_head", "onset_head", "offset_head", "pedal_head",
                 "pedal_onset_head", "pedal_offset_head")
        hooks = [getattr(model, name).register_forward_pre_hook(remember(name)) for name in names]
        outputs = model(torch.randn(1, 64000) * .1)
        for hook in hooks:
            hook.remove()
        self.assertEqual(observed["short_encoder"], (1, 1, 1025, 201))
        self.assertEqual(observed["long_encoder"], (1, 1, 4097, 201))
        for name in ("temporal", "parallel_residual", "frame_head", "velocity_head"):
            self.assertEqual(observed[name], (1, 201, 680))
        for name in ("onset_head", "offset_head", "pedal_head", "pedal_onset_head", "pedal_offset_head"):
            self.assertEqual(observed[name], (1, 201, 1360))
        self.assertEqual(set(outputs), {"frame", "velocity", "onset", "offset", "pedal",
                                        "pedal_onset", "pedal_offset"})
        for name, value in outputs.items():
            self.assertEqual(value.shape, (1, 201, 1 if name.startswith("pedal") else 88))
        self.objective(model, outputs).backward()
        for name, parameter in model.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
                self.assertGreater(float(parameter.grad.abs().sum()), 0)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        tracked = (model.short_encoder.projection[0].weight,
                   model.long_encoder.projection[0].weight,
                   model.parallel_residual.convolution[0].weight,
                   model.frame_head.weight, model.onset_head.weight)
        before = [parameter.detach().clone() for parameter in tracked]
        optimizer.step()
        self.assertTrue(all(not torch.equal(previous, current)
                            for previous, current in zip(before, tracked)))

    def test_heads_read_normalized_gru_and_raw_right_cnn_directly(self):
        model = self.small(feature_width=24, hidden_size=16).eval()
        observed = {}

        def output(name):
            def hook(module, args, value):
                observed[name] = value
            return hook

        def input_tensor(name):
            def hook(module, args):
                observed[name] = args[0]
            return hook

        hooks = [model.pre_gru_residual.register_forward_hook(output("left")),
                 model.temporal.register_forward_pre_hook(input_tensor("gru_input")),
                 model.parallel_residual.register_forward_hook(output("right")),
                 model.sequence_norm.register_forward_hook(output("sequence"))]
        heads = ("frame", "velocity", "onset", "offset", "pedal", "pedal_onset", "pedal_offset")
        hooks += [getattr(model, name + "_head").register_forward_pre_hook(input_tensor(name))
                  for name in heads]
        result = model(torch.randn(1, 3201) * .1)
        for hook in hooks:
            hook.remove()
        self.assertIs(observed["left"], observed["gru_input"])
        for name in ("frame", "velocity"):
            self.assertIs(observed[name], observed["sequence"])
        context = torch.cat((observed["sequence"], observed["right"]), dim=-1)
        self.assertEqual(context.shape[-1], 56)
        for name in heads[2:]:
            self.assertIs(observed[name], observed["onset"])
            torch.testing.assert_close(observed[name], context, atol=0, rtol=0)
        for name in heads:
            head = getattr(model, name + "_head")
            self.assertIs(type(head), nn.Linear)
            torch.testing.assert_close(result[name], head(observed[name]), atol=0, rtol=0)

    def test_each_head_has_independent_gradients_and_correct_shared_paths(self):
        model = self.small().eval()
        wave = torch.randn(1, 3200) * .1
        heads = ("frame", "velocity", "onset", "offset", "pedal", "pedal_onset", "pedal_offset")
        self.assertEqual(len({getattr(model, name + "_head").weight.data_ptr()
                              for name in heads}), len(heads))
        for name in heads:
            with self.subTest(head=name):
                model.zero_grad(set_to_none=True)
                model(wave)[name].square().mean().backward()
                for other in heads:
                    self.assert_gradients(getattr(model, other + "_head"), active=other == name)
                for branch in (model.short_encoder, model.long_encoder, model.fusion,
                               model.pre_gru_residual, model.temporal, model.sequence_norm):
                    self.assert_gradients(branch, active=True)
                self.assert_gradients(model.parallel_residual, active=name not in ("frame", "velocity"))

    def test_frame_velocity_ignore_right_context_and_events_use_it(self):
        model = self.small().eval()
        wave = torch.randn(1, 3200) * .1
        with torch.no_grad():
            expected = model(wave)
            hook = model.parallel_residual.register_forward_hook(lambda module, args, value: value * 0)
            without_right = model(wave)
            hook.remove()
        for name in expected:
            if name in ("frame", "velocity"):
                torch.testing.assert_close(expected[name], without_right[name], atol=0, rtol=0)
            else:
                self.assertFalse(torch.equal(expected[name], without_right[name]), name)

    def test_custom_checkpoint_roundtrip_omits_fan_options(self):
        model = self.small(feature_width=24, hidden_size=16, gru_layers=2,
                           residual_blocks=2, short_fft=1024, long_fft=4096).eval()
        config = model_config(model)
        self.assertEqual(config["architecture"], V127_ARCHITECTURE)
        self.assertEqual(config["note_duration"], "sustain_extended")
        for absent in ("event_width", "event_fan_layers", "fan_window"):
            self.assertNotIn(absent, config)
        self.assertEqual(len(model.pre_gru_residual), 2)
        self.assertEqual(model.frame_head.weight.shape, (88, 32))
        self.assertEqual(model.onset_head.weight.shape, (88, 56))
        buffer = io.BytesIO()
        torch.save({"model_config": config, "model": model.state_dict()}, buffer)
        buffer.seek(0)
        saved = torch.load(buffer, weights_only=True)
        restored = build_model(saved["model_config"]).eval()
        restored.load_state_dict(saved["model"], strict=True)
        wave = torch.randn(1, 3201) * .1
        with torch.no_grad():
            expected, actual = model(wave), restored(wave)
        for name in expected:
            torch.testing.assert_close(expected[name], actual[name], atol=0, rtol=0)

    def test_invalid_dimensions_and_fan_options_are_rejected(self):
        for options in ({"feature_width": 17}, {"hidden_size": 10}, {"gru_layers": 0},
                        {"long_fft": 3000}, {"long_fft": 1024}, {"short_fft": 3000},
                        {"residual_blocks": 0}, {"note_duration": "key_release"},
                        {"rnn_backend": "other"}, {"release_frames": 1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.small(**options)
        for options in ({"event_width": 16}, {"event_fan_layers": 2}, {"fan_window": 8192}):
            with self.subTest(options=options), self.assertRaises(TypeError):
                self.small(**options)
            with self.assertRaises(TypeError):
                build_model(dict(architecture=V127_ARCHITECTURE, **options))

    def test_older_models_retain_fan_and_original_budgets(self):
        for cls, count in ((DirectLinearHeadFANSustainPianoNet, 20057206),
                           (LinearPreGRUFANSustainPianoNet, 20243718)):
            with torch.device("meta"):
                model = cls()
            self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), count)
            self.assertTrue(hasattr(model, "event_fan"))
            self.assertTrue(hasattr(model, "event_skip"))
            self.assertIn("event_width", model_config(model))
            self.assertIn("event_fan_layers", model_config(model))


if __name__ == "__main__":
    unittest.main()
