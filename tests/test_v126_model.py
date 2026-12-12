"""V12.6 direct linear heads, FAN residual, aligned FFTs and legacy graphs."""

import io
import unittest

import torch
from torch import nn

from piano_ml.model import (FIVE_SCORE_ARCHITECTURES,
                            V126_ARCHITECTURE, DirectLinearHeadFANSustainPianoNet,
                            LinearPreGRUFANSustainPianoNet, PreGRUFANSustainPianoNet,
                            LinearSpectralEncoder, build_model, checkpoint_format_version,
                            default_selection_metric, model_config)
from tests import test_v124_model as v124
from tests import test_v125_model as v125


class V126ModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    @staticmethod
    def small(**options):
        config = dict(feature_width=16, hidden_size=8, gru_layers=1,
                      event_width=16, event_fan_layers=2, dropout=0,
                      rnn_backend="native")
        config.update(options)
        return DirectLinearHeadFANSustainPianoNet(**config)

    objective = staticmethod(v124.V124ModelTest.objective)
    assert_gradients = v125.V125ModelTest.assert_gradients
    test_spectrum_amplitude_context_alignment_and_mixed_precision = (
        v124.V124ModelTest.test_spectrum_amplitude_context_alignment_and_mixed_precision)
    test_invalid_options = v124.V124ModelTest.test_invalid_options
    test_linear_encoders_process_frames_independently = (
        v125.V125ModelTest.test_linear_encoders_process_frames_independently)
    test_disabling_each_residual_contribution_preserves_the_other_and_its_gradients = (
        v125.V125ModelTest.test_disabling_each_residual_contribution_preserves_the_other_and_its_gradients)

    def test_default_budget_alignment_all_gradients_and_optimizer(self):
        torch.manual_seed(126)
        model = DirectLinearHeadFANSustainPianoNet(rnn_backend="native")
        self.assertEqual(model.architecture, V126_ARCHITECTURE)
        self.assertEqual(model.model_version, "12.6")
        self.assertIn(V126_ARCHITECTURE, FIVE_SCORE_ARCHITECTURES)
        self.assertEqual(default_selection_metric(V126_ARCHITECTURE), "avgf_loss")
        self.assertEqual(checkpoint_format_version(V126_ARCHITECTURE), 21)
        self.assertEqual(model.threshold_module.betas, (1, 2, 3, 4, 5))
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 20057206)
        expected = {"short_encoder": 690816, "long_encoder": 2755200,
                    "fusion": 905184, "pre_gru_residual": 5425056,
                    "parallel_residual": 5425056, "temporal": 4072320,
                    "sequence_norm": 1344, "frame_head": 59224,
                    "velocity_head": 59224, "event_fan": 257040,
                    "event_skip": 226128, "onset_head": 88792,
                    "offset_head": 88792, "pedal_head": 1009,
                    "pedal_onset_head": 1009, "pedal_offset_head": 1009,
                    "threshold_module": 3}
        for name, count in expected.items():
            self.assertEqual(sum(parameter.numel() for parameter in getattr(model, name).parameters()),
                             count, name)
        for absent in ("frame_cnn", "onset_cnn", "offset_cnn", "pedal_cnn"):
            self.assertFalse(hasattr(model, absent))
            self.assertFalse(any(key.startswith(absent + ".") for key in model.state_dict()))
        for encoder, bins in ((model.short_encoder, 1025), (model.long_encoder, 4097)):
            self.assertIsInstance(encoder, LinearSpectralEncoder)
            self.assertEqual([type(layer) for layer in encoder.projection],
                             [nn.Linear, nn.LayerNorm, nn.GELU, nn.Dropout])
            self.assertEqual(encoder.projection[0].in_features, bins)
            self.assertEqual(encoder.projection[0].out_features, 672)
        self.assertEqual(model.temporal.hidden_size, 336)
        self.assertEqual(model.temporal.num_layers, 2)
        self.assertTrue(model.temporal.bidirectional)
        self.assertEqual((model.event_skip.in_features, model.event_skip.out_features), (672, 336))
        self.assertIsNotNone(model.event_skip.bias)
        observed = {}

        def remember(name):
            def hook(module, args):
                observed[name] = tuple(args[0].shape)
            return hook

        names = ("short_encoder", "long_encoder", "temporal", "event_fan", "event_skip",
                 "frame_head", "velocity_head", "onset_head", "offset_head", "pedal_head",
                 "pedal_onset_head", "pedal_offset_head")
        hooks = [getattr(model, name).register_forward_pre_hook(remember(name)) for name in names]
        outputs = model(torch.randn(1, 64000) * .1)
        for hook in hooks:
            hook.remove()
        self.assertEqual(observed["short_encoder"], (1, 1, 1025, 201))
        self.assertEqual(observed["long_encoder"], (1, 1, 4097, 201))
        for name in ("temporal", "event_fan", "event_skip", "frame_head", "velocity_head"):
            self.assertEqual(observed[name], (1, 201, 672))
        for name in ("onset_head", "offset_head", "pedal_head", "pedal_onset_head", "pedal_offset_head"):
            self.assertEqual(observed[name], (1, 201, 1008))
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
                   model.long_encoder.projection[0].weight, model.event_skip.weight,
                   model.frame_head.weight, model.onset_head.weight)
        before = [parameter.detach().clone() for parameter in tracked]
        optimizer.step()
        self.assertTrue(all(not torch.equal(previous, current)
                            for previous, current in zip(before, tracked)))

    def test_heads_read_normalized_gru_and_exact_residual_concat_directly(self):
        model = self.small(feature_width=24, hidden_size=16, event_width=16).eval()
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
                 model.sequence_norm.register_forward_hook(output("sequence")),
                 model.event_fan.register_forward_pre_hook(input_tensor("fan_input")),
                 model.event_skip.register_forward_pre_hook(input_tensor("skip_input")),
                 model.event_fan.register_forward_hook(output("fan")),
                 model.event_skip.register_forward_hook(output("skip"))]
        head_names = ("frame", "velocity", "onset", "offset", "pedal", "pedal_onset", "pedal_offset")
        hooks += [getattr(model, name + "_head").register_forward_pre_hook(input_tensor(name))
                  for name in head_names]
        result = model(torch.randn(1, 3201) * .1)
        for hook in hooks:
            hook.remove()
        self.assertIs(observed["left"], observed["gru_input"])
        self.assertIs(observed["right"], observed["fan_input"])
        self.assertIs(observed["right"], observed["skip_input"])
        for name in ("frame", "velocity"):
            self.assertIs(observed[name], observed["sequence"])
        context = torch.cat((observed["sequence"], observed["fan"] + observed["skip"]), dim=-1)
        for name in head_names[2:]:
            self.assertIs(observed[name], observed["onset"])
            torch.testing.assert_close(observed[name], context, atol=0, rtol=0)
        for name in head_names:
            head = getattr(model, name + "_head")
            self.assertIs(type(head), nn.Linear)
            torch.testing.assert_close(result[name], head(observed[name]), atol=0, rtol=0)

    def test_each_output_head_has_independent_gradients_and_correct_shared_paths(self):
        model = self.small().eval()
        wave = torch.randn(1, 3200) * .1
        head_names = ("frame", "velocity", "onset", "offset", "pedal", "pedal_onset", "pedal_offset")
        self.assertEqual(len({getattr(model, name + "_head").weight.data_ptr()
                              for name in head_names}), len(head_names))
        for name in head_names:
            with self.subTest(head=name):
                model.zero_grad(set_to_none=True)
                model(wave)[name].square().mean().backward()
                for other in head_names:
                    self.assert_gradients(getattr(model, other + "_head"), active=other == name)
                for branch in (model.short_encoder, model.long_encoder, model.fusion,
                               model.pre_gru_residual, model.temporal, model.sequence_norm):
                    self.assert_gradients(branch, active=True)
                for branch in (model.parallel_residual, model.event_fan, model.event_skip):
                    self.assert_gradients(branch, active=name not in ("frame", "velocity"))

    def test_frame_velocity_ignore_event_context_and_skip_changes_event_heads(self):
        model = self.small().eval()
        wave = torch.randn(1, 3200) * .1
        with torch.no_grad():
            expected = model(wave)
            hook = model.event_skip.register_forward_hook(lambda module, args, value: value * 0)
            without_skip = model(wave)
            hook.remove()
            hook = model.event_fan.register_forward_hook(lambda module, args, value: value * 0)
            without_fan = model(wave)
            hook.remove()
        for actual in (without_skip, without_fan):
            for name in expected:
                if name in ("frame", "velocity"):
                    torch.testing.assert_close(expected[name], actual[name], atol=0, rtol=0)
                else:
                    self.assertFalse(torch.equal(expected[name], actual[name]), name)

    def test_custom_checkpoint_roundtrip_and_preserved_legacy_budgets(self):
        model = self.small(feature_width=24, hidden_size=16, event_width=24, gru_layers=2,
                           event_fan_layers=3, residual_blocks=2,
                           short_fft=1024, long_fft=4096).eval()
        config = model_config(model)
        self.assertEqual(config["architecture"], V126_ARCHITECTURE)
        self.assertEqual(config["note_duration"], "sustain_extended")
        self.assertEqual(config["event_width"], 24)
        self.assertEqual(config["event_fan_layers"], 3)
        self.assertEqual(len(model.pre_gru_residual), 2)
        self.assertEqual(model.frame_head.weight.shape, (88, 32))
        self.assertEqual(model.onset_head.weight.shape, (88, 56))
        self.assertEqual(model.event_skip.weight.shape, (24, 24))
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
        for cls, count in ((LinearPreGRUFANSustainPianoNet, 20243718),
                           (PreGRUFANSustainPianoNet, 19909894)):
            with torch.device("meta"):
                legacy = cls()
            self.assertEqual(sum(parameter.numel() for parameter in legacy.parameters()), count)
            for name in ("frame_cnn", "onset_cnn", "offset_cnn", "pedal_cnn"):
                self.assertTrue(hasattr(legacy, name))
                self.assertTrue(any(key.startswith(name + ".") for key in legacy.state_dict()))


if __name__ == "__main__":
    unittest.main()
