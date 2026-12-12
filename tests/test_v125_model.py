"""V12.5 linear FFT frontends, projected FAN residual and legacy regressions."""

import io
import unittest

import torch
from torch import nn

from piano_ml.model import (FIVE_SCORE_ARCHITECTURES,
                            V125_ARCHITECTURE, LinearPreGRUFANSustainPianoNet,
                            LinearSpectralEncoder, PreGRUFANSustainPianoNet,
                            CompactSpectralEncoder, build_model,
                            checkpoint_format_version, default_selection_metric,
                            model_config)
from tests import test_v124_model as v124


class V125ModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    @staticmethod
    def small(**options):
        config = dict(feature_width=16, hidden_size=8, gru_layers=1,
                      event_width=16, event_fan_layers=2, dropout=0,
                      rnn_backend="native")
        config.update(options)
        return LinearPreGRUFANSustainPianoNet(**config)

    objective = staticmethod(v124.V124ModelTest.objective)
    test_spectrum_amplitude_context_alignment_and_mixed_precision = (
        v124.V124ModelTest.test_spectrum_amplitude_context_alignment_and_mixed_precision)
    test_invalid_options = v124.V124ModelTest.test_invalid_options

    def assert_gradients(self, module, *, active):
        gradients = [parameter.grad for parameter in module.parameters()]
        if active:
            self.assertTrue(all(value is not None and torch.isfinite(value).all()
                                for value in gradients))
            self.assertGreater(sum(float(value.abs().sum()) for value in gradients), 0)
        else:
            self.assertTrue(all(value is None for value in gradients))

    def test_default_budget_alignment_gradients_and_optimizer(self):
        torch.manual_seed(125)
        model = LinearPreGRUFANSustainPianoNet(rnn_backend="native")
        self.assertEqual(model.architecture, V125_ARCHITECTURE)
        self.assertEqual(model.model_version, "12.5")
        self.assertIn(V125_ARCHITECTURE, FIVE_SCORE_ARCHITECTURES)
        self.assertEqual(default_selection_metric(V125_ARCHITECTURE), "avgf_loss")
        self.assertEqual(checkpoint_format_version(V125_ARCHITECTURE), 20)
        self.assertEqual(model.threshold_module.betas, (1, 2, 3, 4, 5))
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 20243718)
        expected = {"short_encoder": 625024, "long_encoder": 2492800,
                    "fusion": 741152, "pre_gru_residual": 4441440,
                    "parallel_residual": 4441440, "temporal": 3334272,
                    "sequence_norm": 1216, "frame_cnn": 1110816,
                    "frame_head": 53592, "velocity_head": 53592,
                    "event_fan": 210672, "event_skip": 185136,
                    "onset_cnn": 832656, "offset_cnn": 832656,
                    "pedal_cnn": 832656, "onset_head": 26840,
                    "offset_head": 26840, "pedal_head": 305,
                    "pedal_onset_head": 305, "pedal_offset_head": 305,
                    "threshold_module": 3}
        for name, count in expected.items():
            self.assertEqual(sum(parameter.numel() for parameter in getattr(model, name).parameters()),
                             count, name)
        for encoder, bands in ((model.short_encoder, 1025), (model.long_encoder, 4097)):
            self.assertIsInstance(encoder, LinearSpectralEncoder)
            self.assertEqual([type(layer) for layer in encoder.projection],
                             [nn.Linear, nn.LayerNorm, nn.GELU, nn.Dropout])
            self.assertEqual(encoder.projection[0].in_features, bands)
            self.assertEqual(encoder.projection[0].out_features, 608)
            self.assertFalse(any(isinstance(layer, (nn.Conv1d, nn.Conv2d, nn.MaxPool1d,
                                                    nn.MaxPool2d, nn.AvgPool1d, nn.AvgPool2d))
                                 for layer in encoder.modules()))
        self.assertEqual(model.event_skip.in_features, 608)
        self.assertEqual(model.event_skip.out_features, 304)
        self.assertIsNotNone(model.event_skip.bias)
        self.assertEqual(model.temporal.hidden_size, 304)
        self.assertEqual(model.temporal.num_layers, 2)
        self.assertTrue(model.temporal.bidirectional)
        observed = {}

        def remember(name):
            def hook(module, args):
                observed[name] = tuple(args[0].shape)
            return hook

        hooks = [getattr(model, name).register_forward_pre_hook(remember(name))
                 for name in ("short_encoder", "long_encoder", "temporal", "event_fan",
                              "event_skip", "frame_cnn", "onset_cnn", "offset_cnn", "pedal_cnn")]
        outputs = model(torch.randn(1, 64000) * .1)
        for hook in hooks:
            hook.remove()
        self.assertEqual(observed["short_encoder"], (1, 1, 1025, 201))
        self.assertEqual(observed["long_encoder"], (1, 1, 4097, 201))
        for name in ("temporal", "event_fan", "event_skip"):
            self.assertEqual(observed[name], (1, 201, 608))
        self.assertEqual(observed["frame_cnn"], (1, 608, 201))
        for name in ("onset_cnn", "offset_cnn", "pedal_cnn"):
            self.assertEqual(observed[name], (1, 912, 201))
        self.assertEqual(set(outputs), {"frame", "velocity", "onset", "offset", "pedal",
                                        "pedal_onset", "pedal_offset"})
        for head, output in outputs.items():
            self.assertEqual(output.shape, (1, 201, 1 if head.startswith("pedal") else 88))
        self.objective(model, outputs).backward()
        for name, parameter in model.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
                self.assertGreater(float(parameter.grad.abs().sum()), 0)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        previous = {name: getattr(model, name).projection[0].weight.detach().clone()
                    for name in ("short_encoder", "long_encoder")}
        previous_skip = model.event_skip.weight.detach().clone()
        optimizer.step()
        for name, value in previous.items():
            self.assertFalse(torch.equal(value, getattr(model, name).projection[0].weight))
        self.assertFalse(torch.equal(previous_skip, model.event_skip.weight))

    def test_linear_encoders_process_frames_independently(self):
        encoder = LinearSpectralEncoder(17, 16, 0).eval()
        spectrum = torch.rand(2, 1, 17, 7)
        expected = encoder(spectrum)
        changed = spectrum.clone()
        changed[:, :, :, 3] += torch.rand(2, 1, 17)
        actual = encoder(changed)
        self.assertEqual(expected.shape, (2, 7, 16))
        torch.testing.assert_close(expected[:, :3], actual[:, :3], atol=0, rtol=0)
        torch.testing.assert_close(expected[:, 4:], actual[:, 4:], atol=0, rtol=0)
        self.assertFalse(torch.equal(expected[:, 3], actual[:, 3]))

    def test_projected_residual_receives_raw_right_features_and_adds_before_concat(self):
        model = self.small(feature_width=24, hidden_size=12).eval()
        observed = {}

        def output(name):
            def hook(module, args, value):
                observed[name] = value
            return hook

        def input_tensor(name):
            def hook(module, args):
                observed[name] = args[0]
            return hook

        hooks = [model.parallel_residual.register_forward_hook(output("right")),
                 model.pre_gru_residual.register_forward_hook(output("left")),
                 model.temporal.register_forward_pre_hook(input_tensor("gru_input")),
                 model.sequence_norm.register_forward_hook(output("sequence")),
                 model.event_fan.register_forward_pre_hook(input_tensor("fan_input")),
                 model.event_skip.register_forward_pre_hook(input_tensor("skip_input")),
                 model.event_fan.register_forward_hook(output("fan")),
                 model.event_skip.register_forward_hook(output("skip"))]
        hooks += [getattr(model, name).register_forward_pre_hook(input_tensor(name))
                  for name in ("onset_cnn", "offset_cnn", "pedal_cnn")]
        model(torch.randn(1, 3201) * .1)
        for hook in hooks:
            hook.remove()
        self.assertIs(observed["left"], observed["gru_input"])
        self.assertIs(observed["right"], observed["fan_input"])
        self.assertIs(observed["right"], observed["skip_input"])
        context = torch.cat((observed["sequence"], observed["fan"] + observed["skip"]), dim=-1)
        for name in ("onset_cnn", "offset_cnn", "pedal_cnn"):
            torch.testing.assert_close(observed[name], context.transpose(1, 2), atol=0, rtol=0)

    def test_disabling_each_residual_contribution_preserves_the_other_and_its_gradients(self):
        model = self.small().eval()
        features = torch.randn(1, 11, 16)
        for disabled, remaining in ((model.event_fan, model.event_skip),
                                    (model.event_skip, model.event_fan)):
            with self.subTest(disabled=type(disabled).__name__):
                model.zero_grad(set_to_none=True)
                hook = disabled.register_forward_hook(lambda module, args, value: value * 0)
                context = model._event_context(features)
                hook.remove()
                expected = remaining(model.parallel_residual(features))
                torch.testing.assert_close(context, expected, atol=0, rtol=0)
                (context * torch.randn_like(context)).sum().backward()
                self.assertTrue(all(parameter.grad is not None
                                    and torch.count_nonzero(parameter.grad) == 0
                                    for parameter in disabled.parameters()))
                self.assert_gradients(remaining, active=True)
                self.assert_gradients(model.parallel_residual, active=True)
                self.assert_gradients(model.temporal, active=False)

    def test_task_gradients_reach_both_event_paths_and_keep_cnns_independent(self):
        model = self.small().eval()
        wave = torch.randn(1, 3200) * .1
        branches = {"onset": model.onset_cnn, "offset": model.offset_cnn, "pedal": model.pedal_cnn}
        self.assertEqual(len({branch[0].weight.data_ptr() for branch in branches.values()}), 3)
        for task in branches:
            with self.subTest(task=task):
                model.zero_grad(set_to_none=True)
                outputs = model(wave)
                sum(value.square().mean() for head, value in outputs.items()
                    if head == task or (task == "pedal" and head.startswith("pedal"))).backward()
                for name, branch in branches.items():
                    self.assert_gradients(branch, active=name == task)
                for branch in (model.short_encoder, model.long_encoder, model.fusion,
                               model.pre_gru_residual, model.temporal, model.sequence_norm,
                               model.parallel_residual, model.event_fan, model.event_skip):
                    self.assert_gradients(branch, active=True)
                for branch in (model.frame_cnn, model.frame_head, model.velocity_head):
                    self.assert_gradients(branch, active=False)

    def test_frame_and_velocity_do_not_reach_event_residual(self):
        model = self.small().eval()
        wave = torch.randn(1, 3200) * .1
        for head in ("frame", "velocity"):
            model.zero_grad(set_to_none=True)
            model(wave)[head].square().mean().backward()
            for branch in (model.parallel_residual, model.event_fan, model.event_skip,
                           model.onset_cnn, model.offset_cnn, model.pedal_cnn):
                self.assert_gradients(branch, active=False)
            for branch in (model.short_encoder, model.long_encoder, model.fusion,
                           model.pre_gru_residual, model.temporal, model.frame_cnn):
                self.assert_gradients(branch, active=True)
        with torch.no_grad():
            expected = model(wave)
            hook = model.event_skip.register_forward_hook(lambda module, args, value: value * 0)
            no_skip = model(wave)
            hook.remove()
        for head in expected:
            if head in ("frame", "velocity"):
                torch.testing.assert_close(expected[head], no_skip[head], atol=0, rtol=0)
            else:
                self.assertFalse(torch.equal(expected[head], no_skip[head]), head)

    def test_checkpoint_roundtrip_nondefault_dimensions_and_v124_graph(self):
        model = self.small(feature_width=24, hidden_size=12, event_width=24, gru_layers=2,
                           event_fan_layers=3, residual_blocks=2,
                           short_fft=1024, long_fft=4096).eval()
        config = model_config(model)
        self.assertEqual(config["architecture"], V125_ARCHITECTURE)
        self.assertEqual(config["note_duration"], "sustain_extended")
        self.assertEqual(config["event_width"], 24)
        self.assertEqual(config["event_fan_layers"], 3)
        self.assertEqual(config["residual_blocks"], 2)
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
        for head in expected:
            torch.testing.assert_close(expected[head], actual[head], atol=0, rtol=0)
        with torch.device("meta"):
            legacy = PreGRUFANSustainPianoNet()
        self.assertEqual(sum(parameter.numel() for parameter in legacy.parameters()), 19909894)
        self.assertIsInstance(legacy.short_encoder, CompactSpectralEncoder)
        self.assertIsInstance(legacy.long_encoder, CompactSpectralEncoder)
        self.assertFalse(hasattr(legacy, "event_skip"))


if __name__ == "__main__":
    unittest.main()
