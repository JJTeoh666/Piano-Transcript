"""V13's exact budget, independent recurrent paths and concatenated bypasses."""

import io
import unittest

import torch
from torch import nn

from piano_ml import model as models
from piano_ml.model import (DualGRUSustainPianoNet, V13_ARCHITECTURE, build_model,
                            DirectCNNHeadSustainPianoNet, DirectCNNHead10msSustainPianoNet,
                            LongSTFTDirectCNNHeadSustainPianoNet, model_config)
from piano_ml.timing import model_hop_length, validate_checkpoint_timing
from tests import test_v127_model as v127


class V13ModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    @staticmethod
    def small(**changes):
        options = dict(feature_width=16, hidden_size=8, head_width=16,
                       gru_layers=1, dropout=0., rnn_backend="native")
        return DualGRUSustainPianoNet(**{**options, **changes})

    assert_gradients = v127.V127ModelTest.assert_gradients

    def test_exact_default_budget_four_second_gradients_and_optimizer(self):
        torch.manual_seed(13)
        model = DualGRUSustainPianoNet(rnn_backend="native")
        self.assertEqual(model.architecture, models.V13_ARCHITECTURE)
        self.assertEqual(model.model_version, "13")
        self.assertEqual(models.checkpoint_format_version(V13_ARCHITECTURE), 25)
        self.assertEqual(models.default_selection_metric(V13_ARCHITECTURE), "avgf_loss")
        self.assertEqual(model.threshold_module.betas, (1, 2, 3, 4, 5))
        expected = {"short_encoder": 592128, "long_encoder": 2361600, "fusion": 665280,
                    "left_residual": 3986496, "right_residual": 3986496,
                    "frame_temporal": 2463744, "event_temporal": 2463744,
                    "frame_norm": 1024, "event_norm": 1024,
                    "frame_cnn": 836352, "onset_cnn": 836352, "offset_cnn": 836352,
                    "pedal_cnn": 836352, "frame_head": 22616, "velocity_head": 22616,
                    "onset_head": 22616, "offset_head": 22616, "pedal_head": 257,
                    "pedal_onset_head": 257, "pedal_offset_head": 257, "threshold_module": 3}
        self.assertEqual(sum(expected.values()), 19958182)
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 19958182)
        for name, count in expected.items():
            self.assertEqual(sum(parameter.numel() for parameter in getattr(model, name).parameters()), count, name)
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
        for gru in (model.frame_temporal, model.event_temporal):
            self.assertTrue(gru.bidirectional)
            self.assertEqual((gru.num_layers, gru.hidden_size), (2, 256))
            for layer in range(2):
                self.assertGreater(float(getattr(gru, f"weight_hh_l{layer}_reverse").grad.abs().sum()), 0)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0003)
        parameters = [model.frame_temporal.weight_ih_l0, model.event_temporal.weight_ih_l0,
                      model.onset_cnn[0].weight, model.frame_head.weight]
        before = [parameter.detach().clone() for parameter in parameters]
        optimizer.step()
        self.assertTrue(all(not torch.equal(first, second) for first, second in zip(before, parameters)))

    def test_exact_routing_normalized_gru_and_raw_residual_concatenations(self):
        model = self.small(feature_width=24, hidden_size=16, head_width=32).eval()
        observed = {}
        def remember(name, *, inputs=False):
            def hook(module, args, result=None):
                observed[name] = args[0] if inputs else result
            return hook
        hooks = []
        for name in ("left_residual", "right_residual", "frame_norm", "event_norm",
                     "frame_cnn", "onset_cnn", "offset_cnn", "pedal_cnn"):
            hooks.append(getattr(model, name).register_forward_hook(remember(name)))
        for name in ("left_residual", "right_residual", "frame_temporal", "event_temporal",
                     "frame_cnn", "onset_cnn", "offset_cnn", "pedal_cnn",
                     "frame_head", "velocity_head", "onset_head", "offset_head", "pedal_head",
                     "pedal_onset_head", "pedal_offset_head"):
            hooks.append(getattr(model, name).register_forward_pre_hook(remember(name + "_input", inputs=True)))
        outputs = model(torch.randn(1, 3201) * .1)
        for hook in hooks:
            hook.remove()
        self.assertIs(observed["left_residual_input"], observed["right_residual_input"])
        self.assertIs(observed["left_residual"], observed["frame_temporal_input"])
        self.assertIs(observed["right_residual"], observed["event_temporal_input"])
        frame_context = torch.cat((observed["frame_norm"], observed["left_residual"]), -1).transpose(1, 2)
        event_context = torch.cat((observed["event_norm"], observed["right_residual"]), -1).transpose(1, 2)
        self.assertEqual(frame_context.shape, (1, 56, 11))
        torch.testing.assert_close(observed["frame_cnn_input"], frame_context, rtol=0, atol=0)
        for name in ("onset", "offset", "pedal"):
            torch.testing.assert_close(observed[name + "_cnn_input"], event_context, rtol=0, atol=0)
            self.assertIs(observed[name + "_cnn_input"], observed["onset_cnn_input"])
        self.assertIs(observed["frame_head_input"], observed["velocity_head_input"])
        self.assertIs(observed["pedal_head_input"], observed["pedal_onset_head_input"])
        self.assertIs(observed["pedal_head_input"], observed["pedal_offset_head_input"])
        for head in outputs:
            cnn = "frame_cnn" if head in ("frame", "velocity") else "pedal_cnn" if head.startswith("pedal") else head + "_cnn"
            torch.testing.assert_close(observed[head + "_head_input"], observed[cnn].transpose(1, 2), rtol=0, atol=0)
            torch.testing.assert_close(outputs[head], getattr(model, head + "_head")(observed[head + "_head_input"]), rtol=0, atol=0)

    def test_independent_parameters_and_individual_head_gradient_isolation(self):
        model = self.small().eval()
        for left, right in ((model.left_residual, model.right_residual),
                            (model.frame_temporal, model.event_temporal),
                            (model.onset_cnn, model.offset_cnn), (model.offset_cnn, model.pedal_cnn)):
            self.assertTrue(set(id(parameter) for parameter in left.parameters()).isdisjoint(
                            id(parameter) for parameter in right.parameters()))
        heads = ("frame", "velocity", "onset", "offset", "pedal", "pedal_onset", "pedal_offset")
        wave = torch.randn(1, 3200) * .1
        for head in heads:
            model.zero_grad(set_to_none=True)
            model(wave)[head].square().mean().backward()
            frame = head in ("frame", "velocity")
            with self.subTest(head=head):
                for name in ("short_encoder", "long_encoder", "fusion"):
                    self.assert_gradients(getattr(model, name), active=True)
                for name in ("left_residual", "frame_temporal", "frame_norm", "frame_cnn"):
                    self.assert_gradients(getattr(model, name), active=frame)
                for name in ("right_residual", "event_temporal", "event_norm"):
                    self.assert_gradients(getattr(model, name), active=not frame)
                for name in ("onset", "offset", "pedal"):
                    self.assert_gradients(getattr(model, name + "_cnn"), active=(head == name or name == "pedal" and head.startswith("pedal")))
                for other in heads:
                    self.assert_gradients(getattr(model, other + "_head"), active=other == head)

    def test_each_bypass_survives_zero_recurrent_features(self):
        model = self.small().eval()
        wave = torch.randn(1, 6400) * .1
        captured = {}
        hooks = [model.frame_norm.register_forward_hook(lambda module, args, result: torch.zeros_like(result)),
                 model.event_norm.register_forward_hook(lambda module, args, result: torch.zeros_like(result))]
        def capture(name):
            def hook(module, args):
                captured[name] = args[0].detach().clone()
            return hook
        hooks += [model.frame_cnn.register_forward_pre_hook(capture("frame")),
                  model.onset_cnn.register_forward_pre_hook(capture("event"))]
        with torch.no_grad():
            before = model(wave)
        for context in captured.values():
            self.assertEqual(float(context[:, :16].abs().sum()), 0)
            self.assertGreater(float(context[:, 16:].abs().sum()), 0)
        for name, affected in (("left_residual", {"frame", "velocity"}),
                               ("right_residual", {"onset", "offset", "pedal", "pedal_onset", "pedal_offset"})):
            zero = getattr(model, name).register_forward_hook(lambda module, args, result: torch.zeros_like(result))
            with torch.no_grad():
                after = model(wave)
            zero.remove()
            for head in before:
                with self.subTest(path=name, head=head):
                    if head in affected:
                        self.assertFalse(torch.equal(before[head], after[head]))
                    else:
                        torch.testing.assert_close(before[head], after[head], rtol=0, atol=0)
        for hook in hooks:
            hook.remove()

    def test_recurrent_paths_do_not_feed_the_opposite_output_branch(self):
        model = self.small(gru_layers=2).eval()
        wave = torch.randn(1, 3201) * .1
        with torch.no_grad():
            original = model(wave)
        for name, affected in (("frame_temporal", {"frame", "velocity"}),
                               ("event_temporal", {"onset", "offset", "pedal", "pedal_onset", "pedal_offset"})):
            hook = getattr(model, name).register_forward_hook(lambda module, args, result: (torch.zeros_like(result[0]), result[1]))
            with torch.no_grad():
                altered = model(wave)
            hook.remove()
            for head in original:
                if head in affected:
                    self.assertFalse(torch.equal(original[head], altered[head]), (name, head))
                else:
                    torch.testing.assert_close(original[head], altered[head], rtol=0, atol=0)

    def test_full_spectra_amplitude_context_and_short_odd_inputs(self):
        model = self.small().eval()
        time = torch.arange(32000) / 16000
        wave = (.2 * torch.sin(2 * torch.pi * 437.5 * time))[None]
        for method, bins, peak, duration in ((model.short_spectrum, 1025, 56, .128),
                                              (model.long_spectrum, 4097, 224, .512)):
            spectrum = method(wave)
            self.assertEqual(spectrum.shape, (1, bins, 101))
            self.assertAlmostEqual(float(spectrum[0, peak, 50]), .1, places=5)
            torch.testing.assert_close(method(wave * 3), spectrum * 3, atol=1e-6, rtol=1e-3)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                self.assertEqual(method(wave).dtype, torch.float32)
            self.assertEqual((bins - 1) * 2 / 16000, duration)
        for samples in (1, 159, 160, 319, 320, 321, 16001):
            with torch.no_grad():
                outputs = model(torch.randn(1, samples) * .1)
            for name, values in outputs.items():
                self.assertEqual(values.shape, (1, samples // 320 + 1, 1 if name.startswith("pedal") else 88))
                self.assertTrue(torch.isfinite(values).all())

    def test_custom_dimensions_roundtrip_and_both_path_depths(self):
        model = self.small(feature_width=24, hidden_size=16, head_width=32, gru_layers=3,
                           residual_blocks=2, short_fft=1024, long_fft=4096).eval()
        self.assertEqual(len(model.left_residual), 2)
        self.assertEqual(len(model.right_residual), 2)
        self.assertEqual(model.frame_temporal.num_layers, 3)
        self.assertEqual(model.event_temporal.num_layers, 3)
        for name in ("frame_cnn", "onset_cnn", "offset_cnn", "pedal_cnn"):
            self.assertEqual(getattr(model, name)[0].weight.shape, (32, 56, 3))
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
        for name in first:
            torch.testing.assert_close(first[name], second[name], rtol=0, atol=0)
        for absent in ("event_width", "event_fan_layers", "fan_window"):
            self.assertNotIn(absent, model.config)

    def test_fixed_timing_guards_invalid_options_and_old_grid_isolation(self):
        for options in ({"feature_width": 17}, {"head_width": 12}, {"head_width": 17},
                        {"hidden_size": 10}, {"gru_layers": 0}, {"gru_layers": True},
                        {"residual_blocks": 0}, {"residual_blocks": True}, {"long_fft": 1024},
                        {"short_fft": 3000}, {"hop_length": 160}, {"release_frames": 1},
                        {"note_duration": "key_release"}, {"rnn_backend": "other"}, {"dropout": 1.}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.small(**options)
        for name in ("event_width", "event_fan_layers", "fan_window"):
            with self.assertRaises(TypeError):
                self.small(**{name: 16})
        model = self.small()
        for metadata in ({"hop_length": 160}, {"sample_rate": 44100},
                         {"training_config": {"hop_length": 160}}):
            with self.assertRaises(ValueError):
                validate_checkpoint_timing(metadata, model)
        wave = torch.randn(1, 3201) * .1
        for old_class, expected_hop in ((DirectCNNHeadSustainPianoNet, 320),
                                         (DirectCNNHead10msSustainPianoNet, 160),
                                         (LongSTFTDirectCNNHeadSustainPianoNet, 320)):
            old = old_class(feature_width=16, hidden_size=8, gru_layers=1, dropout=0).eval()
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
