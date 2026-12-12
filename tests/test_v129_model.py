"""V12.9 long-only FFT inputs with V12.7 routing and a 20 ms grid."""

import io
import unittest

import torch
from torch import nn

from piano_ml import model as models
from piano_ml.model import (DirectCNNHeadSustainPianoNet, DirectCNNHead10msSustainPianoNet,
                            LongSTFTDirectCNNHeadSustainPianoNet, FourierAnalysisLayer,
                            LinearSpectralEncoder, V129_ARCHITECTURE,
                            build_model, model_config)
from piano_ml.timing import model_hop_length, validate_checkpoint_timing
from tests import test_v127_model as v127


class V129ModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    @staticmethod
    def small(**options):
        config = dict(feature_width=16, hidden_size=8, gru_layers=1,
                      dropout=0, rnn_backend="native")
        config.update(options)
        return LongSTFTDirectCNNHeadSustainPianoNet(**config)

    objective = staticmethod(v127.V127ModelTest.objective)
    assert_gradients = v127.V127ModelTest.assert_gradients
    test_heads_read_normalized_gru_and_raw_right_cnn_directly = (
        v127.V127ModelTest.test_heads_read_normalized_gru_and_raw_right_cnn_directly)
    test_frame_velocity_ignore_right_context_and_events_use_it = (
        v127.V127ModelTest.test_frame_velocity_ignore_right_context_and_events_use_it)

    def test_default_budget_201_frames_all_gradients_and_optimizer(self):
        torch.manual_seed(129)
        model = LongSTFTDirectCNNHeadSustainPianoNet(rnn_backend="native")
        self.assertEqual(model.architecture, V129_ARCHITECTURE)
        self.assertEqual(model.model_version, "12.9")
        self.assertEqual(models.checkpoint_format_version(V129_ARCHITECTURE), 24)
        self.assertEqual(models.default_selection_metric(V129_ARCHITECTURE), "avgf_loss")
        self.assertIn(V129_ARCHITECTURE, models.FIVE_SCORE_ARCHITECTURES)
        self.assertEqual(model.threshold_module.betas, (1, 2, 3, 4, 5))
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 18896878)
        expected = {"long_encoder": 2788000, "fusion": 464440,
                    "pre_gru_residual": 5554920, "parallel_residual": 5554920,
                    "temporal": 4169760, "sequence_norm": 1360,
                    "frame_head": 59928, "velocity_head": 59928,
                    "onset_head": 119768, "offset_head": 119768,
                    "pedal_head": 1361, "pedal_onset_head": 1361,
                    "pedal_offset_head": 1361, "threshold_module": 3}
        for name, count in expected.items():
            self.assertEqual(sum(parameter.numel() for parameter in getattr(model, name).parameters()), count, name)
        for absent in ("short_stft", "short_encoder", "event_fan", "event_skip",
                       "frame_cnn", "onset_cnn", "offset_cnn", "pedal_cnn"):
            self.assertFalse(hasattr(model, absent))
            self.assertFalse(any(key.startswith(absent + ".") for key in model.state_dict()))
        for absent in ("short_fft", "event_width", "event_fan_layers", "fan_window"):
            self.assertNotIn(absent, model_config(model))
        self.assertFalse(any(isinstance(module, FourierAnalysisLayer) for module in model.modules()))
        self.assertIsInstance(model.long_encoder, LinearSpectralEncoder)
        self.assertEqual(model.long_encoder.projection[0].in_features, 4097)
        self.assertEqual(model.fusion[0].in_features, 680)
        self.assertEqual(model.fusion[0].out_features, 680)
        self.assertEqual((model.temporal.hidden_size, model.temporal.num_layers), (340, 2))
        self.assertTrue(model.temporal.bidirectional)
        self.assertEqual((model_hop_length(model), model.config["release_frames"]), (320, 3))
        observed = {}
        def remember(name):
            def hook(module, args):
                observed[name] = tuple(args[0].shape)
            return hook
        names = ("long_encoder", "fusion", "temporal", "parallel_residual",
                 "frame_head", "onset_head", "pedal_head")
        hooks = [getattr(model, name).register_forward_pre_hook(remember(name)) for name in names]
        output = model(torch.randn(1, 64000) * .1)
        for hook in hooks:
            hook.remove()
        self.assertEqual(observed["long_encoder"], (1, 1, 4097, 201))
        for name in ("fusion", "temporal", "parallel_residual", "frame_head"):
            self.assertEqual(observed[name], (1, 201, 680))
        for name in ("onset_head", "pedal_head"):
            self.assertEqual(observed[name], (1, 201, 1360))
        for name, values in output.items():
            self.assertEqual(values.shape, (1, 201, 1 if name.startswith("pedal") else 88))
        self.objective(model, output).backward()
        for name, parameter in model.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
                self.assertGreater(float(parameter.grad.abs().sum()), 0)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0003)
        tracked = (model.long_encoder.projection[0].weight, model.fusion[0].weight,
                   model.parallel_residual.convolution[0].weight,
                   model.frame_head.weight, model.onset_head.weight)
        before = [parameter.detach().clone() for parameter in tracked]
        optimizer.step()
        self.assertTrue(all(not torch.equal(previous, current) for previous, current in zip(before, tracked)))

    def test_long_spectrum_context_amplitude_short_odd_alignment(self):
        model = self.small().eval()
        time = torch.arange(32000) / 16000
        wave = (.2 * torch.sin(2 * torch.pi * 437.5 * time))[None]
        spectrum = model.long_spectrum(wave)
        self.assertEqual(spectrum.shape, (1, 4097, 101))
        self.assertAlmostEqual(float(spectrum[0, 224, 50]), .1, places=5)
        torch.testing.assert_close(model.long_spectrum(wave * 3), spectrum * 3, atol=1e-6, rtol=1e-3)
        self.assertEqual(model.long_stft.n_fft / 16000, .512)
        self.assertEqual(model.long_stft.hop_length, 320)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            self.assertEqual(model.long_spectrum(wave).dtype, torch.float32)
        for samples in (1, 159, 160, 319, 320, 321, 16001):
            with torch.no_grad():
                outputs = model(torch.randn(1, samples) * .1)
            for head, value in outputs.items():
                self.assertEqual(value.shape, (1, samples // 320 + 1, 1 if head.startswith("pedal") else 88))
                self.assertTrue(torch.isfinite(value).all())

    def test_each_head_has_independent_gradients_and_correct_shared_paths(self):
        model = self.small().eval()
        wave = torch.randn(1, 3200) * .1
        heads = ("frame", "velocity", "onset", "offset", "pedal", "pedal_onset", "pedal_offset")
        self.assertEqual(len({getattr(model, name + "_head").weight.data_ptr() for name in heads}), len(heads))
        for name in heads:
            with self.subTest(head=name):
                model.zero_grad(set_to_none=True)
                model(wave)[name].square().mean().backward()
                for other in heads:
                    self.assert_gradients(getattr(model, other + "_head"), active=other == name)
                for branch in (model.long_encoder, model.fusion, model.pre_gru_residual,
                               model.temporal, model.sequence_norm):
                    self.assert_gradients(branch, active=True)
                self.assert_gradients(model.parallel_residual, active=name not in ("frame", "velocity"))

    def test_long_projection_is_framewise_and_shared_projection_has_single_input(self):
        model = self.small().eval()
        spectra = torch.rand(1, 1, 4097, 7)
        original = model.long_encoder(spectra)
        changed = spectra.clone()
        changed[:, :, :, 3] *= 4
        perturbed = model.long_encoder(changed)
        torch.testing.assert_close(original[:, :3], perturbed[:, :3], atol=0, rtol=0)
        torch.testing.assert_close(original[:, 4:], perturbed[:, 4:], atol=0, rtol=0)
        self.assertFalse(torch.equal(original[:, 3], perturbed[:, 3]))
        observed = {}
        def encoder_output(module, args, value):
            observed["encoded"] = value
        def fusion_input(module, args):
            observed["projection_input"] = args[0]
        hooks = [model.long_encoder.register_forward_hook(encoder_output),
                 model.fusion.register_forward_pre_hook(fusion_input)]
        model(torch.randn(1, 3200) * .1)
        for hook in hooks:
            hook.remove()
        self.assertIs(observed["encoded"], observed["projection_input"])

    def test_custom_checkpoint_roundtrip_and_fixed_grid_guards(self):
        model = self.small(feature_width=24, hidden_size=16, gru_layers=2,
                           residual_blocks=2, long_fft=4096).eval()
        config = model_config(model)
        self.assertEqual(config["architecture"], V129_ARCHITECTURE)
        self.assertEqual(config["hop_length"], 320)
        self.assertNotIn("short_fft", config)
        self.assertEqual(model.frame_head.weight.shape, (88, 32))
        self.assertEqual(model.onset_head.weight.shape, (88, 56))
        buffer = io.BytesIO()
        torch.save({"model_config": config, "model": model.state_dict(), "sample_rate": 16000, "hop_length": 320}, buffer)
        buffer.seek(0)
        saved = torch.load(buffer, weights_only=True)
        restored = build_model(saved["model_config"]).eval()
        restored.load_state_dict(saved["model"], strict=True)
        validate_checkpoint_timing(saved, restored)
        wave = torch.randn(1, 3201) * .1
        with torch.no_grad():
            expected, actual = model(wave), restored(wave)
        for name in expected:
            torch.testing.assert_close(expected[name], actual[name], atol=0, rtol=0)
        for wrong in ({"hop_length": 160}, {"sample_rate": 22050},
                      {"training_config": {"hop_length": 160}}):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                validate_checkpoint_timing(wrong, model)
        for hop in (160, 80, 0):
            with self.assertRaises(ValueError):
                self.small(hop_length=hop)

    def test_invalid_dimensions_and_removed_options_are_rejected(self):
        for options in ({"feature_width": 17}, {"hidden_size": 10}, {"gru_layers": 0},
                        {"long_fft": 3000}, {"long_fft": 1024}, {"residual_blocks": 0},
                        {"note_duration": "key_release"}, {"rnn_backend": "other"}, {"release_frames": 1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.small(**options)
        for options in ({"short_fft": 2048}, {"event_width": 16}, {"event_fan_layers": 2}, {"fan_window": 8192}):
            with self.subTest(options=options), self.assertRaises(TypeError):
                self.small(**options)
            with self.assertRaises(TypeError):
                build_model(dict(architecture=V129_ARCHITECTURE, **options))

    def test_v127_and_v128_remain_unchanged_after_loading_v129(self):
        old = DirectCNNHeadSustainPianoNet(feature_width=16, hidden_size=8, gru_layers=1, dropout=0).eval()
        newer = DirectCNNHead10msSustainPianoNet(feature_width=16, hidden_size=8, gru_layers=1, dropout=0).eval()
        wave = torch.randn(1, 3201) * .1
        with torch.no_grad():
            before_old, before_new = old(wave), newer(wave)
            latest = self.small().eval()
            current = latest(wave)
            after_old, after_new = old(wave), newer(wave)
        self.assertEqual(models.HOP_LENGTH, 320)
        self.assertEqual((model_hop_length(old), model_hop_length(newer), model_hop_length(latest)), (320, 160, 320))
        for head in current:
            self.assertEqual((before_old[head].shape[1], before_new[head].shape[1], current[head].shape[1]), (11, 21, 11))
            torch.testing.assert_close(before_old[head], after_old[head], atol=0, rtol=0)
            torch.testing.assert_close(before_new[head], after_new[head], atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
