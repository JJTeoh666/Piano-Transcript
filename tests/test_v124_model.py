import io
import os
import unittest

import torch
from torch.nn import functional as F

from piano_ml.model import (FIVE_SCORE_ARCHITECTURES,
                            V124_ARCHITECTURE, PreGRUFANSustainPianoNet,
                            LargeSeparateFANSustainPianoNet,
                            SeparateFANSustainPianoNet,
                            ParallelFANSustainPianoNet, SplitFANSustainPianoNet,
                            DualSTFTSustainPianoNet, STFTFANSustainPianoNet,
                            STFTCQTPianoNet, ThreeBranchPianoNet,
                            FourierRecurrentPianoNet, FourierAnalysisLayer,
                            build_model, checkpoint_format_version,
                            default_selection_metric, model_config)


class V124ModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    @staticmethod
    def small(**options):
        config = dict(feature_width=16, hidden_size=8, gru_layers=1,
                      event_width=16, event_fan_layers=2, dropout=0)
        config.update(options)
        return PreGRUFANSustainPianoNet(**config)

    @staticmethod
    def objective(model, outputs):
        targets = {head: torch.zeros_like(value) for head, value in outputs.items()}
        for head in targets:
            targets[head][:, 30:70] = .7 if head == "velocity" else 1
        return sum(F.binary_cross_entropy_with_logits(outputs[head], target)
                   for head, target in targets.items()) + model.threshold_module.loss(outputs, targets)

    def test_default_budget_alignment_all_gradients_and_optimizer(self):
        model = PreGRUFANSustainPianoNet()
        self.assertEqual(model.architecture, V124_ARCHITECTURE)
        self.assertEqual(model.model_version, "12.4")
        self.assertIn(V124_ARCHITECTURE, FIVE_SCORE_ARCHITECTURES)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 19909894)
        expected = {"short_encoder": 1020864, "long_encoder": 3675072,
                    "fusion": 665280, "temporal": 2992896,
                    "sequence_norm": 1152, "parallel_residual": 3986496,
                    "pre_gru_residual": 3986496, "frame_cnn": 997056, "frame_head": 50776,
                    "velocity_head": 50776, "event_fan": 189216,
                    "onset_cnn": 747360, "offset_cnn": 747360,
                    "pedal_cnn": 747360, "onset_head": 25432,
                    "offset_head": 25432, "pedal_head": 289,
                    "pedal_onset_head": 289, "pedal_offset_head": 289,
                    "threshold_module": 3}
        for key, count in expected.items():
            self.assertEqual(sum(p.numel() for p in getattr(model, key).parameters()), count, key)
        self.assertEqual(model.temporal.num_layers, 2)
        self.assertEqual(model.temporal.hidden_size, 288)
        self.assertTrue(model.temporal.bidirectional)
        for absent in ("pedal_temporal", "offset_refinement", "joint_fusion", "event_cnn", "residual"):
            self.assertFalse(hasattr(model, absent))
        self.assertEqual(sum(isinstance(layer, FourierAnalysisLayer)
                             for layer in model.event_fan), 2)
        self.assertEqual(model.threshold_module.betas, (1, 2, 3, 4, 5))
        self.assertEqual(default_selection_metric(V124_ARCHITECTURE), "avgf_loss")
        self.assertEqual(checkpoint_format_version(V124_ARCHITECTURE), 19)
        observed = {}

        def remember(name):
            def hook(module, args):
                observed[name] = tuple(args[0].shape)
            return hook

        hooks = [getattr(model, key).register_forward_pre_hook(remember(key))
                 for key in ("short_encoder", "long_encoder", "temporal", "parallel_residual",
                             "pre_gru_residual", "frame_cnn", "event_fan", "onset_cnn", "offset_cnn", "pedal_cnn")]
        outputs = model(torch.randn(1, 64000) * .1)
        for hook in hooks:
            hook.remove()
        self.assertEqual(observed["short_encoder"], (1, 1, 1025, 201))
        self.assertEqual(observed["long_encoder"], (1, 1, 4097, 201))
        self.assertEqual(observed["temporal"], (1, 201, 576))
        self.assertEqual(observed["parallel_residual"], (1, 201, 576))
        self.assertEqual(observed["pre_gru_residual"], (1, 201, 576))
        self.assertEqual(observed["frame_cnn"], (1, 576, 201))
        self.assertEqual(observed["event_fan"], (1, 201, 576))
        for name in ("onset_cnn", "offset_cnn", "pedal_cnn"):
            self.assertEqual(observed[name], (1, 864, 201))
        self.assertEqual(set(outputs), {"frame", "onset", "offset", "velocity",
                                        "pedal", "pedal_onset", "pedal_offset"})
        for head, value in outputs.items():
            self.assertEqual(value.shape, (1, 201, 1 if head.startswith("pedal") else 88))
        self.objective(model, outputs).backward()
        for name, parameter in model.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
                self.assertGreater(float(parameter.grad.abs().sum()), 0)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        original = model.onset_cnn[0].weight.detach().clone()
        optimizer.step()
        self.assertFalse(torch.equal(original, model.onset_cnn[0].weight))

    def test_fan_reads_only_right_path_and_pregru_cnn_precedes_recurrence(self):
        model = self.small().eval()
        wave = torch.randn(1, 3201) * .1
        observed = {}
        hooks = [model.pre_gru_residual.register_forward_hook(
                    lambda module, args, output: observed.update(pre_gru=output)),
                 model.temporal.register_forward_pre_hook(
                    lambda module, args: observed.update(temporal_input=args[0])),
                 model.parallel_residual.register_forward_hook(
                    lambda module, args, output: observed.update(right=output)),
                 model.event_fan.register_forward_pre_hook(
                    lambda module, args: observed.update(fan_input=args[0])),
                 model.event_fan.register_forward_hook(
                    lambda module, args, output: observed.update(fan=output))]
        model(wave)
        for hook in hooks:
            hook.remove()
        self.assertIs(observed["pre_gru"], observed["temporal_input"])
        self.assertIs(observed["right"], observed["fan_input"])
        observed["fan"].square().mean().backward()
        for branch in (model.pre_gru_residual, model.temporal, model.sequence_norm,
                       model.frame_cnn, model.frame_head, model.velocity_head,
                       model.onset_cnn, model.offset_cnn, model.pedal_cnn):
            self.assertTrue(all(p.grad is None for p in branch.parameters()))
        for branch in (model.parallel_residual, model.event_fan, model.fusion,
                       model.short_encoder, model.long_encoder):
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                for p in branch.parameters()))
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in branch.parameters()), 0)

    def test_three_event_cnns_have_independent_gradients(self):
        model = self.small().eval()
        wave = torch.randn(1, 3200) * .1
        branches = {"onset": model.onset_cnn, "offset": model.offset_cnn,
                    "pedal": model.pedal_cnn}
        weights = [branch[0].weight.data_ptr() for branch in branches.values()]
        self.assertEqual(len(set(weights)), 3)
        for task, selected in branches.items():
            with self.subTest(task=task):
                model.zero_grad(set_to_none=True)
                outputs = model(wave)
                loss = sum(value.square().mean() for head, value in outputs.items()
                           if head == task or (task == "pedal" and head.startswith("pedal")))
                loss.backward()
                for other_task, branch in branches.items():
                    if other_task == task:
                        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                            and float(p.grad.abs().sum()) > 0
                                            for p in branch.parameters()))
                    else:
                        self.assertTrue(all(p.grad is None for p in branch.parameters()))
                for branch in (model.pre_gru_residual, model.temporal, model.parallel_residual, model.event_fan,
                               model.short_encoder, model.long_encoder):
                    self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                        for p in branch.parameters()))
                    self.assertGreater(sum(float(p.grad.abs().sum()) for p in branch.parameters()), 0)
                for branch in (model.frame_cnn, model.frame_head, model.velocity_head):
                    self.assertTrue(all(p.grad is None for p in branch.parameters()))

    def test_frame_and_velocity_only_use_recurrent_branch(self):
        model = self.small().eval()
        wave = torch.randn(1, 3200) * .1
        for head in ("frame", "velocity"):
            model.zero_grad(set_to_none=True)
            model(wave)[head].square().mean().backward()
            for branch in (model.parallel_residual, model.event_fan, model.onset_cnn,
                           model.offset_cnn, model.pedal_cnn, model.onset_head,
                           model.offset_head, model.pedal_head, model.pedal_onset_head,
                           model.pedal_offset_head):
                self.assertTrue(all(p.grad is None for p in branch.parameters()))
            for branch in (model.pre_gru_residual, model.temporal, model.frame_cnn,
                           model.short_encoder, model.long_encoder):
                self.assertGreater(sum(float(p.grad.abs().sum()) for p in branch.parameters()), 0)
        with torch.no_grad():
            original = model(wave)
            hook = model.parallel_residual.register_forward_hook(
                lambda module, args, value: torch.zeros_like(value))
            no_parallel_cnn = model(wave)
            hook.remove()
        for head in original:
            if head in ("frame", "velocity"):
                torch.testing.assert_close(original[head], no_parallel_cnn[head], atol=0, rtol=0)
            else:
                self.assertFalse(torch.equal(original[head], no_parallel_cnn[head]), head)

    def test_spectrum_amplitude_context_alignment_and_mixed_precision(self):
        model = self.small().eval()
        time = torch.arange(32000) / 16000
        wave = (.2 * torch.sin(2 * torch.pi * 437.5 * time))[None]
        short, long = model.short_spectrum(wave), model.long_spectrum(wave)
        self.assertEqual(short.shape, (1, 1025, 101))
        self.assertEqual(long.shape, (1, 4097, 101))
        self.assertEqual(int(short[0, :, 50].argmax()), 56)
        self.assertEqual(int(long[0, :, 50].argmax()), 224)
        self.assertAlmostEqual(float(short[0, 56, 50]), .1, places=5)
        self.assertAlmostEqual(float(long[0, 224, 50]), .1, places=5)
        torch.testing.assert_close(model.short_spectrum(wave * 3), short * 3, atol=1e-6, rtol=1e-3)
        torch.testing.assert_close(model.long_spectrum(wave * 3), long * 3, atol=1e-6, rtol=1e-3)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            self.assertEqual(model.short_spectrum(wave).dtype, torch.float32)
            self.assertEqual(model.long_spectrum(wave).dtype, torch.float32)
        for samples in (1, 319, 320, 321, 16001):
            with torch.no_grad():
                outputs = model(torch.randn(1, samples) * .1)
            for head, value in outputs.items():
                self.assertEqual(value.shape,
                                 (1, samples // 320 + 1, 1 if head.startswith("pedal") else 88))
                self.assertTrue(torch.isfinite(value).all())

    def test_checkpoint_roundtrip_and_legacy_models(self):
        model = self.small(gru_layers=2, event_width=24, event_fan_layers=3, residual_blocks=2,
                           long_fft=4096, short_fft=1024).eval()
        self.assertEqual(model.note_duration, "sustain_extended")
        config = model_config(model)
        self.assertEqual(config["event_width"], 24)
        self.assertEqual(config["event_fan_layers"], 3)
        self.assertEqual(config["residual_blocks"], 2)
        self.assertEqual(len(model.pre_gru_residual), 2)
        self.assertNotIn("fan_window", config)
        self.assertNotIn("pedal_hidden_size", config)
        buffer = io.BytesIO()
        torch.save({"model_config": config, "model": model.state_dict()}, buffer)
        buffer.seek(0)
        checkpoint = torch.load(buffer, weights_only=True)
        restored = build_model(checkpoint["model_config"]).eval()
        restored.load_state_dict(checkpoint["model"], strict=True)
        wave = torch.randn(1, 16001) * .1
        with torch.no_grad():
            expected, actual = model(wave), restored(wave)
        for head in expected:
            torch.testing.assert_close(expected[head], actual[head], atol=0, rtol=0)
        for model_class, count in ((LargeSeparateFANSustainPianoNet, 19907878),
                                  (SeparateFANSustainPianoNet, 9988582),
                                  (ParallelFANSustainPianoNet, 9976422),
                                  (SplitFANSustainPianoNet, 9991654),
                                  (DualSTFTSustainPianoNet, 9929470),
                                  (STFTFANSustainPianoNet, 10256830),
                                  (STFTCQTPianoNet, 3054988),
                                  (ThreeBranchPianoNet, 10168060),
                                  (FourierRecurrentPianoNet, 10012924)):
            legacy = model_class()
            self.assertEqual(sum(p.numel() for p in legacy.parameters()), count)
            old = build_model(model_config(legacy))
            old.load_state_dict(legacy.state_dict(), strict=True)

    def test_invalid_options(self):
        for options in ({"feature_width": 17}, {"hidden_size": 10}, {"gru_layers": 0},
                        {"long_fft": 3000}, {"long_fft": 1024}, {"short_fft": 3000},
                        {"residual_blocks": 0}, {"event_width": 8}, {"event_width": 20},
                        {"event_fan_layers": 0}, {"note_duration": "key_release"},
                        {"rnn_backend": "other"}, {"release_frames": 1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.small(**options)
        with self.assertRaises(TypeError):
            self.small(fan_window=8192)

    @unittest.skipUnless(os.environ.get("PIANO_V124_GPU_TEST") == "1" and torch.cuda.is_available(),
                         "Explicit idle-GPU test not requested")
    def test_default_cuda_forward_backward(self):
        model = PreGRUFANSustainPianoNet().cuda()
        audio = torch.randn(1, 64000, device="cuda") * .1
        self.objective(model, model(audio)).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
