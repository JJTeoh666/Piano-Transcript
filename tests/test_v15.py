"""Time-frequency geometry, exact parameter budget and gradient routing of V15."""

import unittest
from argparse import Namespace

import torch

from piano_ml.model import DualLogFreq2DCNNCoordinatedPianoNet, V15_ARCHITECTURE
from piano_ml.orthogonal import orthogonal_loss, resolve_orthogonal
from tests import test_v142_model as coordinated


class V15ModelTest(unittest.TestCase):
    paths = coordinated.V142ModelTest.paths
    heads = coordinated.V142ModelTest.heads
    assert_gradients = coordinated.V142ModelTest.assert_gradients
    test_exact_corrections = coordinated.V142ModelTest.test_exact_correction_inputs_and_residual_equations
    test_task_gradients = coordinated.V142ModelTest.test_detached_cues_preserve_task_path_gradient_isolation
    test_two_updates = coordinated.V142ModelTest.test_zero_init_internal_gradients_activate_after_second_step

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    @staticmethod
    def small(**changes):
        options = dict(freq_bins=32, cnn2d_channels=(8, 16, 16, 24), feature_width=16,
                       head_width=16, hidden_size=8, gru_layers=1, dropout=0.,
                       rnn_backend="native", offset_refine_width=16, frame_refine_hidden=8)
        return DualLogFreq2DCNNCoordinatedPianoNet(**{**options, **changes})

    def test_parameter_budget_by_component(self):
        model = DualLogFreq2DCNNCoordinatedPianoNet()
        count = coordinated.V142ModelTest.count
        for path in self.paths:
            encoder = getattr(model, path + "_residual")
            self.assertEqual(count(encoder.stages), 259360)
            self.assertEqual(count(encoder.projection), 787968)
            self.assertEqual(count(getattr(model, path + "_temporal"),
                                   getattr(model, path + "_norm")), 7594496 // 4)
            self.assertEqual(count(getattr(model, path + "_cnn")), 1551744 // 4)
        self.assertEqual(count(*(getattr(model, head + "_head") for head in self.heads)), 102595)
        self.assertEqual(count(model.offset_refine_cnn, model.offset_refine_head), 191064)
        self.assertEqual(count(model.frame_refine_temporal, model.frame_refine_norm, model.frame_refine_head), 328024)
        self.assertEqual(count(model.threshold_module), 3)
        model.threshold_module.requires_grad_(False)
        self.assertEqual(count(model), 13957238)
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 13957235)

    def test_default_grid_and_register_preserving_pyramid(self):
        model = DualLogFreq2DCNNCoordinatedPianoNet().eval()
        wave = torch.randn(1, 64000) * .05
        with torch.no_grad():
            grid = model.frontend(wave)
            self.assertEqual(tuple(grid.shape), (1, 2, 256, 201))
            for channel, prefix in enumerate(("short", "long")):
                bank = getattr(model, prefix + "_scale").fb
                fft = model.config[prefix + "_fft"]
                torch.testing.assert_close(bank.sum(0), torch.ones(256))
                self.assertTrue((bank.amax(0) > 0).all())
                a0_index = round(27.5 * fft / 16000)
                self.assertGreater(float(bank[a0_index, 0]), 0.0)
                peaks = bank.argmax(0).float() * 16000 / fft
                centers = 27.5 * (8000 / 27.5) ** torch.linspace(0, 1, 256)
                self.assertTrue(((peaks - centers).abs() <= 16000 / fft).all())
                spectrum = getattr(model, prefix + "_spectrum")(wave)
                expected = torch.log1p(10 * bank.T.matmul(spectrum))
                torch.testing.assert_close(grid[:, channel], expected)
            stage_output = grid
            for i, stage in enumerate(model.frame_residual.stages):
                stage_output = stage(stage_output)
                self.assertEqual(stage_output.shape, (1, model.cnn2d_channels[i], 256 // 2**(i+1), 201))
            self.assertEqual(model.frame_residual(grid).shape, (1, 201, 512))
            self.assertEqual(model.frontend(torch.zeros(1, 128000)).shape[-1], 401)

    def test_odd_clip_alignment_and_batch_independence(self):
        model = self.small().eval()
        wave = torch.randn(2, 3333) * .05
        with torch.no_grad():
            together = model(wave)
            single = model(wave[:1])
        self.assertEqual(set(single), set(self.heads))
        for name, logits in single.items():
            self.assertEqual(logits.shape, (1, 11, 1 if name.startswith("pedal") else 88))
            torch.testing.assert_close(logits, together[name][:1], rtol=1e-4, atol=1e-5)

    def test_regularizer_selects_stage_one_second_conv(self):
        model = self.small()
        selected = {id(getattr(model, path + "_residual").stages[0].conv2.weight) for path in self.paths}
        self.assertEqual(len(selected), 4)
        orthogonal_loss(model).backward()
        self.assertEqual({id(p) for p in model.parameters() if p.grad is not None}, selected)
        cfg = resolve_orthogonal(Namespace(), {}, V15_ARCHITECTURE)["orthogonal_regularization"]
        self.assertEqual((cfg["weight"], cfg["layers"]), (.002, "stage1_conv2_kernel3x3_per_task"))

    def test_independent_task_encoder_weights(self):
        model = self.small()
        encoders = [getattr(model, path + "_residual") for path in self.paths]
        ptrs = {p.data_ptr() for encoder in encoders for p in encoder.parameters()}
        self.assertEqual(len(ptrs), sum(len(list(encoder.parameters())) for encoder in encoders))
        for i, left in enumerate(encoders):
            for right in encoders[i + 1:]:
                for (_, lp), (_, rp) in zip(left.named_parameters(), right.named_parameters()):
                    if lp.ndim >= 2:
                        self.assertFalse(torch.equal(lp, rp))

    def test_invalid_geometry(self):
        for settings in (dict(freq_bins=24), dict(freq_bins=0), dict(cnn2d_channels=[8, 16, 24]),
                         dict(cnn2d_channels=[8, 12, 16, 24]), dict(residual_blocks=2)):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                self.small(**settings)
