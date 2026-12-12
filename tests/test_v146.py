"""V14.6 normalized projected skips, warmup+cosine LR, decoupled decay and note_f_avg selection."""

import io
import math
import os
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from torch import nn

from piano_ml.model import (V15_ARCHITECTURE, DEFAULT_ARCHITECTURE, V144_ARCHITECTURE, V145_ARCHITECTURE, V146_ARCHITECTURE,
    IdentityOrthogonalCoordinatedPianoNet, NormalizedProjectedResidualTemporalCNN,
    NormalizedSkipOrthogonalCoordinatedPianoNet, OrthogonalCoordinatedPianoNet,
    ResidualTemporalCNN, build_model, checkpoint_format_version, default_selection_metric)
from piano_ml.orthogonal import orthogonal_loss, resolve_orthogonal
from piano_ml.training import cosine_epoch_lr, train
from piano_ml.inference import load_model
from tests import test_v144 as prior
from tests import test_v142_model as routing


class V146ModelTest(unittest.TestCase):
    paths = routing.V142ModelTest.paths
    heads = routing.V142ModelTest.heads
    assert_gradients = routing.V142ModelTest.assert_gradients
    batch = staticmethod(prior.V144ModelTest.batch)
    test_exact_correction_inputs_and_residual_equations = routing.V142ModelTest.test_exact_correction_inputs_and_residual_equations
    test_detached_cues_preserve_task_path_gradient_isolation = routing.V142ModelTest.test_detached_cues_preserve_task_path_gradient_isolation
    test_zero_init_internal_gradients_activate_after_second_step = routing.V142ModelTest.test_zero_init_internal_gradients_activate_after_second_step
    test_frontend_shared_once_and_short_odd_alignment = routing.V142ModelTest.test_frontend_shared_once_and_short_odd_alignment
    test_penalty_only_reaches_selected_first_convolutions = prior.V144ModelTest.test_penalty_only_reaches_selected_first_convolutions
    test_accumulation_matches_manually_weighted_gradient_including_partial_group = prior.V144ModelTest.test_accumulation_matches_manually_weighted_gradient_including_partial_group
    test_zero_weight_has_no_regularizer_work_or_inference_changes = prior.V144ModelTest.test_zero_weight_has_no_regularizer_work_or_inference_changes

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    @staticmethod
    def small(**changes):
        return NormalizedSkipOrthogonalCoordinatedPianoNet(**{**dict(feature_width=16, hidden_size=8,
            head_width=16, gru_layers=1, dropout=0., rnn_backend='native',
            offset_refine_width=16, frame_refine_hidden=8), **changes})

    def test_default_budget_four_second_forward_and_two_optimizer_steps(self):
        self.assertEqual(DEFAULT_ARCHITECTURE, V15_ARCHITECTURE)
        self.assertEqual(checkpoint_format_version(V146_ARCHITECTURE), 41)
        self.assertEqual(default_selection_metric(V146_ARCHITECTURE), 'note_f_avg')
        self.assertEqual(default_selection_metric(V145_ARCHITECTURE), 'avgf_loss')
        self.assertEqual(default_selection_metric(V144_ARCHITECTURE), 'avgf_loss')
        m = NormalizedSkipOrthogonalCoordinatedPianoNet(rnn_backend='native')
        self.assertEqual(sum(p.numel() for p in m.parameters()), 30_761_974)
        m.threshold_module.requires_grad_(False)
        self.assertEqual(sum(p.numel() for p in m.parameters() if p.requires_grad), 30_761_971)
        self.assertEqual((m.config['feature_width'], m.config['cnn_hidden_width']), (512, 1024))
        self.assertNotIn('task_width', m.config)
        self.assertEqual(m.config['residual_skip'], 'normalized_projected')
        for path in self.paths:
            block = getattr(m, path + '_residual')[0]
            self.assertIsInstance(block, NormalizedProjectedResidualTemporalCNN)
            self.assertEqual(block.convolution[0].in_channels, 1024)
            self.assertEqual(block.convolution[4].out_channels, 512)
            self.assertIsInstance(block.skip[0], nn.Conv1d)
            self.assertEqual((block.skip[0].in_channels, block.skip[0].out_channels), (1024, 512))
            self.assertIsNone(block.skip[0].bias)
            self.assertIsInstance(block.skip[1], nn.GroupNorm)
            self.assertEqual((block.skip[1].num_groups, block.skip[1].num_channels), (8, 512))
            self.assertEqual(getattr(m, path + '_temporal').input_size, 512)
        decay_params = [p for n, p in m.named_parameters() if p.requires_grad and p.ndim >= 2]
        no_decay_params = [p for n, p in m.named_parameters() if p.requires_grad and p.ndim < 2]
        self.assertGreater(len(decay_params), 0)
        self.assertGreater(len(no_decay_params), 0)
        optimizer = torch.optim.AdamW([
            {'params': decay_params, 'lr': .0003, 'weight_decay': 1e-3},
            {'params': no_decay_params, 'lr': .0003, 'weight_decay': 0.},
        ], lr=.0003)
        initial = m.frame_residual[0].convolution[0].weight.detach().clone()
        for _ in range(2):
            output = m(torch.randn(1, 64000) * .05)
            for head, values in output.items():
                self.assertEqual(values.shape, (1, 201, 1 if head.startswith('pedal') else 88))
            loss = sum(nn.functional.binary_cross_entropy_with_logits(x, torch.full_like(x, .1))
                       for x in output.values()) + .004 * orthogonal_loss(m)
            optimizer.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.); optimizer.step()
        self.assertFalse(torch.equal(initial, m.frame_residual[0].convolution[0].weight))
        for name, p in m.named_parameters():
            if p.requires_grad:
                self.assertIsNotNone(p.grad, name)
                self.assertTrue(torch.isfinite(p.grad).all(), name)
                self.assertGreater(float(p.grad.abs().sum()), 0, name)

    def test_normalized_projected_skip_equation_and_gradients(self):
        block = NormalizedProjectedResidualTemporalCNN(32, 16, 0., 24).eval()
        self.assertIsNone(block.skip[0].bias)
        x = torch.randn(2, 9, 32, requires_grad=True)
        cf = x.transpose(1, 2)
        expected = nn.functional.gelu(block.convolution(cf) + block.skip(cf)).transpose(1, 2)
        torch.testing.assert_close(block(x), expected, rtol=0, atol=0)
        block(x).sum().backward()
        self.assertGreater(float(x.grad.abs().sum()), 0)
        self.assertGreater(float(block.skip[0].weight.grad.abs().sum()), 0)
        self.assertGreater(float(block.skip[1].weight.grad.abs().sum()), 0)
        self.assertGreater(float(block.skip[1].bias.grad.abs().sum()), 0)

    def test_custom_depth_roundtrip_and_v144_v145_outputs_unchanged(self):
        v144 = OrthogonalCoordinatedPianoNet(feature_width=16, hidden_size=8, head_width=16,
            gru_layers=1, dropout=0., rnn_backend='native', offset_refine_width=16, frame_refine_hidden=8).eval()
        v145 = IdentityOrthogonalCoordinatedPianoNet(feature_width=16, hidden_size=8, head_width=16,
            gru_layers=1, dropout=0., rnn_backend='native', offset_refine_width=16, frame_refine_hidden=8).eval()
        x = torch.randn(1, 3201) * .05
        with torch.no_grad():
            before_144, before_145 = v144(x), v145(x)
        m = self.small(feature_width=24, hidden_size=16, head_width=32, gru_layers=2,
            residual_blocks=2, cnn_hidden_width=40).eval()
        for path in self.paths:
            extra = getattr(m, path + '_residual')[1]
            self.assertIsInstance(extra, ResidualTemporalCNN)
            self.assertEqual(extra.convolution[0].in_channels, 24)
            self.assertEqual(extra.convolution[0].out_channels, 48)
            self.assertEqual(getattr(m, path + '_temporal').input_size, 24)
        restored = build_model(m.config).eval()
        restored.load_state_dict(m.state_dict())
        with torch.no_grad():
            a, b, after_144, after_145 = m(x), restored(x), v144(x), v145(x)
        for head in a:
            torch.testing.assert_close(a[head], b[head], rtol=0, atol=0)
            torch.testing.assert_close(before_144[head], after_144[head], rtol=0, atol=0)
            torch.testing.assert_close(before_145[head], after_145[head], rtol=0, atol=0)

    def test_invalid_widths_policies_cosine_math_and_orthogonal_defaults(self):
        for changes in ({'residual_skip': 'identity'}, {'residual_skip': 'projected'},
                        {'cnn_hidden_width': 17}, {'feature_width': True}, {'feature_width': 15}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.small(**changes)
        for changes in ({'input_width': 15, 'width': 16}, {'input_width': 32, 'width': 15},
                        {'input_width': 32, 'width': 16, 'hidden_width': 17},
                        {'input_width': 32, 'width': 16, 'dropout': 1.}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                NormalizedProjectedResidualTemporalCNN(**changes)
        self.assertEqual(resolve_orthogonal(Namespace(), {}, V146_ARCHITECTURE)['orthogonal_regularization']['weight'], .004)
        self.assertEqual(resolve_orthogonal(Namespace(), {}, V145_ARCHITECTURE)['orthogonal_regularization']['weight'], .006)
        self.assertEqual(resolve_orthogonal(Namespace(), {}, V144_ARCHITECTURE)['orthogonal_regularization']['weight'], .003)
        # Verify exact warmup + cosine curve
        self.assertAlmostEqual(cosine_epoch_lr(1, 3e-4, 1e-5, 5, 100), 0.6e-4, places=12)
        self.assertAlmostEqual(cosine_epoch_lr(5, 3e-4, 1e-5, 5, 100), 3.0e-4, places=12)
        self.assertAlmostEqual(cosine_epoch_lr(100, 3e-4, 1e-5, 5, 100), 1.0e-5, places=12)
        self.assertAlmostEqual(cosine_epoch_lr(120, 3e-4, 1e-5, 5, 100), 1.0e-5, places=12)
        mid = cosine_epoch_lr(5 + 95 // 2, 3e-4, 1e-5, 5, 100)
        self.assertGreater(mid, 1.5e-4)
        self.assertLess(mid, 1.65e-4)
        for bad in ((-1, 10, 1e-5), (6, 5, 1e-5), (2, 0, 1e-5), (2, 10, -1e-5), (2, 10, 4e-4)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                cosine_epoch_lr(1, 3e-4, bad[2], bad[0], bad[1])


class V146PipelineTest(unittest.TestCase):
    setUp = prior.V144PipelineTest.setUp
    tearDown = prior.V144PipelineTest.tearDown
    records = prior.V144PipelineTest.records
    run_training = prior.V144PipelineTest.run_training
    setUpClass = classmethod(lambda cls: torch.set_num_threads(2))

    def options(self, output, **changes):
        return prior.legacy.V142PipelineTest.options(self, output, **{'architecture': V146_ARCHITECTURE, **changes})

    def test_fresh_v146_defaults_and_versioned_output(self):
        class Captured(Exception): pass
        with patch('piano_ml.training.build_model', side_effect=Captured) as construct:
            with self.assertRaises(Captured):
                train(self.options(self.root / 'defaults.pt', architecture=V146_ARCHITECTURE, feature_width=None,
                    hidden_size=None, head_width=None, gru_layers=None, offset_refine_width=None, frame_refine_hidden=None))
        config = construct.call_args.args[0]
        self.assertEqual(config['architecture'], V146_ARCHITECTURE)
        self.assertEqual((config['feature_width'], config['hidden_size'], config['head_width'], config['cnn_hidden_width']), (512, 224, 288, 1024))
        previous = Path.cwd()
        try:
            os.chdir(self.root)
            args = self.options(None, architecture=V146_ARCHITECTURE)
            args.output = None
            with redirect_stdout(io.StringIO()):
                train(args)
        finally:
            os.chdir(previous)
        self.assertTrue((self.root / 'checkpoints/piano-v14.6.last.pt').is_file())

    def test_cosine_preflight_resume_decoupled_decay_and_note_f_avg_selection(self):
        # Compare uninterrupted 4-epoch cosine run vs 1-epoch preflight + 3-epoch resume with lr_horizon=10
        full_out = self.root / 'full.pt'
        self.run_training(full_out, epochs=4, lr_horizon=10, lr_warmup_epochs=2, batch_size=3, accumulation_steps=2, windows_per_file=4)
        full_rows = self.records(full_out)
        self.assertEqual(len(full_rows), 4)

        split_out = self.root / 'split.pt'
        saved1 = self.run_training(split_out, epochs=1, lr_horizon=10, lr_warmup_epochs=2, batch_size=3, accumulation_steps=2, windows_per_file=4)
        self.assertEqual((saved1['model_version'], saved1['format_version']), ('14.6', 41))
        self.assertEqual((saved1['selection_metric'], saved1['selection_mode']), ('note_f_avg', 'max'))
        cfg = saved1['training_config']
        self.assertEqual(cfg['orthogonal_regularization']['weight'], .004)
        self.assertEqual((cfg['lr_schedule'], cfg['lr_warmup_epochs'], cfg['lr_horizon'], cfg['lr_min']), ('cosine', 2, 10, 1e-5))
        self.assertEqual((cfg['weight_decay'], cfg['weight_decay_policy']), (1e-3, 'decoupled_2d_only'))
        self.assertEqual(len(saved1['optimizer']['param_groups']), 2)
        self.assertEqual(saved1['optimizer']['param_groups'][0]['weight_decay'], 1e-3)
        self.assertEqual(saved1['optimizer']['param_groups'][1]['weight_decay'], 0.0)
        self.assertTrue(split_out.with_name('split.best-note.pt').is_file())

        resumed = self.run_training(split_out, resume=str(split_out.with_name('split.last.pt')),
            epochs=3, feature_width=None, hidden_size=None, head_width=None, gru_layers=None,
            offset_refine_width=None, frame_refine_hidden=None, batch_size=3, accumulation_steps=None, windows_per_file=4)
        self.assertEqual(resumed['epoch'], 4)
        self.assertEqual(resumed['validation_signature'], saved1['validation_signature'])
        split_rows = self.records(split_out)
        self.assertEqual([round(r['lr'], 12) for r in split_rows], [round(r['lr'], 12) for r in full_rows])
        expected_lrs = [round(cosine_epoch_lr(ep, 3e-4, 1e-5, 2, 10), 12) for ep in range(1, 5)]
        self.assertEqual([round(r['lr'], 12) for r in split_rows], expected_lrs)
        for row in split_rows:
            self.assertEqual(set(row['orthogonal_diagnostics']), set(V146ModelTest.paths))
            self.assertAlmostEqual(row['train_loss_components']['orthogonal'], .004 * row['train_orthogonal_loss'])
            self.assertIn('avgf_loss', row['validation'])
            self.assertIn('note_f_avg', row['validation'])

    def test_version_isolation_and_legacy_v144_v145_recipes_preserved(self):
        source = self.root / 'v146.pt'
        saved = self.run_training(source)
        initialized = self.run_training(self.root / 'init146.pt', init_from=str(source), orthogonal_weight=.003)
        self.assertEqual(initialized['model_config'], saved['model_config'])
        self.assertEqual(initialized['training_config']['orthogonal_regularization']['weight'], .003)
        for bad_resume in ({'orthogonal_weight': .003}, {'lr_schedule': 'plateau'},
                           {'weight_decay': 1e-4}, {'weight_decay_policy': 'all_recognizer'},
                           {'lr_warmup_epochs': 3}, {'cnn_hidden_width': 48}):
            with self.subTest(bad_resume=bad_resume), self.assertRaises(ValueError):
                self.run_training(source, resume=str(source.with_name('v146.last.pt')), **bad_resume)

        old145 = self.root / 'old145.pt'
        old144 = self.root / 'old144.pt'
        prior.V144PipelineTest.run_training(self, old145, architecture=V145_ARCHITECTURE)
        prior.V144PipelineTest.run_training(self, old144, architecture=V144_ARCHITECTURE)
        for src, dst_arch in ((old145, V146_ARCHITECTURE), (old144, V146_ARCHITECTURE), (source, V145_ARCHITECTURE), (source, V144_ARCHITECTURE)):
            with self.subTest(dst_arch=dst_arch), self.assertRaisesRegex(ValueError, 'version-isolated'):
                self.run_training(self.root / 'bad.pt', architecture=dst_arch, init_from=str(src))

        resumed145 = self.run_training(old145, resume=str(old145.with_name('old145.last.pt')), architecture='auto')
        self.assertEqual((resumed145['model_version'], resumed145['selection_metric']), ('14.5', 'avgf_loss'))
        self.assertEqual(resumed145['training_config']['lr_schedule'], 'plateau')
        self.assertEqual(resumed145['training_config']['weight_decay'], 1e-4)
        self.assertEqual(resumed145['training_config']['weight_decay_policy'], 'all_recognizer')
        self.assertEqual(resumed145['training_config']['orthogonal_regularization']['weight'], .006)


class V146PreflightTest(unittest.TestCase):
    def test_only_cuda_oom_reduces_microbatch_and_keeps_effective_sixteen(self):
        from diagnostics.v146_gpu_smoke import choose_batch_pair
        calls = []
        def trial(batch, accumulation):
            calls.append((batch, accumulation))
            return {'status': 'passed' if batch == 4 else 'cuda_oom'}
        result = choose_batch_pair(trial)
        self.assertEqual(calls, [(16, 1), (8, 2), (4, 4)])
        self.assertEqual((result['selected_batch_size'], result['selected_accumulation_steps']), (4, 4))


if __name__ == '__main__':
    unittest.main()
