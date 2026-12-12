"""V14.1 training recipe, independent checkpoints and saved-policy compatibility."""
import io
import json
import os
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from piano_ml.augmentation import PROFILE, resolve_profile
from piano_ml.data import MaestroWindows
from piano_ml.inference import load_model
from piano_ml.model import (V141_ARCHITECTURE, V14_ARCHITECTURE, V138_ARCHITECTURE, build_model,
                            LogMelIndependentCNNFourGRUSustainPianoNet)
from piano_ml.policies import default_event_policy
from piano_ml.training import LOSS_COMPONENTS, train
from tests import test_v137_pipeline as v137

POLICY = {'algorithm': 'clip_gain_db_v1', 'gain_db': [-12., 6.], 'peak_ceiling': .98}


class V141PipelineTest(unittest.TestCase):
    setUp = v137.V137PipelineTest.setUp
    tearDown = v137.V137PipelineTest.tearDown
    records = v137.V137PipelineTest.records
    setUpClass = classmethod(lambda cls: torch.set_num_threads(2))

    def options(self, output, **changes):
        return v137.V137PipelineTest.options(self, output, **{
            'architecture': V141_ARCHITECTURE, 'augment': None, 'training_profile': None,
            'gain_db': None, 'fixed_thresholds': None, 'lr': None, **changes})

    def run_training(self, output, **changes):
        with redirect_stdout(io.StringIO()):
            train(self.options(output, **changes))
        return torch.load(output.with_name(output.stem + '.last.pt'), weights_only=True)

    def test_fresh_auto_default_policy_dimensions_and_explicit_legacy_profile(self):
        args = Namespace(training_profile=None, gain_db=None, augment=None, resume=None)
        self.assertEqual(resolve_profile(args, {}, V141_ARCHITECTURE)['augmentation_policy'], POLICY)
        self.assertEqual(resolve_profile(args, {}, V138_ARCHITECTURE), {'training_profile': 'legacy'})
        args.training_profile = 'legacy'; args.augment = False
        self.assertEqual(resolve_profile(args, {}, V141_ARCHITECTURE), {'training_profile': 'legacy'})
        class Captured(Exception): pass
        with patch('piano_ml.training.build_model', side_effect=Captured) as construct:
            with self.assertRaises(Captured):
                train(self.options(self.root / 'defaults.pt', architecture=V141_ARCHITECTURE, feature_width=None,
                                   hidden_size=None, head_width=None, gru_layers=None))
        config = construct.call_args.args[0]
        for key, value in dict(architecture=V141_ARCHITECTURE, feature_width=512,
                               hidden_size=224, head_width=288, gru_layers=2,
                               fft_size=4096, mel_bands=1024, release_frames=3).items():
            self.assertEqual(config[key], value)
        self.assertNotIn('short_fft', config)
        self.assertNotIn('long_fft', config)

    def test_real_training_resume_gain_metadata_accumulation_and_versioned_defaults(self):
        previous = Path.cwd()
        try:
            os.chdir(self.root)
            with redirect_stdout(io.StringIO()):
                args = self.options(None, architecture=V141_ARCHITECTURE, batch_size=3,
                                    accumulation_steps=2, windows_per_file=4)
                args.output = None
                train(args)
        finally:
            os.chdir(previous)
        output = self.root / 'checkpoints/piano-v14.1.pt'
        latest = output.with_name('piano-v14.1.last.pt')
        saved = torch.load(latest, weights_only=True)
        self.assertEqual((saved['model_version'], saved['format_version']), ('14.1', 36))
        self.assertEqual(saved['model_config']['architecture'], V141_ARCHITECTURE)
        self.assertEqual(saved['model_config']['fft_size'], 4096)
        self.assertEqual(saved['model_config']['mel_bands'], 32)
        for obsolete in ('short_fft', 'long_fft', 'short_mels', 'long_mels'):
            self.assertNotIn(obsolete, saved['model_config'])
        config = saved['training_config']
        self.assertEqual(config['training_profile'], PROFILE)
        self.assertEqual(config['augmentation_policy'], POLICY)
        self.assertEqual(config['model_version'], '14.1')
        self.assertEqual(config['fixed_thresholds'], [.5, .5, .5])
        self.assertTrue(config['freeze_thresholds'])
        self.assertEqual(config['effective_batch_size'], 6)
        self.assertEqual(config['lr_patience'], 15)
        self.assertFalse(config['early_stopping'])
        self.assertEqual(saved['selection_metric'], 'avgf_loss')
        self.assertEqual(saved['selection_mode'], 'min')
        self.assertEqual(saved['avgf_betas'], [1, 2, 3, 4, 5])
        self.assertEqual(saved['event_policy'], default_event_policy(V141_ARCHITECTURE))
        self.assertEqual(saved['training_metrics']['gain_stats']['clips'], 8)
        self.assertEqual(saved['training_metrics']['optimizer_steps'], 2)
        self.assertEqual(saved['training_metrics']['loss_components']['threshold'], 0)
        self.assertEqual(len(saved['optimizer']['param_groups']), 1)
        self.assertAlmostEqual(saved['optimizer']['param_groups'][0]['lr'], .0003)
        self.assertTrue(output.with_name('piano-v14.1.best-note.pt').is_file())
        resumed = self.run_training(output, architecture='auto', resume=str(latest),
            feature_width=None, hidden_size=None, head_width=None, gru_layers=None,
            batch_size=3, accumulation_steps=None, windows_per_file=4)
        self.assertEqual(resumed['model_config'], saved['model_config'])
        self.assertEqual(resumed['epoch'], saved['epoch'] + 1)
        self.assertEqual(resumed['training_config']['accumulation_steps'], 2)
        self.assertEqual(resumed['validation_signature'], saved['validation_signature'])
        self.assertEqual(resumed['scheduler']['last_epoch'], saved['scheduler']['last_epoch'] + 1)
        self.assertEqual(resumed['model_version'], '14.1')
        self.assertEqual(load_model(output, torch.device('cpu')).model_version, '14.1')
        history = self.records(output)
        for row in history:
            self.assertEqual(row['model_version'], '14.1')
            self.assertEqual(row['augmentation_policy'], POLICY)
            self.assertEqual(set(row['train_loss_components']), set(LOSS_COMPONENTS))
            self.assertAlmostEqual(sum(row['train_loss_components'].values()), row['train_loss'], places=6)

    def test_labels_and_velocity_stay_unchanged_with_training_gain(self):
        options = dict(note_duration='sustain_extended', pedal_events=True,
                       event_target_mode='triangular', multi_target=True)
        clean = MaestroWindows(self.root, 'train', **options)
        augmented = MaestroWindows(self.root, 'train', augment=True, augmentation_policy=POLICY, **options)
        for key, expected in clean[0][1].items():
            actual = augmented[0][1][key]
            if isinstance(expected, np.ndarray): np.testing.assert_array_equal(actual, expected)
            else: self.assertEqual(actual, expected)

    def test_independent_avgf_and_note_best_ties_fifteen_epoch_lr_and_completion(self):
        output = self.root / 'independent.pt'
        values = iter([(.3, .5), (.2, .4), (.25, .7)] + [(.25, .7000001)] * 15)
        def score(model, *args, **kwargs):
            avgf, note = next(values)
            thresholds = model.learned_thresholds()
            return dict(loss=.1, frame_bce=.1, f1=.2, note_f1=note,
                        note_f_avg=.2, avgf_loss=avgf, onset_f1=.2,
                        precision=.2, recall=.2, threshold=.5, thresholds=thresholds.to_dict())
        with patch('piano_ml.training.score', side_effect=score), redirect_stdout(io.StringIO()):
            train(self.options(output, epochs=18, patience=1))
        best = torch.load(output, weights_only=True)
        note = torch.load(output.with_name('independent.best-note.pt'), weights_only=True)
        latest = torch.load(output.with_name('independent.last.pt'), weights_only=True)
        self.assertEqual((best['epoch'], note['epoch'], latest['epoch']), (2, 3, 18))
        self.assertEqual(note['checkpoint_role'], 'best_note_f1')
        history = self.records(output)
        self.assertEqual(history[15]['lr'], .0003)
        self.assertEqual(history[16]['lr'], .00015)
        self.assertEqual(latest['epoch'], 18)

    def test_explicit_learning_legacy_and_init_resume_guards(self):
        source = self.root / 'source.pt'
        saved = self.run_training(source, training_profile='legacy', augment=False,
                                  initial_thresholds=[.3,.4,.6], freeze_thresholds=False)
        self.assertFalse(saved['training_config']['freeze_thresholds'])
        self.assertEqual(saved['training_config']['training_profile'], 'legacy')
        self.assertNotIn('gain_stats', saved['training_metrics'])
        initialized = self.run_training(self.root / 'initialized.pt', init_from=str(source),
                                      feature_width=None, hidden_size=None, gru_layers=None, head_width=None)
        self.assertEqual(initialized['model_config'], saved['model_config'])
        self.assertEqual(initialized['model_version'], '14.1')
        self.assertEqual(initialized['training_config']['training_profile'], PROFILE)
        old = LogMelIndependentCNNFourGRUSustainPianoNet(feature_width=16, hidden_size=8,
                                                        head_width=16, gru_layers=1)
        old_path = self.root / 'old.pt'
        torch.save({'model': old.state_dict(), 'model_config': old.config}, old_path)
        with self.assertRaisesRegex(ValueError, r'V14\.1.*version-isolated'):
            train(self.options(self.root / 'bad-init.pt', init_from=str(old_path)))
        for option in ('fan_window', 'event_width', 'event_fan_layers'):
            with self.subTest(option=option), self.assertRaisesRegex(ValueError, r'V14\.1.*no FAN'):
                train(self.options(self.root / 'bad-option.pt', **{option: 16}))
        for changes in ({'short_fft':4096},{'feature_width':24},{'training_profile':PROFILE},
                        {'gain_db':[-6,3]}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                train(self.options(source, architecture='auto', resume=str(source.with_name('source.last.pt')),
                                   **changes))

    def test_v14_initialization_is_rejected_and_auto_resume_preserves_v14(self):
        old = build_model(dict(architecture=V14_ARCHITECTURE, feature_width=16,
                               hidden_size=8, head_width=16, gru_layers=1))
        source = self.root / 'v14-init.pt'
        torch.save({'model': old.state_dict(), 'model_config': old.config}, source)
        with self.assertRaisesRegex(ValueError, r'V14\.1.*version-isolated'):
            train(self.options(self.root / 'cross-version.pt', init_from=str(source)))
        output = self.root / 'legacy-v14.pt'
        previous = self.run_training(output, architecture=V14_ARCHITECTURE,
                                     training_profile='legacy', augment=False)
        resumed = self.run_training(output, architecture='auto',
            resume=str(output.with_name('legacy-v14.last.pt')), feature_width=None,
            hidden_size=None, head_width=None, gru_layers=None)
        self.assertEqual(resumed['model_config'], previous['model_config'])
        self.assertEqual(resumed['model_version'], '14')
        self.assertEqual(resumed['training_config']['training_profile'], 'legacy')

    def test_custom_fixed_thresholds_restore_and_cli_selects_v141(self):
        output = self.root / 'custom-thresholds.pt'
        saved = self.run_training(output, fixed_thresholds=[.3, .4, .6])
        resumed = self.run_training(output, architecture='auto',
            resume=str(output.with_name('custom-thresholds.last.pt')),
            feature_width=None, hidden_size=None, head_width=None, gru_layers=None)
        self.assertEqual(saved['training_config']['fixed_thresholds'], [.3, .4, .6])
        self.assertEqual(resumed['training_config']['fixed_thresholds'], [.3, .4, .6])
        self.assertTrue(resumed['training_config']['freeze_thresholds'])
        from piano_ml.__main__ import main
        with patch('piano_ml.__main__.train') as invoked, patch('sys.argv',
                ['piano_ml', 'train', '--architecture', V141_ARCHITECTURE]):
            main()
        self.assertEqual(invoked.call_args.args[0].architecture, V141_ARCHITECTURE)

    def test_no_augmentation_is_rejected_for_default_gain_profile(self):
        with self.assertRaisesRegex(ValueError, 'augmentation'):
            train(self.options(self.root / 'bad.pt', augment=False))


if __name__ == '__main__':
    unittest.main()
