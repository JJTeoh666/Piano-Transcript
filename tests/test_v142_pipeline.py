"""V14.2 training recipe, independent checkpoints and saved-policy compatibility."""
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
from piano_ml.model import (V142_ARCHITECTURE, V14_ARCHITECTURE, V138_ARCHITECTURE, build_model,
                            LogMelIndependentCNNFourGRUSustainPianoNet)
from piano_ml.policies import default_event_policy
from piano_ml.training import LOSS_COMPONENTS, train
from tests import test_v137_pipeline as v137

POLICY = {'algorithm': 'clip_gain_db_v1', 'gain_db': [-12., 6.], 'peak_ceiling': .98}


class V142PipelineTest(unittest.TestCase):
    setUp = v137.V137PipelineTest.setUp
    tearDown = v137.V137PipelineTest.tearDown
    records = v137.V137PipelineTest.records
    setUpClass = classmethod(lambda cls: torch.set_num_threads(2))

    def options(self, output, **changes):
        return v137.V137PipelineTest.options(self, output, **{
            'architecture': V142_ARCHITECTURE, 'augment': None, 'training_profile': None,
            'gain_db': None, 'fixed_thresholds': None, 'lr': None,
            'offset_refine_width':16, 'frame_refine_hidden':8, **changes})

    def run_training(self, output, **changes):
        with redirect_stdout(io.StringIO()):
            train(self.options(output, **changes))
        return torch.load(output.with_name(output.stem + '.last.pt'), weights_only=True)

    def test_fresh_auto_v142_policy_dimensions_and_explicit_legacy_profile(self):
        args = Namespace(training_profile=None, gain_db=None, augment=None, resume=None)
        self.assertEqual(resolve_profile(args, {}, V142_ARCHITECTURE)['augmentation_policy'], POLICY)
        self.assertEqual(resolve_profile(args, {}, V138_ARCHITECTURE), {'training_profile': 'legacy'})
        args.training_profile = 'legacy'; args.augment = False
        self.assertEqual(resolve_profile(args, {}, V142_ARCHITECTURE), {'training_profile': 'legacy'})
        class Captured(Exception): pass
        with patch('piano_ml.training.build_model', side_effect=Captured) as construct:
            with self.assertRaises(Captured):
                train(self.options(self.root / 'defaults.pt', architecture=V142_ARCHITECTURE, feature_width=None,
                                   hidden_size=None, head_width=None, gru_layers=None,
                                   offset_refine_width=None, frame_refine_hidden=None))
        config = construct.call_args.args[0]
        for key, value in dict(architecture=V142_ARCHITECTURE, feature_width=512,
                               hidden_size=224, head_width=288, gru_layers=2,
                               short_fft=2048, long_fft=8192, release_frames=3,
                               offset_refine_width=128, frame_refine_hidden=128).items():
            self.assertEqual(config[key], value)
        self.assertNotIn('fft_size', config)

    def test_real_training_resume_gain_metadata_accumulation_and_versioned_defaults(self):
        previous = Path.cwd()
        try:
            os.chdir(self.root)
            with redirect_stdout(io.StringIO()):
                args = self.options(None, architecture=V142_ARCHITECTURE, batch_size=3,
                                    accumulation_steps=2, windows_per_file=4)
                args.output = None
                train(args)
        finally:
            os.chdir(previous)
        output = self.root / 'checkpoints/piano-v14.2.pt'
        latest = output.with_name('piano-v14.2.last.pt')
        saved = torch.load(latest, weights_only=True)
        self.assertEqual((saved['model_version'], saved['format_version']), ('14.2', 37))
        self.assertEqual(saved['model_config']['architecture'], V142_ARCHITECTURE)
        self.assertNotIn('fft_size', saved['model_config'])
        self.assertEqual(saved['model_config']['short_mels'], 16)
        self.assertEqual(saved['model_config']['long_mels'], 16)
        config = saved['training_config']
        self.assertEqual(config['training_profile'], PROFILE)
        self.assertEqual(config['augmentation_policy'], POLICY)
        self.assertEqual(config['model_version'], '14.2')
        self.assertEqual(config['initialization']['mode'],'random')
        self.assertEqual(config['fixed_thresholds'], [.5, .5, .5])
        self.assertTrue(config['freeze_thresholds'])
        self.assertEqual(config['effective_batch_size'], 6)
        self.assertEqual(config['lr_patience'], 15)
        self.assertFalse(config['early_stopping'])
        self.assertEqual(saved['selection_metric'], 'avgf_loss')
        self.assertEqual(saved['selection_mode'], 'min')
        self.assertEqual(saved['avgf_betas'], [1, 2, 3, 4, 5])
        self.assertEqual(saved['event_policy'], default_event_policy(V142_ARCHITECTURE))
        self.assertEqual(saved['training_metrics']['gain_stats']['clips'], 8)
        self.assertEqual(saved['training_metrics']['optimizer_steps'], 2)
        self.assertEqual(saved['training_metrics']['loss_components']['threshold'], 0)
        self.assertEqual(len(saved['optimizer']['param_groups']), 1)
        self.assertAlmostEqual(saved['optimizer']['param_groups'][0]['lr'], .0003)
        self.assertTrue(output.with_name('piano-v14.2.best-note.pt').is_file())
        resumed = self.run_training(output, architecture=V142_ARCHITECTURE, resume=str(latest),
            feature_width=None, hidden_size=None, head_width=None, gru_layers=None,
            batch_size=3, accumulation_steps=None, windows_per_file=4)
        self.assertEqual(resumed['model_config'], saved['model_config'])
        self.assertEqual(resumed['epoch'], saved['epoch'] + 1)
        self.assertEqual(resumed['training_config']['accumulation_steps'], 2)
        self.assertEqual(resumed['validation_signature'], saved['validation_signature'])
        self.assertEqual(resumed['scheduler']['last_epoch'], saved['scheduler']['last_epoch'] + 1)
        self.assertEqual(resumed['model_version'], '14.2')
        self.assertEqual(load_model(output, torch.device('cpu')).model_version, '14.2')
        history = self.records(output)
        for row in history:
            self.assertEqual(row['model_version'], '14.2')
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
        self.assertEqual(initialized['model_version'], '14.2')
        self.assertEqual(initialized['training_config']['training_profile'], PROFILE)
        old = LogMelIndependentCNNFourGRUSustainPianoNet(feature_width=16, hidden_size=8,
                                                        head_width=16, gru_layers=1)
        old_path = self.root / 'old.pt'
        torch.save({'model': old.state_dict(), 'model_config': old.config}, old_path)
        with self.assertRaisesRegex(ValueError, r'V14\.2.*version-isolated'):
            train(self.options(self.root / 'bad-init.pt', init_from=str(old_path)))
        for option in ('fan_window', 'event_width', 'event_fan_layers'):
            with self.subTest(option=option), self.assertRaisesRegex(ValueError, r'V14\.2.*no FAN'):
                train(self.options(self.root / 'bad-option.pt', **{option: 16}))
        for changes in ({'short_fft':4096},{'feature_width':24},{'training_profile':PROFILE},
                        {'gain_db':[-6,3]}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                train(self.options(source, architecture=V142_ARCHITECTURE, resume=str(source.with_name('source.last.pt')),
                                   **changes))

    def test_init_v14_is_explicit_matching_zero_correction_and_fresh_optimizer(self):
        source_model = build_model(dict(architecture=V14_ARCHITECTURE, feature_width=16,
            hidden_size=8, head_width=16, gru_layers=1)).eval()
        source = self.root / 'original-v14.pt'
        torch.save({'model':source_model.state_dict(), 'model_config':source_model.config,
                    'model_version':'14', 'epoch':95, 'event_policy':default_event_policy(V14_ARCHITECTURE)}, source)
        wave = torch.randn(1,1600)
        with torch.no_grad(): expected = source_model(wave)
        original_score = __import__('piano_ml.training',fromlist=['score']).score
        calls=[]
        def check_initial(model, *args, **kwargs):
            if not calls:
                model.eval()
                with torch.no_grad(): actual=model(wave)
                for name in expected: self.assertTrue(torch.equal(actual[name],expected[name]), name)
            calls.append(True)
            return original_score(model,*args,**kwargs)
        destination = self.root / 'warm.pt'
        with patch('piano_ml.training.score',side_effect=check_initial):
            saved=self.run_training(destination,init_v14=str(source),feature_width=None,hidden_size=None,
                gru_layers=None,head_width=None)
        self.assertEqual(saved['epoch'],1)
        self.assertEqual(saved['training_config']['initialization']['mode'],'v14_warm_start')
        self.assertEqual(saved['training_config']['initialization']['source_epoch'],95)
        self.assertEqual(saved['training_config']['fixed_thresholds'],[.5,.5,.5])
        self.assertEqual(saved['optimizer_steps_total'],saved['training_metrics']['optimizer_steps'])
        self.assertEqual(self.records(destination)[0]['initialization'],saved['training_config']['initialization'])
        self.assertGreaterEqual(len(calls),2)
        with self.assertRaisesRegex(ValueError,'version-isolated'):
            train(self.options(self.root/'ordinary.pt',init_from=str(source)))
        for options in ({'resume':str(source),'init_v14':str(source)},
                        {'init_from':str(source),'init_v14':str(source)},
                        {'architecture':V14_ARCHITECTURE,'init_v14':str(source)},
                        {'init_v14':str(source),'feature_width':24}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                train(self.options(self.root/'rejected.pt',**options))
        resumed=self.run_training(destination,architecture='auto',resume=str(destination.with_name('warm.last.pt')),
            feature_width=None,hidden_size=None,gru_layers=None,head_width=None,
            offset_refine_width=None,frame_refine_hidden=None)
        self.assertEqual(resumed['training_config']['initialization'],saved['training_config']['initialization'])
        self.assertEqual(resumed['epoch'],2)

    def test_cli_chooses_v142_and_warm_start_controls(self):
        from piano_ml.__main__ import main
        with patch('piano_ml.__main__.train') as invoked, patch('sys.argv',
            ['piano_ml','train','--architecture',V142_ARCHITECTURE,'--init-v14','source.pt',
             '--offset-refine-width','64','--frame-refine-hidden','32']): main()
        args=invoked.call_args.args[0]
        self.assertEqual(args.init_v14,'source.pt')
        self.assertEqual((args.offset_refine_width,args.frame_refine_hidden),(64,32))

    def test_correction_settings_are_version_isolated_and_restore(self):
        destination=self.root/'custom.pt'
        saved=self.run_training(destination,offset_refine_width=24,frame_refine_hidden=12)
        resumed=self.run_training(destination,architecture='auto',resume=str(destination.with_name('custom.last.pt')),
            feature_width=None,hidden_size=None,gru_layers=None,head_width=None,
            offset_refine_width=None,frame_refine_hidden=None)
        self.assertEqual(resumed['model_config'],saved['model_config'])
        with self.assertRaisesRegex(ValueError,'resumed V14.2'):
            train(self.options(destination,resume=str(destination.with_name('custom.last.pt')),offset_refine_width=16))
        with self.assertRaisesRegex(ValueError,'specific to V14.2'):
            train(self.options(self.root/'legacy.pt',architecture=V14_ARCHITECTURE))

    def test_no_augmentation_is_rejected_for_default_gain_profile(self):
        with self.assertRaisesRegex(ValueError, 'augmentation'):
            train(self.options(self.root / 'bad.pt', augment=False))


if __name__ == '__main__':
    unittest.main()
