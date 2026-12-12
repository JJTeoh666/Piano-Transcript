"""V12.10 training defaults, version isolation, checkpoints and calibration."""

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

from piano_ml.evaluation import evaluate
from piano_ml.inference import load_model
from piano_ml.model import SeparateCNNSustainPianoNet, SeparateFANSustainPianoNet, V1210_ARCHITECTURE, V122_ARCHITECTURE
from piano_ml.policies import default_event_policy
from piano_ml.training import train, LOSS_COMPONENTS
from tests import test_v123_pipeline as v123


class V1210PipelineTest(unittest.TestCase):
    setUp = v123.V123PipelineTest.setUp
    tearDown = v123.V123PipelineTest.tearDown
    records = v123.V123PipelineTest.records

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def options(self, output, **changes):
        return v123.V123PipelineTest.options(self, output, **{
            'architecture': V1210_ARCHITECTURE, 'event_fan_layers': None,
            'fixed_thresholds': None, 'initial_thresholds': None, 'freeze_thresholds': None,
            'reference_thresholds': None, 'lr': None, **changes})

    def run_training(self, output, **changes):
        with redirect_stdout(io.StringIO()):
            train(self.options(output, **changes))
        return torch.load(output.with_name(output.stem+'.last.pt'), weights_only=True)

    def assert_fixed(self, saved, values):
        self.assertEqual(saved['training_config']['fixed_thresholds'], values)
        self.assertTrue(saved['training_config']['freeze_thresholds'])
        self.assertEqual([g.get('name') for g in saved['optimizer']['param_groups']], ['recognizer'])
        model = load_model(saved['_path'], torch.device('cpu')) if '_path' in saved else None
        if model is not None:
            np.testing.assert_allclose(list(model.learned_thresholds().summary().values()), values, atol=1e-6)
        self.assertEqual(saved['training_metrics']['loss_components']['threshold'], 0)

    def test_version_default_dimensions_files_and_resume(self):
        previous = Path.cwd()
        try:
            os.chdir(self.root)
            args=self.options(None, architecture=V1210_ARCHITECTURE, feature_width=None, hidden_size=None,
                              event_width=None, gru_layers=None, epochs=1)
            args.output=None
            with redirect_stdout(io.StringIO()): train(args)
        finally:
            os.chdir(previous)
        output=self.root/'checkpoints/piano-v12.10.pt'
        latest=output.with_name('piano-v12.10.last.pt')
        for suffix in ('.pt','.best-note.pt','.last.pt','.history.jsonl'):
            self.assertTrue((output.parent/('piano-v12.10'+suffix)).is_file())
        saved=torch.load(latest,weights_only=True)
        self.assertEqual((saved['model_version'],saved['format_version']),('12.10',33))
        for key,value in dict(feature_width=384,hidden_size=224,event_width=192,gru_layers=2,short_fft=2048,long_fft=8192).items():
            self.assertEqual(saved['model_config'][key],value)
        self.assertNotIn('event_fan_layers',saved['model_config'])
        self.assertEqual(saved['model']['onset_cnn.0.weight'].shape,(192,832,3))
        self.assertEqual(saved['event_policy'],default_event_policy(V1210_ARCHITECTURE))
        self.assertEqual(saved['avgf_betas'],[1,2,3,4,5])
        self.assertEqual(saved['selection_metric'],'avgf_loss')
        self.assertEqual(saved['training_config']['lr_patience'],15)
        self.assertFalse(saved['training_config']['early_stopping'])
        self.assertEqual(saved['validation']['calibration_search'],'fixed')
        saved['_path']=latest
        self.assert_fixed(saved,[.5,.5,.5])
        resumed=self.run_training(output,architecture='auto',resume=str(latest),feature_width=None,
                                  hidden_size=None,event_width=None,gru_layers=None)
        self.assertEqual(resumed['model_config'],saved['model_config'])
        self.assertEqual(resumed['epoch'],2)
        self.assert_fixed(resumed,[.5,.5,.5])

    def test_explicit_modes_override_only_fresh_default(self):
        custom=self.run_training(self.root/'fixed.pt',fixed_thresholds=[.3,.6,.7])
        self.assert_fixed(custom,[.3,.6,.7])
        for name,options in [('learn',{'freeze_thresholds':False}),('initial',{'initial_thresholds':[.3,.5,.7]})]:
            with self.subTest(mode=name):
                output=self.root/(name+'.pt')
                saved=self.run_training(output,**options)
                self.assertFalse(saved['training_config']['freeze_thresholds'])
                self.assertNotIn('fixed_thresholds',saved['training_config'])
                self.assertEqual(len(saved['optimizer']['param_groups']),2)
                resumed=self.run_training(output,architecture='auto',resume=str(output.with_name(name+'.last.pt')))
                self.assertFalse(resumed['training_config']['freeze_thresholds'])
                self.assertNotIn('fixed_thresholds',resumed['training_config'])
        frozen=self.run_training(self.root/'frozen.pt',freeze_thresholds=True)
        self.assertTrue(frozen['training_config']['freeze_thresholds'])
        self.assertNotIn('fixed_thresholds',frozen['training_config'])

    def test_initialization_and_option_guards(self):
        model=SeparateCNNSustainPianoNet(feature_width=16,hidden_size=8,event_width=16,gru_layers=1)
        source=self.root/'source.pt'
        torch.save({'model':model.state_dict(),'model_config':model.config,'event_policy':default_event_policy(V1210_ARCHITECTURE)},source)
        initialized=self.run_training(self.root/'init.pt',init_from=str(source),feature_width=None,
                                      hidden_size=None,event_width=None,gru_layers=None)
        self.assertEqual(initialized['model_config'],model.config)
        self.assert_fixed(initialized,[.5,.5,.5])
        with self.assertRaisesRegex(ValueError,'V12.10.*matching model dimensions'):
            train(self.options(self.root/'bad-width.pt',init_from=str(source),event_width=24))
        old=SeparateFANSustainPianoNet(feature_width=16,hidden_size=8,event_width=16,gru_layers=1,event_fan_layers=1)
        torch.save({'model':old.state_dict(),'model_config':old.config},source)
        with self.assertRaisesRegex(ValueError,'V12.10.*version-isolated'):
            train(self.options(self.root/'bad-version.pt',init_from=str(source)))
        for option in ('event_fan_layers','fan_window'):
            with self.subTest(option=option),self.assertRaises(ValueError):
                train(self.options(self.root/'bad-option.pt',**{option:2}))
        legacy=self.run_training(self.root/'legacy.pt',architecture=V122_ARCHITECTURE,event_fan_layers=1)
        self.assertFalse(legacy['training_config']['freeze_thresholds'])
        resumed=self.run_training(self.root/'legacy.pt',architecture='auto',event_fan_layers=None,
                                  resume=str(self.root/'legacy.last.pt'))
        self.assertEqual(resumed['model_version'],'12.2')
        self.assertEqual(resumed['event_policy']['event_target_mode'],'binary_two_frame')
        self.assertFalse(resumed['training_config']['freeze_thresholds'])

    def test_primary_note_best_logging_and_exact_lr_patience(self):
        output=self.root/'scores.pt'
        values=iter([(.3,.5),(.2,.4),(.25,.7),(.26,.7000001)])
        def score(model,*args,**kwargs):
            avgf,note=next(values);thresholds=model.learned_thresholds()
            return dict(loss=.1,frame_bce=.1,f1=.2,note_f1=note,note_f_avg=.2,avgf_loss=avgf,
                        onset_f1=.2,precision=.2,recall=.2,threshold=thresholds.frame,thresholds=thresholds.to_dict())
        with patch('piano_ml.training.score',side_effect=score):
            latest=self.run_training(output,epochs=4)
        self.assertEqual(torch.load(output,weights_only=True)['epoch'],2)
        self.assertEqual(torch.load(self.root/'scores.best-note.pt',weights_only=True)['epoch'],3)
        self.assertEqual(latest['epoch'],4)
        history=self.records(output)
        for row in history:
            self.assertEqual(set(row['train_loss_components']),set(LOSS_COMPONENTS))
            self.assertAlmostEqual(sum(row['train_loss_components'].values()),row['train_loss'],places=6)
            self.assertEqual(row['threshold_loss'],0)
            self.assertGreaterEqual(row['train_frame_bce'],0)
        def flat(model,*args,**kwargs):
            thresholds=model.learned_thresholds()
            return dict(loss=.1,frame_bce=.1,f1=.2,onset_f1=.2,note_f1=.2,note_f_avg=.2,avgf_loss=.3,
                        precision=.2,recall=.2,threshold=thresholds.frame,thresholds=thresholds.to_dict())
        plateau=self.root/'plateau.pt'
        with patch('piano_ml.training.score',side_effect=flat):
            final=self.run_training(plateau,epochs=16)
        rows=self.records(plateau)
        self.assertEqual(final['epoch'],16)
        self.assertEqual(len(rows),16)
        self.assertEqual(rows[14]['lr'],.0003)
        self.assertEqual(rows[15]['lr'],.00015)

    def test_window_full_evaluation_and_calibrated_checkpoint(self):
        source=self.root/'eval.pt'
        self.run_training(source)
        args=Namespace(data=str(self.root),checkpoint=str(source),split='validation',threshold=None,
                       thresholds=None,frame_threshold=None,selection_metric='auto',full_recordings=False,
                       min_note_seconds=None,seconds=1,max_files=None,windows_per_file=1,batch_size=1,
                       workers=0,device='cpu',calibrate_output=None,output=None)
        for full in (False,True):
            args.full_recordings=full
            with redirect_stdout(io.StringIO()):report=evaluate(args)
            self.assertEqual(report['model_version'],'12.10')
            self.assertEqual(report['avgf_betas'],[1,2,3,4,5])
            self.assertEqual(report['event_policy'],default_event_policy(V1210_ARCHITECTURE))
            self.assertTrue(np.isfinite(report['avgf_loss']))
        args.tune_thresholds=True;args.selection_metric='note_f1';args.calibrate_output=str(self.root/'tuned.pt')
        args.calibration_values=[.5]
        with redirect_stdout(io.StringIO()):evaluate(args)
        tuned=torch.load(self.root/'tuned.pt',weights_only=True)
        self.assertEqual(tuned['model_config']['architecture'],V1210_ARCHITECTURE)
        self.assertEqual(tuned['checkpoint_purpose'],'inference_calibrated')


if __name__=='__main__':unittest.main()
