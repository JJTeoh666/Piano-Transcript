"""Narrow coordinated CNNs, soft orthogonality, accumulation and saved policies."""

import copy
import io
import json
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from unittest.mock import patch

import torch

from piano_ml.model import (V143_ARCHITECTURE, V142_ARCHITECTURE, DEFAULT_ARCHITECTURE,
    NarrowOrthogonalCoordinatedPianoNet, CoordinatedDualLogMelFourGRUSustainPianoNet,
    InputProjectedResidualTemporalCNN, build_model, checkpoint_format_version)
from piano_ml.orthogonal import filter_penalty, orthogonal_loss, resolve_orthogonal
from piano_ml.training import train, train_epoch, training_loss
from piano_ml.inference import load_model
from piano_ml.architecture_inspect import inspect_architecture
from tests import test_v142_pipeline as legacy


class V143ModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    @staticmethod
    def small(**changes):
        return NarrowOrthogonalCoordinatedPianoNet(**{**dict(feature_width=16, hidden_size=8,
            head_width=16, gru_layers=1, dropout=0., rnn_backend='native',
            offset_refine_width=16, frame_refine_hidden=8), **changes})

    @staticmethod
    def batch(n=1, frames=6):
        waves = torch.randn(n, (frames-1)*320) * .05
        targets = {h: torch.zeros(n, frames, 1 if h.startswith('pedal') else 88)
                   for h in ('frame','velocity','onset','offset','pedal','pedal_onset','pedal_offset')}
        targets['frame'][:,1:4,40] = 1
        targets['onset'][:,1,40] = 1
        targets['velocity'][:,1,40] = .7
        targets['offset'][:,4,40] = 1
        return waves, targets

    def test_default_count_four_second_forward_and_two_optimizer_steps(self):
        self.assertEqual(build_model({"architecture": V143_ARCHITECTURE}).architecture, V143_ARCHITECTURE)
        self.assertEqual(checkpoint_format_version(V143_ARCHITECTURE), 38)
        m = NarrowOrthogonalCoordinatedPianoNet(rnn_backend='native')
        self.assertEqual(sum(p.numel() for p in m.parameters()), 26038262)
        m.threshold_module.requires_grad_(False)
        self.assertEqual(sum(p.numel() for p in m.parameters() if p.requires_grad), 26038259)
        self.assertEqual(m.config['cnn_hidden_width'], 768)
        self.assertEqual(sum(p.numel() for x in m.orthogonal_convolutions() for p in x.parameters()), 9440256)
        optimizer = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=.0003)
        for step in range(2):
            output = m(torch.randn(1,64000)*.05)
            self.assertTrue(all(x.shape[1] == 201 and torch.isfinite(x).all() for x in output.values()))
            loss = sum(x.square().mean() for x in output.values()) + .001 * orthogonal_loss(m)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        for name,p in m.named_parameters():
            if p.requires_grad:
                self.assertIsNotNone(p.grad, name)
                self.assertTrue(torch.isfinite(p.grad).all(), name)
                self.assertGreater(float(p.grad.abs().sum()), 0, name)

    def test_projected_residual_equation_and_legacy_default(self):
        block = InputProjectedResidualTemporalCNN(32,16,0.,24).eval()
        x = torch.randn(1,9,32)
        expected = torch.nn.functional.gelu(block.convolution(x.transpose(1,2)) + block.skip(x.transpose(1,2))).transpose(1,2)
        torch.testing.assert_close(block(x),expected,rtol=0,atol=0)
        old = InputProjectedResidualTemporalCNN(32,16,0.)
        self.assertEqual(old.convolution[0].out_channels,32)
        self.assertEqual(block.convolution[0].out_channels,24)
        self.assertEqual(block.skip.weight.shape,old.skip.weight.shape)

    def test_penalty_known_filters_scale_invariance_and_gradients(self):
        identity = torch.eye(3).reshape(3,3,1).requires_grad_()
        self.assertEqual(float(filter_penalty(identity).detach()),0)
        identical = torch.ones(3,3,1)
        self.assertAlmostEqual(float(filter_penalty(identical)),2,places=5)
        w = torch.randn(8,12,3,requires_grad=True)
        torch.testing.assert_close(filter_penalty(w),filter_penalty(w * torch.arange(1,9)[:,None,None]))
        filter_penalty(w).backward()
        self.assertTrue(torch.isfinite(w.grad).all())
        self.assertGreater(float(w.grad.abs().sum()),0)
        self.assertTrue(torch.isfinite(filter_penalty(torch.zeros_like(w))))

    def test_penalty_only_reaches_selected_first_convolutions(self):
        m=self.small()
        orthogonal_loss(m).backward()
        selected={id(layer.weight) for layer in m.orthogonal_convolutions()}
        for p in m.parameters():
            self.assertEqual(p.grad is not None, id(p) in selected)

    def test_roundtrip_short_inputs_and_exact_shared_forward(self):
        m=self.small().eval()
        restored=build_model(m.config).eval(); restored.load_state_dict(m.state_dict())
        for n in (1,319,320,321,16001):
            x=torch.randn(1,n)*.05
            with torch.no_grad(): a,b=m(x),restored(x)
            for h in a:
                self.assertEqual(a[h].shape[1],n//320+1)
                torch.testing.assert_close(a[h],b[h],rtol=0,atol=0)
        self.assertEqual(m.config['coordination_policy'],'detached_cross_task_residual_v1')

    def test_accumulation_matches_manually_weighted_gradient_including_partial_group(self):
        torch.manual_seed(4)
        m=self.small(); m.threshold_module.requires_grad_(False)
        expected=copy.deepcopy(m)
        batches=[self.batch(2),self.batch(1),self.batch(1)]
        optimizer=torch.optim.SGD(m.parameters(),lr=.001)
        reference=torch.optim.SGD(expected.parameters(),lr=.001)
        metrics,_=train_epoch(m,batches,optimizer,torch.device('cpu'),accumulation_steps=2,
            train_thresholds=False,orthogonal_weight=.001)
        for group in (batches[:2],batches[2:]):
            reference.zero_grad()
            size=sum(len(w) for w,t in group)
            for w,t in group:
                (training_loss(expected(w),t)*len(w)/size).backward()
            (.001*orthogonal_loss(expected)).backward()
            torch.nn.utils.clip_grad_norm_(expected.parameters(),1.)
            reference.step()
        for a,b in zip(m.parameters(),expected.parameters()):
            torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-7)
        self.assertEqual(metrics['optimizer_steps'],2)
        self.assertAlmostEqual(sum(metrics['loss_components'].values()),metrics['total_loss'],places=6)
        self.assertAlmostEqual(metrics['supervised_loss'] + metrics['loss_components']['orthogonal'],metrics['total_loss'])

    def test_zero_weight_has_no_regularizer_work_or_inference_changes(self):
        m=self.small().eval(); x,t=self.batch()
        with torch.no_grad(): before=m(x)
        for name in ('onset','offset','pedal','frame'):
            self.assertTrue(torch.isfinite(before[name]).all())
        with patch('piano_ml.orthogonal.orthogonal_loss',side_effect=AssertionError('disabled')):
            metrics,_=train_epoch(m,[(x,t)],torch.optim.SGD(m.parameters(),lr=0),torch.device('cpu'),
                train_thresholds=False,orthogonal_weight=0)
        self.assertEqual(metrics['loss_components']['orthogonal'],0)
        with torch.no_grad(): after=m(x)
        for h in before: torch.testing.assert_close(before[h],after[h],rtol=0,atol=0)


class V143PipelineTest(unittest.TestCase):
    setUp=legacy.V142PipelineTest.setUp
    tearDown=legacy.V142PipelineTest.tearDown
    records=legacy.V142PipelineTest.records
    setUpClass=classmethod(lambda cls:torch.set_num_threads(2))

    def options(self,output,**changes):
        return legacy.V142PipelineTest.options(self,output,**{'architecture':V143_ARCHITECTURE,**changes})

    run_training=legacy.V142PipelineTest.run_training

    def test_training_resume_policy_logging_and_checkpoint_roles(self):
        output=self.root/'new.pt'
        saved=self.run_training(output,batch_size=3,accumulation_steps=2,windows_per_file=4)
        self.assertEqual((saved['model_version'],saved['format_version']),('14.3',38))
        self.assertEqual(saved['model_config']['cnn_hidden_width'],24)
        config=saved['training_config']
        self.assertEqual(config['fixed_thresholds'],[.5,.5,.5])
        self.assertEqual(config['orthogonal_regularization']['weight'],.001)
        self.assertEqual(config['augmentation_policy']['gain_db'],[-12.,6.])
        self.assertEqual(config['lr_patience'],15)
        self.assertTrue(output.with_name('new.best-note.pt').exists())
        self.assertEqual(load_model(output,torch.device('cpu')).model_version,'14.3')
        resumed=self.run_training(output,resume=str(output.with_name('new.last.pt')),
            feature_width=None,hidden_size=None,head_width=None,gru_layers=None,
            offset_refine_width=None,frame_refine_hidden=None,batch_size=3,accumulation_steps=None,windows_per_file=4)
        self.assertEqual(resumed['model_config'],saved['model_config'])
        self.assertEqual(resumed['training_config']['orthogonal_regularization'],config['orthogonal_regularization'])
        self.assertEqual(resumed['epoch'],saved['epoch']+1)
        self.assertEqual(resumed['validation_signature'],saved['validation_signature'])
        for row in self.records(output):
            self.assertGreater(row['train_orthogonal_loss'],0)
            self.assertAlmostEqual(row['train_loss_components']['orthogonal'],.001*row['train_orthogonal_loss'])
            self.assertAlmostEqual(row['train_supervised_loss']+row['train_loss_components']['orthogonal'],row['train_loss'])

    def test_guards_and_zero_weight_control(self):
        output=self.root/'control.pt'
        saved=self.run_training(output,orthogonal_weight=0)
        self.assertEqual(saved['training_metrics']['loss_components']['orthogonal'],0)
        with self.assertRaisesRegex(ValueError,'Changing orthogonal'):
            self.run_training(output,resume=str(output.with_name('control.last.pt')),orthogonal_weight=.002)
        with self.assertRaisesRegex(ValueError,'version-isolated'):
            self.run_training(self.root/'wrong.pt',architecture=V142_ARCHITECTURE,init_from=str(output))
        with self.assertRaisesRegex(ValueError,'specific to V14.2'):
            self.run_training(self.root/'warm.pt',init_v14=str(output))
        for value in (-1,float('nan'),float('inf')):
            with self.assertRaises(ValueError):
                resolve_orthogonal(Namespace(orthogonal_weight=value),{},V143_ARCHITECTURE)

    def test_fresh_auto_defaults_without_training_and_saved_architecture_diagram(self):
        class Captured(Exception): pass
        with patch('piano_ml.training.build_model',side_effect=Captured) as construct:
            with self.assertRaises(Captured):
                train(self.options(self.root/'defaults.pt',architecture=V143_ARCHITECTURE,feature_width=None,
                    hidden_size=None,head_width=None,gru_layers=None,offset_refine_width=None,frame_refine_hidden=None))
        self.assertEqual(construct.call_args.args[0]['cnn_hidden_width'],768)
        d=inspect_architecture({'kind':'defaults','model_config':{'architecture':V143_ARCHITECTURE}})
        self.assertEqual(d['total_parameters'],26038262)
        layers={x['id']:x for x in d['layers']}
        self.assertEqual(layers['frame_residual.0.convolution.0']['settings']['out_channels'],768)
        graph={x['id']:x for x in d['graph']}
        self.assertIn('768',graph['frame_residual.0.convolution']['label'])
        self.assertEqual(d['training_config']['orthogonal_regularization']['weight'],.001)


if __name__=='__main__': unittest.main()
