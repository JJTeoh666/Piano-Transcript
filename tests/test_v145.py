"""Wide identity CNNs, version-isolated training and stronger filter diversity."""

import io
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from unittest.mock import patch

import torch
from torch import nn

from piano_ml.model import (V15_ARCHITECTURE, DEFAULT_ARCHITECTURE, V144_ARCHITECTURE, V145_ARCHITECTURE, V146_ARCHITECTURE,
    IdentityOrthogonalCoordinatedPianoNet, IdentityResidualTemporalCNN,
    OrthogonalCoordinatedPianoNet, ResidualTemporalCNN, build_model, checkpoint_format_version)
from piano_ml.orthogonal import orthogonal_loss, resolve_orthogonal
from piano_ml.training import train
from piano_ml.inference import load_model
from tests import test_v144 as prior
from tests import test_v142_model as routing


class V145ModelTest(unittest.TestCase):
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
    test_per_path_diagnostics_and_legacy_weight_default = prior.V144ModelTest.test_per_path_diagnostics_and_legacy_weight_default

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    @staticmethod
    def small(**changes):
        return IdentityOrthogonalCoordinatedPianoNet(**{**dict(feature_width=16, hidden_size=8,
            head_width=16, gru_layers=1, dropout=0., rnn_backend='native',
            offset_refine_width=16, frame_refine_hidden=8), **changes})

    def test_default_budget_four_second_forward_and_two_optimizer_steps(self):
        self.assertEqual(DEFAULT_ARCHITECTURE, V15_ARCHITECTURE)
        self.assertEqual(checkpoint_format_version(V145_ARCHITECTURE), 40)
        m = IdentityOrthogonalCoordinatedPianoNet(rnn_backend='native')
        self.assertEqual(sum(p.numel() for p in m.parameters()), 37_710_838)
        m.threshold_module.requires_grad_(False)
        self.assertEqual(sum(p.numel() for p in m.parameters() if p.requires_grad), 37_710_835)
        self.assertEqual((m.config['task_width'], m.config['cnn_hidden_width']), (1024,1024))
        self.assertEqual(m.config['residual_skip'], 'identity')
        for path in self.paths:
            block = getattr(m, path+'_residual')[0]
            self.assertIsInstance(block, IdentityResidualTemporalCNN)
            self.assertEqual(block.convolution[0].in_channels,1024)
            self.assertEqual(block.convolution[4].out_channels,1024)
            self.assertEqual(getattr(m,path+'_temporal').input_size,1024)
        self.assertFalse(any('.skip.' in name for name in m.state_dict()))
        optimizer = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.0003)
        initial = m.frame_residual[0].convolution[0].weight.detach().clone()
        for step in range(2):
            output = m(torch.randn(1,64000)*.05)
            for head, values in output.items():
                self.assertEqual(values.shape,(1,201,1 if head.startswith('pedal') else 88))
            loss = sum(nn.functional.binary_cross_entropy_with_logits(x,torch.full_like(x,.1))
                       for x in output.values()) + .006*orthogonal_loss(m)
            optimizer.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(),1.); optimizer.step()
        self.assertFalse(torch.equal(initial,m.frame_residual[0].convolution[0].weight))
        for name,p in m.named_parameters():
            if p.requires_grad:
                self.assertIsNotNone(p.grad,name)
                self.assertTrue(torch.isfinite(p.grad).all(),name)
                self.assertGreater(float(p.grad.abs().sum()),0,name)

    def test_identity_equation_zero_main_branch_and_input_gradient(self):
        block = IdentityResidualTemporalCNN(32,0.,24).eval()
        x = torch.randn(2,9,32,requires_grad=True)
        expected = nn.functional.gelu(x+block.convolution(x.transpose(1,2)).transpose(1,2))
        torch.testing.assert_close(block(x),expected,rtol=0,atol=0)
        for parameter in block.convolution.parameters():
            nn.init.zeros_(parameter)
        torch.testing.assert_close(block(x),nn.functional.gelu(x),rtol=0,atol=0)
        block(x).sum().backward()
        self.assertGreater(float(x.grad.abs().sum()),0)
        self.assertFalse(hasattr(block,'skip'))
        self.assertEqual(set(block.state_dict()),{'convolution.'+n for n in block.convolution.state_dict()})

    def test_exact_task_inputs_normalized_head_inputs_and_no_gru_bypasses(self):
        m = self.small().eval(); seen = {}; hooks = []
        for path in self.paths:
            for suffix in ('residual','temporal','norm','cnn'):
                key=path+'_'+suffix
                hooks.append(getattr(m,key).register_forward_pre_hook(
                    lambda module,args,key=key: seen.__setitem__(key+'_input',args[0])))
                hooks.append(getattr(m,key).register_forward_hook(
                    lambda module,args,value,key=key: seen.__setitem__(key+'_output',value)))
        with torch.no_grad(): m(torch.randn(1,3201)*.05)
        for hook in hooks: hook.remove()
        shared=seen['frame_residual_input']
        for path in self.paths:
            self.assertIs(seen[path+'_residual_input'],shared)
            self.assertIs(seen[path+'_temporal_input'],seen[path+'_residual_output'])
            torch.testing.assert_close(seen[path+'_norm_input'],seen[path+'_temporal_output'][0],rtol=0,atol=0)
            torch.testing.assert_close(seen[path+'_cnn_input'],seen[path+'_norm_output'].transpose(1,2),rtol=0,atol=0)
            self.assertEqual(seen[path+'_temporal_input'].shape[-1],32)
        replacements=[getattr(m,path+'_norm').register_forward_hook(lambda mod,args,value:torch.zeros_like(value))
                      for path in self.paths]
        with torch.no_grad():
            a=m(torch.randn(1,3201)*.05); b=m(torch.randn(1,3201)*.3)
        for hook in replacements: hook.remove()
        for head in self.heads: torch.testing.assert_close(a[head],b[head],rtol=0,atol=0)

    def test_custom_depth_roundtrip_and_v144_outputs_unchanged(self):
        old=OrthogonalCoordinatedPianoNet(feature_width=16,hidden_size=8,head_width=16,
            gru_layers=1,dropout=0.,rnn_backend='native',offset_refine_width=16,frame_refine_hidden=8).eval()
        x=torch.randn(1,3201)*.05
        with torch.no_grad(): before=old(x)
        m=self.small(feature_width=24,hidden_size=16,head_width=32,gru_layers=3,
            residual_blocks=2,cnn_hidden_width=40).eval()
        self.assertEqual(m.config['task_width'],48)
        for path in self.paths:
            extra=getattr(m,path+'_residual')[1]
            self.assertIsInstance(extra,ResidualTemporalCNN)
            self.assertEqual(extra.convolution[0].in_channels,48)
            self.assertEqual(extra.convolution[0].out_channels,96)
        restored=build_model(m.config).eval(); restored.load_state_dict(m.state_dict())
        with torch.no_grad(): a,b,after=m(x),restored(x),old(x)
        for head in a:
            torch.testing.assert_close(a[head],b[head],rtol=0,atol=0)
            torch.testing.assert_close(before[head],after[head],rtol=0,atol=0)
        self.assertTrue(hasattr(old.frame_residual[0],'skip'))
        self.assertEqual(old.frame_temporal.input_size,16)

    def test_invalid_widths_policies_and_legacy_coefficients(self):
        for changes in ({'task_width':16},{'task_width':True},{'residual_skip':'projected'},
                        {'cnn_hidden_width':17},{'feature_width':True},{'feature_width':15}):
            with self.subTest(changes=changes),self.assertRaises(ValueError): self.small(**changes)
        for changes in ({'width':15},{'width':True},{'width':32,'hidden_width':17}, {'width':32,'dropout':1.}):
            with self.subTest(changes=changes),self.assertRaises(ValueError): IdentityResidualTemporalCNN(**changes)
        self.assertEqual(resolve_orthogonal(Namespace(),{},V145_ARCHITECTURE)['orthogonal_regularization']['weight'],.006)
        self.assertEqual(resolve_orthogonal(Namespace(),{},V144_ARCHITECTURE)['orthogonal_regularization']['weight'],.003)
        for value in (-1,float('nan'),float('inf')):
            with self.assertRaises(ValueError): resolve_orthogonal(Namespace(orthogonal_weight=value),{},V145_ARCHITECTURE)


class V145PipelineTest(unittest.TestCase):
    setUp=prior.V144PipelineTest.setUp
    tearDown=prior.V144PipelineTest.tearDown
    records=prior.V144PipelineTest.records
    run_training=prior.V144PipelineTest.run_training
    setUpClass=classmethod(lambda cls:torch.set_num_threads(2))
    test_independent_avgf_and_note_best_ties_fifteen_epoch_lr_and_completion = prior.legacy.V142PipelineTest.test_independent_avgf_and_note_best_ties_fifteen_epoch_lr_and_completion

    def options(self,output,**changes):
        return prior.legacy.V142PipelineTest.options(self,output,**{'architecture':V145_ARCHITECTURE,**changes})

    def test_fresh_auto_defaults_and_versioned_output(self):
        class Captured(Exception): pass
        with patch('piano_ml.training.build_model',side_effect=Captured) as construct:
            with self.assertRaises(Captured):
                train(self.options(self.root/'defaults.pt',architecture=V145_ARCHITECTURE,feature_width=None,
                    hidden_size=None,head_width=None,gru_layers=None,offset_refine_width=None,frame_refine_hidden=None))
        config=construct.call_args.args[0]
        self.assertEqual(config['architecture'],V145_ARCHITECTURE)
        self.assertEqual((config['feature_width'],config['hidden_size'],config['head_width'],config['cnn_hidden_width']),(512,224,288,1024))
        from pathlib import Path
        import os
        previous=Path.cwd()
        try:
            os.chdir(self.root)
            args=self.options(None,architecture=V145_ARCHITECTURE)
            args.output=None
            with redirect_stdout(io.StringIO()): train(args)
        finally: os.chdir(previous)
        self.assertTrue((self.root/'checkpoints/piano-v14.5.last.pt').is_file())

    def test_training_resume_logging_policies_and_partial_batches(self):
        output=self.root/'new.pt'
        saved=self.run_training(output,batch_size=3,accumulation_steps=2,windows_per_file=4)
        self.assertEqual((saved['model_version'],saved['format_version']),('14.5',40))
        self.assertEqual((saved['model_config']['task_width'],saved['model_config']['cnn_hidden_width']),(32,32))
        cfg=saved['training_config']
        self.assertEqual(cfg['orthogonal_regularization']['weight'],.006)
        self.assertEqual(cfg['fixed_thresholds'],[.5,.5,.5])
        self.assertEqual(cfg['augmentation_policy']['gain_db'],[-12.,6.])
        self.assertEqual(cfg['initialization']['mode'],'random')
        self.assertEqual(cfg['lr_patience'],15)
        self.assertTrue(output.with_name('new.best-note.pt').is_file())
        self.assertEqual(load_model(output,torch.device('cpu')).model_version,'14.5')
        self.assertEqual(saved['training_metrics']['optimizer_steps'],2)
        resumed=self.run_training(output,resume=str(output.with_name('new.last.pt')),
            feature_width=None,hidden_size=None,head_width=None,gru_layers=None,offset_refine_width=None,
            frame_refine_hidden=None,batch_size=3,accumulation_steps=None,windows_per_file=4)
        self.assertEqual(resumed['model_config'],saved['model_config'])
        self.assertEqual(resumed['validation_signature'],saved['validation_signature'])
        self.assertEqual(resumed['epoch'],saved['epoch']+1)
        self.assertEqual(resumed['training_config']['orthogonal_regularization'],cfg['orthogonal_regularization'])
        for row in self.records(output):
            self.assertEqual(set(row['orthogonal_diagnostics']),set(V145ModelTest.paths))
            self.assertAlmostEqual(row['train_loss_components']['orthogonal'],.006*row['train_orthogonal_loss'])
            self.assertAlmostEqual(row['train_supervised_loss']+row['train_loss_components']['orthogonal'],row['train_loss'])

    def test_compatible_init_controls_and_cross_version_resume_guards(self):
        source=self.root/'source.pt'; saved=self.run_training(source)
        initialized=self.run_training(self.root/'init.pt',init_from=str(source),orthogonal_weight=.003)
        self.assertEqual(initialized['model_config'],saved['model_config'])
        self.assertEqual(initialized['training_config']['orthogonal_regularization']['weight'],.003)
        self.assertEqual(initialized['training_config']['initialization']['mode'],'compatible_checkpoint')
        for changes in ({'orthogonal_weight':.003},{'cnn_hidden_width':48},{'event_width':16},{'fan_window':8192}):
            with self.subTest(changes=changes),self.assertRaises(ValueError):
                self.run_training(source,resume=str(source.with_name('source.last.pt')),**changes)
        old=self.root/'old.pt'
        prior.V144PipelineTest.run_training(self,old,architecture=V144_ARCHITECTURE)
        for path,architecture in ((old,V145_ARCHITECTURE),(source,V144_ARCHITECTURE)):
            with self.subTest(architecture=architecture),self.assertRaisesRegex(ValueError,'version-isolated'):
                self.run_training(self.root/'bad.pt',architecture=architecture,init_from=str(path))
        restored=self.run_training(old,resume=str(old.with_name('old.last.pt')),architecture='auto')
        self.assertEqual(restored['model_version'],'14.4')
        self.assertEqual(restored['training_config']['orthogonal_regularization']['weight'],.003)
        self.assertNotIn('task_width',restored['model_config'])


class V145PreflightTest(unittest.TestCase):
    def test_only_cuda_oom_reduces_microbatch_and_keeps_effective_sixteen(self):
        from diagnostics.v145_gpu_smoke import choose_batch_pair
        calls=[]
        def trial(batch,accumulation):
            calls.append((batch,accumulation))
            return {'status':'passed' if batch==4 else 'cuda_oom'}
        result=choose_batch_pair(trial)
        self.assertEqual(calls,[(16,1),(8,2),(4,4)])
        self.assertEqual((result['selected_batch_size'],result['selected_accumulation_steps']),(4,4))
        calls=[]
        result=choose_batch_pair(lambda batch,accumulation:calls.append((batch,accumulation)) or {'status':'failed'})
        self.assertEqual(calls,[(16,1)])
        self.assertEqual(result['status'],'failed')


if __name__=='__main__': unittest.main()
