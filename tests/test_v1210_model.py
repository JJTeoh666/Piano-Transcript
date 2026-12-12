"""V12.10's direct event routing, spectral frontend and exact parameter budget."""

import io
import unittest

import torch
from torch.nn import functional as F

from piano_ml.model import (V1210_ARCHITECTURE, SeparateCNNSustainPianoNet,
                            SeparateFANSustainPianoNet, FourierAnalysisLayer,
                            build_model, model_config, checkpoint_format_version,
                            default_selection_metric)
from piano_ml.policies import default_event_policy


class V1210ModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    @staticmethod
    def small(**options):
        config=dict(feature_width=16,hidden_size=8,gru_layers=1,event_width=16,dropout=0)
        config.update(options)
        return SeparateCNNSustainPianoNet(**config)

    @staticmethod
    def assert_gradients(module,active=True):
        parameters=list(module.parameters())
        if active:
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters)
            assert sum(float(p.grad.abs().sum()) for p in parameters)>0
        else:
            assert all(p.grad is None for p in parameters)

    def test_default_budget_alignment_finite_backward_and_optimizer(self):
        model=SeparateCNNSustainPianoNet()
        self.assertEqual(sum(p.numel() for p in model.parameters()),10946086)
        self.assertEqual(model.architecture,V1210_ARCHITECTURE)
        self.assertEqual(model.model_version,'12.10')
        self.assertEqual(checkpoint_format_version(V1210_ARCHITECTURE),33)
        self.assertEqual(default_selection_metric(V1210_ARCHITECTURE),'avgf_loss')
        self.assertEqual(default_event_policy(V1210_ARCHITECTURE)['event_target_mode'],'triangular')
        self.assertEqual(model.event_input_norm.normalized_shape,(832,))
        self.assertFalse(any(isinstance(m,FourierAnalysisLayer) for m in model.modules()))
        self.assertFalse(any('fan' in k for k in model.state_dict()))
        self.assertFalse(hasattr(model,'pedal_temporal'))
        self.assertFalse(hasattr(model,'joint_fusion'))
        for name in ('onset','offset','pedal'):
            cnn=getattr(model,name+'_cnn')
            self.assertEqual((cnn[0].in_channels,cnn[0].out_channels),(832,192))
            self.assertEqual(cnn[0].kernel_size,(3,))
            self.assertEqual(cnn[0].padding,(1,))
            self.assertEqual(cnn[1].num_groups,8)
        model.threshold_module.requires_grad_(False)
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad),10946083)
        outputs=model(torch.randn(1,64000)*.1)
        self.assertEqual(set(outputs),{'frame','velocity','onset','offset','pedal','pedal_onset','pedal_offset'})
        for head,value in outputs.items():
            self.assertEqual(value.shape,(1,201,1 if head.startswith('pedal') else 88))
            self.assertTrue(torch.isfinite(value).all())
        loss=sum(F.binary_cross_entropy_with_logits(v,torch.full_like(v,.3)) for v in outputs.values())
        loss.backward()
        for name,p in model.named_parameters():
            if name.startswith('threshold_module.'):
                self.assertIsNone(p.grad)
            else:
                self.assertIsNotNone(p.grad,name)
                self.assertTrue(torch.isfinite(p.grad).all(),name)
                self.assertGreater(float(p.grad.abs().sum()),0,name)
        original=model.onset_cnn[0].weight.detach().clone()
        torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=.0003).step()
        self.assertFalse(torch.equal(original,model.onset_cnn[0].weight))

    def test_exact_direct_normalized_concatenation_and_head_routing(self):
        model=self.small().eval();observed={};hooks=[]
        for name in ('sequence_norm','parallel_residual','event_input_norm','residual','onset_cnn','offset_cnn','pedal_cnn'):
            hooks.append(getattr(model,name).register_forward_hook(lambda m,a,r,key=name:observed.__setitem__(key,r)))
        for name in ('event_input_norm','onset_cnn','offset_cnn','pedal_cnn','frame_head','velocity_head','onset_head','offset_head','pedal_head','pedal_onset_head','pedal_offset_head'):
            hooks.append(getattr(model,name).register_forward_pre_hook(lambda m,a,key=name:observed.__setitem__(key+'_input',a[0])))
        outputs=model(torch.randn(1,3201)*.1)
        for hook in hooks:hook.remove()
        expected=torch.cat((observed['sequence_norm'],observed['parallel_residual']),dim=-1)
        torch.testing.assert_close(observed['event_input_norm_input'],expected,rtol=0,atol=0)
        event=observed['event_input_norm'].transpose(1,2)
        for name in ('onset','offset','pedal'):
            torch.testing.assert_close(observed[name+'_cnn_input'],event,rtol=0,atol=0)
        self.assertIs(observed['frame_head_input'],observed['residual'])
        self.assertIs(observed['velocity_head_input'],observed['residual'])
        for name in outputs:
            if name in ('frame','velocity'):continue
            owner='pedal' if name.startswith('pedal') else name
            torch.testing.assert_close(observed[name+'_head_input'],observed[owner+'_cnn'].transpose(1,2),rtol=0,atol=0)

    def test_independent_event_gradients_and_recurrent_frame_isolation(self):
        model=self.small().eval();wave=torch.randn(1,3201)*.1
        self.assertEqual(len({getattr(model,k+'_cnn')[0].weight.data_ptr() for k in ('onset','offset','pedal')}),3)
        for head in ('frame','velocity','onset','offset','pedal','pedal_onset','pedal_offset'):
            with self.subTest(head=head):
                model.zero_grad(set_to_none=True);model(wave)[head].square().mean().backward()
                is_frame=head in ('frame','velocity');owner='pedal' if head.startswith('pedal') else head
                for module in (model.short_encoder,model.long_encoder,model.fusion,model.temporal,model.sequence_norm):self.assert_gradients(module)
                self.assert_gradients(model.residual,is_frame)
                self.assert_gradients(model.parallel_residual,not is_frame)
                self.assert_gradients(model.event_input_norm,not is_frame)
                for task in ('onset','offset','pedal'):self.assert_gradients(getattr(model,task+'_cnn'),not is_frame and owner==task)
                for task in ('frame','velocity','onset','offset','pedal','pedal_onset','pedal_offset'):self.assert_gradients(getattr(model,task+'_head'),task==head)

    def test_spectra_amplitude_precision_and_short_odd_alignment(self):
        model=self.small().eval();time=torch.arange(32000)/16000
        wave=(.2*torch.sin(2*torch.pi*437.5*time))[None]
        for method,bins,peak in ((model.short_spectrum,1025,56),(model.long_spectrum,4097,224)):
            spectrum=method(wave)
            self.assertEqual(spectrum.shape,(1,bins,101));self.assertEqual(int(spectrum[0,:,50].argmax()),peak)
            self.assertAlmostEqual(float(spectrum[0,peak,50]),.1,places=5)
            torch.testing.assert_close(method(wave*3),spectrum*3,atol=1e-6,rtol=1e-3)
            with torch.autocast('cpu',dtype=torch.bfloat16):self.assertEqual(method(wave).dtype,torch.float32)
        for samples in (1,319,320,321,16001):
            with torch.no_grad():outputs=model(torch.randn(1,samples)*.1)
            for head,value in outputs.items():
                self.assertEqual(value.shape,(1,samples//320+1,1 if head.startswith('pedal') else 88))
                self.assertTrue(torch.isfinite(value).all())

    def test_custom_dimensions_roundtrip_no_fan_fields_and_old_model_unchanged(self):
        model=self.small(feature_width=24,hidden_size=12,event_width=24,gru_layers=2,residual_blocks=2,long_fft=4096,short_fft=1024).eval()
        config=model_config(model)
        self.assertEqual(config['event_width'],24)
        self.assertEqual(model.event_input_norm.normalized_shape,(48,))
        self.assertFalse(any('fan' in key for key in config))
        buffer=io.BytesIO();torch.save({'model_config':config,'model':model.state_dict()},buffer);buffer.seek(0)
        saved=torch.load(buffer,weights_only=True);restored=build_model(saved['model_config']).eval();restored.load_state_dict(saved['model'])
        wave=torch.randn(1,3201)*.1
        with torch.no_grad():expected,actual=model(wave),restored(wave)
        for head in expected:torch.testing.assert_close(expected[head],actual[head],rtol=0,atol=0)
        old=SeparateFANSustainPianoNet()
        self.assertEqual(sum(p.numel() for p in old.parameters()),9988582)
        self.assertTrue(hasattr(old,'event_fan'))
        self.assertEqual(default_event_policy(old.architecture)['event_target_mode'],'binary_two_frame')

    def test_invalid_widths_depths_and_fan_options(self):
        for options in ({'feature_width':15},{'feature_width':20},{'hidden_size':10},{'event_width':15},{'event_width':20},{'gru_layers':0},{'residual_blocks':0},{'short_fft':1000},{'long_fft':1000},{'release_frames':1},{'dropout':1},{'note_duration':'key_release'}):
            with self.subTest(options=options),self.assertRaises(ValueError):self.small(**options)
        for options in ({'event_fan_layers':2},{'fan_window':8192}):
            with self.subTest(options=options),self.assertRaises(TypeError):self.small(**options)


if __name__=='__main__':unittest.main()
