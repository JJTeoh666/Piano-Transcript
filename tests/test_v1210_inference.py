"""V12.10 saved timing, event semantics and desktop/inference integration."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

import numpy as np
import torch

from piano_ml.inference import load_model, transcribe_audio
from piano_ml.model import build_model, V1210_ARCHITECTURE
from piano_ml.policies import default_event_policy
from piano_ml.thresholds import Thresholds
from piano_ml.timing import model_hop_length


class V1210InferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=Path.cwd())
        self.root=Path(self.temp.name)
        self.checkpoint=self.root/'piano-v12.10.pt'
        self.model=build_model(dict(architecture=V1210_ARCHITECTURE,feature_width=16,hidden_size=8,
                                   event_width=16,gru_layers=1,short_fft=512,long_fft=2048,dropout=0))
        self.model.threshold_module.initialize(Thresholds(.5,.5,.5))
        self.policy=default_event_policy(V1210_ARCHITECTURE)
        self.saved={'model':self.model.state_dict(),'model_config':self.model.config,
                    'model_version':'12.10','format_version':33,'sample_rate':16000,'hop_length':320,
                    'event_policy':self.policy,'training_config':{'fixed_thresholds':[.5,.5,.5],'freeze_thresholds':True}}
        torch.save(self.saved,self.checkpoint)
        self.audio=self.root/'quiet.wav'
        time=np.arange(65920)/16000
        samples=np.rint(.01*np.sin(2*np.pi*440*time)*32768).astype('<i2')
        with wave.open(str(self.audio),'wb') as output:
            output.setnchannels(1);output.setsampwidth(2);output.setframerate(16000);output.writeframes(samples.tobytes())

    def tearDown(self):
        self.temp.cleanup()

    def test_checkpoint_version_grid_policy_and_numerical_roundtrip(self):
        loaded=load_model(self.checkpoint,torch.device('cpu'))
        self.assertEqual(loaded.model_version,'12.10')
        self.assertEqual(loaded.event_policy,self.policy)
        self.assertEqual(model_hop_length(loaded),320)
        for value in loaded.decoding_thresholds.summary().values():self.assertAlmostEqual(value,.5,places=6)
        self.model.eval()
        with torch.inference_mode():
            wave_input=torch.randn(1,1601)*.01
            expected=self.model(wave_input);actual=loaded(wave_input)
        self.assertEqual(set(actual),{'frame','velocity','onset','offset','pedal','pedal_onset','pedal_offset'})
        for name in actual:torch.testing.assert_close(actual[name],expected[name],rtol=0,atol=0)
        self.saved['hop_length']=160
        torch.save(self.saved,self.checkpoint)
        with self.assertRaisesRegex(ValueError,'hop length contradicts'):
            load_model(self.checkpoint,torch.device('cpu'))

    def test_overlap_normalization_and_saved_result_semantics(self):
        # Stable silence predictions exercise the complete stitching/decoder path
        # without making random model detections part of this compatibility test.
        for name in ('frame','velocity','onset','offset','pedal','pedal_onset','pedal_offset'):
            head=getattr(self.model,name+'_head')
            with torch.no_grad():head.weight.zero_();head.bias.fill_(-10)
        self.saved['model']=self.model.state_dict();torch.save(self.saved,self.checkpoint)
        for blend in ('crop','weighted','equal'):
            for normalize in (False,True):
                with self.subTest(blend=blend,normalize=normalize):
                    result=transcribe_audio(self.audio,self.checkpoint,device='cpu',context_seconds=1,
                                            overlap_blend=blend,normalize_quiet=normalize,compensate_velocity=True)
                    self.assertEqual(result['model_version'],'12.10')
                    self.assertEqual((result['sample_rate'],result['hop_length']),(16000,320))
                    self.assertEqual(result['event_policy'],self.policy)
                    self.assertEqual(result['event_decoder']['profile'],'triangular_peaks_v1')
                    self.assertEqual(result['note_duration'],'sustain_extended')
                    self.assertEqual(result['pedal_decoder'],dict(frame=.5,onset=.3,offset=.2))
                    self.assertEqual(result['inference_config']['overlap_blend'],blend)
                    normalization=result['inference_config']['quiet_normalization']
                    self.assertEqual(normalization['enabled'],normalize)
                    self.assertTrue(normalization['compensate_velocity'])
                    self.assertEqual(result['notes'],[])
                    self.assertEqual(json.loads(json.dumps(result)),result)


if __name__=='__main__':unittest.main()
