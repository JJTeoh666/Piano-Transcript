"""Volume augmentation, recipe compatibility and cached stress evaluation."""

import io
import json
import random
import tempfile
import unittest
import wave
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from piano_ml.augmentation import PROFILE, GAIN_POLICY, GainStats, resolve_profile
from piano_ml.data import augment_audio, MaestroWindows
from piano_ml.inference import load_model, predict_probabilities
from piano_ml.model import V138_ARCHITECTURE, LogMelIndependentCNNFourGRUSustainPianoNet
from piano_ml.training import train
from piano_ml.evaluation import evaluate
from tests import test_v137_pipeline as v137
from tests.test_inference_overlap import AudioMarkerModel


POLICY = dict(algorithm=GAIN_POLICY, gain_db=[-12., 6.], peak_ceiling=.98)


class GainTest(unittest.TestCase):
    def test_logging_preserves_gradients_and_forward_counts(self):
        import copy
        from tests.test_gradient_accumulation import ToyPiano, GradientAccumulationTest
        from piano_ml.training import train_epoch
        a = ToyPiano(); b = copy.deepcopy(a)
        batches = GradientAccumulationTest.batches()
        augmented = [(wave, {**targets, 'augmentation': {
            'requested_db': torch.zeros(len(wave)), 'applied_db': torch.zeros(len(wave))}})
                     for wave, targets in batches]
        counts = [0, 0]
        def count(index):
            def hook(*unused): counts[index] += 1
            return hook
        a.register_forward_hook(count(0)); b.register_forward_hook(count(1))
        results = []
        for model, data in ((a,batches), (b,augmented)):
            optimizer = torch.optim.AdamW(model.parameters(), lr=.0003)
            results.append(train_epoch(model,data,optimizer,torch.device('cpu'),
                train_thresholds=False,accumulation_steps=2))
        self.assertEqual(counts, [len(batches),len(batches)])
        self.assertEqual(results[0][0]['total_loss'], results[1][0]['total_loss'])
        for key, value in a.state_dict().items():
            torch.testing.assert_close(value,b.state_dict()[key],atol=0,rtol=0)

    def test_default_model_parameters_alignment_and_optimizer(self):
        torch.set_num_threads(2)
        model = LogMelIndependentCNNFourGRUSustainPianoNet(rnn_backend='native')
        self.assertEqual(sum(p.numel() for p in model.parameters()), 21850182)
        model.threshold_module.requires_grad_(False)
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 21850179)
        outputs = model(torch.randn(1, 64000) * .05)
        self.assertTrue(all(v.shape[1] == 201 for v in outputs.values()))
        sum(v.square().mean() for v in outputs.values()).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.parameters() if p.requires_grad))
        before = model.frame_head.weight.detach().clone()
        torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.0003).step()
        self.assertFalse(torch.equal(before, model.frame_head.weight))

    def test_known_gains_peak_limit_and_silence(self):
        for level in (-12., -6., 0., 6.):
            x = np.linspace(-.1, .1, 64000, dtype=np.float32)
            with patch('piano_ml.data.random.random', return_value=.9), \
                    patch('piano_ml.data.random.uniform', return_value=level):
                y, info = augment_audio(x, policy=POLICY, return_metadata=True)
            np.testing.assert_allclose(y, x * 10 ** (level / 20), rtol=1e-6)
            self.assertAlmostEqual(info['applied_db'], level)
        with patch('piano_ml.data.random.random', return_value=.9), \
                patch('piano_ml.data.random.uniform', return_value=6.):
            x = np.array([-.9, -.3, .3, .9], dtype=np.float32)
            y, info = augment_audio(x, policy=POLICY, return_metadata=True)
            np.testing.assert_allclose(y, x * (.98 / .9), rtol=1e-6)
            self.assertLessEqual(float(np.abs(y).max()), .980001)
            self.assertLess(info['applied_db'], info['requested_db'])
            np.testing.assert_array_equal(augment_audio(np.zeros(64000, np.float32), policy=POLICY), 0)

    def test_legacy_exact_and_seeded_new_policy(self):
        x = np.sin(np.arange(64000) * .03).astype(np.float32) * .8
        def legacy(audio):
            output = audio.copy()
            if random.random() < .4:
                delay = random.randint(240, 960)
                for multiple, decay in ((1, .10), (2, .05)):
                    shift = delay * multiple
                    if shift < len(output):
                        output[shift:] += decay * audio[:-shift]
            rms = float(np.sqrt(np.mean(output ** 2)))
            if rms > 1e-6 and random.random() < .5:
                noise = np.random.normal(0, rms * 10 ** (-random.uniform(25, 40) / 20), len(output))
                output += noise.astype(np.float32)
            output *= 10 ** (random.uniform(-6, 3) / 20)
            return np.clip(output, -1, 1).astype(np.float32)
        for seed in range(10):
            random.seed(seed); np.random.seed(seed)
            expected = legacy(x)
            random.seed(seed); np.random.seed(seed)
            np.testing.assert_array_equal(augment_audio(x), expected)
        random.seed(42); np.random.seed(42)
        a = [augment_audio(x, policy=POLICY, return_metadata=True) for _ in range(3)]
        random.seed(42); np.random.seed(42)
        b = [augment_audio(x, policy=POLICY, return_metadata=True) for _ in range(3)]
        for (y, info), (z, other) in zip(a, b):
            np.testing.assert_array_equal(y, z)
            self.assertEqual(info, other)
        self.assertGreater(len({v['requested_db'] for _, v in a}), 1)

    def test_profile_guards_and_cpu_stats(self):
        args = Namespace(training_profile=PROFILE, gain_db=None, augment=True, resume=None)
        config = resolve_profile(args, {}, V138_ARCHITECTURE)
        self.assertEqual(config['augmentation_policy'], POLICY)
        saved = {'training_config': config}
        args.resume = 'latest.pt'; args.training_profile = None
        self.assertEqual(resolve_profile(args, saved, V138_ARCHITECTURE), config)
        args.gain_db = [-6, 3]
        with self.assertRaisesRegex(ValueError, 'resume'):
            resolve_profile(args, saved, V138_ARCHITECTURE)
        args.gain_db = None; args.training_profile = PROFILE
        with self.assertRaisesRegex(ValueError, 'profile on resume'):
            resolve_profile(args, {}, V138_ARCHITECTURE)
        args.resume = None; args.augment = False
        with self.assertRaises(ValueError): resolve_profile(args, {}, V138_ARCHITECTURE)
        args.augment = True; args.gain_db = [6, -12]
        with self.assertRaises(ValueError): resolve_profile(args, {}, V138_ARCHITECTURE)
        stats = GainStats()
        stats.add({'requested_db': torch.tensor([-6., 6.]), 'applied_db': torch.tensor([-6., 1.])})
        stats.add({'requested_db': torch.tensor([0.]), 'applied_db': torch.tensor([0.])})
        result = stats.result()
        self.assertEqual(result['clips'], 3)
        self.assertEqual(result['peak_limited_clips'], 1)
        self.assertAlmostEqual(result['applied_db']['mean'], -5/3)


class ProfilePipelineTest(unittest.TestCase):
    setUp = v137.V137PipelineTest.setUp
    tearDown = v137.V137PipelineTest.tearDown
    setUpClass = classmethod(lambda cls: torch.set_num_threads(2))

    def options(self, output, **changes):
        return v137.V137PipelineTest.options(self, output, **{
            'architecture': V138_ARCHITECTURE, 'training_profile': PROFILE,
            'augment': True, 'gain_db': None, 'fixed_thresholds': [.5, .5, .5], **changes})

    def run_training(self, output, **changes):
        with redirect_stdout(io.StringIO()):
            train(self.options(output, **changes))
        return torch.load(output.with_name(output.stem + '.last.pt'), weights_only=True)

    def test_fresh_resume_labels_and_version_discovery(self):
        from piano_ml.training_logs import TrainingLogIndex
        options = dict(note_duration='sustain_extended', pedal_events=True,
                       event_target_mode='triangular', multi_target=True)
        clean = MaestroWindows(self.root, 'train', **options)
        gained = MaestroWindows(self.root, 'train', augment=True, augmentation_policy=POLICY, **options)
        for key, value in clean[0][1].items():
            other = gained[0][1][key]
            if isinstance(value, np.ndarray): np.testing.assert_array_equal(other, value)
            else: self.assertEqual(other, value)
        output = self.root / 'checkpoints/piano-v13.8.1.pt'
        a = self.run_training(output, batch_size=3, accumulation_steps=2, windows_per_file=4)
        self.assertEqual(a['model_version'], '13.8.1')
        self.assertEqual(a['format_version'], 34)
        self.assertEqual(a['training_config']['augmentation_policy'], POLICY)
        self.assertEqual(a['training_metrics']['gain_stats']['clips'], 8)
        self.assertEqual(a['training_metrics']['optimizer_steps'], 2)
        self.assertEqual(a['selection_metric'], 'avgf_loss')
        self.assertEqual(a['training_config']['lr_patience'], 15)
        self.assertTrue(a['training_config']['freeze_thresholds'])
        self.assertEqual(load_model(output, torch.device('cpu')).model_version, '13.8.1')
        b = self.run_training(output, resume=str(output.with_name('piano-v13.8.1.last.pt')),
                              architecture='auto', training_profile=None, gain_db=None,
                              hidden_size=None, feature_width=None, gru_layers=None, head_width=None,
                              augment=None, lr=None, windows_per_file=4, batch_size=3, accumulation_steps=2)
        self.assertEqual(b['epoch'], a['epoch'] + 1)
        self.assertEqual(b['training_config']['augmentation_policy'], POLICY)
        self.assertEqual(b['validation_signature'], a['validation_signature'])
        self.assertGreater(b['optimizer_steps_total'], a['optimizer_steps_total'])
        run = TrainingLogIndex(self.root).snapshot()['runs'][0]
        self.assertEqual(run['version'], '13.8.1')
        self.assertEqual(run['rows'][-1]['gain_stats']['clips'], 8)
        self.assertTrue(output.with_name('piano-v13.8.1.best-note.pt').exists())

    def test_multiworker_metadata_and_legacy_resume(self):
        from torch.utils.data import DataLoader
        from piano_ml.data import collate_windows
        data = MaestroWindows(self.root, 'train', multi_target=True, augment=True,
                              windows_per_file=2, augmentation_policy=POLICY)
        count = 0
        for _, targets in DataLoader(data, batch_size=3, num_workers=1, collate_fn=collate_windows):
            self.assertEqual(targets['augmentation']['requested_db'].device.type, 'cpu')
            count += len(targets['augmentation']['requested_db'])
        self.assertEqual(count, 4)
        output = self.root / 'legacy.pt'
        saved = self.run_training(output, training_profile=None, augment=False)
        saved['training_config'].pop('training_profile')
        latest = output.with_name('legacy.last.pt')
        torch.save(saved, latest)
        resumed = self.run_training(output, resume=str(latest), architecture='auto', training_profile=None,
                                    augment=None, lr=None, hidden_size=None, feature_width=None,
                                    gru_layers=None, head_width=None)
        self.assertEqual(resumed['model_version'], '13.8')
        self.assertFalse(resumed['training_config']['augment'])
        self.assertNotIn('gain_stats', resumed['training_metrics'])

    def test_stress_cached_and_uncached_identical(self):
        # Give the marker model a nonzero signal and seven real output heads.
        for name in ('validation',):
            with wave.open(str(self.root / (name + '.wav')), 'wb') as wav:
                wav.setnchannels(1); wav.setsampwidth(2); wav.setframerate(16000)
                wav.writeframes((np.sin(np.arange(16000)*.1)*5000).astype('<i2').tobytes())
        output = self.root / 'source.pt'
        self.run_training(output)
        args = Namespace(data=str(self.root), checkpoint=str(output), split='validation', full_recordings=True,
            output=str(self.root/'stress.json'), pitch_output=None, volume_stress_db=[0, -6, -12, -18],
            tune_thresholds=False, calibrate_output=None, device='cpu', max_files=1,
            min_note_seconds=None, context_seconds=1., overlap_blend='weighted')
        with redirect_stdout(io.StringIO()):
            first = evaluate(args)
        self.assertEqual([r['input_gain_db'] for r in first['results']], [0, -6, -12, -18])
        self.assertTrue(all(r['cache_hits']==0 for r in first['results']))
        with patch('piano_ml.comparison.predict_probabilities', side_effect=AssertionError('Cache miss')), \
                redirect_stdout(io.StringIO()):
            second = evaluate(args)
        for a, b in zip(first['results'], second['results']):
            self.assertEqual(b['cache_hits'], 1)
            self.assertEqual(a['note_f1'], b['note_f1'])
            self.assertEqual(a['velocity_mse'], b['velocity_mse'])
        self.assertEqual(len(list((self.root/'stress-probabilities/cache').glob('*.npz'))),4)
        self.assertTrue((self.root/'stress.csv').exists())
        args.volume_stress_db=[6]
        with self.assertRaises(ValueError): evaluate(args)
        args.volume_stress_db=[-6]; args.tune_thresholds=True
        with self.assertRaises(ValueError): evaluate(args)


class GainInferenceTest(unittest.TestCase):
    def test_gain_alignment_all_blends_and_both_grids(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp:
            audio = Path(temp)/'audio.wav'
            with wave.open(str(audio), 'wb') as wav:
                wav.setnchannels(1); wav.setsampwidth(2); wav.setframerate(16000)
                wav.writeframes(np.full(128640,4000,dtype='<i2').tobytes())
            class Marker10ms(AudioMarkerModel):
                def __init__(self):
                    super().__init__()
                    self.config['hop_length'] = 160
                def __call__(self, samples):
                    self.inputs.append(samples.clone())
                    values = samples[:, ::160].unsqueeze(-1)
                    return {'frame': values.expand(-1,-1,88)}
            for marker in (AudioMarkerModel, Marker10ms):
                for blend in ('crop','weighted','equal'):
                    for context in (0.,1.,2.):
                        model = marker()
                        duration, p = predict_probabilities(audio,model,torch.device('cpu'),
                            context_seconds=context,overlap_blend=blend,input_gain_db=-12)
                        expected = torch.tensor(4000/32768 * 10**(-12/20)).sigmoid().item()
                        np.testing.assert_allclose(p['frame'],expected,atol=1e-7)
                        self.assertEqual(len(model.inputs),3)
            with self.assertRaises(ValueError):
                predict_probabilities(audio,AudioMarkerModel(),torch.device('cpu'),input_gain_db=6)


if __name__ == '__main__':
    unittest.main()
