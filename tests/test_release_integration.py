"""Release settings cross the inference, saved-checkpoint and cache boundaries."""

import io
import json
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from piano_ml.comparison import compare, completed_training, write_json
from piano_ml.evaluation import evaluate
from piano_ml.inference import load_model, transcribe_audio
from piano_ml.model import V14_ARCHITECTURE, build_model
from piano_ml.policies import default_event_policy
from tests import test_v11_pipeline as fixture
from tests.test_v14_inference import FourGRUNoBypassMarkerModel
from tests.test_training_improvements import ComparisonTest as ComparisonFixture


class ReleaseIntegrationTest(unittest.TestCase):
    setUp = fixture.V11PipelineTest.setUp
    tearDown = fixture.V11PipelineTest.tearDown
    setUpClass = classmethod(lambda cls: torch.set_num_threads(2))

    def checkpoint(self):
        model = build_model(dict(architecture=V14_ARCHITECTURE, feature_width=16,
                                hidden_size=8, head_width=16, gru_layers=1))
        source = self.root / 'source.pt'
        torch.save({'model': model.state_dict(), 'model_config': model.config,
                    'event_policy': default_event_policy(model.architecture),
                    'release_settings': {'release_threshold': .25, 'release_ms': 100}}, source)
        return source

    def test_transcription_restores_release_settings_without_extra_forward_passes(self):
        marker = FourGRUNoBypassMarkerModel()
        marker.release_settings = {'release_threshold': .3, 'release_ms': 100}
        with patch('piano_ml.inference.load_model', return_value=marker), \
                patch('piano_ml.inference.decode_outputs', return_value={'notes': [], 'chords': []}) as decoder:
            result = transcribe_audio(self.root / 'bass.wav', 'fake.pt', device='cpu', release_ms=160)
        self.assertEqual(len(marker.calls), 1)
        self.assertEqual(decoder.call_args.kwargs['release_threshold'], .3)
        self.assertEqual(decoder.call_args.kwargs['release_ms'], 160)
        self.assertEqual(result['inference_config']['release_settings'],
                         {'release_threshold': .3, 'release_ms': 160})

    def test_invalid_release_is_rejected_before_prediction(self):
        marker = FourGRUNoBypassMarkerModel()
        with patch('piano_ml.inference.load_model', return_value=marker), \
                patch('piano_ml.inference.predict_probabilities') as predict:
            with self.assertRaisesRegex(ValueError, 'must not exceed'):
                transcribe_audio(self.root / 'bass.wav', 'fake.pt', device='cpu', release_threshold=.8)
        predict.assert_not_called()

    def test_saved_and_calibrated_settings_work_in_window_and_full_evaluation(self):
        source = self.checkpoint()
        loaded = load_model(source, torch.device('cpu'))
        self.assertEqual(loaded.release_settings, {'release_threshold': .25, 'release_ms': 100})
        args = Namespace(data=str(self.root), checkpoint=str(source), split='validation',
            threshold=None, thresholds=None, frame_threshold=.5, selection_metric='auto',
            full_recordings=False, min_note_seconds=None, seconds=1, max_files=None,
            windows_per_file=1, batch_size=1, workers=0, device='cpu',
            calibrate_output=str(self.root / 'calibrated.pt'), output=None, release_ms=160)
        for full in (False, True):
            args.full_recordings = full
            with redirect_stdout(io.StringIO()):
                result = evaluate(args)
            self.assertEqual(result['release_settings'], {'release_threshold': .25, 'release_ms': 160})
            self.assertEqual(result['inference_config']['release_settings'], result['release_settings'])
        restored = load_model(args.calibrate_output, torch.device('cpu'))
        self.assertEqual(restored.release_settings, {'release_threshold': .25, 'release_ms': 160})
        self.assertEqual(restored.model_version, '14')

class ReleaseCacheTest(unittest.TestCase):
    setUp = ComparisonFixture.setUp
    tearDown = ComparisonFixture.tearDown
    make_validation_pair = ComparisonFixture.make_validation_pair
    predict = staticmethod(ComparisonFixture.predict)
    setUpClass = classmethod(lambda cls: torch.set_num_threads(2))

    def test_release_only_changes_reuse_probabilities_and_emit_per_record_counts(self):
        self.make_validation_pair()
        model = build_model(dict(architecture=V14_ARCHITECTURE, feature_width=16,
                                hidden_size=8, head_width=16, gru_layers=1))
        source = self.root / 'piano-v14.pt'
        torch.save({'model': model.state_dict(), 'model_config': model.config,
                    'event_policy': default_event_policy(model.architecture)}, source)
        args = Namespace(data=str(self.root), checkpoints=[str(source)],
            output_dir=str(self.root / 'comparison'), device='cpu', max_files=None, smoke_seconds=None)
        with patch('piano_ml.comparison.predict_probabilities', side_effect=self.predict) as forward, \
                redirect_stdout(io.StringIO()):
            first = compare(args)
            self.assertEqual(forward.call_count, 2)
            args.release_threshold, args.release_ms = .3, 100
            second = compare(args)
        self.assertEqual(forward.call_count, 2)
        run = second['runs'][0]
        self.assertEqual(run['status'], 'complete', run.get('reason'))
        self.assertEqual(run['cache_hits'], 2)
        self.assertEqual(run['release_settings'], {'release_threshold': .3, 'release_ms': 100})
        self.assertEqual(len(run['per_recording']), 2)
        self.assertEqual(sum(row['counts']['note'][0] for row in run['per_recording']),
                         run['calibrated']['counts']['note'][0])
        manifest = json.loads(next((self.root / 'comparison/cache').glob('*.json')).read_text())
        self.assertNotIn('decoder_code', manifest['fingerprint'])
        self.assertIn('probability_code', manifest['fingerprint'])
        self.assertEqual(first['runs'][0]['baseline'], second['runs'][0]['baseline'])

    def test_completed_epochs_are_distinct_from_best_checkpoint_epoch(self):
        source = self.root / 'piano-v14.best-note.pt'
        saved = {'epoch': 95, 'model_version': '14', 'checkpoint_role': 'best_note_f1',
                 'training_config': {'seed': 42}}
        self.assertEqual(completed_training(source, saved), {})
        history = self.root / 'piano-v14.history.jsonl'
        history.write_text('\n'.join(json.dumps(dict(epoch=e, model_version='14', seed=42))
                                     for e in (95, 100)) + '\npartial', encoding='utf-8')
        result = completed_training(source, saved)
        self.assertEqual(result['training_completed_epochs'], 100)
        self.assertTrue(result['training_history_sha256'])

    def test_atomic_report_publication_retries_only_transient_windows_locks(self):
        target = self.root / 'published.json'
        target.write_text('{"old": true}', encoding='utf-8')
        replace = Path.replace
        calls = []

        def once_locked(path, destination):
            calls.append(str(destination))
            if len(calls) == 1:
                self.assertEqual(json.loads(target.read_text()), {'old': True})
                error = PermissionError('temporarily held by a Windows reader')
                error.winerror = 32
                raise error
            return replace(path, destination)

        with patch.object(Path, 'replace', once_locked), patch('piano_ml.comparison.time.sleep'):
            write_json(target, {'complete': True})
        self.assertEqual(len(calls), 2)
        self.assertEqual(json.loads(target.read_text()), {'complete': True})
        with patch.object(Path, 'replace', side_effect=PermissionError('not a Windows sharing lock')) as attempt:
            with self.assertRaises(PermissionError):
                write_json(target, {'other': True})
        self.assertEqual(attempt.call_count, 1)


del ComparisonFixture
