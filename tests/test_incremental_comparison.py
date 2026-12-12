"""Add a model to saved comparisons without loading or evaluating older models."""

import copy
import io
import json
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch

from piano_ml.comparison import CALIBRATION_PROTOCOL, compare, consolidate_reports, extend_report, score_grid
from piano_ml.model import SingleSTFTPlainCNNFourGRUSustainPianoNet
from piano_ml.training_logs import TrainingLogIndex
from tests.test_training_improvements import ComparisonTest as Fixture


class ReportExtensionTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.files = ['a.wav', 'b.wav']
        self.report = {
            'mode': 'full_recordings', 'inference_config': {'overlap_blend': 'weighted'},
            'validation_files': self.files, 'validation_fingerprints': {'a.wav': 'audio', 'a.mid': 'midi'},
            'calibration_protocol': copy.deepcopy(CALIBRATION_PROTOCOL), 'smoke_seconds': None,
        }
        self.source = self.root / 'old.pt'
        self.run = {
            'name': 'old', 'source': str(self.source), 'status': 'complete', 'rank': 1,
            'baseline': {'note_f1': .5}, 'calibrated': {'note_f1': .6},
            'folds': [{'tuning_files': self.files[i::2], 'scoring_files': self.files[1-i::2]} for i in (0, 1)],
        }
        self.path = self.root / 'comparison.json'
        self.original = {**self.report, 'completed_at': '2026-11-04', 'runs': [self.run]}

    def save(self, original=None):
        self.path.write_text(json.dumps(original or self.original), encoding='utf-8')

    def test_legacy_report_reuses_exact_scores_without_checkpoint_files(self):
        self.original.pop('calibration_protocol')
        self.save()
        before = self.path.read_bytes()
        self.assertFalse(self.source.exists())
        with patch('torch.load', side_effect=AssertionError('Do not load old weights')):
            self.assertEqual(extend_report(self.path, self.report, [self.root / 'new.pt']), 1)
        reused = self.report['runs'][0]
        self.assertEqual(reused['baseline'], self.run['baseline'])
        self.assertEqual(reused['calibrated'], self.run['calibrated'])
        self.assertNotIn('rank', reused)
        self.assertEqual(reused['reused_from']['report'], str(self.path))
        self.assertEqual(self.path.read_bytes(), before)

    def test_selected_checkpoint_replaces_its_previous_row(self):
        self.save()
        self.assertEqual(extend_report(self.path, self.report, [self.source]), 0)
        self.assertEqual(self.report['runs'], [])

    def test_consolidation_preserves_new_measurements_and_hides_superseded_reports(self):
        canonical = self.root / 'diagnostics/comparisons/all-models/comparison.json'
        canonical.parent.mkdir(parents=True)
        self.run.update(inference_seconds=1., calibrated={'note_f1': .6, 'onset_f1': .7})
        canonical.write_text(json.dumps(self.original), encoding='utf-8')
        base_bytes = canonical.read_bytes()
        sources = []
        for name, checkpoint, day in [('with-one', 'one.pt', '2026-11-05'), ('with-two', 'two.pt', '2026-11-06')]:
            path = canonical.parent.parent / name / 'comparison.json'
            path.parent.mkdir()
            row = {**self.run, 'name': checkpoint, 'source': str(self.root / checkpoint)}
            old = {**self.run, 'reused_from': {'completed_at': '2026-11-04'}}
            saved = {**self.original, 'completed_at': day, 'runs': [old, row]}
            path.write_text(json.dumps(saved), encoding='utf-8')
            sources.append(path)
        with patch('torch.load', side_effect=AssertionError('No old checkpoint loading')):
            report = consolidate_reports(canonical, sources)
        self.assertEqual(len(report['runs']), 3)
        self.assertEqual(report['runs'][0]['calibrated'], self.run['calibrated'])
        self.assertTrue(any(path.read_bytes() == base_bytes for path in (canonical.parent / 'archived-reports').glob('*.json')))
        self.assertTrue(all(json.loads(path.read_text(encoding='utf-8'))['superseded_by'] == str(canonical) for path in sources))
        self.assertEqual([r['report_id'] for r in TrainingLogIndex(self.root).snapshot()['benchmarks']], ['all-models'])
        before = canonical.read_bytes()
        invalid = json.loads(sources[0].read_text(encoding='utf-8'))
        invalid['validation_files'] = ['changed.wav']
        sources[0].write_text(json.dumps(invalid), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'differs'):
            consolidate_reports(canonical, sources)
        self.assertEqual(canonical.read_bytes(), before)

    def test_incompatible_inputs_and_protocol_fail_without_rewriting_report(self):
        for key, value in (
            ('mode', 'smoke'), ('inference_config', {'overlap_blend': 'crop'}),
            ('validation_files', list(reversed(self.files))),
            ('validation_fingerprints', {'a.wav': 'changed'}),
            ('calibration_protocol', {'id': 'different'}),
        ):
            with self.subTest(key=key):
                original = {**self.original, key: value}
                self.save(original)
                before = self.path.read_bytes()
                with self.assertRaisesRegex(ValueError, 'differs'):
                    extend_report(self.path, self.report, [self.root / 'new.pt'])
                self.assertEqual(before, self.path.read_bytes())

    def test_fold_mismatch_unfinished_report_and_unknown_smoke_duration(self):
        self.original['runs'][0]['folds'][0]['tuning_files'] = ['b.wav']
        self.save()
        with self.assertRaisesRegex(ValueError, 'folds differ'):
            extend_report(self.path, self.report, [])
        self.original.pop('completed_at')
        self.save()
        with self.assertRaisesRegex(ValueError, 'completed comparison'):
            extend_report(self.path, self.report, [])
        self.original['completed_at'] = '2026-11-04'
        self.original['mode'] = self.report['mode'] = 'smoke'
        self.original.pop('smoke_seconds')
        self.save()
        with self.assertRaisesRegex(ValueError, 'smoke duration'):
            extend_report(self.path, self.report, [])

    def test_extension_requires_selection_and_different_output_before_loading_data(self):
        args = Namespace(data='missing-data', output_dir=str(self.root), extend_report=str(self.path), checkpoints=[])
        with patch('piano_ml.comparison.load_records') as load:
            with self.assertRaisesRegex(ValueError, 'explicit --checkpoints'):
                compare(args)
            args.checkpoints = ['new.pt']
            with self.assertRaisesRegex(ValueError, 'different --output-dir'):
                compare(args)
            load.assert_not_called()

    def test_canonical_lock_rejects_concurrent_updates_and_is_released_on_errors(self):
        output = self.root / 'all-models'
        output.mkdir()
        lock = output / '.comparison.lock'
        lock.write_text('another comparison', encoding='utf-8')
        args = Namespace(data='missing-data', output_dir=str(output), checkpoints=['new.pt'])
        with patch('piano_ml.comparison._compare') as calculation:
            with self.assertRaisesRegex(ValueError, 'already running'):
                compare(args)
            calculation.assert_not_called()
        self.assertEqual(lock.read_text(encoding='utf-8'), 'another comparison')
        lock.unlink()
        with patch('piano_ml.comparison._compare', side_effect=ValueError('stopped')):
            with self.assertRaisesRegex(ValueError, 'stopped'):
                compare(args)
        self.assertFalse(lock.exists())


class SingleModelComparisonTest(unittest.TestCase):
    setUp = Fixture.setUp
    tearDown = Fixture.tearDown
    make_validation_pair = Fixture.make_validation_pair
    predict = staticmethod(Fixture.predict)
    setUpClass = classmethod(lambda cls: torch.set_num_threads(2))

    def test_comparison_chunk_size_changes_inference_and_cache_key(self):
        self.make_validation_pair()
        model = SingleSTFTPlainCNNFourGRUSustainPianoNet(feature_width=16, hidden_size=8, head_width=16, gru_layers=1)
        source = self.root / 'piano-v13.6.pt'
        torch.save({'model': model.state_dict(), 'model_config': model.config}, source)
        args = Namespace(data=str(self.root), checkpoints=[str(source)],
                         output_dir=str(self.root / 'window-comparison'), device='cpu', max_files=None, smoke_seconds=None)
        with patch('piano_ml.comparison.predict_probabilities', side_effect=self.predict) as forwards, redirect_stdout(io.StringIO()):
            four = compare(args)
            args.chunk_seconds = 6
            six = compare(args)
            repeat = compare(args)
        self.assertEqual((four['inference_config']['chunk_seconds'], six['inference_config']['chunk_seconds']), (4, 6))
        self.assertEqual([call.kwargs['chunk_seconds'] for call in forwards.call_args_list], [4, 4, 6, 6])
        self.assertEqual(repeat['runs'][0]['cache_hits'], 2)

    def test_comparison_crop_context_min_note_and_canonical_guards(self):
        self.make_validation_pair()
        model = SingleSTFTPlainCNNFourGRUSustainPianoNet(feature_width=16, hidden_size=8, head_width=16, gru_layers=1)
        source = self.root / 'piano-v13.6.pt'
        torch.save({'model': model.state_dict(), 'model_config': model.config, 'min_note_seconds': 0.04}, source)
        shared_cache = self.root / 'shared-cache'
        args = Namespace(data=str(self.root), checkpoints=[str(source)],
                         output_dir=str(self.root / 'crop-comparison'), device='cpu',
                         chunk_seconds=6, context_seconds=2.0, overlap_blend='crop',
                         min_note_seconds=0.02, cache_dir=str(shared_cache),
                         max_files=None, smoke_seconds=None)
        with patch('piano_ml.comparison.predict_probabilities', side_effect=self.predict) as forwards, redirect_stdout(io.StringIO()):
            report = compare(args)
        self.assertEqual(report['inference_config']['chunk_seconds'], 6.0)
        self.assertEqual(report['inference_config']['context_seconds'], 2.0)
        self.assertEqual(report['inference_config']['overlap_seconds'], 4.0)
        self.assertEqual(report['inference_config']['overlap_blend'], 'crop')
        self.assertEqual(report['decoding_config'], {'min_note_seconds': 0.02})
        self.assertEqual(report['runs'][0]['min_note_seconds'], 0.02)
        self.assertEqual(forwards.call_args.kwargs['overlap_blend'], 'crop')
        self.assertEqual(forwards.call_args.kwargs['context_seconds'], 2.0)
        self.assertEqual(len(list(shared_cache.glob('*.npz'))), 2)
        # Canonical all-models rejects stitching and min-note overrides.
        for bad in (dict(context_seconds=2.0), dict(overlap_blend='crop'), dict(min_note_seconds=0.02)):
            canonical_args = Namespace(data=str(self.root), checkpoints=[str(source)],
                                       output_dir=str(self.root / 'all-models'), device='cpu',
                                       max_files=None, smoke_seconds=None, **bad)
            with self.assertRaises(ValueError):
                compare(canonical_args)

    def test_only_new_model_runs_and_combined_report_is_discovered(self):
        self.make_validation_pair()
        model = SingleSTFTPlainCNNFourGRUSustainPianoNet(feature_width=16, hidden_size=8, head_width=16, gru_layers=1)
        older, newer = (self.root / name for name in ('piano-v13.6.pt', 'piano-v13.6-new.pt'))
        for source in (older, newer):
            torch.save({'model': model.state_dict(), 'model_config': model.config}, source)
        output = self.root / 'diagnostics/comparisons/old'
        args = Namespace(data=str(self.root), checkpoints=[str(older)], output_dir=str(output), device='cpu', max_files=None, smoke_seconds=None)
        with patch('piano_ml.comparison.predict_probabilities', side_effect=self.predict), redirect_stdout(io.StringIO()):
            original = compare(args)
        old_report = output / 'comparison.json'
        old_bytes = old_report.read_bytes()
        older.unlink()
        Path(original['runs'][0]['snapshot']).unlink()
        args.checkpoints = [str(newer)]
        args.extend_report = str(old_report)
        args.output_dir = str(self.root / 'diagnostics/comparisons/combined')
        from piano_ml.inference import load_model
        with patch('piano_ml.comparison.load_model', wraps=load_model) as loads, \
                patch('piano_ml.comparison.score_grid', wraps=score_grid) as scoring, \
                patch('piano_ml.comparison.predict_probabilities', side_effect=self.predict) as forwards, redirect_stdout(io.StringIO()):
            combined = compare(args)
        self.assertEqual(loads.call_count, 1)
        self.assertEqual(forwards.call_count, 2)  # Two recordings, one selected model.
        self.assertEqual(scoring.call_count, 7)  # Baseline + coarse/refine/held-out for each fold, only the new model.
        self.assertTrue(all(run['status'] == 'complete' for run in combined['runs']))
        self.assertEqual(len(combined['runs']), 2)
        self.assertEqual(combined['runs'][0]['calibrated'], original['runs'][0]['calibrated'])
        self.assertIn('reused_from', combined['runs'][0])
        self.assertNotIn('reused_from', combined['runs'][1])
        self.assertEqual(combined['evaluated_checkpoints'], [str(newer)])
        self.assertEqual(old_report.read_bytes(), old_bytes)
        self.assertEqual(len(combined['ranking']), 2)
        with patch('torch.load', side_effect=AssertionError('Refresh cannot load checkpoints')):
            reports = TrainingLogIndex(self.root).snapshot()['benchmarks']
        self.assertEqual({report['report_id'] for report in reports}, {'old', 'combined'})
        saved = next(report for report in reports if report['report_id'] == 'combined')
        self.assertEqual(len(saved['runs']), 2)
        self.assertTrue(all(run['architecture_id'] for run in saved['runs']))

    def test_canonical_updates_in_place_without_rerunning_old_models_and_preserves_failed_replacement(self):
        self.make_validation_pair()
        model = SingleSTFTPlainCNNFourGRUSustainPianoNet(feature_width=16, hidden_size=8, head_width=16, gru_layers=1)
        older, newer = (self.root / name for name in ('piano-v13.6.pt', 'piano-v13.6-new.pt'))
        for source in (older, newer):
            torch.save({'model': model.state_dict(), 'model_config': model.config}, source)
        output = self.root / 'diagnostics/comparisons/all-models'
        args = Namespace(data=str(self.root), checkpoints=[str(older)], output_dir=str(output), device='cpu', max_files=None, smoke_seconds=None)
        with patch('piano_ml.comparison.predict_probabilities', side_effect=self.predict), redirect_stdout(io.StringIO()):
            original = compare(args)
        original_bytes = (output / 'comparison.json').read_bytes()
        older.unlink()
        Path(original['runs'][0]['snapshot']).unlink()
        args.checkpoints = [str(newer)]
        from piano_ml.inference import load_model
        from piano_ml.comparison import write_json
        def guarded_write(path, content):
            if Path(path).name == 'comparison.pending.json':
                self.assertEqual((output / 'comparison.json').read_bytes(), original_bytes)
            else:
                if Path(path).name == 'comparison.json':
                    self.assertIn('completed_at', content)
            write_json(path, content)
        with patch('piano_ml.comparison.write_json', side_effect=guarded_write), \
                patch('piano_ml.comparison.load_model', wraps=load_model) as loads, \
                patch('piano_ml.comparison.predict_probabilities', side_effect=self.predict) as forwards, redirect_stdout(io.StringIO()):
            combined = compare(args)
        self.assertEqual(loads.call_count, 1)
        self.assertEqual(forwards.call_count, 2)
        self.assertEqual(len(combined['runs']), 2)
        self.assertEqual(combined['runs'][0]['calibrated'], original['runs'][0]['calibrated'])
        self.assertFalse((output / 'comparison.pending.json').exists())
        args.checkpoints = [str(older)]
        with patch('piano_ml.comparison.load_model', side_effect=AssertionError('Missing weights must not load')), redirect_stdout(io.StringIO()):
            retained = compare(args)
        self.assertEqual(len(retained['runs']), 2)
        self.assertTrue(all(row['status'] == 'complete' for row in retained['runs']))
        self.assertEqual(retained['failed_updates'][0]['status'], 'unavailable')
        self.assertEqual(next(row for row in retained['runs'] if row['source'] == str(older))['calibrated'], original['runs'][0]['calibrated'])


del Fixture
