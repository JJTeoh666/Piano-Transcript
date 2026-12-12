"""Initialization labels use recorded provenance without model work during refresh."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from piano_ml.architecture_catalog import ArchitectureCatalog, ARCHITECTURES
from piano_ml.training_logs import TrainingLogIndex


class InitializationProvenanceTest(unittest.TestCase):
    def test_fresh_and_resumed_warm_histories_stay_distinct_without_checkpoint_reads(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as root:
            project = Path(root)
            (project / 'checkpoints').mkdir()
            fresh = {'mode': 'random', 'seed': 42}
            warm = {'mode': 'v14_warm_start', 'source': 'checkpoints/piano-v14.best-note.pt',
                    'source_sha256': 'a' * 64, 'source_epoch': 95, 'source_model_version': '14'}
            def record(epoch, initialization=None):
                row = dict(epoch=epoch, model_version='14.2', seed=42, validation={'frame_bce': .2})
                if initialization is not None:
                    row['initialization'] = initialization
                return json.dumps(row) + '\n'
            (project / 'checkpoints/piano-v14.2.history.jsonl').write_text(record(1, fresh))
            path = project / 'checkpoints/piano-v14.2-warm.history.jsonl'
            path.write_text(record(1, warm))
            (project / 'checkpoints/piano-v13.7.history.jsonl').write_text(record(1))
            for name in ('piano-v14.2.pt', 'piano-v14.2-warm.pt'):
                (project / 'checkpoints' / name).write_bytes(b'Never load checkpoints during refresh')
            index = TrainingLogIndex(project)
            with patch('torch.load', side_effect=AssertionError('Refresh must not load model weights')), patch('subprocess.run', side_effect=AssertionError('Refresh must not inspect models')):
                first = index.snapshot()
                with path.open('a') as stream:
                    stream.write(record(2, warm))
                current = index.snapshot()
                catalog = ArchitectureCatalog(project)
                listing = catalog.snapshot(current)
            runs = {row['name']: row for row in current['runs']}
            self.assertEqual(runs['piano-v14.2']['initialization'], fresh)
            self.assertEqual(runs['piano-v14.2-warm']['initialization'], warm)
            self.assertEqual([r['segment'] for r in runs['piano-v14.2-warm']['rows']], [1, 1])
            self.assertTrue(all(r['initialization'] == warm for r in runs['piano-v14.2-warm']['rows']))
            self.assertIsNone(runs['piano-v13.7']['initialization'])
            saved = {r['name']: r for r in listing['models'] if r['kind'] == 'checkpoint'}
            self.assertEqual(saved['piano-v14.2-warm']['initialization'], warm)
            self.assertEqual(saved['piano-v14.2']['initialization']['mode'], 'random')
            self.assertEqual(first['runs'][-1]['rows'][0]['initialization']['mode'], 'v14_warm_start')

    def test_inspection_shows_saved_warm_source_and_fresh_default_separately(self):
        from piano_ml.architecture_inspect import inspect_architecture
        config = dict(architecture=ARCHITECTURES['14.2'], feature_width=16, hidden_size=8,
                      head_width=16, gru_layers=1, offset_refine_width=16, frame_refine_hidden=8)
        warm = {'mode': 'v14_warm_start', 'source_epoch': 95, 'source_model_version': '14'}
        detail = inspect_architecture({'kind': 'benchmark', 'model_config': config,
                                      'training_config': {'initialization': warm}})
        self.assertEqual(detail['initialization'], warm)
        self.assertEqual(detail['training_config']['initialization'], warm)
        defaults = inspect_architecture({'kind': 'defaults', 'model_config': config})
        self.assertEqual(defaults['initialization']['mode'], 'random')
        unknown = inspect_architecture({'kind': 'benchmark', 'model_config': config})
        self.assertIsNone(unknown['initialization'])


if __name__ == '__main__':
    unittest.main()
