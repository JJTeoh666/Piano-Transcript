"""V14.6 normalized projected shortcuts and runtime-validated architecture metadata."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from piano_ml.architecture_catalog import ARCHITECTURES, ArchitectureCatalog
from piano_ml.architecture_inspect import inspect_architecture
from tests import test_v142_architecture as routing


class V146ArchitectureTest(unittest.TestCase):
    test_actual_module_shapes_and_acyclic_forward_routing = routing.V142ArchitectureTest.test_actual_module_shapes_and_acyclic_forward_routing
    test_corrections_stay_above_decoding_without_dropping_connections = routing.V142ArchitectureTest.test_corrections_stay_above_decoding_without_dropping_connections

    @classmethod
    def setUpClass(cls):
        cls.detail = inspect_architecture({'kind': 'defaults', 'model_config': {'architecture': ARCHITECTURES['14.6']}})

    def test_catalog_discovery_defaults_and_numeric_order_without_model_work(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as root:
            catalog = ArchitectureCatalog(root)
            with patch('subprocess.run', side_effect=AssertionError('Discovery must not inspect models')):
                listing = catalog.snapshot({'runs': [], 'benchmarks': []})
            self.assertEqual(listing['default_id'], 'default-v15')
            versions = [r['version'] for r in listing['models'] if r['kind'] == 'defaults']
            self.assertLess(versions.index('14.5'), versions.index('14.6'))
            policy = catalog.entries['default-v14.6']['training_config']
            self.assertEqual((policy['batch_size'], policy['accumulation_steps']), (16, 1))
            self.assertEqual(policy['orthogonal_regularization']['weight'], .004)
            self.assertEqual(policy['lr_schedule'], 'cosine')
            self.assertEqual(policy['weight_decay'], 1e-3)
            self.assertEqual(policy['weight_decay_policy'], 'decoupled_2d_only')
            self.assertEqual(policy['selection_metric'], 'note_f_avg')
            self.assertEqual(catalog.entries['default-v14.5']['training_config']['orthogonal_regularization']['weight'], .006)
            self.assertEqual(catalog.entries['default-v14.4']['training_config']['orthogonal_regularization']['weight'], .003)

    def test_parameter_count_shapes_and_training_policy(self):
        d = self.detail
        self.assertEqual((d['version'], d['format_version']), ('14.6', 41))
        self.assertEqual(d['total_parameters'], 30_761_974)
        self.assertEqual(d['configured_trainable_parameters'], 30_761_971)
        self.assertEqual(d['threshold_policy'], 'fixed')
        self.assertEqual(d['thresholds'], dict(frame=.5, onset=.5, offset=.5))
        self.assertEqual(d['selection_metric'], 'note_f_avg')
        self.assertEqual(d['selection_betas'], [0, 1, 2, 3, 4])
        self.assertEqual(d['training_config']['orthogonal_regularization']['weight'], .004)
        self.assertEqual(d['training_config']['lr_schedule'], 'cosine')
        self.assertEqual(d['training_config']['weight_decay_policy'], 'decoupled_2d_only')
        self.assertEqual((d['training_config']['batch_size'], d['training_config']['accumulation_steps']), (16, 1))
        self.assertEqual(d['interval_ms'], 20)
        for key, shape in d['output_shapes'].items():
            self.assertEqual(shape, [1, 201, 1 if key.startswith('pedal') else 88])
        self.assertEqual(sum(c['parameters'] for c in d['components']), d['total_parameters'])
        self.assertEqual(sum(c['direct_parameters'] for c in d['layers']), d['total_parameters'])

    def test_all_normalized_projected_skip_edges_and_shapes(self):
        graph = {n['id']: n for n in self.detail['graph']}
        layers = {n['id']: n for n in self.detail['layers']}
        for path in ('frame', 'pedal', 'offset', 'onset'):
            first = path + '_residual.0'
            self.assertEqual(graph[first + '.skip']['parents'], ['fusion'])
            self.assertEqual(graph[first + '.skip']['parameters'], 525_312)
            self.assertIn('GroupNorm8', graph[first + '.skip']['operation'])
            self.assertEqual(layers[first + '.skip.0']['settings']['bias'], False)
            self.assertEqual(layers[first + '.skip.1']['settings']['num_groups'], 8)
            self.assertEqual(layers[first + '.skip.1']['settings']['num_channels'], 512)
            self.assertEqual(graph[first]['parents'], [first + '.convolution', first + '.skip'])
            self.assertEqual(layers[path + '_temporal']['settings']['input_size'], 512)
            self.assertEqual(layers[path + '_temporal']['input'], [[1, 201, 512]])
            self.assertIn('GroupNorm8(Conv1x1_nobias(x))', layers[first]['settings']['equation'])


if __name__ == '__main__':
    unittest.main()
