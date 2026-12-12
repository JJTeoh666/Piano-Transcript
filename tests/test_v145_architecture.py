"""V14.5 identity shortcuts and runtime-validated architecture metadata."""

import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from piano_ml.architecture_catalog import ARCHITECTURES, ArchitectureCatalog
from piano_ml.architecture_inspect import inspect_architecture
from tests import test_v142_architecture as routing


class V145ArchitectureTest(unittest.TestCase):
    test_actual_module_shapes_and_acyclic_forward_routing = routing.V142ArchitectureTest.test_actual_module_shapes_and_acyclic_forward_routing
    test_corrections_stay_above_decoding_without_dropping_connections = routing.V142ArchitectureTest.test_corrections_stay_above_decoding_without_dropping_connections

    @classmethod
    def setUpClass(cls):
        cls.detail=inspect_architecture({'kind':'defaults','model_config':{'architecture':ARCHITECTURES['14.5']}})

    def test_catalog_discovery_defaults_and_numeric_order_without_model_work(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as root:
            catalog=ArchitectureCatalog(root)
            with patch('subprocess.run',side_effect=AssertionError('Discovery must not inspect models')):
                listing=catalog.snapshot({'runs':[],'benchmarks':[]})
            self.assertEqual(listing['default_id'],'default-v15')
            versions=[r['version'] for r in listing['models'] if r['kind']=='defaults']
            self.assertLess(versions.index('14.4'),versions.index('14.5'))
            policy=catalog.entries['default-v14.5']['training_config']
            self.assertEqual((policy['batch_size'],policy['accumulation_steps']),(16,1))
            self.assertEqual(policy['orthogonal_regularization']['weight'],.006)
            self.assertEqual(catalog.entries['default-v14.4']['training_config']['orthogonal_regularization']['weight'],.003)

    def test_parameter_count_shapes_and_training_policy(self):
        d=self.detail
        self.assertEqual((d['version'],d['format_version']),('14.5',40))
        self.assertEqual(d['total_parameters'],37_710_838)
        self.assertEqual(d['configured_trainable_parameters'],37_710_835)
        self.assertEqual(d['threshold_policy'],'fixed')
        self.assertEqual(d['thresholds'],dict(frame=.5,onset=.5,offset=.5))
        self.assertEqual(d['training_config']['orthogonal_regularization']['weight'],.006)
        self.assertEqual((d['training_config']['batch_size'],d['training_config']['accumulation_steps']),(16,1))
        self.assertEqual(d['interval_ms'],20)
        for key,shape in d['output_shapes'].items():
            self.assertEqual(shape,[1,201,1 if key.startswith('pedal') else 88])
        self.assertEqual(sum(c['parameters'] for c in d['components']),d['total_parameters'])
        self.assertEqual(sum(c['direct_parameters'] for c in d['layers']),d['total_parameters'])
        self.assertEqual([p['fft_size'] for p in d['preprocessing']],[2048,8192])
        self.assertTrue(all(p['mel_bands']==512 for p in d['preprocessing']))

    def test_all_identity_edges_shapes_and_no_projection_layers(self):
        graph={n['id']:n for n in self.detail['graph']}
        layers={n['id']:n for n in self.detail['layers']}
        self.assertFalse(any('.skip' in key for key in layers))
        for path in ('frame','pedal','offset','onset'):
            first=path+'_residual.0'
            self.assertEqual(graph[first+'.identity']['parents'],['fusion'])
            self.assertEqual(graph[first+'.identity']['shape'],[1,201,1024])
            self.assertEqual(graph[first+'.identity']['parameters'],0)
            self.assertIsNone(graph[first+'.identity']['module'])
            self.assertEqual(graph[first]['parents'],[first+'.convolution',first+'.identity'])
            self.assertIn('transpose main CNN',graph[first]['operation'])
            self.assertEqual(layers[path+'_temporal']['settings']['input_size'],1024)
            self.assertEqual(layers[path+'_temporal']['input'],[[1,201,1024]])
            self.assertEqual(layers[path+'_cnn']['input'],[[1,448,201]])
            self.assertIn('GELU(x + CNN(x))',layers[first]['settings']['equation'])

    def test_custom_depth_keeps_derived_task_width_and_shapes(self):
        detail=inspect_architecture({'model_config':dict(architecture=ARCHITECTURES['14.5'],
            feature_width=24,hidden_size=16,head_width=32,gru_layers=1,residual_blocks=2,
            cnn_hidden_width=40,offset_refine_width=24,frame_refine_hidden=12)})
        graph={n['id']:n for n in detail['graph']}; layers={n['id']:n for n in detail['layers']}
        self.assertEqual(graph['fusion']['shape'],[1,201,48])
        self.assertEqual(graph['frame_residual.0.identity']['shape'],[1,201,48])
        self.assertEqual(graph['frame_residual.1']['parents'],['frame_residual.0'])
        self.assertEqual(layers['frame_residual.1.convolution.0']['settings']['in_channels'],48)
        self.assertEqual(layers['frame_residual.1.convolution.0']['settings']['out_channels'],96)
        self.assertEqual(layers['frame_temporal']['settings']['input_size'],48)
        self.assertEqual(graph['offset_refine_input']['shape'],[1,201,211])


if __name__=='__main__': unittest.main()
