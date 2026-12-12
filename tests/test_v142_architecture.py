"""V14.2 catalog metadata and forward-validated correction routing."""

import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from piano_ml.architecture_catalog import ARCHITECTURES, ArchitectureCatalog
from piano_ml.architecture_inspect import inspect_architecture


class V142ArchitectureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detail = inspect_architecture({'kind': 'defaults', 'model_config': {'architecture': ARCHITECTURES['14.2']}})

    def test_catalog_discovers_version_without_model_work(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as root:
            catalog = ArchitectureCatalog(root)
            with patch('subprocess.run', side_effect=AssertionError('Discovery must not inspect models')):
                listing = catalog.snapshot({'runs': [], 'benchmarks': []})
            row = next(x for x in listing['models'] if x['id'] == 'default-v14.2')
            self.assertEqual(row['version'], '14.2')
            versions = [x['version'] for x in listing['models'] if x['kind'] == 'defaults']
            self.assertLess(versions.index('14.1'), versions.index('14.2'))
            training = catalog.entries[row['id']]['training_config']
            self.assertEqual((training['batch_size'], training['accumulation_steps']), (12, 1))
            self.assertEqual(training['augmentation_policy']['gain_db'], [-12., 6.])

    def test_parameter_counts_shapes_and_default_training_policy(self):
        d = self.detail
        self.assertEqual((d['version'], d['format_version']), ('14.2', 37))
        self.assertEqual(d['total_parameters'], 30759926)
        self.assertEqual(d['configured_trainable_parameters'], 30759923)
        self.assertEqual(d['threshold_policy'], 'fixed')
        self.assertEqual(d['thresholds'], dict(frame=.5, onset=.5, offset=.5))
        self.assertEqual(d['training_config']['training_profile'], 'v13.8.1')
        self.assertEqual(d['interval_ms'], 20)
        self.assertEqual(len(d['output_shapes']), 7)
        for key, shape in d['output_shapes'].items():
            self.assertEqual(shape, [1, 201, 1 if key.startswith('pedal') else 88])
        self.assertEqual(sum(x['parameters'] for x in d['components']), d['total_parameters'])
        self.assertEqual(sum(x['direct_parameters'] for x in d['layers']), d['total_parameters'])
        self.assertEqual([p['fft_size'] for p in d['preprocessing']], [2048, 8192])
        self.assertTrue(all(p['mel_bands'] == 512 for p in d['preprocessing']))

    def test_actual_module_shapes_and_acyclic_forward_routing(self):
        d = self.detail
        graph = {x['id']: x for x in d['graph']}
        layers = {x['id']: x for x in d['layers']}
        self.assertEqual(graph['fusion']['parents'], ['short_logmel', 'long_logmel'])
        self.assertEqual(graph['offset_refine_input']['parents'], ['offset_cnn', 'offset_frame_cue', 'onset_cue', 'pedal_cues'])
        self.assertEqual(graph['offset_refine_input']['shape'], [1, 201, 467])
        self.assertEqual(graph['corrected_offset']['parents'], ['offset_head', 'offset_refine_head'])
        self.assertEqual(graph['frame_refine_input']['parents'], ['raw_frame_probability', 'onset_cue', 'corrected_offset_cue', 'pedal_cues'])
        self.assertEqual(graph['frame_refine_input']['shape'], [1, 201, 267])
        self.assertEqual(graph['corrected_frame']['parents'], ['frame_head', 'frame_refine_head'])
        self.assertEqual(graph['decoding']['parents'], ['corrected_frame', 'velocity_head', 'onset_head', 'corrected_offset', 'pedal_head', 'pedal_onset_head', 'pedal_offset_head', 'threshold_module'])
        self.assertEqual(layers['offset_refine_cnn']['input'], [[1, 467, 201]])
        self.assertEqual(layers['offset_refine_head']['input'], [[1, 201, 128]])
        self.assertEqual(layers['frame_refine_temporal']['input'], [[1, 201, 267]])
        self.assertEqual(layers['frame_refine_head']['input'], [[1, 201, 256]])
        recurrent = [x for x in d['layers'] if x['type'] == 'PortableGRU']
        self.assertEqual(len(recurrent), 5)
        self.assertEqual(layers['frame_refine_temporal']['settings']['num_layers'], 1)
        for cue in ('offset_frame_cue', 'onset_cue', 'pedal_cues', 'corrected_offset_cue'):
            self.assertIn('detach', graph[cue]['operation'])
        self.assertIn('live', graph['raw_frame_probability']['operation'])
        remaining = set(graph)
        while remaining:
            ready = {key for key in remaining if not set(graph[key]['parents']) & remaining}
            self.assertTrue(ready)
            self.assertTrue(all(parent in graph for key in ready for parent in graph[key]['parents']))
            remaining -= ready

    def test_custom_dimensions_preserve_correction_shapes(self):
        d = inspect_architecture({'model_config': dict(architecture=ARCHITECTURES['14.2'],
            feature_width=24, hidden_size=16, head_width=32, gru_layers=1, residual_blocks=2,
            offset_refine_width=24, frame_refine_hidden=12)})
        graph = {x['id']: x for x in d['graph']}
        layers = {x['id']: x for x in d['layers']}
        self.assertEqual(graph['fusion']['shape'], [1, 201, 48])
        self.assertEqual(graph['offset_refine_input']['shape'], [1, 201, 211])
        self.assertEqual(layers['offset_refine_head']['input'], [[1, 201, 24]])
        self.assertEqual(layers['frame_refine_head']['input'], [[1, 201, 24]])
        self.assertEqual(graph['frame_residual.1']['parents'], ['frame_residual.0'])

    @unittest.skipUnless(shutil.which('node'), 'Node is needed for layout geometry')
    def test_corrections_stay_above_decoding_without_dropping_connections(self):
        script = r"""
import {readFileSync} from 'node:fs';
import {layoutSignalFlow,segmentHitsBox} from './studio/web/src/dashboard/architecture_layout.mjs';
const graph=JSON.parse(readFileSync(0,'utf8'));
const layout=layoutSignalFlow(graph), byId=new Map(layout.nodes.map(n=>[n.id,n]));
if(layout.nodes.length!==graph.length)throw Error('Lost graph stages');
if(layout.edges.length!==graph.reduce((n,x)=>n+x.parents.length,0))throw Error('Lost graph links');
for(const edge of layout.edges){
 if(!edge.control&&byId.get(edge.to).y<=byId.get(edge.from).y)throw Error('Backward edge '+edge.from+' to '+edge.to);
 for(let i=1;i<edge.points.length;i++)for(const box of layout.nodes)
  if(box.id!==edge.from&&box.id!==edge.to&&segmentHitsBox(edge.points[i-1],edge.points[i],box))throw Error('Connector intersects '+box.id);
}
"""
        result = subprocess.run(['node', '--input-type=module', '-e', script], input=json.dumps(self.detail['graph']),
                                capture_output=True, text=True, cwd=Path(__file__).resolve().parent.parent)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
