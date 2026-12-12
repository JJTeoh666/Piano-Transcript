"""Read-only architecture documentation and report integration."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from piano_ml.architecture_catalog import ARCHITECTURES, ArchitectureCatalog, InspectionBusy, benchmark_entry_id
from tests.test_studio_dashboard import StudioDashboardFixture


class ArchitectureDescriptionsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from piano_ml.architecture_inspect import inspect_architecture
        cls.details = {v: inspect_architecture({'model_config': {'architecture': a}}) for v, a in ARCHITECTURES.items()}

    def test_all_versions_shapes_counts_layers_and_graphs(self):
        from piano_ml.model import FIVE_SCORE_ARCHITECTURES
        self.assertEqual(set(ARCHITECTURES.values()), set(FIVE_SCORE_ARCHITECTURES[4:]))
        self.assertEqual(len(self.details), len(ARCHITECTURES))
        for version, detail in self.details.items():
            with self.subTest(version=version):
                self.assertEqual(detail['inspection_device'], 'cpu')
                self.assertEqual(sum(r['parameters'] for r in detail['components']), detail['total_parameters'])
                self.assertEqual(sum(r['direct_parameters'] for r in detail['layers']), detail['total_parameters'])
                self.assertEqual(len(detail['output_shapes']), 7)
                for shape in detail['output_shapes'].values():
                    self.assertEqual(shape[1], 401 if version in ('12.8', '16.1') else 201)
                nodes = detail['graph']; keys = [n['id'] for n in nodes]
                self.assertEqual(len(keys), len(set(keys)))
                self.assertTrue(all(p in keys for n in nodes for p in n['parents']))
                self.assertTrue(all(n['module'] is None or n['module'] in {r['id'] for r in detail['layers']} for n in nodes))
                self.assertTrue(detail['source']['forward']['line'] > 0)
        for version, count in [('12.2',9988582),('12.8',20058318),('12.10',10946086),('13.5',20014150),('13.6',20014150),('13.7',23164486),('14',30240838),('14.1',30240838)]:
            self.assertEqual(self.details[version]['total_parameters'], count)

    def test_v15_frequency_pyramid_and_custom_projection(self):
        from piano_ml.architecture_inspect import inspect_architecture
        custom = inspect_architecture({'kind': 'defaults', 'model_config': dict(architecture=ARCHITECTURES['15'],
            freq_bins=64, cnn2d_channels=[8, 16, 24, 32], feature_width=24, head_width=16,
            hidden_size=8, gru_layers=1, offset_refine_width=16, frame_refine_hidden=8)})
        self.assertEqual(self.details['15']['total_parameters'], 13_957_238)
        self.assertEqual(custom['training_config']['orthogonal_regularization']['weight'], .002)
        self.assertEqual(custom['selection_metric'], 'note_f_avg')
        for detail in (self.details['15'], custom):
            graph = {node['id']: node for node in detail['graph']}
            config = detail['config']
            self.assertEqual(graph['fusion']['parents'], ['short_logfreq', 'long_logfreq'])
            self.assertEqual(graph['fusion']['shape'], [1, 2, config['freq_bins'], 201])
            for task in ('frame', 'pedal', 'offset', 'onset'):
                parent = 'fusion'
                for index, channels in enumerate(config['cnn2d_channels']):
                    key = f'{task}_residual.stages.{index}'
                    self.assertEqual(graph[key]['parents'], [parent])
                    self.assertEqual(graph[key]['shape'], [1, channels, config['freq_bins'] >> (index + 1), 201])
                    parent = key
                projection = task + '_residual.projection'
                self.assertEqual(graph[projection]['parents'], [parent])
                self.assertEqual(graph[projection]['shape'], [1, 201, config['feature_width']])
                self.assertEqual(graph[task + '_temporal']['parents'], [projection])

    def test_shared_plain_independent_and_bypass_routing(self):
        graphs = {v: {n['id']:n for n in d['graph']} for v,d in self.details.items()}
        for path in ('pedal','offset'):
            self.assertEqual(graphs['13.5'][path+'_temporal']['parents'], ['duration_residual'])
            self.assertEqual(graphs['13.7'][path+'_temporal']['parents'], [path+'_residual'])
        self.assertNotIn('duration_residual',graphs['13.7'])
        self.assertIn('frame_concat',graphs['13.2']);self.assertNotIn('frame_concat',graphs['13.3'])
        self.assertEqual(graphs['12.5']['fan_add']['parents'], ['event_fan','event_skip'])
        self.assertIn('GELU(CNN(x))',graphs['13.6']['frame_residual']['operation'])
        self.assertIn('GELU(x + CNN(x))',graphs['13.5']['frame_residual']['operation'])
        self.assertEqual(graphs['12.2']['event_concat']['parents'], ['sequence_norm','parallel_residual'])

    def test_v1210_direct_event_routing_and_documented_fixed_defaults(self):
        graph={n['id']:n for n in self.details['12.10']['graph']}
        self.assertEqual(graph['event_concat']['parents'],['sequence_norm','parallel_residual'])
        self.assertEqual(graph['event_concat']['shape'],[1,201,832])
        self.assertEqual(graph['event_input_norm']['parents'],['event_concat'])
        for head in ('onset','offset','pedal'):
            self.assertEqual(graph[head+'_cnn']['parents'],['event_input_norm'])
        self.assertFalse(any('fan' in name for name in graph))
        from piano_ml.architecture_inspect import inspect_architecture
        detail=inspect_architecture({'kind':'defaults','model_config':{'architecture':ARCHITECTURES['12.10']}})
        self.assertEqual(detail['format_version'],33)
        self.assertEqual(detail['threshold_policy'],'fixed')
        self.assertEqual(detail['thresholds'],dict(frame=.5,onset=.5,offset=.5))
        self.assertEqual(detail['configured_trainable_parameters'],10946083)
        self.assertEqual(detail['event_policy']['event_target_mode'],'triangular')
        explicit=inspect_architecture({'kind':'defaults','model_config':dict(architecture=ARCHITECTURES['12.10'],feature_width=16,hidden_size=8,event_width=16,gru_layers=1),
                                     'training_config':{'freeze_thresholds':False}})
        self.assertEqual(explicit['threshold_policy'],'learned')

    def test_signal_flow_layout_preserves_every_stage_and_routes_around_cards(self):
        runner = Path(__file__).with_name('verify_architecture_layout.mjs')
        result = subprocess.run(['node', str(runner)], input=json.dumps({v:d['graph'] for v,d in self.details.items()}),
                                text=True, encoding='utf-8', capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(set(json.loads(result.stdout)), set(self.details))

    def test_custom_widths_and_saved_fixed_policy(self):
        from piano_ml.architecture_inspect import inspect_architecture
        d=inspect_architecture({'model_config':dict(architecture=ARCHITECTURES['13.7'],feature_width=24,hidden_size=16,head_width=32,gru_layers=1,residual_blocks=2),
            'training_config':{'fixed_thresholds':[.4,.5,.6],'freeze_thresholds':True}})
        self.assertEqual(d['recorded_trainable_parameters'],d['total_parameters']-3)
        self.assertEqual(d['threshold_policy'],'fixed')
        self.assertEqual(d['thresholds'],{'frame':.4,'onset':.5,'offset':.6})
        row=next(r for r in d['layers'] if r['id']=='pedal_cnn.0')
        self.assertEqual(row['input'],[[1,32,201]])
        self.assertEqual(row['settings']['kernel_size'],(3,))

    def test_v14_dual_logmel_projected_residual_routing_and_defaults(self):
        from piano_ml.architecture_inspect import inspect_architecture
        detail = inspect_architecture({'kind':'defaults','model_config':{'architecture':ARCHITECTURES['14']}})
        graph = {node['id']:node for node in detail['graph']}
        self.assertEqual(detail['version'],'14')
        self.assertEqual(detail['format_version'],35)
        self.assertEqual(detail['total_parameters'],30240838)
        self.assertEqual(detail['configured_trainable_parameters'],30240835)
        self.assertEqual(detail['threshold_policy'],'fixed')
        self.assertEqual(detail['thresholds'],dict(frame=.5,onset=.5,offset=.5))
        self.assertEqual(detail['training_config']['training_profile'],'v13.8.1')
        self.assertEqual(detail['training_config']['batch_size'],6)
        self.assertEqual(detail['training_config']['accumulation_steps'],2)
        self.assertEqual(detail['event_policy']['event_target_mode'],'triangular')
        self.assertEqual(graph['fusion']['parents'],['short_logmel','long_logmel'])
        self.assertEqual(graph['fusion']['shape'],[1,201,1024])
        self.assertIsNone(graph['fusion']['module'])
        self.assertEqual([p['fft_size'] for p in detail['preprocessing']],[2048,8192])
        self.assertEqual([p['amplitude_divisor'] for p in detail['preprocessing']],[1024,4096])
        self.assertTrue(all(p['mel_bands']==512 and p['mel_norm']=='slaney' for p in detail['preprocessing']))
        layers = {row['id']:row for row in detail['layers']}
        for path in ('frame','pedal','offset','onset'):
            first = path+'_residual.0'
            self.assertEqual(graph[first+'.convolution']['parents'],['fusion'])
            self.assertEqual(graph[first+'.skip']['parents'],['fusion'])
            self.assertEqual(graph[first]['parents'],[first+'.convolution',first+'.skip'])
            self.assertEqual(graph[path+'_temporal']['parents'],[path+'_residual'])
            self.assertEqual(graph[path+'_cnn']['parents'],[path+'_norm'])
            self.assertEqual(layers[first+'.skip']['settings']['kernel_size'],(1,))
            self.assertEqual(layers[first+'.skip']['settings']['in_channels'],1024)
            self.assertEqual(layers[first+'.skip']['settings']['out_channels'],512)
            self.assertEqual(layers[path+'_residual']['input'],[[1,201,1024]])
            self.assertEqual(layers[path+'_temporal']['input'][0],[1,201,512])
        custom=inspect_architecture({'model_config':dict(architecture=ARCHITECTURES['14'],feature_width=24,
            hidden_size=16,head_width=32,gru_layers=1,residual_blocks=2)})
        custom_graph={node['id']:node for node in custom['graph']}
        self.assertEqual(custom_graph['fusion']['shape'],[1,201,48])
        self.assertEqual(custom_graph['pedal_residual.1']['parents'],['pedal_residual.0'])
        self.assertIn('48 to 24',custom_graph['pedal_residual.0.convolution']['label'])

    def test_v141_single_logmel_projected_routing_and_defaults(self):
        from piano_ml.architecture_inspect import inspect_architecture
        detail=inspect_architecture({'kind':'defaults','model_config':{'architecture':ARCHITECTURES['14.1']}})
        graph={node['id']:node for node in detail['graph']}
        layers={row['id']:row for row in detail['layers']}
        self.assertEqual(detail['version'],'14.1')
        self.assertEqual(detail['format_version'],36)
        self.assertEqual(detail['total_parameters'],30240838)
        self.assertEqual(detail['configured_trainable_parameters'],30240835)
        self.assertEqual(detail['threshold_policy'],'fixed')
        self.assertEqual(detail['thresholds'],dict(frame=.5,onset=.5,offset=.5))
        self.assertEqual(detail['training_config']['training_profile'],'v13.8.1')
        self.assertEqual(detail['training_config']['batch_size'],6)
        self.assertEqual(detail['training_config']['accumulation_steps'],2)
        self.assertEqual(detail['event_policy']['event_target_mode'],'triangular')
        self.assertEqual(graph['scaled']['parents'],['stft'])
        self.assertEqual(graph['mel']['parents'],['scaled'])
        self.assertEqual(graph['fusion']['parents'],['mel'])
        self.assertEqual(graph['fusion']['shape'],[1,201,1024])
        self.assertIsNone(graph['fusion']['module'])
        self.assertEqual(len(detail['preprocessing']),1)
        front=detail['preprocessing'][0]
        self.assertEqual((front['fft_size'],front['bins'],front['mel_bands'],front['context_ms']),(4096,2049,1024,256))
        self.assertEqual(front['amplitude_divisor'],2048)
        self.assertEqual(front['mel_norm'],'slaney')
        self.assertEqual(detail['config']['mel_bands'],1024)
        for unused in ('short_stft','long_stft','short_mel','long_mel','acoustic_concat'):
            self.assertNotIn(unused,graph)
        self.assertEqual(layers['stft']['calls'],1)
        self.assertEqual(layers['mel']['calls'],1)
        for path in ('frame','pedal','offset','onset'):
            first=path+'_residual.0'
            self.assertEqual(graph[first+'.convolution']['parents'],['fusion'])
            self.assertEqual(graph[first+'.skip']['parents'],['fusion'])
            self.assertEqual(graph[first]['parents'],[first+'.convolution',first+'.skip'])
            self.assertEqual(graph[path+'_temporal']['parents'],[path+'_residual'])
            self.assertEqual(graph[path+'_cnn']['parents'],[path+'_norm'])
            self.assertEqual(layers[first+'.skip']['settings']['in_channels'],1024)
            self.assertEqual(layers[first+'.skip']['settings']['out_channels'],512)
            self.assertEqual(layers[path+'_residual']['input'],[[1,201,1024]])
        custom=inspect_architecture({'model_config':dict(architecture=ARCHITECTURES['14.1'],feature_width=24,
            hidden_size=16,head_width=32,gru_layers=1,residual_blocks=2),
            'training_config':{'freeze_thresholds':False}})
        custom_graph={node['id']:node for node in custom['graph']}
        self.assertEqual(custom['config']['mel_bands'],48)
        self.assertEqual(custom_graph['fusion']['shape'],[1,201,48])
        self.assertEqual(custom_graph['offset_residual.1']['parents'],['offset_residual.0'])
        self.assertIn('48 to 24',custom_graph['pedal_residual.0.convolution']['label'])
        self.assertEqual(custom['threshold_policy'],'learned')

    def test_checkpoint_metadata_is_cpu_only_and_frozen_mismatch_is_rejected(self):
        import torch
        from piano_ml.model import build_model
        from piano_ml.thresholds import Thresholds
        from piano_ml.architecture_inspect import inspect_architecture
        model=build_model(dict(architecture=ARCHITECTURES['13.5'],feature_width=16,hidden_size=8,head_width=16,gru_layers=1))
        model.threshold_module.initialize(Thresholds(.4,.5,.6))
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'model.pt'
            torch.save({'model':model.state_dict(),'model_config':model.config,'epoch':7,'min_note_seconds':.06,
                        'training_config':{'freeze_thresholds':True}},path)
            detail=inspect_architecture({'checkpoint':str(path)})
            self.assertEqual(detail['checkpoint_metadata']['epoch'],7)
            self.assertEqual(detail['timing_notes']['minimum_note_seconds'],.06)
            self.assertEqual(detail['recorded_trainable_parameters'],detail['total_parameters']-3)
            self.assertAlmostEqual(detail['thresholds']['frame'],.4,places=5)
            self.assertEqual(detail['inspection_device'],'cpu')
            self.assertGreater(detail['buffer_elements'],0)
            with self.assertRaisesRegex(ValueError,'differs from the benchmark'):
                inspect_architecture({'checkpoint':str(path),'model_config':{'architecture':ARCHITECTURES['13.7']},'frozen':True})


class CatalogTest(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);(self.root/'checkpoints').mkdir()
        self.catalog=ArchitectureCatalog(self.root)
        self.run={'name':'piano-v13.7','source_sha256':'abc','model_config':{'architecture':ARCHITECTURES['13.7']},'status':'complete'}
        self.training={'runs':[],'benchmarks':[{'name':'full','report_id':'full','runs':[self.run]}]}

    def tearDown(self):self.temp.cleanup()

    def test_discovery_never_starts_inspection_and_frozen_config_is_retained(self):
        with patch('subprocess.run',side_effect=AssertionError('No model work in discovery')):
            result=self.catalog.snapshot(self.training)
        self.assertEqual(len(result['models']),len(ARCHITECTURES)+1)
        self.assertEqual(result['default_id'],'default-v15')
        versions=[row['version'] for row in result['models'] if row['kind']=='defaults']
        self.assertLess(versions.index('12.9'),versions.index('12.10'))
        self.assertLess(versions.index('12.10'),versions.index('13'))
        self.assertIn('default-v12.8',[r['id'] for r in result['models']])
        self.assertIn('default-v14',[r['id'] for r in result['models']])
        self.assertIn('default-v14.1',[r['id'] for r in result['models']])
        self.assertLess(versions.index('14'),versions.index('14.1'))
        self.assertLess(versions.index('13.8.1'),versions.index('14'))
        policy=self.catalog.entries['default-v14']['training_config']
        self.assertEqual(policy['model_version'],'14')
        self.assertEqual(policy['augmentation_policy']['gain_db'],[-12.,6.])
        new_policy=self.catalog.entries['default-v14.1']['training_config']
        self.assertEqual(new_policy['model_version'],'14.1')
        self.assertEqual(new_policy['training_profile'],'v13.8.1')
        self.assertEqual((new_policy['batch_size'],new_policy['accumulation_steps']),(6,2))
        key=benchmark_entry_id('full',self.run)
        self.assertEqual(self.catalog.entries[key]['model_config'],self.run['model_config'])
        self.assertEqual(self.catalog.entries[key]['kind'],'benchmark')

    def test_cache_source_revision_checkpoint_replacement_and_single_worker(self):
        checkpoint=self.root/'checkpoints/experiment.pt';checkpoint.write_bytes(b'old')
        self.training['runs']=[{'name':'experiment','version':'13.7'}]
        listing=self.catalog.snapshot(self.training)
        key=next(r['id'] for r in listing['models'] if r['kind']=='checkpoint')
        result=subprocess.CompletedProcess([],0,json.dumps({'layers':[]}), '')
        with patch('piano_ml.architecture_catalog.subprocess.run',return_value=result) as runner:
            self.assertFalse(self.catalog.detail(key)['cached'])
            self.assertTrue(self.catalog.detail(key)['cached']);self.assertEqual(runner.call_count,1)
            checkpoint.write_bytes(b'replacement')
            self.assertFalse(self.catalog.detail(key)['cached']);self.assertEqual(runner.call_count,2)
            with patch('piano_ml.architecture_catalog.source_revision',return_value='changed'):
                self.catalog.detail(key)
            self.assertEqual(runner.call_count,3)
        self.catalog.worker.acquire()
        try:
            with self.assertRaises(InspectionBusy):self.catalog.detail('default-v12.8')
        finally:self.catalog.worker.release()
        with self.assertRaises(KeyError):self.catalog.detail('../../private.pt')

    def test_normal_dashboard_import_has_no_torch(self):
        # The dashboard now lives in the Piano Notes Studio server; opening it must not import PyTorch.
        code="import sys; sys.path.insert(0,'studio'); import piano_studio.server, piano_studio.dashboard; assert 'torch' not in sys.modules"
        result=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True,cwd=Path(__file__).resolve().parents[1])
        self.assertEqual(result.returncode,0,result.stderr)

    def test_frozen_report_survives_missing_snapshot(self):
        self.run['snapshot']=str(self.root/'missing.pt')
        listing=self.catalog.snapshot(self.training)
        key=next(r['id'] for r in listing['models'] if r['kind']=='benchmark')
        result=subprocess.CompletedProcess([],0,json.dumps({'layers':[]}), '')
        with patch('piano_ml.architecture_catalog.subprocess.run',return_value=result) as runner:
            detail=self.catalog.detail(key)
        request=json.loads(runner.call_args.kwargs['input'])
        self.assertNotIn('checkpoint',request)
        self.assertEqual(request['model_config'],self.run['model_config'])
        self.assertTrue(detail['entry']['frozen'])


class ArchitectureHTTPTest(StudioDashboardFixture, unittest.TestCase):
    # The dashboard API now lives in the Piano Notes Studio server (studio/piano_studio/dashboard.py).

    def test_catalog_assets_guards_and_unknown_ids(self):
        with patch('piano_ml.architecture_catalog.subprocess.run',side_effect=AssertionError('No inspections on polls')):
            self.assertEqual(len(self.request('/api/dash/architectures')['models']),len(ARCHITECTURES))
            self.request('/api/dash/training')
        for path in ('/api/dash/architectures/not-known','/api/dash/architectures/../../private'):
            with self.assertRaises(HTTPError) as caught:self.request(path)
            self.assertEqual(caught.exception.code,404)
        with self.assertRaises(HTTPError) as caught:self.request('/api/dash/architectures',headers={'Origin':'https://elsewhere.test'})
        self.assertEqual(caught.exception.code,403)
        result=subprocess.CompletedProcess([],0,json.dumps({'layers':[], 'total_parameters':23164486}), '')
        with patch('piano_ml.architecture_catalog.subprocess.run',return_value=result) as inspect:
            first=self.request('/api/dash/architectures/default-v13.7')
            second=self.request('/api/dash/architectures/default-v13.7')
        self.assertFalse(first['cached']);self.assertTrue(second['cached']);self.assertEqual(inspect.call_count,1)

    def test_busy_timeout_and_invalid_report_are_reported(self):
        self.studio.dashboard.architectures.worker.acquire()
        try:
            with self.assertRaises(HTTPError) as caught:self.request('/api/dash/architectures/default-v13.7')
            self.assertEqual(caught.exception.code,409)
        finally:self.studio.dashboard.architectures.worker.release()
        with patch('piano_ml.architecture_catalog.subprocess.run',side_effect=subprocess.TimeoutExpired('inspector',90)):
            with self.assertRaises(HTTPError) as caught:self.request('/api/dash/architectures/default-v13.7')
            self.assertEqual(caught.exception.code,504)
        report=self.project/'diagnostics/comparisons/invalid/comparison.json';report.parent.mkdir(parents=True)
        report.write_text('[]')
        self.assertTrue(self.request('/api/dash/training')['warnings'])
        self.assertEqual(len(self.request('/api/dash/architectures')['models']),len(ARCHITECTURES))


if __name__=='__main__':unittest.main()
