import csv
import io
import json
import shutil
import tempfile
import time
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import torch
from torch.nn import functional as F

from piano_ml.training_logs import TrainingLogIndex, HistoryFile, version_key
from piano_ml.diagnostics import EventDiagnostics, onset_pairs
from piano_ml.training import _ValidationLosses, training_loss_components, train
from piano_ml.comparison import compare, candidates, pooled_results, winner
from piano_ml.experiments import dataset_snapshot, verify_dataset_manifest, prepare, assess
from piano_ml.model import SingleSTFTPlainCNNFourGRUSustainPianoNet
from tests.test_v136_pipeline import V136PipelineTest as Fixture
from tests.test_studio_dashboard import StudioDashboardFixture as WebFixture


def record(epoch=1, version='13.6', seed=42, **changes):
    return dict(epoch=epoch, model_version=version, seed=seed, validation={'frame_bce': .2, 'note_f1': .5},
                epoch_seconds=36, optimizer_steps=3, lr=.0003, **changes)


class LogIndexTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.root = Path(self.temp.name)
        (self.root / 'checkpoints').mkdir()
        self.path = self.root / 'checkpoints/piano-v13.6.history.jsonl'
        self.index = TrainingLogIndex(self.root)

    def tearDown(self): self.temp.cleanup()

    def write(self, rows, mode='w'):
        with self.path.open(mode, encoding='utf-8') as stream:
            for r in rows: stream.write(json.dumps(r) + '\n')

    def test_discovery_numeric_versions_metadata_and_nested_runs(self):
        for v in ('12', '12.1', '12.2', '12.9', '13', '13.6', '13.10', '14'):
            p = self.root / f'checkpoints/piano-v{v}.history.jsonl'
            p.write_text(json.dumps(record(version=v)) + '\n')
        sub = self.root / 'checkpoints/controlled'
        sub.mkdir()
        (sub / 'experiment.history.jsonl').write_text(json.dumps(record()) + '\n')
        runs = self.index.snapshot()['runs']
        self.assertEqual([r['version'] for r in runs], ['12.2', '12.9', '13', '13.6', '13.6', '13.10', '14'])
        self.assertTrue(any(r['name'].startswith('controlled/') for r in runs))

    def test_partial_append_malformed_line_and_no_checkpoint_reads(self):
        self.write([record()])
        first = self.index.snapshot()['runs'][0]
        with self.path.open('ab') as stream: stream.write(json.dumps(record(2)).encode()[:40])
        self.assertEqual(len(self.index.snapshot()['runs'][0]['rows']), 1)
        with self.path.open('ab') as stream:
            stream.write(json.dumps(record(2)).encode()[40:] + b'\nnot json\n')
        with patch('torch.load', side_effect=AssertionError('log refresh must not load weights')):
            updated = self.index.snapshot()['runs'][0]
        self.assertEqual(len(updated['rows']), 2)
        self.assertEqual(updated['errors'], 1)
        self.assertNotEqual(first['revision'], updated['revision'])
        self.assertEqual(updated['rows'][-1]['updates'], 6)

    def test_unchanged_read_truncation_and_larger_rewrite(self):
        self.write([record(1), record(2)])
        self.index.snapshot()
        reader = self.index.files[self.path]
        with patch.object(reader, 'add', side_effect=AssertionError('must not reparse unchanged data')):
            self.index.snapshot()
        self.write([record(8)])
        self.assertEqual([r['epoch'] for r in self.index.snapshot()['runs'][0]['rows']], [8])
        self.write([record(20), record(21), record(22)])
        self.assertEqual([r['epoch'] for r in self.index.snapshot()['runs'][0]['rows']], [20,21,22])

    def test_restarted_segments_missing_metrics_and_deleted_file(self):
        self.write([record(1), record(2), record(1, seed=43)])
        rows = self.index.snapshot()['runs'][0]['rows']
        self.assertEqual([r['segment'] for r in rows], [1,1,2])
        self.assertEqual(rows[-1]['hours'], .01)
        self.assertIsNone(rows[0]['avgf_loss'])
        self.path.unlink()
        self.assertEqual(self.index.snapshot()['runs'], [])


class DiagnosticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(2)

    def test_maximum_matching_precedes_nearest_timing(self):
        ref=[{'start':0.,'pitch':60},{'start':.05,'pitch':60}]
        pred=[{'start':.04,'pitch':60},{'start':-.04,'pitch':60}]
        self.assertEqual(set(onset_pairs(ref,pred)), {(0,1),(1,0)})
        self.assertEqual(onset_pairs(ref, [{'start':0.,'pitch':61}]), [])
        for _ in range(4): self.assertEqual(onset_pairs(ref, pred), onset_pairs(ref, pred))

    def test_offset_errors_are_not_filtered_by_correct_offsets(self):
        d=EventDiagnostics()
        d.add_notes([{'pitch':60,'start':.2,'end':.8}], [{'pitch':60,'start':.21,'end':.4}],1.)
        m=d.results()['timing']
        self.assertAlmostEqual(m['onset']['mae_ms'],10)
        self.assertAlmostEqual(m['offset']['mae_ms'],400)
        self.assertAlmostEqual(m['duration']['bias_ms'],-410)
        self.assertEqual(m['matched_reference_fraction'],1)

    def test_empty_censored_and_window_crossing_notes(self):
        d=EventDiagnostics()
        self.assertIsNone(d.results()['timing']['offset']['mae_ms'])
        d.add_notes([{'pitch':60,'start':.2,'end':1.}], [{'pitch':60,'start':.2,'end':.9}],1.)
        self.assertEqual(d.results()['timing']['offset']['count'],0)
        other=EventDiagnostics()
        other.add_notes([{'pitch':60,'start':.2,'end':1.2}], [{'pitch':60,'start':.2,'end':.8}],1.,True)
        self.assertEqual(other.matched,0)

    def test_head_losses_element_aggregation_and_weighted_components(self):
        torch.manual_seed(42)
        acc=_ValidationLosses(); errors=[]; weighted=[]
        for size in (3,1):
            output={h:torch.randn(size,9,1 if h.startswith('pedal') else 88,requires_grad=True)
                    for h in ('frame','onset','offset','velocity','pedal','pedal_onset','pedal_offset')}
            targets={h:torch.zeros_like(v) for h,v in output.items()}
            targets['onset'][:,2:4,0]=.5
            options=dict(positive_weight=5,event_weight=10,offset_loss_weight=1.,release_loss_weight=.25,event_target_mode='triangular')
            acc.add(output,targets,torch.device('cpu'),options)
            errors.append(F.binary_cross_entropy_with_logits(output['onset'],targets['onset']).item()*size)
            weighted.append({k:v.item()*size for k,v in training_loss_components(output,targets,**options).items()})
        result=acc.results()
        self.assertAlmostEqual(result['head_losses']['onset'],sum(errors)/4,places=6)
        for key in weighted[0]:self.assertAlmostEqual(result['loss_components'][key],sum(r[key] for r in weighted)/4,places=6)
        self.assertTrue(all(not value.requires_grad for value in acc.sums.values()))
        self.assertTrue(all(value.grad is None for value in output.values()))

    def test_pedal_events_and_activity(self):
        d=EventDiagnostics();p=np.zeros((51,1),np.float32);p[10:30]=1
        on=np.zeros_like(p);off=np.zeros_like(p);on[10]=1;off[30]=1
        d.add_pedals({'pedal':p,'pedal_onset':on,'pedal_offset':off},p,1.,320,[{'start':.2,'end':.6}])
        result=d.results()['pedal_metrics']
        self.assertEqual(result['activity']['f1'],1.)
        self.assertEqual(result['down']['f1'],1.)
        self.assertEqual(result['up']['f1'],1.)


class CheckpointTest(unittest.TestCase):
    setUp=Fixture.setUp
    tearDown=Fixture.tearDown
    options=Fixture.options
    setUpClass=classmethod(lambda cls:torch.set_num_threads(2))

    def metric_sequence(self, values):
        sequence=iter(values)
        def score(model,*a,**kw):
            avg,note=next(sequence);threshold=model.learned_thresholds()
            return {'loss':.1,'frame_bce':.1,'f1':.2,'note_f1':note,'note_f_avg':.2,'avgf_loss':avg,
                    'onset_f1':.2,'precision':.2,'recall':.2,'threshold':threshold.frame,'thresholds':threshold.to_dict()}
        return score

    def test_primary_secondary_ties_history_and_resume(self):
        output=self.root/'independent.pt'
        with patch('piano_ml.training.score',side_effect=self.metric_sequence([(.3,.5),(.2,.4),(.25,.7),(.26,.7000001)])),redirect_stdout(io.StringIO()):
            train(self.options(output,epochs=4,fixed_thresholds=[.5,.5,.5]))
        primary=torch.load(output,weights_only=True)
        secondary=torch.load(self.root/'independent.best-note.pt',weights_only=True)
        latest=torch.load(self.root/'independent.last.pt',weights_only=True)
        self.assertEqual((primary['epoch'],secondary['epoch'],latest['epoch']),(2,3,4))
        self.assertEqual(secondary['checkpoint_role'],'best_note_f1')
        self.assertEqual(latest['note_tracking']['best_note_epoch'],3)
        old_scheduler=latest['scheduler']
        with patch('piano_ml.training.score',side_effect=self.metric_sequence([(.27,.6)])),redirect_stdout(io.StringIO()):
            train(self.options(output,epochs=1,resume=str(self.root/'independent.last.pt')))
        resumed=torch.load(self.root/'independent.last.pt',weights_only=True)
        self.assertEqual(resumed['note_tracking'],latest['note_tracking'])
        self.assertEqual(resumed['scheduler']['last_epoch'],old_scheduler['last_epoch']+1)

    def test_legacy_resume_initializes_from_available_weights_not_historical_log(self):
        output=self.root/'legacy.pt'
        with patch('piano_ml.training.score',side_effect=self.metric_sequence([(.3,.8),(.2,.4)])),redirect_stdout(io.StringIO()):
            train(self.options(output,epochs=2,fixed_thresholds=[.5,.5,.5]))
        latest=self.root/'legacy.last.pt';saved=torch.load(latest,weights_only=True);saved.pop('note_tracking')
        torch.save(saved,latest);(self.root/'legacy.best-note.pt').unlink()
        with patch('piano_ml.training.score',side_effect=self.metric_sequence([(.21,.3)])),redirect_stdout(io.StringIO()):
            train(self.options(output,epochs=1,resume=str(latest)))
        secondary=torch.load(self.root/'legacy.best-note.pt',weights_only=True)
        self.assertEqual(secondary['epoch'],2)
        self.assertEqual(secondary['note_tracking']['best_note_f1'],.4)


class DashboardHTTPTest(unittest.TestCase):
    setUp=WebFixture.setUp
    tearDown=WebFixture.tearDown
    request=WebFixture.request
    setUpClass=classmethod(lambda cls:torch.set_num_threads(2))

    def test_page_etag_refresh_and_no_weights_loaded(self):
        path=self.project/'checkpoints/piano-v13.6.history.jsonl'
        path.write_text(json.dumps(record())+'\n')
        with patch('torch.load',side_effect=AssertionError('refresh must not load checkpoints')):
            status,headers,content=self.request('/api/dash/training',raw=True)
            self.assertEqual(len(json.loads(content)['runs']),1)
            with self.assertRaises(HTTPError) as caught:
                self.request('/api/dash/training',headers={'If-None-Match':headers['ETag']})
            self.assertEqual(caught.exception.code,304)
            started=time.monotonic()
            with path.open('a') as stream:stream.write(json.dumps(record(2))+'\n')
            result=self.request('/api/dash/training')
            self.assertEqual(result['runs'][0]['rows'][-1]['epoch'],2)
            self.assertLess(time.monotonic()-started,10)


class ComparisonTest(unittest.TestCase):
    setUp=Fixture.setUp
    tearDown=Fixture.tearDown
    setUpClass=classmethod(lambda cls:torch.set_num_threads(2))

    def make_validation_pair(self):
        p=self.root/'maestro-v3.0.0.csv'
        with p.open(newline='',encoding='utf-8') as stream:reader=csv.DictReader(stream);fields=reader.fieldnames;rows=list(reader)
        validation=next(r for r in rows if r['split']=='validation').copy()
        for key in ('audio_filename','midi_filename'):
            source=self.root/validation[key];destination=source.with_stem(source.stem+'2');shutil.copyfile(source,destination);validation[key]=destination.name
        rows.append(validation)
        with p.open('w',newline='',encoding='utf-8') as stream:writer=csv.DictWriter(stream,fields);writer.writeheader();writer.writerows(rows)

    @staticmethod
    def predict(*a,**kw):
        p={h:np.full((50,1 if h.startswith('pedal') else 88),.001,np.float32) for h in ('frame','onset','offset','velocity','pedal','pedal_onset','pedal_offset')}
        p['frame'][5:40,39]=.99;p['onset'][5,39]=.99;p['offset'][40,39]=.99
        p['pedal'][6:40]=.99;p['pedal_onset'][6]=.99;p['pedal_offset'][40]=.99
        return 1.,p

    def test_two_folds_cache_reuse_and_metadata(self):
        self.make_validation_pair()
        m=SingleSTFTPlainCNNFourGRUSustainPianoNet(feature_width=16,hidden_size=8,head_width=16,gru_layers=1)
        source=self.root/'piano-v13.6.pt';torch.save({'model':m.state_dict(),'model_config':m.config},source)
        args=Namespace(data=str(self.root),checkpoints=[str(source)],output_dir=str(self.root/'comparison'),device='cpu',max_files=None,smoke_seconds=None)
        with patch('piano_ml.comparison.predict_probabilities',side_effect=self.predict) as forward,redirect_stdout(io.StringIO()):
            first=compare(args);self.assertEqual(forward.call_count,2)
            second=compare(args);self.assertEqual(forward.call_count,2)
        run=first['runs'][0];self.assertEqual(run['status'],'complete',run.get('reason'))
        self.assertEqual(second['runs'][0]['cache_hits'],2)
        for fold in run['folds']:
            self.assertFalse(set(fold['tuning_files'])&set(fold['scoring_files']))
        self.assertEqual(run['calibrated']['counts']['note'][0],2)
        self.assertEqual(run['calibrated']['note_f1'],run['baseline']['note_f1'])
        self.assertEqual(first['inference_config']['overlap_blend'],'weighted')
        self.assertNotEqual(Path(run['snapshot']),source)
        next((self.root/'comparison/cache').glob('*.npz')).write_bytes(b'corrupted cache')
        with patch('piano_ml.comparison.predict_probabilities',side_effect=self.predict) as forward,redirect_stdout(io.StringIO()):
            recovered=compare(args)
        self.assertEqual(forward.call_count,1)
        self.assertEqual(recovered['runs'][0]['cache_hits'],1)

    def test_dataset_manifest_detects_content_change(self):
        snapshot=dataset_snapshot(self.root);p=self.root/'manifest.json';p.write_text(json.dumps(snapshot))
        self.assertTrue(verify_dataset_manifest(p,self.root))
        with (self.root/'bass.wav').open('ab') as stream:stream.write(b'xx')
        with self.assertRaisesRegex(ValueError,'Frozen dataset differs'):verify_dataset_manifest(p,self.root)

    def test_preparation_writes_commands_without_training(self):
        model=SingleSTFTPlainCNNFourGRUSustainPianoNet(feature_width=16,hidden_size=8,head_width=16,gru_layers=1)
        report={'mode':'full_recordings','runs':[{'name':'piano-v13.6','status':'complete',
                 'model_config':model.config,'training_config':{'model_version':'13.6'},
                 'calibrated':{'note_f1':.6,'onset_f1':.7},'inference_seconds':1.}]}
        path=self.root/'full.json';path.write_text(json.dumps(report))
        with patch('piano_ml.training.train',side_effect=AssertionError('preparation must not start training')),redirect_stdout(io.StringIO()):
            plan=prepare(Namespace(comparison=str(path),data=str(self.root),output_dir=str(self.root/'prepared')))
        self.assertEqual(len(plan['runs']),6)
        for run in plan['runs']:
            self.assertIn('--dataset-manifest',run['argv'])
            self.assertIn('--architecture',run['argv'])
            self.assertFalse(Path(run['output']).exists())

    def test_all_checkpoints_are_snapshotted_before_inference(self):
        self.make_validation_pair()
        model=SingleSTFTPlainCNNFourGRUSustainPianoNet(feature_width=16,hidden_size=8,head_width=16,gru_layers=1)
        paths=[self.root/f'v13.6-{i}.pt' for i in range(2)]
        for path in paths:torch.save({'model':model.state_dict(),'model_config':model.config},path)
        output=self.root/'snapshot-order'
        def forward(*args,**kwargs):
            self.assertEqual(len(list((output/'snapshots').glob('*.pt'))),2)
            return self.predict(*args,**kwargs)
        args=Namespace(data=str(self.root),checkpoints=list(map(str,paths)),output_dir=str(output),device='cpu',max_files=None,smoke_seconds=None)
        with patch('piano_ml.comparison.predict_probabilities',side_effect=forward),redirect_stdout(io.StringIO()):
            report=compare(args)
        self.assertTrue(all(run['status']=='complete' for run in report['runs']))

    def test_candidate_bounds_and_smoke_experiment_guard(self):
        from piano_ml.thresholds import Thresholds
        self.assertLessEqual(len(candidates(Thresholds(.64,.51,.78))),64)
        for c in candidates(Thresholds(.051,.949,.5),True):
            self.assertTrue(all(.05<v<.95 for v in c.summary().values()))
        report=self.root/'smoke.json';report.write_text(json.dumps({'mode':'smoke'}))
        with self.assertRaisesRegex(ValueError,'not a smoke'):
            prepare(Namespace(comparison=str(report),data=str(self.root),output_dir=str(self.root/'experiments')))

    def test_assessment_gate(self):
        def run(seed,weight,score):return {'status':'complete','checkpoint_role':'best_note_f1','model_config':{'architecture':'same'},'training_config':{'seed':seed,'positive_weight':weight,'dataset_manifest_sha256':'same'},'calibrated':{'note_f1':score}}
        report=self.root/'assessment.json'
        report.write_text(json.dumps({'mode':'full_recordings','runs':[run(42,5,.6),run(42,2,.62)]}))
        with redirect_stdout(io.StringIO()):result=assess(Namespace(reports=[str(report)]))
        self.assertEqual(result['decision'],'repeat_both_settings_with_seeds_43_and_44')
        report.write_text(json.dumps({'mode':'full_recordings','runs':[run(s,w,.6 if w==5 else .62) for s in (42,43,44) for w in (5,2)]}))
        with redirect_stdout(io.StringIO()):result=assess(Namespace(reports=[str(report)]))
        self.assertEqual(result['decision'],'promote_positive_weight_2')


# Fixtures are reused above, not additional test classes in this module.
del Fixture, WebFixture
