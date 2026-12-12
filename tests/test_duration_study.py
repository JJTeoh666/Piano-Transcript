"""Verified-cache duration studies, matching diagnostics and pooled uncertainty."""

import copy
import csv
import io
import json
import tempfile
import unittest
import wave
from argparse import Namespace
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from piano_ml.comparison import fingerprint, pooled_results
from piano_ml.diagnostics import note_pair_diagnostics, note_breakdowns
from piano_ml.duration_study import (checkpoint_identity, verified_items, choice, evaluate_choice,
                                     score_candidates, tune_release, paired_bootstrap, run_study, _save_calibrated)
from piano_ml.midi import Note
from piano_ml.policies import default_event_policy
from piano_ml.model import V14_ARCHITECTURE
from piano_ml.thresholds import Thresholds


class DurationStudyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.root = Path(self.temporary.name)
        self.data = self.root / 'data'; self.data.mkdir()
        self.report_dir = self.root / 'benchmarks'; self.report_dir.mkdir()
        self.cache_dir = self.report_dir / 'cache'; self.cache_dir.mkdir()
        self.notes = [Note(60, .2, .8, 30)]
        self.config = {'architecture': V14_ARCHITECTURE, 'feature_width': 512, 'hidden_size': 224,
                       'head_width': 288, 'short_fft': 2048, 'long_fft': 8192, 'hop_length': 320,
                       'release_frames': 3, 'gru_layers': 2}
        self.checkpoint = self.root / 'piano-v14.pt'
        self.payload = {'model': {'recognizer.weight': torch.arange(4.).reshape(2, 2),
                                 'threshold_module.raw': torch.zeros(3),
                                 'threshold_module.prior': torch.full((3,), .5)},
                        'model_config': self.config, 'thresholds': dict(frame=.5, onset=.5, offset=.5),
                        'checkpoint_role': 'primary', 'epoch': 95, 'min_note_seconds': .04,
                        'optimizer': {'unused': torch.ones(5)}}
        torch.save(self.payload, self.checkpoint)
        self.best_note = self.root / 'piano-v14.best-note.pt'
        other = copy.deepcopy(self.payload); other['checkpoint_role'] = 'best_note_f1'
        other['model']['threshold_module.raw'] = torch.ones(3)
        torch.save(other, self.best_note)
        snapshot = self.report_dir / 'snapshot.pt'
        torch.save({k:v for k,v in self.payload.items() if k != 'optimizer'}, snapshot)
        inference = dict(chunk_seconds=4., context_seconds=1., overlap_seconds=2.,
                         overlap_blend='weighted', quiet_normalization=False)
        self.policy = default_event_policy(V14_ARCHITECTURE)
        rows, hashes = [], {}
        self.manifests = []
        self.source_hash = fingerprint(self.checkpoint)
        self.probabilities = {head: np.zeros((50, 1 if head.startswith('pedal') else 88), np.float32)
                              for head in ('frame', 'onset', 'offset', 'velocity', 'pedal', 'pedal_onset', 'pedal_offset')}
        self.probabilities['frame'][10:40, 39] = .8
        self.probabilities['frame'][20:23, 39] = .4
        self.probabilities['onset'][10, 39] = .95
        self.probabilities['velocity'][10, 39] = .5
        for index in range(2):
            audio, midi = f'validation-{index}.wav', f'validation-{index}.midi'
            with wave.open(str(self.data/audio),'wb') as wav:
                wav.setnchannels(1);wav.setsampwidth(2);wav.setframerate(16000)
                wav.writeframes(np.full(16000,index,dtype='<i2').tobytes())
            (self.data / midi).write_bytes(b'midi-' + bytes([index]))
            rows.append(dict(split='validation', audio_filename=audio, midi_filename=midi, duration='1.0'))
            for name in (audio,midi): hashes[name] = fingerprint(self.data/name)
            fp = dict(checkpoint=self.source_hash, audio=hashes[audio], midi=hashes[midi],
                      audio_filename=audio, midi_filename=midi, context_seconds=1., overlap_blend='weighted',
                      quiet_normalization=False, smoke_seconds=None, hop_length=320,
                      event_policy=self.policy, torch='historical', device='cuda',
                      inference_code='old-inference-revision', decoder_code='old-decoder-revision',
                      data_code='old-data-revision', midi_code='old-midi-revision')
            import hashlib
            key = hashlib.sha256(json.dumps(fp, sort_keys=True).encode()).hexdigest()
            cache = self.cache_dir / (key+'.npz')
            np.savez_compressed(cache, **self.probabilities)
            record = dict(audio=audio, midi=midi, duration=1., reference=[asdict(n) for n in self.notes],
                          pedals=[], clipped=False, inference_seconds=1., frame_error=1., frame_elements=4400)
            manifest = self.cache_dir / (key+'.json')
            manifest.write_text(json.dumps(dict(fingerprint=fp, cache_sha256=fingerprint(cache), record=record)),encoding='utf-8')
            self.manifests.append(manifest)
        with (self.data/'maestro-v3.0.0.csv').open('w',newline='',encoding='utf-8') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        run=dict(name='piano-v14',source=str(self.checkpoint),source_sha256=self.source_hash,
                 snapshot=str(snapshot),status='complete',model_config=self.config,event_policy=self.policy,
                 training_config={'model_version':'14','seed':42},checkpoint_role='primary',
                 baseline={'note_f1':.3},inference_seconds=2.)
        self.report=dict(mode='full_recordings',completed_at='2026-11-11T00:00:00Z',runs=[run],
                         inference_config=inference,validation_files=[r['audio_filename'] for r in rows],
                         validation_fingerprints=hashes)
        self.report_path=self.report_dir/'comparison.json'
        self.report_path.write_text(json.dumps(self.report),encoding='utf-8')
        self.read_midi=patch('piano_ml.duration_study.read_performance',return_value=(self.notes,[]))
        self.read_midi.start()

    def tearDown(self):
        self.read_midi.stop()
        self.temporary.cleanup()

    def args(self, **changes):
        return Namespace(comparison=str(self.report_path),data=str(self.data),run='piano-v14',
                         output_dir=str(self.root/'study'),max_files=2,smoke_seconds=.96,
                         calibrate_output=None,**changes)

    def test_recognizer_identity_excludes_thresholds_and_optimizer_but_includes_weights(self):
        first=checkpoint_identity(self.checkpoint)
        second=checkpoint_identity(self.best_note)
        self.assertEqual(first['recognizer_state_sha256'],second['recognizer_state_sha256'])
        changed=copy.deepcopy(self.payload);changed['model']['recognizer.weight'][0,0]+=1
        torch.save(changed,self.best_note)
        self.assertNotEqual(first['recognizer_state_sha256'],checkpoint_identity(self.best_note)['recognizer_state_sha256'])

    def test_verified_old_probabilities_preserve_provenance_without_current_code_hash_match(self):
        with patch('piano_ml.model.build_model',side_effect=AssertionError('no model')):
            report,run,items,pair,hashes=verified_items(self.report_path,self.data,'piano-v14')
        self.assertEqual(len(items),2)
        self.assertTrue(pair['identical_recognizer'])
        self.assertTrue(pair['probabilities_reused_for_identical_weights'])
        self.assertEqual(items[0]['probability_provenance']['decoder_code'],'old-decoder-revision')
        self.assertEqual(items[0]['reference'][0]['velocity'],30)
        self.assertEqual(hashes,self.report['validation_fingerprints'])

    def test_v2_target_only_policy_and_selected_best_note_find_primary_sibling(self):
        import hashlib
        selected_hash=fingerprint(self.best_note)
        self.report['runs'][0].update(source=str(self.best_note),source_sha256=selected_hash,
                                      checkpoint_role='best_note_f1')
        self.report_path.write_text(json.dumps(self.report),encoding='utf-8')
        for old in self.manifests:
            info=json.loads(old.read_text(encoding='utf-8'))
            info['fingerprint'].update(checkpoint=selected_hash,cache_format=2,
                                        probability_code={'predict':'recorded-forward-revision'})
            info['fingerprint']['event_policy'].pop('decoder_profile')
            key=hashlib.sha256(json.dumps(info['fingerprint'],sort_keys=True).encode()).hexdigest()
            new=self.cache_dir/(key+'.json')
            new.write_text(json.dumps(info),encoding='utf-8')
            new.with_suffix('.npz').write_bytes(old.with_suffix('.npz').read_bytes())
            old.unlink();old.with_suffix('.npz').unlink()
        _,_,items,pair,_=verified_items(self.report_path,self.data,'piano-v14')
        self.assertEqual(pair['selected']['path'],str(self.best_note))
        self.assertEqual(pair['primary']['path'],str(self.checkpoint))
        self.assertEqual(pair['best_note']['path'],str(self.best_note))
        self.assertTrue(pair['identical_recognizer'])
        self.assertEqual(items[0]['probability_provenance']['cache_format'],2)

    def test_corrupt_arrays_changed_inputs_references_and_checkpoint_are_rejected(self):
        manifest=self.manifests[0]
        saved=manifest.read_text(encoding='utf-8'); info=json.loads(saved)
        cache=manifest.with_suffix('.npz'); original=cache.read_bytes();cache.write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError,'integrity'):
            verified_items(self.report_path,self.data,'piano-v14')
        cache.write_bytes(original)
        info['record']['reference'][0]['end']=.4
        manifest.write_text(json.dumps(info),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'reference events'):
            verified_items(self.report_path,self.data,'piano-v14')
        manifest.write_text(saved,encoding='utf-8')
        original_audio=(self.data/'validation-0.wav').read_bytes()
        (self.data/'validation-0.wav').write_bytes(b'new')
        with self.assertRaisesRegex(ValueError,'Frozen validation file'):
            verified_items(self.report_path,self.data,'piano-v14')
        (self.data/'validation-0.wav').write_bytes(original_audio)
        self.checkpoint.write_bytes(b'new checkpoint')
        with self.assertRaisesRegex(ValueError,'source checkpoint'):
            verified_items(self.report_path,self.data,'piano-v14')

    def test_release_search_has_no_fold_leakage_and_cache_agrees_with_direct_diagnostics(self):
        _,_,items,_,_=verified_items(self.report_path,self.data,'piano-v14')
        config=dict(minimum=.04,release_frames=3,decoder_profile='triangular_peaks_v1',hop_length=320)
        baseline=choice(Thresholds(.5,.5,.5))
        release=choice(Thresholds(.5,.5,.5),dict(release_threshold=.3,release_ms=100))
        old,records,notes=evaluate_choice(items,baseline,config)
        new,new_records,new_notes=evaluate_choice(items,release,config)
        self.assertGreater(new['note_f1'],old['note_f1'])
        self.assertEqual(new_records[0]['termination_counts'],{'frame_gap':1})
        self.assertEqual(new_notes[0]['reference_velocity'],30)
        self.assertAlmostEqual(new_notes[0]['predicted_end'],.8)
        with patch('piano_ml.duration_study.candidates',side_effect=lambda base,refine=False:[base]):
            old_choice,new_choice,counts=tune_release(items,Thresholds(.5,.5,.5),config)
        self.assertEqual(old_choice['release_settings'],{})
        self.assertLessEqual(new_choice['release_settings']['release_threshold'],.5)
        self.assertEqual(counts['legacy_candidates'],2)

    def test_pair_diagnostics_separate_wrong_ending_censoring_and_reference_groups(self):
        refs=[dict(pitch=30,start=.1,end=.8,velocity=25),dict(pitch=60,start=.5,end=1.5,velocity=80),
              dict(pitch=70,start=.7,end=2.,velocity=30)]
        pred=[dict(pitch=30,start=.11,end=.3,end_reason='frame_gap'),
              dict(pitch=60,start=.51,end=1.5,end_reason='offset_peak'),
              dict(pitch=70,start=.71,end=1.9,end_reason='recording_end'),
              dict(pitch=80,start=.9,end=1.1,end_reason='offset_peak')]
        rows=note_pair_diagnostics(refs,pred,2.)
        self.assertEqual(rows[0]['match_status'],'matched_onset_wrong_offset')
        self.assertEqual(rows[0]['end_reason'],'frame_gap')
        censored=next(r for r in rows if r['pitch']==70)
        self.assertIsNone(censored['offset_error_ms'])
        self.assertTrue(censored['offset_censored'])
        groups=note_breakdowns(rows)
        self.assertEqual(groups['quiet_velocity_le_40']['reference_notes'],2)
        self.assertEqual(groups['long_notes']['reference_notes'],2)
        self.assertEqual(groups['bass']['onset_matched_notes'],1)
        self.assertEqual(groups['bass']['offset_accurate_pairs'],0)
        self.assertEqual(len(note_pair_diagnostics([],[],1.)),0)

    def test_bootstrap_uses_pooled_counts_and_paired_recording_ids(self):
        baseline=[dict(audio='a',counts={'note':[1,0,0]}),dict(audio='b',counts={'note':[0,0,99]})]
        candidate=[dict(audio='a',counts={'note':[1,0,0]}),dict(audio='b',counts={'note':[10,0,89]})]
        a=paired_bootstrap(baseline,candidate,1000,42)
        self.assertEqual(a,paired_bootstrap(baseline,candidate,1000,42))
        self.assertEqual(a['method'],'paired_recording_bootstrap_pooled_counts')
        self.assertGreater(a['note_f1_difference_mean'],0)
        with self.assertRaises(ValueError): paired_bootstrap(baseline,candidate[:1])
        with self.assertRaises(ValueError): paired_bootstrap([],[])
        with self.assertRaisesRegex(ValueError,'duplicate'):
            paired_bootstrap(baseline+[baseline[0]],candidate)

    def test_smoke_study_writes_reports_csv_and_never_constructs_model_or_overwrites_baseline(self):
        original=fingerprint(self.checkpoint)
        original_report=fingerprint(self.report_path)
        with patch('piano_ml.duration_study.candidates',side_effect=lambda base,refine=False:[base]), \
             patch('piano_ml.model.build_model',side_effect=AssertionError('no model')),redirect_stdout(io.StringIO()):
            report=run_study(self.args())
        self.assertEqual(report['mode'],'smoke')
        self.assertEqual(report['model_forward_passes'],0)
        self.assertEqual(len(report['folds']),2)
        for fold in report['folds']:
            self.assertFalse(set(fold['tuning_files']) & set(fold['scoring_files']))
        for name in ('comparison.json','study.json','per-record.csv','per-note.csv','summary.csv'):
            self.assertTrue((self.root/'study'/name).is_file())
        for row in report['runs']:
            self.assertEqual(len(row['per_recording']),2)
            self.assertEqual(row['inference_seconds'],2.)
            self.assertIn('historical',row['runtime_provenance'])
            self.assertIn('quiet_velocity_le_40',row['calibrated']['breakdowns'])
        self.assertEqual(fingerprint(self.checkpoint),original)
        self.assertEqual(fingerprint(self.report_path),original_report)
        args=self.args();args.calibrate_output=str(self.root/'tuned.pt')
        with self.assertRaisesRegex(ValueError,'smoke'):
            run_study(args)

    def test_calibrated_checkpoint_is_separate_restorable_metadata_without_recognizer_construction(self):
        from piano_ml.learned_thresholds import PitchFiveScoreThresholds
        output=self.root/'tuned.pt'
        selected=choice(Thresholds(.55,.6,.7),dict(release_threshold=.35,release_ms=100))
        original=fingerprint(self.checkpoint)
        with patch('piano_ml.model.build_model',side_effect=AssertionError('no recognizer')):
            _save_calibrated(output,self.checkpoint,selected,self.report)
        saved=torch.load(output,weights_only=True)
        self.assertNotIn('optimizer',saved)
        self.assertEqual(saved['release_settings'],selected['release_settings'])
        self.assertEqual(saved['checkpoint_role'],'inference_calibrated')
        self.assertEqual(saved['checkpoint_purpose'],'inference_calibrated')
        self.assertEqual(saved['source_epoch'],95)
        for field in ('epoch','optimizer','validation','best_score','note_tracking'):
            self.assertNotIn(field,saved)
        module=PitchFiveScoreThresholds()
        module.load_state_dict({key.split('threshold_module.')[1]:value for key,value in saved['model'].items()
                                if key.startswith('threshold_module.')})
        np.testing.assert_allclose(list(module.export().summary().values()),[.55,.6,.7],atol=1e-6)
        self.assertEqual(checkpoint_identity(output)['recognizer_state_sha256'],
                         checkpoint_identity(self.checkpoint)['recognizer_state_sha256'])
        self.assertEqual(fingerprint(self.checkpoint),original)
        with self.assertRaisesRegex(ValueError,'never overwritten'):
            _save_calibrated(output,self.checkpoint,selected,self.report)


if __name__=='__main__':
    unittest.main()
