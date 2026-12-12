"""Frozen, two-run sampling recipes and strict provisional assessment gates."""

import copy
import csv
import io
import json
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from piano_ml.experiments import prepare, assess
from piano_ml.model import V14_ARCHITECTURE
from piano_ml.sampling import SAMPLING_POLICY_VERSION


class SamplingExperimentsTest(unittest.TestCase):
    def setUp(self):
        temporary = Path('diagnostics/temp-sampling-experiments')
        temporary.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=temporary)
        self.root = Path(self.temp.name).resolve()
        with (self.root / 'maestro-v3.0.0.csv').open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=['split', 'audio_filename', 'midi_filename', 'duration'])
            writer.writeheader()
            for name, split in [('train', 'train'), ('a', 'validation'), ('b', 'validation'), ('test', 'test')]:
                (self.root / (name + '.wav')).write_bytes(b'audio' + name.encode())
                (self.root / (name + '.midi')).write_bytes(b'midi' + name.encode())
                writer.writerow(dict(split=split, audio_filename=name+'.wav', midi_filename=name+'.midi', duration=2))
        self.config = dict(architecture=V14_ARCHITECTURE, feature_width=512, hidden_size=224,
                           head_width=288, gru_layers=2, residual_blocks=1, dropout=.2,
                           short_fft=2048, long_fft=8192, short_mels=512, long_mels=512,
                           hop_length=320, rnn_backend='auto', release_frames=3,
                           note_duration='sustain_extended')
        self.report = dict(mode='full_recordings', completed_at='2026-11-11T01:00:00Z',
            validation_files=['a.wav', 'b.wav'], validation_fingerprints={'a.wav':'a','b.wav':'b'},
            inference_config=dict(context_seconds=1., overlap_seconds=2., overlap_blend='weighted',
                                  quiet_normalization=False),
            calibration_protocol=dict(id='alternating_validation_v1'), runs=[])

    def tearDown(self):
        self.temp.cleanup()

    def write_report(self, value, name='comparison.json'):
        path = self.root / name
        path.write_text(json.dumps(value), encoding='utf-8')
        return path

    def preparation_args(self, **changes):
        baseline = dict(name='piano-v14', status='complete', model_config=self.config,
                        source_sha256='frozen-reference', calibrated=dict(note_f1=.64,onset_f1=.85),
                        inference_seconds=1.)
        report = {**self.report, 'runs':[baseline]}
        path = self.write_report(report)
        return Namespace(experiment='window-sampling', comparison=str(path), data=str(self.root),
                         output_dir=str(self.root/'prepared'), batch_size=12, accumulation_steps=1,
                         run=None, **changes)

    def run_result(self, policy, note_tp=600, onset_tp=800, mae=100., p90=300.):
        config = dict(seed=42, sampling_seed=42, sampling_policy_version=SAMPLING_POLICY_VERSION,
            window_sampling=policy, dataset_manifest_sha256='same-manifest', positive_weight=5.,
            event_weight=10., offset_loss_weight=1., release_loss_weight=.25,
            fixed_thresholds=[.5,.5,.5], reference_thresholds=[.5,.5,.5], freeze_thresholds=True,
            seconds=4., windows_per_file=32, batch_size=12, accumulation_steps=1,
            augment=True, training_profile='v13.8.1', initial_lr=.0003, lr_patience=15,
            selection_metric='avgf_loss', early_stopping=False, run_start_epoch=0,
            edge_loss_weight=1., middle_loss_weight=1., bass_sampling=0., treble_sampling=0., middle_sampling=0.,
            augmentation_policy=dict(algorithm='clip_gain_db_v1',gain_db=[-12.,6.],peak_ceiling=.98))
        records = [dict(audio=name, counts=dict(note=[note_tp,1000-note_tp,1000-note_tp],
                                                onset=[onset_tp,1000-onset_tp,1000-onset_tp]))
                   for name in self.report['validation_files']]
        counts = {head:[sum(row['counts'][head][j] for row in records) for j in range(3)]
                  for head in ('note','onset')}
        metrics = dict(note_f1=note_tp/1000, onset_f1=onset_tp/1000, counts=counts,
                       timing=dict(offset=dict(mae_ms=mae,p90_absolute_ms=p90)))
        return dict(name='piano-v14-'+policy+'-seed42.best-note',status='complete',
                    checkpoint_role='best_note_f1',model_config=copy.deepcopy(self.config),
                    training_config=config, training_completed_epochs=100,
                    baseline=dict(note_f1=note_tp/1000-.02,onset_f1=onset_tp/1000),
                    calibrated=metrics,per_recording=records,
                    folds=[dict(tuning_files=['a.wav'],scoring_files=['b.wav']),
                           dict(tuning_files=['b.wav'],scoring_files=['a.wav'])])

    def assessment(self, baseline=None, candidate=None):
        report = {**self.report, 'runs':[baseline or self.run_result('uniform'),
                   candidate or self.run_result('stratified-jitter',620,800,90,280)]}
        path = self.write_report(report)
        with redirect_stdout(io.StringIO()):
            return assess(Namespace(experiment='window-sampling', reports=[str(path)]))

    def test_preparation_creates_exactly_two_fresh_runs_and_explicit_shared_controls(self):
        args = self.preparation_args()
        with patch('piano_ml.training.train',side_effect=AssertionError('must not train')),redirect_stdout(io.StringIO()):
            plan = prepare(args)
        self.assertEqual(plan['budget'],dict(runs=2,epochs_per_run=100,seeds=[42],automatic_followup_runs=False))
        self.assertEqual([r['window_sampling'] for r in plan['runs']],['uniform','stratified-jitter'])
        for run in plan['runs']:
            argv=run['argv']
            for key, value in [('--epochs','100'),('--seed','42'),('--batch-size','12'),
                               ('--accumulation-steps','1'),('--positive-weight','5'),
                               ('--training-profile','v13.8.1'),('--architecture',V14_ARCHITECTURE)]:
                self.assertEqual(argv[argv.index(key)+1],value)
            self.assertEqual(argv[argv.index('--gain-db')+1:argv.index('--gain-db')+3],['-12','6'])
            self.assertNotIn('--resume',argv);self.assertNotIn('--init-from',argv)
            self.assertFalse(Path(run['output']).exists())
        self.assertTrue(Path(plan['baseline_reference']).is_file())
        self.assertTrue(Path(plan['dataset_manifest']).is_file())
        with redirect_stdout(io.StringIO()):self.assertEqual(prepare(args),plan)

    def test_preparation_supports_paired_fallback_and_protects_frozen_manifest(self):
        args = self.preparation_args();args.batch_size=6;args.accumulation_steps=2
        with redirect_stdout(io.StringIO()):plan=prepare(args)
        self.assertEqual(plan['runs'][0]['argv'][plan['runs'][0]['argv'].index('--batch-size')+1],'6')
        (self.root/'train.wav').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'Frozen dataset differs'):
            prepare(args)

    def test_preparation_rejects_wrong_architecture_status_and_batch(self):
        args = self.preparation_args();args.batch_size=8
        with self.assertRaisesRegex(ValueError,'shared batch'):prepare(args)
        args.batch_size=12
        report = json.loads(Path(args.comparison).read_text())
        report['runs'][0]['model_config']['architecture']='other'
        self.write_report(report)
        with self.assertRaisesRegex(ValueError,'requires V14'):prepare(args)
        report['mode']='smoke';self.write_report(report)
        with self.assertRaisesRegex(ValueError,'not a smoke'):prepare(args)

    def test_promising_result_has_all_gates_bootstrap_and_no_automatic_followup(self):
        result=self.assessment()
        self.assertEqual(result['decision'],'provisional_stratified_jitter')
        self.assertTrue(all(result['gates'].values()))
        self.assertAlmostEqual(result['held_out_note_f1_difference'],.02)
        self.assertTrue(result['provisional']);self.assertFalse(result['automatic_followup_runs'])
        self.assertIsInstance(result['paired_bootstrap'],dict)
        self.assertAlmostEqual(result['stored_threshold_note_f1_difference'],.02)

    def test_any_failed_gate_retains_uniform(self):
        cases = [self.run_result('stratified-jitter',609,800,90,280),
                 self.run_result('stratified-jitter',620,794,90,280),
                 self.run_result('stratified-jitter',620,800,101,280),
                 self.run_result('stratified-jitter',620,800,90,301)]
        for candidate in cases:
            with self.subTest(candidate=candidate['calibrated']):
                result=self.assessment(candidate=candidate)
                self.assertEqual(result['decision'],'retain_uniform')

    def test_missing_or_conflicting_controls_and_incomplete_training_are_rejected(self):
        for key,value in [('positive_weight',2),('training_profile','legacy'),('initial_lr',.001),
                          ('run_start_epoch',10),('sampling_policy_version','other')]:
            candidate=self.run_result('stratified-jitter',620,800,90,280)
            candidate['training_config'][key]=value
            with self.subTest(key=key),self.assertRaisesRegex(ValueError,'missing or different'):
                self.assessment(candidate=candidate)
        candidate=self.run_result('stratified-jitter',620,800,90,280)
        candidate['training_completed_epochs']=99
        with self.assertRaisesRegex(ValueError,'exactly 100'):self.assessment(candidate=candidate)
        candidate=self.run_result('stratified-jitter',620,800,90,280)
        candidate['training_config']['dataset_manifest_sha256']='different'
        with self.assertRaisesRegex(ValueError,'differ beyond'):self.assessment(candidate=candidate)
        candidate=self.run_result('stratified-jitter',620,800,90,280)
        candidate['checkpoint_role']='primary'
        with self.assertRaisesRegex(ValueError,'best-note'):self.assessment(candidate=candidate)

    def test_missing_metrics_and_unpaired_or_inconsistent_record_counts_are_rejected(self):
        candidate=self.run_result('stratified-jitter',620,800,90,280)
        del candidate['calibrated']['timing']['offset']['mae_ms']
        with self.assertRaisesRegex(ValueError,'recorded finite'):self.assessment(candidate=candidate)
        candidate=self.run_result('stratified-jitter',620,800,90,280)
        candidate['per_recording'].pop()
        with self.assertRaisesRegex(ValueError,'per-recording'):self.assessment(candidate=candidate)
        candidate=self.run_result('stratified-jitter',620,800,90,280)
        candidate['per_recording'][0]['counts']['note'][0]+=1
        with self.assertRaisesRegex(ValueError,'Pooled note_f1'):self.assessment(candidate=candidate)
        candidate=self.run_result('stratified-jitter',620,800,90,280)
        candidate['per_recording'][0]['audio']='wrong.wav'
        with self.assertRaisesRegex(ValueError,'frozen validation'):self.assessment(candidate=candidate)

    def test_assessment_ignores_study_legacy_rows_and_rejects_fold_leakage(self):
        base=self.run_result('uniform')
        candidate=self.run_result('stratified-jitter',620,800,90,280)
        base['decoder_study_variant']=candidate['decoder_study_variant']='release-hysteresis'
        legacy=copy.deepcopy(base);legacy['decoder_study_variant']='baseline'
        report={**self.report,'runs':[legacy,base,candidate]}
        path=self.write_report(report)
        with redirect_stdout(io.StringIO()):
            result=assess(Namespace(experiment='window-sampling',reports=[str(path)]))
        self.assertEqual(result['decision'],'provisional_stratified_jitter')
        candidate['folds'][0]['scoring_files']=['a.wav']
        with self.assertRaisesRegex(ValueError,'held-out validation folds'):
            self.assessment(baseline=base,candidate=candidate)


if __name__ == '__main__':unittest.main()
