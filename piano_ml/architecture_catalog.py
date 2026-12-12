"""Lightweight architecture discovery. PyTorch is imported only in the inspector child."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

ARCHITECTURES = {
    '12.2': 'onsets-dual-stft-separate-fan-sustain',
    '12.3': 'onsets-dual-stft-separate-fan-sustain-large',
    '12.4': 'onsets-dual-stft-pregru-residual-fan-sustain',
    '12.5': 'onsets-dual-stft-linear-pregru-residual-fan-sustain',
    '12.6': 'onsets-dual-stft-linear-heads-fan-sustain',
    '12.7': 'onsets-dual-stft-linear-heads-sustain',
    '12.8': 'onsets-dual-stft-linear-heads-sustain-10ms',
    '12.9': 'onsets-long-stft-linear-heads-sustain',
    '12.10': 'onsets-dual-stft-separate-cnn-sustain',
    '13': 'onsets-dual-stft-dual-gru-sustain',
    '13.1': 'onsets-dual-stft-triple-gru-sustain',
    '13.2': 'onsets-single-stft-triple-gru-sustain',
    '13.3': 'onsets-dual-stft-triple-gru-no-bypass-sustain',
    '13.4': 'onsets-dual-stft-four-gru-no-bypass-sustain',
    '13.5': 'onsets-single-stft-four-gru-no-bypass-sustain',
    '13.6': 'onsets-single-stft-four-gru-plain-cnn-sustain',
    '13.8': 'onsets-single-logmel-four-residual-four-gru-sustain',
    '13.8.1': 'onsets-single-logmel-four-residual-four-gru-sustain',
    '13.7': 'onsets-single-stft-four-residual-four-gru-sustain',
    '14': 'onsets-dual-logmel-four-residual-four-gru-sustain',
    '14.1': 'onsets-single-logmel-projected-four-residual-four-gru-sustain',
    '14.2': 'onsets-dual-logmel-coordinated-four-gru-sustain',
    '14.3': 'onsets-dual-logmel-narrow-orthogonal-coordinated-four-gru-sustain',
    '14.4': 'onsets-dual-logmel-orthogonal-coordinated-four-gru-sustain',
    '14.5': 'onsets-dual-logmel-identity-orthogonal-coordinated-four-gru-sustain',
    '14.6': 'onsets-dual-logmel-normalized-skip-orthogonal-coordinated-four-gru-sustain',
    '15': 'onsets-dual-logfreq-2d-cnn-coordinated-four-gru-sustain',
    '15.2': 'onsets-dual-logfreq-2d-cnn-coordinated-four-gru-linear-sustain',
    '15.3': 'onsets-dual-logfreq-norm-2d-cnn-velocity-coordinated-four-gru-sustain',
    '16': 'onsets-dual-logfreq-freq-attention-key-query-coordinated-four-gru-sustain',
    '16.1': 'onsets-dual-logfreq-freq-attention-key-query-transient-10ms-coordinated-four-gru-sustain',
}


def v15_training_defaults(version='15'):
    v153 = version in ('15.3', '16', '16.1')
    defaults = dict(model_version=version, training_profile='v13.8.1',
                    batch_size=8 if v153 else 16,
                    accumulation_steps=2 if v153 else 1,
                    fixed_thresholds=[.5, .5, .5], freeze_thresholds=True,
                    initialization={'mode': 'random'}, amp='auto',
                    augmentation_policy=dict(algorithm='clip_gain_db_v1', gain_db=[-12., 6.], peak_ceiling=.98),
                    orthogonal_regularization=dict(policy='normalized_offdiag_per_filter_v1', weight=.002,
                        layers='stage1_conv2_kernel3x3_per_task',
                        reduction='sum_offdiagonal_squared_cosines_per_filter_then_mean_layers'),
                    selection_metric='note_f_avg', lr_schedule='cosine', lr_warmup_epochs=5,
                    lr_min=1e-5, weight_decay=1e-3, weight_decay_policy='decoupled_2d_only')
    if v153:
        defaults.update(seconds=6.0, windows_per_file=20, positive_weight=2.0, event_weight=4.0)
    if version in ('16', '16.1'):
        # One shared encoder has no per-task kernels to decorrelate.
        defaults.pop('orthogonal_regularization')
    if version == '16.1':
        # 10 ms grid doubles activations: half the microbatch, same effective batch of 24.
        defaults.update(batch_size=12, accumulation_steps=2, onset_loss_weight=2.5,
                        quiet_onset_weight=1.0, velocity_loss='bce', ema_decay=.999)
    return defaults


def benchmark_entry_id(report_id, run):
    key = [report_id, run.get('name'), run.get('source_sha256'), run.get('snapshot')]
    return 'benchmark-' + hashlib.sha256(json.dumps(key).encode()).hexdigest()[:24]


def source_revision():
    digest = hashlib.sha256()
    for name in ('model.py', 'architecture_inspect.py', 'architecture_catalog.py',
                 'policies.py', 'decode.py', 'timing.py', 'training.py', 'orthogonal.py', 'ema.py'):
        digest.update(Path(__file__).with_name(name).read_bytes())
    return digest.hexdigest()


def signature(path):
    stat = Path(path).stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns]


class InspectionBusy(Exception):
    pass


class ArchitectureCatalog:
    def __init__(self, project):
        self.project = Path(project).resolve()
        self.entries = {}
        self.cache = {}
        self.lock = threading.RLock()
        self.worker = threading.Lock()
        self.inspection_count = 0

    def snapshot(self, training):
        entries = {}
        for version, architecture in ARCHITECTURES.items():
            key = 'default-v' + version
            entries[key] = dict(id=key, version=version, name='Version defaults',
                                kind='defaults', model_config={'architecture': architecture})
            if version in ('15', '15.2', '15.3', '16', '16.1'):
                entries[key]['training_config'] = v15_training_defaults(version)
                entries[key]['initialization'] = entries[key]['training_config']['initialization']
            if version in ('13.8.1', '14', '14.1', '14.2', '14.3', '14.4', '14.5', '14.6'):
                entries[key]['training_config'] = dict(model_version=version, training_profile='v13.8.1',
                    fixed_thresholds=[.5, .5, .5], freeze_thresholds=True,
                    augmentation_policy=dict(algorithm='clip_gain_db_v1', gain_db=[-12., 6.], peak_ceiling=.98))
                if version in ('14', '14.1'):
                    entries[key]['training_config'].update(batch_size=6, accumulation_steps=2)
                if version in ('14.2', '14.3', '14.4', '14.5', '14.6'):
                    entries[key]['training_config'].update(batch_size=16 if version in ('14.4', '14.5', '14.6') else 12, accumulation_steps=1, initialization={'mode': 'random'})
                    entries[key]['initialization'] = {'mode': 'random'}
                if version in ('14.3', '14.4', '14.5', '14.6'):
                    entries[key]['training_config']['orthogonal_regularization'] = dict(policy='normalized_offdiag_per_filter_v1', weight=.004 if version == '14.6' else .006 if version == '14.5' else .003 if version == '14.4' else .001, layers='first_kernel3_per_task', reduction='sum_offdiagonal_squared_cosines_per_filter_then_mean_layers')
                if version == '14.6':
                    entries[key]['training_config'].update(selection_metric='note_f_avg', lr_schedule='cosine', lr_warmup_epochs=5, lr_min=1e-5, weight_decay=1e-3, weight_decay_policy='decoupled_2d_only')
        inverse = {a: v for v, a in ARCHITECTURES.items() if v != '13.8.1'}
        for report in training.get('benchmarks', []):
            for run in report.get('runs', []):
                config = run.get('model_config') or {}
                version = (run.get('model_version') or run.get('training_config', {}).get('model_version')
                           or inverse.get(config.get('architecture')))
                if not version:
                    continue
                key = benchmark_entry_id(report['report_id'], run)
                entries[key] = dict(id=key, version=version, name=run.get('name', version),
                    kind='benchmark', report=report.get('name'), report_id=report['report_id'],
                    model_config=config, training_config=run.get('training_config', {}),
                    event_policy=run.get('event_policy'), source_sha256=run.get('source_sha256'),
                    checkpoint_role=run.get('checkpoint_role'), frozen=True,
                    initialization=run.get('training_config', {}).get('initialization') or run.get('initialization'),
                    benchmark_settings={'mode': report.get('mode'), 'inference_config': report.get('inference_config'),
                                        'calibration_folds': run.get('folds'), 'recordings': run.get('records')})
                snapshot = Path(run.get('snapshot') or '')
                if snapshot.is_file() and snapshot.resolve().is_relative_to(self.project / 'diagnostics' / 'comparisons'):
                    entries[key]['checkpoint'] = str(snapshot.resolve())
        checkpoint_root = (self.project / 'checkpoints').resolve()
        for run in training.get('runs', []):
            if run['version'] not in ARCHITECTURES:
                continue
            relative = run['name']
            candidates = [checkpoint_root / (relative + '.pt'), checkpoint_root / (relative + '.last.pt')]
            path = next((p for p in candidates if p.is_file() and p.resolve().is_relative_to(checkpoint_root)), None)
            if path is None:
                continue
            key = 'checkpoint-' + hashlib.sha256(relative.encode()).hexdigest()[:24]
            entries[key] = dict(id=key, version=run['version'], name=relative, kind='checkpoint',
                                checkpoint=str(path.resolve()), revision=signature(path), frozen=False,
                                initialization=run.get('initialization'))
        with self.lock:
            self.entries = entries
        public = [{k: v for k, v in row.items() if k not in ('checkpoint', 'training_config', 'event_policy', 'benchmark_settings')}
                  for row in entries.values()]
        public.sort(key=lambda e: (tuple(map(int, e['version'].split('.'))), e['kind'] != 'defaults', e['name'], e['id']))
        return {'models': public, 'default_id': 'default-v15', 'inspection': 'CPU-only; on selection; cached'}

    def detail(self, key):
        with self.lock:
            entry = dict(self.entries[key])
        checkpoint = entry.get('checkpoint')
        if checkpoint:
            entry['revision'] = signature(checkpoint)
        revision = source_revision()
        cache_key = hashlib.sha256(json.dumps([entry, revision], sort_keys=True).encode()).hexdigest()
        with self.lock:
            if cache_key in self.cache:
                return {**self.cache[cache_key], 'cached': True}
        if not self.worker.acquire(blocking=False):
            raise InspectionBusy('Another architecture is being inspected. Retrying shortly.')
        try:
            environment = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1',
                           'MKL_NUM_THREADS': '1', 'PYTHONIOENCODING': 'utf-8'}
            options = {'creationflags': subprocess.CREATE_NO_WINDOW} if sys.platform == 'win32' else {}
            result = subprocess.run([sys.executable, '-m', 'piano_ml.architecture_inspect'],
                input=json.dumps(entry), text=True, encoding='utf-8', capture_output=True,
                cwd=Path(__file__).resolve().parent.parent, env=environment, timeout=90, **options)
            if result.returncode:
                try:
                    message = json.loads(result.stdout).get('error')
                except ValueError:
                    message = None
                raise ValueError(message or 'Architecture inspection failed. Check the saved model configuration.')
            detail = json.loads(result.stdout)
            if checkpoint and signature(checkpoint) != entry['revision']:
                raise ValueError('Checkpoint changed during inspection. Select it again after saving finishes.')
            detail.update(entry={k: v for k, v in entry.items() if k != 'checkpoint'},
                          source_revision=revision, cached=False)
            with self.lock:
                self.inspection_count += 1
                if len(self.cache) >= 64:
                    self.cache.pop(next(iter(self.cache)))
                self.cache[cache_key] = detail
            return detail
        finally:
            self.worker.release()
