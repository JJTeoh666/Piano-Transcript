"""Prepare reproducible commands; never launch training automatically."""

import json
import math
import re
from pathlib import Path

from .comparison import fingerprint, write_json, winner
from .data import load_records


def dataset_snapshot(root):
    root = Path(root).resolve()
    splits, hashes = {}, {}
    for split in ('train', 'validation', 'test'):
        records = load_records(root, split)
        splits[split] = sorted((r['audio_filename'], r['midi_filename']) for r in records)
        for audio, midi in splits[split]:
            for name in (audio, midi):
                hashes[name] = fingerprint(root / name)
    exclusions = root / 'training-exclusions.json'
    return {'splits': splits, 'sha256': hashes, 'metadata_sha256': fingerprint(root / 'maestro-v3.0.0.csv'),
            'exclusions_sha256': fingerprint(exclusions) if exclusions.exists() else None}


def verify_dataset_manifest(path, root):
    expected = json.loads(Path(path).read_text(encoding='utf-8'))
    actual = dataset_snapshot(root)
    # JSON represents path pairs as lists.
    if json.loads(json.dumps(actual)) != expected:
        raise ValueError('Frozen dataset differs: file inventory or contents changed. Restore it or create a new experiment.')
    return fingerprint(path)


def prepare(args):
    if getattr(args, 'experiment', 'positive-weight') == 'window-sampling':
        return prepare_window_sampling(args)
    report = json.loads(Path(args.comparison).read_text(encoding='utf-8'))
    if report.get('mode') != 'full_recordings':
        raise ValueError('Experiment preparation requires a completed full-recording benchmark, not a smoke report.')
    best = winner(report['runs'])
    if best is None:
        raise ValueError('No successfully evaluated model is available.')
    if any(run.get('status') not in ('complete', 'unavailable') for run in report['runs']):
        raise ValueError('Resolve failed/incomplete benchmark runs before selecting an architecture.')
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / 'dataset-manifest.json'
    if manifest.exists():
        verify_dataset_manifest(manifest, args.data)
    else:
        print('Fingerprinting the fixed dataset. This reads files once; it does not train.', flush=True)
        write_json(manifest, dataset_snapshot(args.data))
    config = best['model_config']
    if config.get('dropout', .2) != .2:
        raise ValueError('These recipes require the current default dropout of 0.2.')
    common = ['python', '-m', 'piano_ml', 'train', '--data', str(Path(args.data).resolve()),
              '--architecture', config['architecture'], '--dataset-manifest', str(manifest),
              '--epochs', '100', '--batch-size', '12', '--accumulation-steps', '1', '--seconds', '4',
              '--windows-per-file', '32', '--fixed-thresholds', '.5', '.5', '.5', '--lr', '.0003',
              '--selection-metric', 'avgf_loss', '--lr-patience', '15', '--augment',
              '--bass-sampling', '0', '--treble-sampling', '0', '--middle-sampling', '0',
              '--edge-loss-weight', '1', '--middle-loss-weight', '1', '--event-weight', str(best.get('training_config', {}).get('event_weight', 10.)),
              '--offset-loss-weight', str(best.get('training_config', {}).get('offset_loss_weight', 1.)),
              '--release-loss-weight', str(best.get('training_config', {}).get('release_loss_weight', .25))]
    for name in ('feature_width', 'hidden_size', 'gru_layers', 'head_width', 'residual_blocks',
                 'event_width', 'event_fan_layers', 'short_fft', 'long_fft', 'fan_window', 'release_frames', 'rnn_backend'):
        if name in config:
            common.extend(['--' + name.replace('_', '-'), str(config[name])])
    commands, rows = [], []
    version = best.get('training_config', {}).get('model_version') or best['name'].split('-v')[-1]
    for seed in (42, 43, 44):
        for weight in (5, 2):
            destination = output / f'piano-v{version}-pw{weight}-seed{seed}.pt'
            args_list = [*common, '--output', str(destination), '--positive-weight', str(weight), '--seed', str(seed), '--device', 'auto']
            # PowerShell-safe single quoted arguments; no interpolation or execution.
            line = ' '.join(value if re.fullmatch(r'[A-Za-z0-9_./:\\-]+', value)
                            else "'" + value.replace("'", "''") + "'" for value in args_list)
            commands.append(f"# {'Initial pair' if seed == 42 else 'Only after the seed-42 gate passes'}\n{line}")
            rows.append({'seed': seed, 'positive_weight': weight, 'output': str(destination), 'argv': args_list})
    plan = {'winner': best['name'], 'architecture': config['architecture'], 'model_config': config,
            'dataset_manifest': str(manifest), 'dataset_manifest_sha256': fingerprint(manifest),
            'minimum_improvement': .01, 'runs': rows}
    write_json(output / 'experiment-plan.json', plan)
    (output / 'commands.ps1.txt').write_text('\n\n'.join(commands) + '\n', encoding='utf-8')
    print(f"Prepared commands (not executed): {output / 'commands.ps1.txt'}", flush=True)
    return plan


def assess(args):
    if getattr(args, 'experiment', 'positive-weight') == 'window-sampling':
        return assess_window_sampling(args)
    pairs, manifest = {}, None
    architecture = None
    controls = None
    for name in args.reports:
        report = json.loads(Path(name).read_text(encoding='utf-8'))
        if report.get('mode') != 'full_recordings':
            raise ValueError('Only complete-recording comparisons may assess experiments.')
        for run in report['runs']:
            if run.get('status') != 'complete':
                continue
            config = run.get('training_config', {})
            seed, weight = config.get('seed'), config.get('positive_weight')
            if seed not in (42, 43, 44) or weight not in (2, 5):
                continue
            if run.get('checkpoint_role') != 'best_note_f1':
                raise ValueError('Controlled comparisons must use the best-note checkpoints.')
            current = config.get('dataset_manifest_sha256')
            if not current or (manifest is not None and current != manifest):
                raise ValueError('Paired runs must have the same frozen dataset manifest.')
            current_arch = run['model_config']['architecture']
            if architecture is not None and architecture != current_arch:
                raise ValueError('Paired runs must use the same architecture.')
            current_controls = {'model_config': run['model_config'], **{key: config.get(key) for key in
                ('fixed_thresholds', 'batch_size', 'accumulation_steps', 'seconds', 'windows_per_file', 'augment',
                 'event_weight', 'offset_loss_weight', 'release_loss_weight', 'edge_loss_weight', 'middle_loss_weight',
                 'bass_sampling', 'treble_sampling', 'middle_sampling')}}
            if controls is not None and controls != current_controls:
                raise ValueError('Controlled runs differ in dimensions or settings beyond seed/positive weight.')
            controls = current_controls
            manifest, architecture = current, current_arch
            if (seed, weight) in pairs:
                raise ValueError('Duplicate seed/weight results; provide one best-note result per run.')
            pairs[seed, weight] = run['calibrated']['note_f1']
    if not all((42, w) in pairs for w in (2, 5)):
        raise ValueError('Both seed-42 results are required.')
    differences = {seed: pairs[seed, 2] - pairs[seed, 5] for seed in (42, 43, 44)
                   if all((seed, w) in pairs for w in (2, 5))}
    if differences[42] < .01 - 1e-12:
        decision = 'retain_positive_weight_5'
    elif len(differences) < 3:
        decision = 'repeat_both_settings_with_seeds_43_and_44'
    else:
        decision = 'promote_positive_weight_2' if sum(differences.values()) / 3 >= .01 - 1e-12 else 'retain_positive_weight_5'
    result = {'decision': decision, 'note_f1_differences': differences,
              'mean_improvement': sum(differences.values()) / len(differences),
              'caution': 'Review duration, onset and recall tradeoffs before final test evaluation.'}
    print(json.dumps(result, indent=2))
    return result


def _command_line(argv):
    return ' '.join(value if re.fullmatch(r'[A-Za-z0-9_./:\\-]+', value)
                    else "'" + value.replace("'", "''") + "'" for value in argv)


def _immutable_json(path, value):
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != value:
            raise ValueError(f'Prepared experiment differs from {path}; choose a new output directory.')
    else:
        write_json(path, value)


def prepare_window_sampling(args):
    """Freeze a V14 reference and prepare exactly two fresh seed-42 runs."""
    from .model import V14_ARCHITECTURE
    from .sampling import SAMPLING_POLICY_VERSION, WINDOW_SAMPLING_POLICIES
    source = Path(args.comparison).resolve()
    report = json.loads(source.read_text(encoding='utf-8'))
    if report.get('mode') != 'full_recordings' or not report.get('completed_at'):
        raise ValueError('Window-sampling preparation requires a completed full-recording report, not a smoke report.')
    selected = getattr(args, 'run', None) or 'piano-v14'
    matches = [run for run in report.get('runs', []) if run.get('name') == selected]
    if len(matches) != 1 or matches[0].get('status') != 'complete':
        raise ValueError(f'Exactly one completed {selected} benchmark is required.')
    baseline = matches[0]
    config = baseline.get('model_config', {})
    if config.get('architecture') != V14_ARCHITECTURE or config.get('dropout', .2) != .2:
        raise ValueError('This controlled sampling experiment requires V14 with dropout 0.2.')
    batch, accumulation = getattr(args, 'batch_size', 12), getattr(args, 'accumulation_steps', 1)
    if (batch, accumulation) not in ((12, 1), (6, 2)):
        raise ValueError('Use shared batch 12 / accumulation 1, or paired fallback 6 / 2.')
    if not baseline.get('source_sha256') or not report.get('validation_fingerprints'):
        raise ValueError('The baseline report must include frozen checkpoint and validation fingerprints.')
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / 'dataset-manifest.json'
    if manifest.exists():
        verify_dataset_manifest(manifest, args.data)
    else:
        print('Fingerprinting the fixed dataset; no training is launched.', flush=True)
        write_json(manifest, dataset_snapshot(args.data))
    reference = {'experiment': 'window-sampling', 'report': str(source), 'report_sha256': fingerprint(source),
                 'run': baseline, 'validation_files': report.get('validation_files', []),
                 'validation_fingerprints': report['validation_fingerprints'],
                 'inference_config': report.get('inference_config'),
                 'calibration_protocol': report.get('calibration_protocol')}
    _immutable_json(output / 'baseline-reference.json', reference)
    common = ['python', '-m', 'piano_ml', 'train', '--data', str(Path(args.data).resolve()),
              '--architecture', V14_ARCHITECTURE, '--dataset-manifest', str(manifest),
              '--epochs', '100', '--batch-size', str(batch), '--accumulation-steps', str(accumulation),
              '--seconds', '4', '--windows-per-file', '32', '--fixed-thresholds', '.5', '.5', '.5',
              '--lr', '.0003', '--selection-metric', 'avgf_loss', '--lr-patience', '15', '--seed', '42',
              '--augment', '--training-profile', 'v13.8.1', '--gain-db', '-12', '6',
              '--positive-weight', '5', '--event-weight', '10', '--offset-loss-weight', '1',
              '--release-loss-weight', '.25', '--edge-loss-weight', '1', '--middle-loss-weight', '1',
              '--bass-sampling', '0', '--treble-sampling', '0', '--middle-sampling', '0']
    for name in ('feature_width', 'hidden_size', 'gru_layers', 'head_width', 'residual_blocks',
                 'short_fft', 'long_fft', 'release_frames', 'rnn_backend'):
        if name in config:
            common.extend(['--' + name.replace('_', '-'), str(config[name])])
    commands, rows = [], []
    for policy in WINDOW_SAMPLING_POLICIES:
        destination = output / f'piano-v14-{policy}-seed42.pt'
        argv = [*common, '--window-sampling', policy, '--output', str(destination), '--device', 'auto']
        rows.append({'seed': 42, 'window_sampling': policy, 'sampling_policy_version': SAMPLING_POLICY_VERSION,
                     'output': str(destination), 'argv': argv})
        commands.append(f'# {policy}; fresh weights; run separately after the batch preflight\n{_command_line(argv)}')
    plan = {'experiment': 'window-sampling', 'experiment_id': 'v14-window-sampling-v1',
            'winner': baseline['name'], 'architecture': V14_ARCHITECTURE, 'model_config': config,
            'baseline_reference': str(output / 'baseline-reference.json'),
            'dataset_manifest': str(manifest), 'dataset_manifest_sha256': fingerprint(manifest),
            'sampling_policy_version': SAMPLING_POLICY_VERSION,
            'budget': {'runs': 2, 'epochs_per_run': 100, 'seeds': [42], 'automatic_followup_runs': False},
            'preflight': {'required': True, 'preferred': {'batch_size': 12, 'accumulation_steps': 1},
                          'paired_oom_fallback': {'batch_size': 6, 'accumulation_steps': 2}},
            'minimum_improvement': .01, 'maximum_onset_f1_drop': .005,
            'offset_errors_must_not_worsen': ['mae_ms', 'p90_absolute_ms'], 'runs': rows}
    _immutable_json(output / 'experiment-plan.json', plan)
    (output / 'commands.ps1.txt').write_text('\n\n'.join(commands) + '\n', encoding='utf-8')
    print(f"Prepared two commands (not executed): {output / 'commands.ps1.txt'}", flush=True)
    return plan


def _finite_metric(value, name, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f'{name} must be a recorded finite, nonnegative metric.')
    if maximum is not None and value > maximum:
        raise ValueError(f'{name} is outside its supported range.')
    return float(value)


def _sampling_records(run, validation_files):
    from .metrics import precision_recall_f1
    first, second = run.get('per_recording'), run.get('per_record')
    if first is not None and second is not None and first != second:
        raise ValueError('Conflicting per-recording held-out results.')
    records = first if first is not None else second
    if not isinstance(records, list) or len(records) != len(validation_files):
        raise ValueError('Complete per-recording held-out counts are required for paired assessment.')
    names = [row.get('audio') for row in records]
    if len(set(names)) != len(names) or sorted(names) != sorted(validation_files):
        raise ValueError('Per-recording held-out results do not cover the frozen validation recordings.')
    for head, key in (('note', 'note_f1'), ('onset', 'onset_f1')):
        total = [0, 0, 0]
        for row in records:
            counts = row.get('counts', {}).get(head)
            if not isinstance(counts, list) or len(counts) != 3 or any(
                    isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in counts):
                raise ValueError(f'Per-recording {head} counts must be nonnegative integers.')
            total = [a + b for a, b in zip(total, counts)]
        expected = precision_recall_f1(*total)['f1']
        actual = _finite_metric(run.get('calibrated', {}).get(key), key, 1)
        if abs(expected - actual) > 1e-9:
            raise ValueError(f'Pooled {key} does not match per-recording held-out counts.')
        saved = run.get('calibrated', {}).get('counts', {}).get(head)
        if saved is not None and saved != total:
            raise ValueError(f'Pooled {head} counts differ from the held-out recording totals.')
    return records


def assess_window_sampling(args):
    """Apply the provisional single-seed gates without starting further runs."""
    from .model import V14_ARCHITECTURE
    from .sampling import SAMPLING_POLICY_VERSION, WINDOW_SAMPLING_POLICIES
    from .duration_study import paired_bootstrap
    expected = dict(seed=42, sampling_seed=42, sampling_policy_version=SAMPLING_POLICY_VERSION,
                    positive_weight=5., event_weight=10., offset_loss_weight=1., release_loss_weight=.25,
                    fixed_thresholds=[.5, .5, .5], freeze_thresholds=True, seconds=4., windows_per_file=32,
                    augment=True, training_profile='v13.8.1', initial_lr=.0003, lr_patience=15,
                    selection_metric='avgf_loss', early_stopping=False, run_start_epoch=0,
                    edge_loss_weight=1., middle_loss_weight=1., bass_sampling=0., treble_sampling=0.,
                    middle_sampling=0., augmentation_policy={'algorithm': 'clip_gain_db_v1',
                        'gain_db': [-12., 6.], 'peak_ceiling': .98})
    pairs, controls = {}, None
    for name in args.reports:
        report = json.loads(Path(name).read_text(encoding='utf-8'))
        if report.get('mode') != 'full_recordings' or not report.get('completed_at'):
            raise ValueError('Only completed full-recording reports can assess sampling experiments.')
        files = report.get('validation_files')
        if not isinstance(files, list) or len(files) < 2 or len(files) != len(set(files)):
            raise ValueError('A complete, unique validation recording inventory is required.')
        if not report.get('validation_fingerprints'):
            raise ValueError('Frozen validation fingerprints are required.')
        for run in report.get('runs', []):
            config = run.get('training_config', {})
            policy = config.get('window_sampling')
            if run.get('status') != 'complete' or policy not in WINDOW_SAMPLING_POLICIES or config.get('seed') != 42:
                continue
            if run.get('decoder_study_variant') == 'baseline':
                continue  # The study also retains a legacy-decoder reference row.
            if run.get('decoder_study_variant') not in (None, 'release-hysteresis'):
                raise ValueError('Unsupported decoder study variant for sampling assessment.')
            if run.get('checkpoint_role') != 'best_note_f1':
                raise ValueError('Sampling comparisons require best-note checkpoints.')
            if run.get('model_config', {}).get('architecture') != V14_ARCHITECTURE:
                raise ValueError('Sampling comparisons must preserve the V14 architecture.')
            for key, value in expected.items():
                if config.get(key) != value:
                    raise ValueError(f'Controlled sampling run has missing or different {key}.')
            completed = run.get('training_completed_epochs', config.get('completed_epochs'))
            if isinstance(completed, bool) or completed != 100:
                raise ValueError('Both controlled runs must have completed exactly 100 epochs.')
            if (config.get('batch_size'), config.get('accumulation_steps')) not in ((12, 1), (6, 2)):
                raise ValueError('Both runs require batch 12 / accumulation 1 or paired fallback 6 / 2.')
            manifest = config.get('dataset_manifest_sha256')
            if not isinstance(manifest, str) or not manifest:
                raise ValueError('A frozen dataset manifest fingerprint is required.')
            folds = run.get('folds', [])
            if not isinstance(folds, list) or len(folds) != 2 or any(
                    fold.get('tuning_files') != files[index::2]
                    or fold.get('scoring_files') != files[1-index::2]
                    for index, fold in enumerate(folds)):
                raise ValueError('Both runs require the same alternating held-out validation folds.')
            current = {'model_config': run['model_config'], 'dataset_manifest_sha256': manifest,
                       'training_config': {key: value for key, value in config.items() if key != 'window_sampling'},
                       'validation_files': files, 'validation_fingerprints': report['validation_fingerprints'],
                       'inference_config': report.get('inference_config'),
                       'calibration_protocol': run.get('calibration_protocol', report.get('calibration_protocol')),
                       'event_policy': run.get('event_policy'),
                       'batch_size': config['batch_size'], 'accumulation_steps': config['accumulation_steps'],
                       'reference_thresholds': config.get('reference_thresholds'),
                       'release_settings': run.get('release_settings', {})}
            if controls is not None and current != controls:
                raise ValueError('Controlled runs differ beyond window sampling; use identical frozen inputs and procedures.')
            controls = current
            if policy in pairs:
                raise ValueError('Duplicate sampling-policy results; supply one best-note result per run.')
            for section in ('baseline', 'calibrated'):
                metrics = run.get(section, {})
                _finite_metric(metrics.get('note_f1'), f'{section}.note_f1', 1)
                _finite_metric(metrics.get('onset_f1'), f'{section}.onset_f1', 1)
            for metric in ('mae_ms', 'p90_absolute_ms'):
                _finite_metric(run['calibrated'].get('timing', {}).get('offset', {}).get(metric), f'offset.{metric}')
            pairs[policy] = (run, _sampling_records(run, files))
    if set(pairs) != set(WINDOW_SAMPLING_POLICIES):
        raise ValueError('Both uniform and stratified-jitter seed-42 results are required.')
    base, candidate = pairs['uniform'][0], pairs['stratified-jitter'][0]
    a, b = base['calibrated'], candidate['calibrated']
    delta = b['note_f1'] - a['note_f1']
    onset_delta = b['onset_f1'] - a['onset_f1']
    offset = {key: b['timing']['offset'][key] - a['timing']['offset'][key]
              for key in ('mae_ms', 'p90_absolute_ms')}
    gates = {'note_f1_improves_at_least_0_01': delta >= .01 - 1e-12,
             'onset_f1_drop_at_most_0_005': onset_delta >= -.005 - 1e-12,
             'offset_mae_does_not_worsen': offset['mae_ms'] <= 1e-12,
             'offset_p90_does_not_worsen': offset['p90_absolute_ms'] <= 1e-12}
    result = {'experiment': 'window-sampling', 'seed': 42, 'provisional': True,
              'decision': 'provisional_stratified_jitter' if all(gates.values()) else 'retain_uniform',
              'gates': gates, 'held_out_note_f1_difference': delta, 'onset_f1_difference': onset_delta,
              'offset_error_differences_ms': offset,
              'stored_threshold_note_f1_difference': candidate['baseline']['note_f1'] - base['baseline']['note_f1'],
              'baseline': base['name'], 'candidate': candidate['name'],
              'paired_bootstrap': paired_bootstrap(pairs['uniform'][1], pairs['stratified-jitter'][1],
                                                    replicates=1000, seed=42),
              'automatic_followup_runs': False,
              'caution': 'Single-seed development evidence; additional seeds are a separate follow-up. Calibrate the chosen model on validation, then evaluate the untouched test split once.'}
    print(json.dumps(result, indent=2))
    return result
