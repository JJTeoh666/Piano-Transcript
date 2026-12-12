"""Explicit full-recording comparisons. Dashboard refresh never invokes this module."""

import csv
import copy
import hashlib
import json
import ast
import math
import platform
import time
import wave
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from .calibration import Calibration
from .decoder_settings import normalize_release_settings
from .data import load_records
from .diagnostics import EventDiagnostics
from .inference import (CHUNK_SECONDS, MAX_CONTEXT_SECONDS, inference_chunk_seconds,
                        load_model, predict_probabilities, get_device)
from .metrics import note_f_scores, precision_recall_f1
from .midi import read_performance, extend_sustain_notes
from .model import FIVE_SCORE_ARCHITECTURES, SAMPLE_RATE
from .policies import model_event_policy
from .thresholds import Thresholds, threshold_grid, HEADS
from .timing import model_hop_length
from .training_logs import TrainingLogIndex


CALIBRATION_PROTOCOL = {
    'id': 'alternating_validation_v1', 'coarse_candidates': [.3, .5, .7],
    'include_stored_thresholds': True, 'refinement': [-.05, 0., .05],
    'selection_metric': 'note_f1', 'folds': 'filename_sorted_alternating',
}

CANONICAL_DIRECTORY = Path('diagnostics/comparisons/all-models')


def run_identity(run):
    """Keep experiment runs distinct while replacing the same checkpoint's row."""
    return str(Path(run['source']).resolve()).casefold() if run.get('source') else run['name']


def rank_report(report):
    for run in report['runs']:
        run.pop('rank', None)
    best = winner(report['runs'])
    report['winner'] = best['name'] if best else None
    remaining = [run for run in report['runs'] if run['status'] == 'complete']
    report['ranking'] = []
    while remaining:
        selected = winner(remaining)
        selected['rank'] = len(report['ranking']) + 1
        report['ranking'].append(selected['name'])
        remaining.remove(selected)


def consolidate_reports(canonical, sources):
    """Merge compatible completed reports without loading model weights or audio.

    Source reports are retained, with an explicit superseded marker. Untouched
    originals are archived before publishing, retaining frozen-run provenance.
    """
    canonical = Path(canonical).resolve()
    original = json.loads(canonical.read_text(encoding='utf-8'))
    report = copy.deepcopy(original)
    report['name'] = 'all-models'
    report['calibration_protocol'] = copy.deepcopy(CALIBRATION_PROTOCOL)
    report['smoke_seconds'] = None
    imported, contents = [], [(canonical, canonical.read_bytes())]
    measured = {}
    rows = {}
    def add_rows(saved, path, content):
        for run in saved['runs']:
            identity = run_identity(run)
            date = run.get('reused_from', {}).get('completed_at', saved['completed_at'])
            if identity not in rows or (run.get('status') == 'complete' and
                    (rows[identity].get('status') != 'complete' or date > measured[identity])):
                item = copy.deepcopy(run)
                item.setdefault('software', saved.get('software', {}))
                item['imported_from'] = {'report': str(path), 'completed_at': date,
                                         'sha256': hashlib.sha256(content).hexdigest()}
                rows[identity], measured[identity] = item, date
    # Validate the base with the same strict input/fold guards as incremental runs.
    extend_report(canonical, copy.deepcopy(report), [])
    add_rows(original, canonical, contents[0][1])
    for source in sources:
        source = Path(source).resolve()
        if source == canonical:
            continue
        content = source.read_bytes()
        saved = json.loads(content)
        extend_report(source, copy.deepcopy(report), [])
        add_rows(saved, source, content)
        imported.append(source)
        contents.append((source, content))
    report['runs'] = list(rows.values())
    report.pop('superseded_by', None)
    report['consolidated_reports'] = [str(path) for path in imported]
    report['completed_at'] = max([original['completed_at']] +
                                 [json.loads(data)['completed_at'] for _, data in contents])
    rank_report(report)
    archive = canonical.parent / 'archived-reports'
    archive.mkdir(exist_ok=True)
    for source, content in contents:
        saved = archive / (source.parent.name + '-' + hashlib.sha256(content).hexdigest()[:16] + '.json')
        if not saved.exists():
            saved.write_bytes(content)
    write_comparison_outputs(canonical.parent, report)
    for source in imported:
        saved = json.loads(source.read_text(encoding='utf-8'))
        saved['superseded_by'] = str(canonical)
        write_json(source, saved)
    return report


def extend_report(path, report, selected_paths):
    """Copy saved scores, without opening or evaluating their checkpoints."""
    path = Path(path).resolve()
    content = path.read_bytes()
    original = json.loads(content)
    if not isinstance(original, dict) or not original.get('completed_at') or not isinstance(original.get('runs'), list):
        raise ValueError('--extend-report requires a completed comparison report.')
    for key in ('mode', 'inference_config', 'validation_files', 'validation_fingerprints'):
        if original.get(key) != report[key]:
            raise ValueError(f'Cannot extend report: {key} differs. Use matching validation data and benchmark settings.')
    # Reports predating this field used this exact two-fold protocol.
    if original.get('calibration_protocol', CALIBRATION_PROTOCOL) != CALIBRATION_PROTOCOL:
        raise ValueError('Cannot extend report: calibration protocol differs.')
    if report['mode'] == 'smoke' and ('smoke_seconds' not in original or original['smoke_seconds'] != report['smoke_seconds']):
        raise ValueError('Cannot extend report: smoke duration differs or was not recorded.')
    selected = {path.resolve() for path in selected_paths}
    reused = []
    provenance = {'report': str(path), 'sha256': hashlib.sha256(content).hexdigest(),
                  'completed_at': original['completed_at']}
    for previous in original['runs']:
        if not isinstance(previous, dict) or not previous.get('name'):
            raise ValueError('Cannot extend report: invalid saved run.')
        if previous.get('source') and Path(previous['source']).resolve() in selected:
            continue
        run = copy.deepcopy(previous)
        run.pop('rank', None)
        run['reused_from'] = provenance
        # Keep the conditions under which old runtime/recognition values were measured.
        run.setdefault('software', original.get('software', {}))
        if run.get('status') == 'complete':
            expected = report['validation_files']
            folds = run.get('folds', [])
            if not isinstance(folds, list) or len(folds) != 2 or any(
                not isinstance(fold, dict) or fold.get('tuning_files') != expected[i::2]
                or fold.get('scoring_files') != expected[1-i::2]
                for i, fold in enumerate(folds)
            ):
                raise ValueError(f"Cannot extend report: calibration folds differ for {run['name']}.")
        reused.append(run)
    report['runs'] = reused
    report['extended_from'] = provenance
    return len(reused)


def fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(json.dumps(content, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    # Windows readers/virus scanners may briefly hold the destination without
    # delete sharing. Keep publication atomic and bound retries to half a second.
    for delay in (0., .02, .04, .08, .16, .2):
        if delay:
            time.sleep(delay)
        try:
            temporary.replace(path)
            break
        except PermissionError as error:
            if getattr(error, 'winerror', None) not in (5, 32, 33) or delay == .2:
                raise


def completed_training(source, saved):
    """Record completed-run budget separately from an earlier selected checkpoint epoch."""
    source = Path(source)
    stem = source.stem
    for suffix in ('.best-note', '.last', '.tuned'):
        if stem.endswith(suffix):
            stem = stem[:-len(suffix)]
            break
    history = source.with_name(stem + '.history.jsonl')
    config = saved.get('training_config', {})
    epochs = []
    if history.is_file():
        for line in history.read_text(encoding='utf-8').splitlines():
            try:
                row = json.loads(line)
            except (ValueError, TypeError):
                continue
            if (row.get('seed') == config.get('seed') and
                    str(row.get('model_version')) == str(saved.get('model_version', config.get('model_version')))):
                epoch = row.get('epoch')
                if isinstance(epoch, int) and not isinstance(epoch, bool):
                    epochs.append(epoch)
    if epochs:
        return {'training_completed_epochs': max(epochs), 'training_history_sha256': fingerprint(history)}
    completed = config.get('completed_epochs')
    if isinstance(completed, int) and not isinstance(completed, bool):
        return {'training_completed_epochs': completed}
    if saved.get('checkpoint_role') == 'latest' and isinstance(saved.get('epoch'), int):
        return {'training_completed_epochs': saved['epoch']}
    return {}


def candidates(base, refine=False):
    axes = []
    for head in HEADS:
        value = getattr(base, head)
        axis = [value, value - .05, value + .05] if refine else [.3, .5, .7, value]
        axes.append(sorted({round(x, 8) for x in axis if .05 < x < .95}))
    return threshold_grid(base, *axes)


def pooled_results(calibrations):
    counts = {head: np.zeros(3, np.int64) for head in ('frame', 'onset', 'note')}
    diagnostic = EventDiagnostics()
    for calibration, chosen in calibrations:
        for head in counts:
            counts[head] += calibration.counts[chosen][head]
        diagnostic.merge(calibration.diagnostics[chosen])
    return {**precision_recall_f1(*counts['frame']),
            'onset_f1': precision_recall_f1(*counts['onset'])['f1'],
            **note_f_scores(*counts['note']),
            'note_precision': precision_recall_f1(*counts['note'])['precision'],
            'note_recall': precision_recall_f1(*counts['note'])['recall'],
            'counts': {head: list(map(int, value)) for head, value in counts.items()},
            **diagnostic.results()}


def winner(runs):
    best = None
    for run in runs:
        if run.get('status') != 'complete':
            continue
        if best is None:
            best = run
            continue
        a, b = run['calibrated'], best['calibrated']
        if a['note_f1'] > b['note_f1'] + 1e-6 or (abs(a['note_f1'] - b['note_f1']) <= 1e-6 and
                (a['onset_f1'], -run['inference_seconds']) > (b['onset_f1'], -best['inference_seconds'])):
            best = run
    return best


def score_grid(items, grid, config, diagnostics=True, collect_records=False):
    release = {key: config[key] for key in ("release_threshold", "release_ms", "include_termination")
               if config.get(key) is not None}
    options = dict(release_frames=config['release_frames'], decoder_profile=config['decoder_profile'],
                   hop_length=config['hop_length'], diagnostics=diagnostics, **release)
    calibration = Calibration(grid, config['minimum'], **options)
    calibration.record_results = []
    for item in items:
        with np.load(item['cache'], allow_pickle=False) as archive:
            probabilities = {head: archive[head] for head in archive.files}
        frames = len(probabilities['frame'])
        times = np.arange(frames) * config['hop_length'] / SAMPLE_RATE
        truth = np.zeros_like(probabilities['frame'], dtype=bool)
        for note in item['reference']:
            truth[:, note['pitch'] - 21] |= (times >= note['start']) & (times < note['end'])
        pedal = np.zeros((frames, 1), dtype=bool)
        for interval in item['pedals']:
            pedal[:, 0] |= (times >= interval['start']) & (times < interval['end'])
        add_options = dict(window=item['clipped'], pedal_truth=pedal, reference_pedals=item['pedals'])
        calibration.add(probabilities, truth, item['reference'], item['duration'], **add_options)
        if collect_records:
            if len(grid) != 1:
                raise ValueError("Per-record comparison metrics require one selected threshold setting.")
            one = Calibration(grid, config['minimum'], **options)
            one.add(probabilities, truth, item['reference'], item['duration'], **add_options)
            metrics = pooled_results([(one, grid[0])])
            calibration.record_results.append(dict(audio=item['audio'], thresholds=grid[0].to_dict(),
                                                   release_settings={k: v for k, v in release.items() if k != 'include_termination'},
                                                   **metrics))
    return calibration


def probability_revision():
    """Hash probability-producing code separately from decoding and training helpers."""
    digest = hashlib.sha256()
    selected = {'inference.py': {'inference_chunk_seconds', 'inference_context', 'predict_probabilities'},
                'data.py': {'read_wav_window'}}
    for filename, names in selected.items():
        tree = ast.parse(Path(__file__).with_name(filename).read_text(encoding='utf-8'))
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names:
                digest.update(ast.dump(node, include_attributes=False).encode())
    for filename in ('model.py', 'timing.py'):
        digest.update(Path(__file__).with_name(filename).read_bytes())
    return digest.hexdigest()


def cached_record(root, record, model, device, output, source_hash, smoke_seconds=None, expected_files=None,
                  *, input_gain_db=0., context_seconds=1., overlap_blend='weighted', chunk_seconds=None,
                  cache_dir=None):
    if not math.isfinite(input_gain_db) or not -120 <= input_gain_db <= 0:
        raise ValueError('Cached input gain must be an attenuation between -120 and 0 dB.')
    audio, midi = root / record['audio_filename'], root / record['midi_filename']
    policy = model_event_policy(model)
    chunk_seconds = inference_chunk_seconds(model, chunk_seconds)
    config = {'checkpoint': source_hash, 'audio': fingerprint(audio), 'midi': fingerprint(midi),
              'audio_filename': record['audio_filename'], 'midi_filename': record['midi_filename'],
              'chunk_seconds': chunk_seconds, 'context_seconds': context_seconds, 'overlap_blend': overlap_blend,
              'input_gain_db': input_gain_db, 'quiet_normalization': False,
              'smoke_seconds': smoke_seconds, 'hop_length': model_hop_length(model),
              'event_policy': {k: v for k, v in policy.items() if k != 'decoder_profile'},
              'torch': str(torch.__version__), 'device': str(device),
              'cache_format': 2, 'probability_code': probability_revision(),
              'midi_code': fingerprint(Path(__file__).with_name('midi.py'))}
    if expected_files and (config['audio'] != expected_files[record['audio_filename']]
                           or config['midi'] != expected_files[record['midi_filename']]):
        raise ValueError('Validation files changed during this comparison. Restore the frozen inputs and rerun.')
    key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    directory = Path(cache_dir).resolve() if cache_dir is not None else (output / 'cache')
    directory.mkdir(parents=True, exist_ok=True)
    cache, manifest = directory / (key + '.npz'), directory / (key + '.json')
    if cache.exists() and manifest.exists():
        try:
            info = json.loads(manifest.read_text(encoding='utf-8'))
            if info['fingerprint'] == config and fingerprint(cache) == info['cache_sha256']:
                return {**info['record'], 'cache': str(cache), 'cache_hit': True}
        except (OSError, ValueError, KeyError, TypeError):
            pass
        cache.unlink(missing_ok=True)
        manifest.unlink(missing_ok=True)
    source = audio
    if smoke_seconds:
        source = directory / (key + '.wav')
        with wave.open(str(audio), 'rb') as original, wave.open(str(source), 'wb') as short:
            short.setparams(original.getparams())
            short.writeframes(original.readframes(round(smoke_seconds * original.getframerate())))
    if device.type == 'cuda':
        torch.cuda.synchronize()
    started = time.perf_counter()
    inference_options = dict(chunk_seconds=chunk_seconds, context_seconds=context_seconds, overlap_blend=overlap_blend)
    if input_gain_db:
        inference_options['input_gain_db'] = input_gain_db
    duration, probabilities = predict_probabilities(source, model, device, **inference_options)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    temporary = cache.with_suffix('.partial')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **probabilities)
    temporary.replace(cache)
    notes, pedals = read_performance(midi)
    if model.architecture in FIVE_SCORE_ARCHITECTURES:
        notes = extend_sustain_notes(notes, pedals)
    reference = [asdict(note) for note in notes if 21 <= note.pitch <= 108 and note.start < duration]
    if not smoke_seconds:
        for note in reference:
            note['end'] = min(note['end'], duration)
    truth = np.zeros_like(probabilities['frame'], dtype=bool)
    times = np.arange(len(truth)) * model_hop_length(model) / SAMPLE_RATE
    for note in reference:
        truth[:, note['pitch'] - 21] |= (times >= note['start']) & (times < note['end'])
    p = np.clip(probabilities['frame'].astype(np.float64), 1e-7, 1 - 1e-7)
    info = {'audio': record['audio_filename'], 'midi': record['midi_filename'], 'duration': duration,
            'reference': reference, 'pedals': [asdict(pedal) for pedal in pedals], 'clipped': bool(smoke_seconds),
            'inference_seconds': elapsed, 'frame_error': float(-(truth * np.log(p) + (~truth) * np.log1p(-p)).sum()),
            'frame_elements': truth.size}
    write_json(manifest, {'fingerprint': config, 'cache_sha256': fingerprint(cache), 'record': info})
    if smoke_seconds:
        source.unlink(missing_ok=True)
    return {**info, 'cache': str(cache), 'cache_hit': False}


def compare(args):
    output = Path(args.output_dir).resolve()
    smoke = bool(getattr(args, 'smoke_seconds', None)) or getattr(args, 'max_files', None) is not None
    if output.name != 'all-models' or smoke:
        return _compare(args)
    output.mkdir(parents=True, exist_ok=True)
    lock = output / '.comparison.lock'
    try:
        with lock.open('x', encoding='utf-8') as stream:
            stream.write(datetime.now(timezone.utc).isoformat())
    except FileExistsError as error:
        raise ValueError('An all-models comparison is already running. Wait for it to finish. '
                         'If it was interrupted, remove its .comparison.lock before retrying.') from error
    try:
        return _compare(args)
    finally:
        lock.unlink(missing_ok=True)


def _compare(args):
    root = Path(args.data).resolve()
    output = Path(args.output_dir).resolve()
    smoke = bool(getattr(args, 'smoke_seconds', None)) or getattr(args, 'max_files', None) is not None
    canonical = output.name == 'all-models' and not smoke
    chunk_seconds = inference_chunk_seconds(None, getattr(args, 'chunk_seconds', None))
    raw_context = getattr(args, 'context_seconds', None)
    context_seconds = 1.0 if raw_context is None else float(raw_context)
    if not math.isfinite(context_seconds) or not 0 <= context_seconds <= MAX_CONTEXT_SECONDS:
        raise ValueError('Comparison context must be between 0 and 2 seconds on each side.')
    overlap_blend = getattr(args, 'overlap_blend', None) or 'weighted'
    if overlap_blend not in ('crop', 'weighted', 'equal'):
        raise ValueError("Overlap blend must be 'crop', 'weighted', or 'equal'.")
    min_note_override = getattr(args, 'min_note_seconds', None)
    if min_note_override is not None:
        min_note_override = float(min_note_override)
        if not math.isfinite(min_note_override) or min_note_override < 0:
            raise ValueError('Minimum note duration must be finite and nonnegative.')
    cache_dir = getattr(args, 'cache_dir', None)
    if canonical and chunk_seconds != CHUNK_SECONDS:
        raise ValueError('The all-models report uses four-second chunks. Use a separate --output-dir for six-second comparisons.')
    if canonical and (context_seconds != 1.0 or overlap_blend != 'weighted'):
        raise ValueError('The all-models report uses 1.0 s context with weighted blending. Use a separate --output-dir for other stitching modes.')
    if canonical and min_note_override is not None:
        raise ValueError('Minimum note overrides require a separate --output-dir; historical all-model rows must remain unchanged.')
    if canonical and any(getattr(args, key, None) is not None for key in ('release_threshold', 'release_ms')):
        raise ValueError('Release overrides require a separately named calibrated checkpoint or a different --output-dir; historical all-model rows must remain unchanged.')
    if output.name == 'all-models' and smoke:
        output = output.with_name('smoke-latest')
    previous = getattr(args, 'extend_report', None)
    if previous and not args.checkpoints:
        raise ValueError('--extend-report requires explicit --checkpoints; only those checkpoints will be evaluated.')
    if previous and Path(previous).resolve() == output / 'comparison.json' and not canonical:
        raise ValueError('Use a different --output-dir to preserve the original comparison report.')
    if canonical and previous and Path(previous).resolve() != output / 'comparison.json':
        raise ValueError('The all-models report updates automatically. Omit --extend-report, or use a separate custom --output-dir.')
    output.mkdir(parents=True, exist_ok=True)
    published = output / 'comparison.json'
    progress = output / ('comparison.pending.json' if canonical else 'comparison.json')
    previous_rows = {}
    if canonical and published.exists():
        previous = str(published)
        saved_report = json.loads(published.read_text(encoding='utf-8'))
        previous_rows = {run_identity(run): run for run in saved_report.get('runs', [])
                         if run.get('status') == 'complete'}
    paths = [Path(p).resolve() for p in args.checkpoints] if args.checkpoints else [
        Path('checkpoints').resolve() / (run['name'] + '.pt')
        for run in TrainingLogIndex(Path.cwd()).snapshot()['runs']]
    paths = list(dict.fromkeys(paths))
    if not paths:
        raise ValueError('No V12.2-or-newer histories found; supply --checkpoints explicitly.')
    records = sorted(load_records(root, 'validation'), key=lambda record: record['audio_filename'])
    if args.max_files is not None and args.max_files < 2:
        raise ValueError('--max-files must be at least two for a two-fold comparison.')
    if args.max_files is not None:
        records = records[:args.max_files]
    if len(records) < 2:
        raise ValueError('Two-fold comparison requires at least two validation recordings.')
    if args.smoke_seconds is not None and (not math.isfinite(args.smoke_seconds) or args.smoke_seconds <= 0):
        raise ValueError('Smoke duration must be a positive finite number.')
    report = {'name': output.name, 'created_at': datetime.now(timezone.utc).isoformat(),
              'mode': 'smoke' if args.smoke_seconds or args.max_files is not None else 'full_recordings',
              'inference_config': {'chunk_seconds': chunk_seconds, 'context_seconds': context_seconds,
                                   'overlap_seconds': round(2 * context_seconds, 6),
                                   'overlap_blend': overlap_blend, 'quiet_normalization': False},
              **({'decoding_config': {'min_note_seconds': min_note_override}} if min_note_override is not None else {}),
              'validation_files': [record['audio_filename'] for record in records],
              'calibration_protocol': copy.deepcopy(CALIBRATION_PROTOCOL),
              'smoke_seconds': args.smoke_seconds,
              'software': {'torch': str(torch.__version__), 'python': platform.python_version()}, 'runs': []}
    frozen_files = {record[key]: fingerprint(root / record[key]) for record in records
                    for key in ('audio_filename', 'midi_filename')}
    report['validation_fingerprints'] = frozen_files
    if previous:
        reused = extend_report(previous, report, paths)
        print(f'Reusing {reused} saved results; evaluating only {len(paths)} selected checkpoints.', flush=True)
    report['evaluated_checkpoints'] = [str(path) for path in paths]
    device = get_device(args.device)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    snapshots = output / 'snapshots'
    snapshots.mkdir(exist_ok=True)
    for source in paths:
        run = {'name': source.stem, 'source': str(source), 'status': 'unavailable', 'software': report['software']}
        report['runs'].append(run)
        if not source.is_file():
            run['reason'] = 'Primary checkpoint is not available.'
            write_json(progress, report)
            continue
        try:
            source_hash = fingerprint(source)
            saved = torch.load(source, map_location='cpu', weights_only=True)
            if fingerprint(source) != source_hash:
                raise ValueError('Checkpoint changed during snapshot; rerun comparison after it is saved.')
            snapshot = snapshots / (source.stem + '-' + source_hash[:16] + '.pt')
            # Freeze inference weights and metadata, without copying optimizer tensors.
            keep = {key: value for key, value in saved.items() if key not in
                    ('optimizer', 'scheduler', 'rng', 'training_metrics', 'validation')}
            run['training_config'] = saved.get('training_config', {})
            run.update(completed_training(source, saved))
            run['source_epoch'] = saved.get('epoch')
            run['checkpoint_role'] = saved.get('checkpoint_role', 'primary')
            if not snapshot.exists():
                torch.save(keep, snapshot)
            del keep, saved
            run.update(status='prepared', source_sha256=source_hash, snapshot=str(snapshot))
        except (ValueError, OSError, RuntimeError, KeyError) as error:
            run.update(status='error', reason=str(error))
        write_json(progress, report)
    # Every model snapshot is fixed before the first recording is evaluated.
    for run in report['runs']:
        if run.get('reused_from') or run['status'] != 'prepared':
            continue
        try:
            model = load_model(run['snapshot'], device)
            minimum = model.min_note_seconds if min_note_override is None else min_note_override
            config = {'minimum': minimum, 'release_frames': model.config.get('release_frames', 2),
                      'decoder_profile': model_event_policy(model)['decoder_profile'], 'hop_length': model_hop_length(model)}
            if min_note_override is not None:
                run['min_note_seconds'] = minimum
            release = dict(getattr(model, 'release_settings', {}))
            release.update(normalize_release_settings({
                'release_threshold': getattr(args, 'release_threshold', None),
                'release_ms': getattr(args, 'release_ms', None)}))
            config.update(release)
            if release:
                run['release_settings'] = release

            run.update(status='evaluating', model_config=model.config, event_policy=model_event_policy(model))
            write_json(progress, report)
            items = []
            for record in records:
                print(f"{run['name']}: {record['audio_filename']}", flush=True)
                items.append(cached_record(root, record, model, device, output, run['source_sha256'],
                                           args.smoke_seconds, frozen_files,
                                           context_seconds=context_seconds, overlap_blend=overlap_blend,
                                           chunk_seconds=chunk_seconds, cache_dir=cache_dir))
            base = model.decoding_thresholds
            baseline = score_grid(items, [base], config)
            run['baseline'] = pooled_results([(baseline, base)])
            held_out, folds = [], []
            for fold in (0, 1):
                train_items, test_items = items[fold::2], items[1-fold::2]
                coarse_grid = [v for v in candidates(base) if 'release_threshold' not in release or np.all(v.array('frame') >= release['release_threshold'])]
                coarse = score_grid(train_items, coarse_grid, config, diagnostics=False)
                chosen = Thresholds(**coarse.results('note_f1')['thresholds'])
                refined_grid = [v for v in candidates(chosen, refine=True) if 'release_threshold' not in release or np.all(v.array('frame') >= release['release_threshold'])]
                refine = score_grid(train_items, refined_grid, config, diagnostics=False)
                chosen = Thresholds(**refine.results('note_f1')['thresholds'])
                selected = score_grid(test_items, [chosen], config, collect_records=True)
                held_out.append((selected, chosen))
                folds.append({'tuning_files': [i['audio'] for i in train_items],
                              'scoring_files': [i['audio'] for i in test_items], 'thresholds': chosen.to_dict(),
                              'candidate_count': len(coarse.grid) + len(refine.grid),
                              **({'release_settings': release} if release else {})})
            bce = sum(i['frame_error'] for i in items) / sum(i['frame_elements'] for i in items)
            run.update(status='complete', calibrated={**pooled_results(held_out), 'stitched_frame_bce': bce},
                       folds=folds, inference_seconds=sum(i['inference_seconds'] for i in items),
                       cache_hits=sum(i['cache_hit'] for i in items), records=len(items),
                       per_recording=[row for selected, _ in held_out for row in selected.record_results])
            run['baseline']['stitched_frame_bce'] = bce
            del model
        except (ValueError, OSError, RuntimeError, KeyError) as error:
            run.update(status='error', reason=str(error))
        write_json(progress, report)
    if canonical:
        # A failed replacement must not erase the previous completed measurement.
        failed = []
        for index, run in enumerate(report['runs']):
            old = previous_rows.get(run_identity(run))
            if old and run['status'] != 'complete':
                failed.append(copy.deepcopy(run))
                report['runs'][index] = copy.deepcopy(old)
        if failed:
            report['failed_updates'] = failed
            print('Warning: retained earlier completed scores for failed updates: ' +
                  ', '.join(run['name'] for run in failed) + '. See failed_updates in comparison.json.', flush=True)
    rank_report(report)
    report['completed_at'] = datetime.now(timezone.utc).isoformat()
    write_comparison_outputs(output, report)
    if canonical:
        progress.unlink(missing_ok=True)
    print(f"Comparison saved: {output / 'comparison.json'}", flush=True)
    return report


def write_comparison_outputs(output, report):
    """Publish complete scores atomically, followed by their derived exports."""
    output = Path(output)
    write_json(output / 'comparison.json', report)
    with (output / 'summary.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['run', 'status', 'baseline_note_f1', 'held_out_note_f1', 'onset_f1', 'inference_seconds'])
        for run in report['runs']:
            writer.writerow([run['name'], run['status'], run.get('baseline', {}).get('note_f1'),
                             run.get('calibrated', {}).get('note_f1'), run.get('calibrated', {}).get('onset_f1'), run.get('inference_seconds')])
    (output / 'report.md').write_text('# Full-recording comparison\n\nMode: ' + report['mode'] +
        '\n\nWinner by pooled held-out note F1: ' + str(report['winner']) +
        '\n\nSee summary.csv and comparison.json for baseline, calibrated, timing and pedal results. '
        'Validation results are development evidence. Smoke results must not select production experiments.\n', encoding='utf-8')
    complete = [run for run in report['runs'] if run['status'] == 'complete']
    if complete:
        from matplotlib.figure import Figure
        fig = Figure(figsize=(max(8, len(complete) * .8), 5), layout='constrained')
        ax = fig.subplots()
        x = np.arange(len(complete))
        ax.bar(x - .18, [run['baseline']['note_f1'] for run in complete], .36, label='Stored thresholds', color='#829caf')
        ax.bar(x + .18, [run['calibrated']['note_f1'] for run in complete], .36, label='Held-out calibration', color='#096477')
        ax.set_xticks(x, [run['name'] for run in complete], rotation=35, ha='right')
        ax.set(ylabel='Note F1 (higher is better)', title='Complete-recording comparison — ' + report['mode'], ylim=(0, 1))
        ax.legend()
        fig.savefig(output / 'comparison.png', dpi=140)
