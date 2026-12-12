"""Explicit, cached validation diagnostics at fixed recording-wide levels."""

import csv
import math
from pathlib import Path

import numpy as np

from .comparison import cached_record, fingerprint, score_grid, write_json
from .data import load_records
from .event_targets import build_note_event_targets
from .inference import get_device, inference_chunk_seconds, inference_context, load_model
from .model import model_config, SAMPLE_RATE
from .policies import model_event_policy, target_policy_options
from .timing import model_hop_length


def evaluate_volume_stress(args):
    levels = args.volume_stress_db
    if (not args.full_recordings or args.split != 'validation'
            or getattr(args, 'tune_thresholds', False) or args.calibrate_output):
        raise ValueError('Volume stress requires complete validation recordings and no threshold tuning/calibration.')
    if not levels or any(not math.isfinite(v) or not -120 <= v <= 0 for v in levels):
        raise ValueError('Volume stress levels must be finite attenuations between -120 and 0 dB.')
    overrides = ('threshold', 'thresholds', 'calibration_values',
                 *(f'{head}_{suffix}' for head in ('frame', 'onset', 'offset') for suffix in ('threshold', 'thresholds')))
    if any(getattr(args, key, None) is not None for key in overrides):
        raise ValueError('Volume stress uses stored thresholds; omit threshold overrides and grids.')
    output = Path(args.output or 'diagnostics/volume-stress/report.json').resolve()
    csv_output = output.with_suffix('.csv')
    checkpoint = Path(args.checkpoint).resolve()
    if output == checkpoint or csv_output == checkpoint or output == csv_output:
        raise ValueError('Volume stress JSON, CSV and checkpoint paths must be distinct.')
    if getattr(args, 'pitch_output', None):
        raise ValueError('Volume stress writes a summary CSV; omit --pitch-output.')
    device = get_device(args.device)
    model = load_model(checkpoint, device)
    root = Path(args.data)
    records = load_records(root, 'validation')
    if args.max_files is not None:
        records = records[:args.max_files]
    policy = model_event_policy(model)
    hop = model_hop_length(model)
    context = inference_context(model, getattr(args, 'context_seconds', None))
    chunk_seconds = inference_chunk_seconds(model, getattr(args, 'chunk_seconds', None))
    blend = getattr(args, 'overlap_blend', 'crop')
    config = dict(minimum=args.min_note_seconds if args.min_note_seconds is not None else model.min_note_seconds,
                  release_frames=model_config(model).get('release_frames', 2),
                  decoder_profile=policy['decoder_profile'], hop_length=hop)
    from .decoder_settings import normalize_release_settings
    release = dict(getattr(model, 'release_settings', {}))
    release.update(normalize_release_settings({'release_threshold': getattr(args, 'release_threshold', None),
                                               'release_ms': getattr(args, 'release_ms', None)}))
    config.update(release)
    source_hash = fingerprint(checkpoint)
    cache_root = output.parent / (output.stem + '-probabilities')
    cache_root.mkdir(parents=True, exist_ok=True)
    results = []
    for level in dict.fromkeys(levels):
        items = []
        velocity_error = velocity_elements = 0
        for index, record in enumerate(records, 1):
            print(f'Volume {level:g} dB: recording {index}/{len(records)}', flush=True)
            item = cached_record(root, record, model, device, cache_root, source_hash,
                                 input_gain_db=level, context_seconds=context, overlap_blend=blend, chunk_seconds=chunk_seconds)
            items.append(item)
            with np.load(item['cache'], allow_pickle=False) as archive:
                if 'velocity' in archive:
                    targets = build_note_event_targets(np.arange(len(archive['velocity'])) * hop / SAMPLE_RATE,
                        item['reference'], **target_policy_options(policy))
                    mask = targets['onset']
                    velocity_error += float(((archive['velocity'] - targets['velocity']) ** 2 * mask).sum())
                    velocity_elements += float(mask.sum())
        calibration = score_grid(items, [model.decoding_thresholds], config)
        metrics = calibration.results('note_f1')
        metrics.pop('per_pitch_notes', None)
        metrics.pop('threshold_curve', None)
        elements = sum(item['frame_elements'] for item in items)
        results.append(dict(input_gain_db=float(level), **metrics,
            stitched_frame_bce=sum(item['frame_error'] for item in items) / elements if elements else None,
            velocity_mse=velocity_error / velocity_elements if velocity_elements else None,
            inference_seconds=sum(item['inference_seconds'] for item in items),
            cache_hits=sum(item['cache_hit'] for item in items)))
    report = dict(mode='volume_stress', split='validation', model_version=getattr(model, 'model_version', None),
        architecture=model.architecture, checkpoint=str(checkpoint), checkpoint_sha256=source_hash,
        thresholds=model.decoding_thresholds.to_dict(), event_policy=policy,
        recordings=len(records), validation_files=[r['audio_filename'] for r in records],
        inference_config=dict(chunk_seconds=chunk_seconds, context_seconds=context, overlap_blend=blend, quiet_normalization=False,
                              **({'release_settings': release} if release else {})), results=results)
    write_json(output, report)
    fields = ['input_gain_db', 'note_precision', 'note_recall', 'note_f1', 'onset_f1', 'offset_mae_ms',
              'pedal_f1', 'velocity_mse', 'stitched_frame_bce', 'inference_seconds', 'cache_hits']
    with csv_output.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in results:
            values = {key: row.get(key) for key in fields}
            values['offset_mae_ms'] = row.get('timing', {}).get('offset', {}).get('mae_ms')
            values['pedal_f1'] = row.get('pedal_metrics', {}).get('activity', {}).get('f1')
            writer.writerow(values)
    print(f'Volume diagnostics: {output}', flush=True)
    return report
