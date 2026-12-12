"""Save the fixed-threshold ByteDance reference for a full-recording report.

Run from the project root with ``python -m diagnostics.benchmark_bytedance``.
"""

import argparse
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from piano_ml import bytedance
from piano_ml.comparison import CANONICAL_DIRECTORY, fingerprint, write_json
from piano_ml.data import load_records
from piano_ml.diagnostics import EventDiagnostics
from piano_ml.metrics import PreparedNoteMatcher, precision_recall_f1
from piano_ml.midi import extend_sustain_notes, read_performance


def measure(report, root, device):
    if report.get('mode') != 'full_recordings' or not report.get('completed_at'):
        raise ValueError('Use a completed full-recording benchmark report.')
    filenames = report['validation_files']
    expected = report['validation_fingerprints']
    records = {record['audio_filename']: record['midi_filename']
               for record in load_records(root, 'validation')}
    for audio in filenames:
        for filename in (audio, records[audio]):
            if fingerprint(root / filename) != expected.get(filename):
                raise ValueError(f'Validation input differs from the saved report: {filename}')

    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = bytedance._load_model(device)
    diagnostic = EventDiagnostics()
    onset_counts = np.zeros(3, np.int64)
    note_counts = np.zeros(3, np.int64)
    inference_seconds = 0.0

    for index, audio in enumerate(filenames, 1):
        print(f'[{index}/{len(filenames)}] {audio}', flush=True)
        if device == 'cuda':
            torch.cuda.synchronize()
        start = time.perf_counter()
        samples, duration = bytedance.read_audio(root / audio)
        outputs = bytedance.predict_probabilities(samples, model, device)
        if device == 'cuda':
            torch.cuda.synchronize()
        inference_seconds += time.perf_counter() - start

        predicted, _ = bytedance.decode_probabilities(outputs, duration)
        notes, pedals = read_performance(root / records[audio])
        reference = [{'pitch': note.pitch, 'start': note.start, 'end': min(note.end, duration)}
                     for note in extend_sustain_notes(notes, pedals)
                     if 21 <= note.pitch <= 108 and note.start < duration]
        for onset, note in PreparedNoteMatcher(reference).counts(predicted).values():
            onset_counts += onset
            note_counts += note
        diagnostic.add_notes(reference, predicted, duration)

        pedal = outputs['pedal_frame_output']
        times = np.arange(len(pedal)) / bytedance.FPS
        target = np.zeros(len(times), dtype=bool)
        for interval in pedals:
            target |= (times >= interval.start) & (times < interval.end)
        diagnostic.add_pedals({'pedal': pedal}, target, duration, bytedance.SAMPLE_RATE // bytedance.FPS)

    results = diagnostic.results()
    return {
        'name': 'ByteDance',
        'source': 'https://github.com/bytedance/piano_transcription',
        'checkpoint_sha256': bytedance.MODEL_SHA256,
        'thresholds': bytedance.THRESHOLDS,
        'measured_at': datetime.now(timezone.utc).isoformat(),
        'hardware': torch.cuda.get_device_name() if device == 'cuda' else platform.processor() or 'CPU',
        'validation_files': filenames,
        'validation_fingerprints': expected,
        'metrics': {
            'note_f1': precision_recall_f1(*note_counts)['f1'],
            'onset_f1': precision_recall_f1(*onset_counts)['f1'],
            'offset_mae_ms': results['timing']['offset']['mae_ms'],
            'pedal_activity_f1': results['pedal_metrics']['activity']['f1'],
            'inference_seconds': inference_seconds,
        },
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--report', type=Path, default=CANONICAL_DIRECTORY / 'comparison.json')
    parser.add_argument('--data', type=Path, default=Path('data/maestro'))
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding='utf-8'))
    reference = measure(report, args.data, bytedance.resolve_device(args.device))
    output = args.report.with_name('bytedance-reference.json')
    write_json(output, reference)
    print(f'Saved {output}: {reference["metrics"]}', flush=True)
