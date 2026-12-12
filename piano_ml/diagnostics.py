"""Timing and pedal diagnostics; independent of checkpoint selection."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from .metrics import precision_recall_f1, interior_notes
from .decode import decode_pedal_events


def onset_pairs(reference, predicted, tolerance=.05):
    """Maximum cardinality, then minimum total onset error; stable original indices."""
    if not reference or not predicted:
        return []
    errors = np.abs(np.array([n['start'] for n in reference])[:, None]
                    - np.array([n['start'] for n in predicted])[None, :])
    valid = errors <= tolerance + 1e-9
    if 'pitch' in reference[0]:
        valid &= np.array([n['pitch'] for n in reference])[:, None] == np.array([n['pitch'] for n in predicted])[None, :]
    n, m = errors.shape
    cost = np.full((n + m, n + m), n + m + 10., dtype=np.float64)
    cost[:n, m:] = 1
    cost[n:, :m] = 1
    cost[n:, m:] = 0
    # The sum of all valid errors is < 1, so cardinality dominates distance.
    cost[:n, :m] = np.where(valid, errors / (tolerance * (min(n, m) + 1)), n + m + 10.)
    a, b = linear_sum_assignment(cost)
    return [(int(i), int(j)) for i, j in zip(a, b) if i < n and j < m and valid[i, j]]


def error_summary(values):
    a = np.asarray(values, dtype=np.float64) * 1000
    return {"count": len(a), "mae_ms": float(np.abs(a).mean()) if len(a) else None,
            "median_absolute_ms": float(np.median(np.abs(a))) if len(a) else None,
            "p90_absolute_ms": float(np.percentile(np.abs(a), 90)) if len(a) else None,
            "bias_ms": float(a.mean()) if len(a) else None}


def note_pair_diagnostics(reference, predicted, duration, window=False):
    """Inspect onset-constrained pairs without changing official note matching.

    A note can have an accurate strike and an inaccurate ending. These rows make
    that distinction explicit; their pairing is not a replacement for the maximum
    onset-plus-offset matching used by the recognition metrics.
    """
    refs = list(enumerate(reference))
    preds = list(enumerate(predicted))
    if window:
        cut = [n for n in reference if n['end'] > duration - .1]
        eligible = {id(n) for n in interior_notes(reference, duration)}
        refs = [(i, n) for i, n in refs if id(n) in eligible]
        preds = [(i, n) for i, n in preds if .1 <= n['start'] < duration - .1
                 and not any(n['pitch'] == c['pitch'] and abs(n['start'] - c['start']) <= .05 for c in cut)]
    matched_ref, matched_pred, rows = set(), set(), []

    def row_for(ref_index, ref, pred_index=None, pred=None):
        pitch = int((ref or pred)['pitch'])
        censored = bool(ref is not None and ref['end'] >= duration - 1e-9)
        answer = {'reference_index': ref_index, 'predicted_index': pred_index, 'pitch': pitch,
                  'pitch_range': 'bass' if pitch <= 47 else 'middle' if pitch <= 83 else 'treble',
                  'reference_start': ref['start'] if ref else None,
                  'reference_end': ref['end'] if ref else None,
                  'reference_duration_seconds': ref['end'] - ref['start'] if ref else None,
                  'reference_velocity': ref.get('velocity') if ref else None,
                  'predicted_start': pred['start'] if pred else None,
                  'predicted_end': pred['end'] if pred else None,
                  'end_reason': pred.get('end_reason', 'unrecorded') if pred else None,
                  'end_frame': pred.get('end_frame') if pred else None,
                  'end_strength': pred.get('end_strength') if pred else None,
                  'offset_censored': censored,
                  'onset_error_ms': None, 'offset_error_ms': None, 'duration_error_ms': None,
                  'offset_within_tolerance': None,
                  'match_status': 'missed_onset' if pred is None else 'unmatched_prediction' if ref is None else 'matched_onset'}
        if ref is not None and pred is not None:
            answer['onset_error_ms'] = 1000 * (pred['start'] - ref['start'])
            if not censored:
                answer['offset_error_ms'] = 1000 * (pred['end'] - ref['end'])
                answer['duration_error_ms'] = 1000 * ((pred['end'] - pred['start']) - (ref['end'] - ref['start']))
                answer['offset_within_tolerance'] = abs(pred['end'] - ref['end']) <= max(.05, .2 * (ref['end'] - ref['start'])) + 1e-9
                answer['match_status'] = 'matched_note' if answer['offset_within_tolerance'] else 'matched_onset_wrong_offset'
        return answer

    for pitch in sorted({int(n['pitch']) for _, n in refs} | {int(n['pitch']) for _, n in preds}):
        a = [(i, n) for i, n in refs if int(n['pitch']) == pitch]
        b = [(i, n) for i, n in preds if int(n['pitch']) == pitch]
        for i, j in onset_pairs([n for _, n in a], [n for _, n in b]):
            ri, ref = a[i]; pi, pred = b[j]
            matched_ref.add(ri); matched_pred.add(pi)
            rows.append(row_for(ri, ref, pi, pred))
    rows.extend(row_for(i, n) for i, n in refs if i not in matched_ref)
    rows.extend(row_for(None, None, i, n) for i, n in preds if i not in matched_pred)
    return sorted(rows, key=lambda row: (row['reference_start'] if row['reference_start'] is not None else row['predicted_start'],
                                         row['pitch'], row['reference_index'] if row['reference_index'] is not None else -1))


def note_breakdowns(rows):
    """Reference-defined groups, with explicit coverage rather than invented FP.

    Quiet means MIDI velocity <=40, a dynamics proxy rather than measured acoustic
    loudness. Unmatched predictions have no reference velocity or duration, so
    quiet/long-note precision is deliberately not reported.
    """
    predicates = {'bass': lambda r: r['pitch'] <= 47,
                  'middle': lambda r: 48 <= r['pitch'] <= 83,
                  'treble': lambda r: r['pitch'] >= 84,
                  'long_notes': lambda r: (r.get('reference_duration_seconds') or 0) >= 1.,
                  'quiet_velocity_le_40': lambda r: r.get('reference_velocity') is not None and r['reference_velocity'] <= 40}
    groups = {}
    for name, predicate in predicates.items():
        selected = [r for r in rows if r.get('reference_index') is not None and predicate(r)]
        matched = [r for r in selected if r.get('predicted_index') is not None]
        offsets = [r for r in matched if r.get('offset_error_ms') is not None]
        correct = sum(r['offset_within_tolerance'] is True for r in offsets)
        groups[name] = {'reference_notes': len(selected), 'onset_matched_notes': len(matched),
            'observed_offset_pairs': len(offsets), 'offset_accurate_pairs': correct,
            'onset_match_coverage': len(matched) / len(selected) if selected else None,
            'onset_pair_offset_accuracy': correct / len(offsets) if offsets else None,
            'offset': error_summary([r['offset_error_ms'] / 1000 for r in offsets]),
            'duration': error_summary([r['duration_error_ms'] / 1000 for r in offsets]),
            'pairing': 'maximum_onset_matches_then_minimum_onset_error'}
    return groups


class EventDiagnostics:
    def __init__(self):
        self.errors = {head: [] for head in ('onset', 'offset', 'duration')}
        self.reference_count = self.predicted_count = self.matched = 0
        self.pedal_counts = {head: np.zeros(3, np.int64) for head in ('activity', 'down', 'up')}
        self.pedal_recordings = 0
        self.pedal_event_recordings = 0

    def add_notes(self, reference, predicted, duration, window=False):
        if window:
            cut = [n for n in reference if n['end'] > duration - .1]
            reference = interior_notes(reference, duration)
            predicted = [n for n in predicted if .1 <= n['start'] < duration - .1
                         and not any(n['pitch'] == c['pitch'] and abs(n['start'] - c['start']) <= .05 for c in cut)]
        self.reference_count += len(reference)
        self.predicted_count += len(predicted)
        # Work per pitch to bound the assignment matrix on complete performances.
        for pitch in sorted({n['pitch'] for n in reference}):
            ref = [n for n in reference if n['pitch'] == pitch]
            pred = [n for n in predicted if n['pitch'] == pitch]
            pairs = onset_pairs(ref, pred)
            self.matched += len(pairs)
            for i, j in pairs:
                a, b = ref[i], pred[j]
                self.errors['onset'].append(b['start'] - a['start'])
                if a['end'] >= duration - 1e-9:
                    continue  # A recording-end truncation is not an observed release.
                self.errors['offset'].append(b['end'] - a['end'])
                self.errors['duration'].append((b['end'] - b['start']) - (a['end'] - a['start']))

    def add_pedals(self, probabilities, truth, duration, hop_length, reference=None, window=False):
        if 'pedal' not in probabilities or truth is None:
            return
        self.pedal_recordings += 1
        target = np.asarray(truth).reshape(-1) >= .5
        active = np.asarray(probabilities['pedal']).reshape(-1) >= .5
        self.pedal_counts['activity'] += [np.sum(active & target), np.sum(active & ~target), np.sum(~active & target)]
        if reference is None:
            return
        self.pedal_event_recordings += 1
        predicted = decode_pedal_events(probabilities['pedal'], duration, probabilities.get('pedal_onset'),
                                        probabilities.get('pedal_offset'), hop_length)
        for name, key in (('down', 'start'), ('up', 'end')):
            a = [{'start': n[key]} for n in reference if 0 <= n[key] < duration
                 and (not window or .1 <= n[key] < duration - .1)]
            b = [{'start': n[key]} for n in predicted if 0 <= n[key] < duration
                 and (not window or .1 <= n[key] < duration - .1)]
            matches = len(onset_pairs(a, b))
            self.pedal_counts[name] += [matches, len(b) - matches, len(a) - matches]

    def merge(self, other):
        for head in self.errors:
            self.errors[head].extend(other.errors[head])
        for head in self.pedal_counts:
            self.pedal_counts[head] += other.pedal_counts[head]
        self.reference_count += other.reference_count
        self.predicted_count += other.predicted_count
        self.matched += other.matched
        self.pedal_recordings += other.pedal_recordings
        self.pedal_event_recordings += other.pedal_event_recordings

    def results(self):
        return {'timing': {**{key: error_summary(value) for key, value in self.errors.items()},
                'matched_notes': self.matched, 'reference_notes': self.reference_count,
                'predicted_notes': self.predicted_count,
                'matched_reference_fraction': self.matched / self.reference_count if self.reference_count else None},
                'pedal_metrics': {key: {**precision_recall_f1(*counts), 'tp': int(counts[0]),
                                  'fp': int(counts[1]), 'fn': int(counts[2])} if key == 'activity' or self.pedal_event_recordings else None
                                  for key, counts in self.pedal_counts.items()} if self.pedal_recordings else None}
