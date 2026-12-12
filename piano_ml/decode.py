"""Turn frame probabilities into note events and conservative chord names."""

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks
from .thresholds import Thresholds

from .model import HOP_LENGTH, LOW_NOTE, SAMPLE_RATE
from .timing import duration_frames, validate_hop_length
from .decoder_settings import normalize_release_settings

NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
CHORDS = {
    "major": (0, 4, 7),
    "minor": (0, 3, 7),
    "diminished": (0, 3, 6),
    "augmented": (0, 4, 8),
    "sus2": (0, 2, 7),
    "sus4": (0, 5, 7),
    "7": (0, 4, 7, 10),
    "maj7": (0, 4, 7, 11),
    "m7": (0, 3, 7, 10),
    "m7b5": (0, 3, 6, 10),
    "dim7": (0, 3, 6, 9),
}


def decoder_policy(decoder_profile: str = "legacy", hop_length: int = HOP_LENGTH) -> dict:
    """Return the fixed, JSON-safe policy used to decode note probabilities."""
    hop_length = validate_hop_length(hop_length)
    timing = {"sample_rate": SAMPLE_RATE, "hop_length": hop_length} if hop_length != HOP_LENGTH else {}
    if decoder_profile == "legacy":
        return {"profile": "legacy", **timing}
    if decoder_profile == "triangular_peaks_v1":
        return {"profile": decoder_profile,
                "onset_peak_distance_frames": max(1, duration_frames(40, hop_length)),
                "onset_consolidation_seconds": 0.06,
                "onset_consolidation_valley_ratio": 0.75,
                "onset_consolidation_order": "strongest_first_earlier_on_ties",
                "event_interpolation": "local_triangular",
                "plateau_position": "midpoint", "max_shift_frames": 0.5, **timing}
    raise ValueError("Decoder profile must be 'legacy' or 'triangular_peaks_v1'.")


class DecodeCache:
    """Reusable decisions for one audio window and many threshold combinations."""

    def __init__(self, probabilities, decoder_profile: str = "legacy", hop_length: int = HOP_LENGTH):
        self.hop_length = validate_hop_length(hop_length)
        self.decoder_profile = decoder_policy(decoder_profile, self.hop_length)["profile"]
        self.probabilities = probabilities
        frame = probabilities["frame"]
        self.support_before = duration_frames(20, self.hop_length)
        self.support_after = duration_frames(40, self.hop_length)
        padded = np.pad(frame.astype(np.result_type(frame.dtype, np.float32), copy=False),
                        ((self.support_before, self.support_after), (0, 0)), constant_values=-np.inf)
        self.start_strength = np.maximum.reduce([padded[index:index + len(frame)]
            for index in range(self.support_before + self.support_after + 1)])
        self._peaks = {}
        self._gaps = {}

    def peaks(self, head, values):
        key = (head, values)
        if key not in self._peaks:
            output = self.probabilities.get(head)
            thresholds = np.broadcast_to(np.asarray(values), (self.start_strength.shape[1],))
            self._peaks[key] = [find_peaks(np.pad(output[:, column], (1, 1)),
                height=thresholds[column], **({"distance": max(1, duration_frames(40, self.hop_length))}
                    if head == "onset" else {}))[0] - 1
                for column in range(output.shape[1])] if output is not None else [
                    np.empty(0, dtype=np.int64) for _ in range(self.start_strength.shape[1])]
        return self._peaks[key]

    def gaps(self, values, release_frames):
        key = (values, release_frames)
        if key not in self._gaps:
            inactive = self.probabilities["frame"] < np.asarray(values)
            if len(inactive) < release_frames:
                self._gaps[key] = [np.empty(0, dtype=np.int64) for _ in range(inactive.shape[1])]
                return self._gaps[key]
            confirmed = inactive[release_frames - 1:].copy()
            for shift in range(1, release_frames):
                confirmed &= inactive[release_frames - 1 - shift:len(inactive) - shift]
            self._gaps[key] = [np.flatnonzero(confirmed[:, column]) + release_frames - 1
                              for column in range(inactive.shape[1])]
        return self._gaps[key]


def _event_position(curve: np.ndarray, index: int) -> float:
    """Refine a local peak in frame units; recording borders stay on the grid."""
    if index <= 0 or index >= len(curve) - 1:
        return float(index)
    left_edge = right_edge = index
    center = float(curve[index])
    while left_edge > 0 and curve[left_edge - 1] == center:
        left_edge -= 1
    while right_edge + 1 < len(curve) and curve[right_edge + 1] == center:
        right_edge += 1
    if left_edge != right_edge:
        return float(index) if left_edge == 0 or right_edge == len(curve) - 1 else (left_edge + right_edge) / 2
    left, right = float(curve[index - 1]), float(curve[index + 1])
    denominator = 2 * (center - min(left, right))
    if not np.isfinite(denominator) or denominator <= 0:
        return float(index)
    shift = (right - left) / denominator
    return float(index) + float(np.clip(shift, -0.5, 0.5)) if np.isfinite(shift) else float(index)


def _accepted_onsets(curve: np.ndarray, candidates, start_strength: np.ndarray,
                     frame_threshold: float, hop_length: int = HOP_LENGTH) -> list[int]:
    """Consolidate supported shallow duplicates without transitive merging."""
    supported = [int(index) for index in candidates if start_strength[index] >= frame_threshold]
    accepted = set()
    radius = int(np.floor(0.06 * SAMPLE_RATE / hop_length + 1e-9))
    for index in sorted(supported, key=lambda position: (-float(curve[position]), position)):
        duplicate = False
        for previous in range(index - radius, index + radius + 1):
            if previous not in accepted:
                continue
            left, right = sorted((index, previous))
            valley = float(np.min(curve[left:right + 1]))
            if valley >= 0.75 * min(float(curve[index]), float(curve[previous])):
                duplicate = True
                break
        if not duplicate:
            accepted.add(index)
    return sorted(accepted)


def _termination_trace(note, reason, last, probabilities, column, offset_probabilities=None):
    """Opt-in explanation of the accepted ending, without altering timing."""
    note["end_reason"] = reason
    note["end_frame"] = int(last)
    curve = offset_probabilities if reason == "offset_peak" else probabilities
    strength = float(curve[last, column]) if curve is not None and 0 <= last < len(curve) else None
    note["end_strength"] = strength if strength is not None and np.isfinite(strength) else None


def _triangular_notes(probabilities, duration, values, min_note_seconds,
                      release_frames, include_details, velocity_probabilities, cache,
                      release_values=None, include_termination=False):
    """Shared cached/uncached V12.3 path; pedal decoding is handled separately."""
    hop_seconds = cache.hop_length / SAMPLE_RATE
    frame = probabilities["frame"]
    onsets = probabilities["onset"]
    onset_peaks = cache.peaks("onset", values.onset)
    offset_peaks = cache.peaks("offset", values.offset)
    confirmed_gaps = cache.gaps(values.frame if release_values is None else release_values, release_frames)
    frame_thresholds = values.array("frame")
    notes = []
    for column in range(frame.shape[1]):
        peaks = _accepted_onsets(onsets[:, column], onset_peaks[column],
                                 cache.start_strength[:, column], frame_thresholds[column], cache.hop_length)
        onset_positions = [_event_position(onsets[:, column], first) for first in peaks]
        offsets, gaps = offset_peaks[column], confirmed_gaps[column]
        for index, first in enumerate(peaks):
            limit = peaks[index + 1] if index + 1 < len(peaks) else len(frame)
            next_start = onset_positions[index + 1] * hop_seconds if index + 1 < len(peaks) else duration
            offset_index = np.searchsorted(offsets, first + 1)
            offset_frame = int(offsets[offset_index]) if offset_index < len(offsets) else limit
            gap_index = np.searchsorted(gaps, first + release_frames)
            gap_frame = int(gaps[gap_index]) if gap_index < len(gaps) else limit
            last, end_position = limit, next_start / hop_seconds
            end_reason = "repeated_strike" if index + 1 < len(peaks) else "recording_end"
            if gap_frame < limit and gap_frame < offset_frame:
                last = gap_frame - release_frames + 1
                end_position = float(last)
                end_reason = "frame_gap"
            elif offset_frame < limit:
                last = offset_frame
                end_position = _event_position(probabilities["offset"][:, column], last)
                end_reason = "offset_peak"
            start = float(np.clip(onset_positions[index] * hop_seconds, 0, duration))
            end = float(np.clip(min(end_position * hop_seconds, next_start), 0, duration))
            if end <= start or end - start + 1e-9 < min_note_seconds:
                continue
            start, end = min(round(start, 3), duration), min(round(end, 3), duration)
            if end <= start:
                continue
            note = {"pitch": column + LOW_NOTE, "start": start, "end": end}
            if include_details:
                note.update(name=pitch_name(column + LOW_NOTE),
                            confidence=round(float(frame[first:last, column].mean()), 3))
                if velocity_probabilities is not None:
                    note["velocity"] = int(np.clip(round(127 * float(velocity_probabilities[first, column])), 1, 127))
            if include_termination:
                _termination_trace(note, "recording_end" if end >= duration else end_reason,
                                   last, frame, column, probabilities.get("offset"))
            notes.append(note)
    return notes


def pitch_name(pitch: int) -> str:
    return f"{NAMES[pitch % 12]}{pitch // 12 - 1}"


def chord_name(pitches: list[int]) -> str | None:
    classes = {pitch % 12 for pitch in pitches}
    if len(classes) not in (3, 4):
        return None
    for root in sorted(classes):
        shape = {(note - root) % 12 for note in classes}
        for quality, intervals in CHORDS.items():
            if shape == set(intervals):
                return f"{NAMES[root]} {quality}"
    return None


def decode_pedal_events(probabilities: np.ndarray, duration: float,
                        onset_probabilities: np.ndarray | None = None,
                        offset_probabilities: np.ndarray | None = None,
                        hop_length: int = HOP_LENGTH,
                        interpolate_events: bool = False) -> list[dict]:
    """Decode activity with independent pedal events and a 100 ms release fallback.

    Event thresholds are fixed at onset 0.3 and offset 0.2; activity uses 0.5.
    This is used only by models that supply the additional pedal event heads.
    """
    hop_length = validate_hop_length(hop_length)
    if not len(probabilities) or duration <= 0:
        return []
    hop_seconds = hop_length / SAMPLE_RATE
    down = median_filter(probabilities[:, 0] >= 0.5,
                         size=2 * duration_frames(20, hop_length) + 1, mode="nearest")
    peak_distance = max(1, duration_frames(40, hop_length))
    support_before, support_after = duration_frames(20, hop_length), duration_frames(40, hop_length)
    onset_peaks = set(find_peaks(np.pad(onset_probabilities[:, 0], (1, 1)),
                               height=0.3, distance=peak_distance)[0] - 1) if onset_probabilities is not None else set()
    offset_peaks = set(find_peaks(np.pad(offset_probabilities[:, 0], (1, 1)),
                                height=0.2, distance=peak_distance)[0] - 1) if offset_probabilities is not None else set()
    release_frames = max(2, round(0.1 / hop_seconds))
    first = None
    first_guided = False
    inactive = 0
    intervals = []

    def finish(last, offset_peak=False):
        start_pos = (_event_position(onset_probabilities[:, 0], first)
                     if interpolate_events and first_guided and onset_probabilities is not None else float(first))
        end_pos = (_event_position(offset_probabilities[:, 0], last)
                   if interpolate_events and offset_peak and offset_probabilities is not None else float(last))
        start = float(np.clip(start_pos * hop_seconds, 0.0, duration))
        end = float(np.clip(end_pos * hop_seconds, 0.0, duration))
        if end - start + 1e-9 >= 0.06:
            intervals.append({"start": round(start, 3), "end": round(end, 3)})

    for frame, is_down in enumerate(down):
        if frame * hop_seconds >= duration:
            break
        if first is not None:
            if frame > first and frame in offset_peaks:
                finish(frame, offset_peak=True)
                first = None
                first_guided = False
                inactive = 0
            else:
                inactive = 0 if is_down else inactive + 1
                if inactive >= release_frames:
                    finish(frame - inactive + 1)
                    first = None
                    first_guided = False
                    inactive = 0
        if first is None:
            # Rising activity covers missing event peaks and pedal carry-in.
            # An offset while activity remains high cannot restart by itself.
            rising = is_down and (frame == 0 or not down[frame - 1])
            guided = frame in onset_peaks and np.any(
                probabilities[max(0, frame - support_before):frame + support_after + 1, 0] >= 0.5)
            if (rising or guided) and frame not in offset_peaks:
                first = frame
                first_guided = bool(guided)
                inactive = 0
    if first is not None:
        finish(len(probabilities))
    return intervals


def decode(probabilities: np.ndarray, duration: float, threshold: float = 0.5,
           min_note_seconds: float = 0.08, min_chord_seconds: float = 0.20,
           onset_probabilities: np.ndarray | None = None,
           offset_probabilities: np.ndarray | None = None,
           velocity_probabilities: np.ndarray | None = None,
           pedal_probabilities: np.ndarray | None = None,
           include_chords: bool = True,
           frame_threshold: float | None = None,
           onset_threshold: float | None = None,
           offset_threshold: float | None = None,
           release_frames: int = 2, _cache: DecodeCache | None = None,
           include_details: bool = True,
           pedal_onset_probabilities: np.ndarray | None = None,
           pedal_offset_probabilities: np.ndarray | None = None,
           decoder_profile: str = "legacy", hop_length: int = HOP_LENGTH,
           release_threshold: float | None = None, release_ms: float | None = None,
           include_termination: bool = False,
           interpolate_pedal_events: bool = False) -> dict:
    hop_length = validate_hop_length(hop_length)
    profile = decoder_policy(decoder_profile, hop_length)["profile"]
    if _cache is not None and _cache.decoder_profile != profile:
        raise ValueError("Decode cache profile differs from the requested decoder profile.")
    if _cache is not None and _cache.hop_length != hop_length:
        raise ValueError("Decode cache timing grid differs from the requested hop length.")
    if profile != "legacy" and (not np.isfinite(duration) or duration < 0):
        raise ValueError("Recording duration must be finite and nonnegative.")
    values = Thresholds(frame=threshold, onset=threshold).override(
        frame=frame_threshold, onset=onset_threshold, offset=offset_threshold)
    frame_values, onset_values, offset_values = (values.array(head) for head in ("frame", "onset", "offset"))
    if not np.isfinite(min_note_seconds) or min_note_seconds < 0:
        raise ValueError("Threshold must be between 0 and 1 and minimum duration nonnegative.")
    if not isinstance(release_frames, int) or release_frames < 2:
        raise ValueError("Release persistence must be at least two frames.")
    release_settings = normalize_release_settings(dict(release_threshold=release_threshold, release_ms=release_ms))
    if not isinstance(include_termination, bool):
        raise ValueError("include_termination must be a boolean switch.")
    if release_threshold is not None and np.any(release_threshold > frame_values):
        raise ValueError("Release threshold must not exceed the frame/start-support threshold.")
    release_values = frame_values if release_threshold is None else np.full_like(frame_values, release_threshold)
    release_key = values.frame if release_threshold is None else float(release_threshold)
    if release_ms is not None:
        release_frames = duration_frames(release_settings["release_ms"], hop_length)
    hop_seconds = hop_length / SAMPLE_RATE
    median_size = 2 * duration_frames(20, hop_length) + 1
    support_before, support_after = duration_frames(20, hop_length), duration_frames(40, hop_length)
    active = median_filter(probabilities >= frame_values, size=(median_size, 1), mode="nearest") if onset_probabilities is None else None
    cached_peaks = _cache.peaks("onset", values.onset) if _cache is not None and onset_probabilities is not None else None
    cached_offsets = _cache.peaks("offset", values.offset) if cached_peaks is not None else None
    cached_gaps = _cache.gaps(release_key, release_frames) if cached_peaks is not None else None
    notes = []
    if profile == "triangular_peaks_v1" and onset_probabilities is not None:
        predictions = {"frame": probabilities, "onset": onset_probabilities}
        if offset_probabilities is not None:
            predictions["offset"] = offset_probabilities
        cache = _cache if _cache is not None else DecodeCache(predictions, profile, hop_length)
        notes = _triangular_notes(predictions, duration, values, min_note_seconds,
                                  release_frames, include_details, velocity_probabilities, cache,
                                  release_key, include_termination)
    for column in range(probabilities.shape[1]) if profile == "legacy" or onset_probabilities is None else ():
        threshold = frame_values[column]
        if onset_probabilities is not None:
            # Peaks split repeated strikes even when frame activity stays high.
            peaks = cached_peaks[column] if cached_peaks is not None else find_peaks(
                np.pad(onset_probabilities[:, column], (1, 1)), height=onset_values[column],
                distance=max(1, duration_frames(40, hop_length)))[0] - 1
            if cached_offsets is not None:
                offsets = cached_offsets[column]
            elif offset_probabilities is not None:
                offsets = set(find_peaks(np.pad(offset_probabilities[:, column], (1, 1)),
                                        height=offset_values[column])[0] - 1)
            else:
                offsets = set()
            for index, first in enumerate(peaks):
                allowed = (_cache.start_strength[first, column] >= threshold if cached_peaks is not None else
                           np.any(probabilities[max(0, first - support_before):first + support_after + 1, column] >= threshold))
                if not allowed:
                    continue
                limit = int(peaks[index + 1]) if index + 1 < len(peaks) else len(probabilities)
                last = limit
                end_reason = "repeated_strike" if index + 1 < len(peaks) else "recording_end"
                if cached_peaks is not None:
                    offset_index = np.searchsorted(offsets, first + 1)
                    offset_frame = int(offsets[offset_index]) if offset_index < len(offsets) else limit
                    gaps = cached_gaps[column]
                    gap_index = np.searchsorted(gaps, first + release_frames)
                    gap_frame = int(gaps[gap_index]) if gap_index < len(gaps) else limit
                    # An offset wins if it coincides with silence confirmation,
                    # matching the frame-by-frame decoder's decision order.
                    if gap_frame < limit and gap_frame < offset_frame:
                        last = gap_frame - release_frames + 1
                        end_reason = "frame_gap"
                    elif offset_frame < limit:
                        last = offset_frame
                        end_reason = "offset_peak"
                else:
                    inactive = 0
                    for frame in range(first + 1, limit):
                        if frame in offsets:
                            last = frame
                            end_reason = "offset_peak"
                            break
                        inactive = inactive + 1 if probabilities[frame, column] < release_values[column] else 0
                        if inactive >= release_frames:
                            last = frame - inactive + 1
                            end_reason = "frame_gap"
                            break
                start, end = first * hop_seconds, min(last * hop_seconds, duration)
                if end - start + 1e-9 >= min_note_seconds:
                    note = {"pitch": column + LOW_NOTE, "start": round(start, 3), "end": round(end, 3)}
                    if include_details:
                        note.update(name=pitch_name(column + LOW_NOTE),
                                    confidence=round(float(probabilities[first:last, column].mean()), 3))
                    if include_details and velocity_probabilities is not None:
                        note["velocity"] = int(np.clip(round(127 * float(velocity_probabilities[first, column])), 1, 127))
                    if include_termination:
                        _termination_trace(note, "recording_end" if end >= duration else end_reason,
                                           last, probabilities, column, offset_probabilities)
                    notes.append(note)
            continue
        if release_settings:
            # Frame-only checkpoints can opt into the same start/hold hysteresis.
            # The unchanged branch below preserves historical median-only output.
            first, inactive = None, 0
            intervals = []
            for frame in range(len(probabilities)):
                if frame * hop_seconds >= duration:
                    break
                if first is None:
                    if active[frame, column]:
                        first, inactive = frame, 0
                else:
                    inactive = inactive + 1 if probabilities[frame, column] < release_values[column] else 0
                    if inactive >= release_frames:
                        intervals.append((first, frame - inactive + 1, "frame_gap"))
                        first, inactive = None, 0
            if first is not None:
                intervals.append((first, len(probabilities), "recording_end"))
            for first, last, reason in intervals:
                start, end = first * hop_seconds, min(last * hop_seconds, duration)
                if end - start >= min_note_seconds:
                    pitch = column + LOW_NOTE
                    note = {"pitch": pitch, "name": pitch_name(pitch),
                            "start": round(start, 3), "end": round(end, 3),
                            "confidence": round(float(probabilities[first:last, column].mean()), 3)}
                    if include_termination:
                        _termination_trace(note, reason, last, probabilities, column)
                    notes.append(note)
            continue
        changes = np.diff(np.pad(active[:, column].astype(np.int8), (1, 1)))
        for first, last in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
            start = first * hop_seconds
            end = min(last * hop_seconds, duration)
            if end - start >= min_note_seconds:
                pitch = column + LOW_NOTE
                note = {"pitch": pitch, "name": pitch_name(pitch),
                        "start": round(start, 3), "end": round(end, 3),
                        "confidence": round(float(probabilities[first:last, column].mean()), 3)}
                if include_termination:
                    _termination_trace(note, "recording_end" if end >= duration else "frame_gap",
                                       last, probabilities, column)
                notes.append(note)
    notes.sort(key=lambda item: (item["start"], item["pitch"]))
    # Derive chords from the cleaned note events, not from single noisy frames.
    chords = []
    current = None
    segment_start = 0
    for frame in range(len(probabilities) + 1) if include_chords else ():
        time = frame * hop_seconds
        pitches = [item["pitch"] for item in notes if item["start"] <= time < item["end"]] if frame < len(probabilities) else []
        name = chord_name(pitches)
        if name != current:
            if current is not None:
                start = segment_start * hop_seconds
                end = min(time, duration)
                if end - start >= min_chord_seconds:
                    chords.append({"name": current, "start": round(start, 3), "end": round(end, 3)})
            current = name
            segment_start = frame
    result = {"notes": notes, "chords": chords}
    if include_details and pedal_probabilities is not None:
        if pedal_onset_probabilities is not None or pedal_offset_probabilities is not None:
            result["pedals"] = decode_pedal_events(pedal_probabilities, duration,
                pedal_onset_probabilities, pedal_offset_probabilities, hop_length,
                interpolate_events=interpolate_pedal_events)
            return result
        down = median_filter(pedal_probabilities[:, 0] >= 0.5, size=median_size, mode="nearest")
        changes = np.diff(np.pad(down.astype(np.int8), (1, 1)))
        result["pedals"] = [{"start": round(first * hop_seconds, 3),
                             "end": round(min(last * hop_seconds, duration), 3)}
                            for first, last in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1))
                            if min(last * hop_seconds, duration) - first * hop_seconds >= 0.06]
    return result


def decode_outputs(probabilities: dict[str, np.ndarray], duration: float,
                   threshold: float, min_note_seconds: float | None = None,
                   include_chords: bool = True, frame_threshold: float | None = None,
                   onset_threshold: float | None = None, offset_threshold: float | None = None,
                   release_frames: int = 2, _cache: DecodeCache | None = None,
                   include_details: bool = True, decoder_profile: str = "legacy",
                   hop_length: int = HOP_LENGTH,
                   release_threshold: float | None = None, release_ms: float | None = None,
                   include_termination: bool = False,
                   interpolate_pedal_events: bool = False) -> dict:
    return decode(probabilities["frame"], duration, threshold,
                  min_note_seconds=(0.02 if "onset" in probabilities else 0.08)
                  if min_note_seconds is None else min_note_seconds,
                  include_chords=include_chords,
                  frame_threshold=frame_threshold, onset_threshold=onset_threshold,
                  offset_threshold=offset_threshold,
                  release_frames=release_frames,
                  _cache=_cache, include_details=include_details, decoder_profile=decoder_profile,
                  hop_length=hop_length,
                  release_threshold=release_threshold, release_ms=release_ms,
                  include_termination=include_termination,
                  interpolate_pedal_events=interpolate_pedal_events,
                  **{f"{key}_probabilities": value for key, value in probabilities.items() if key != "frame"})
