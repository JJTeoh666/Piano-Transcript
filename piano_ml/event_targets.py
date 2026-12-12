"""Shared note-event targets for windowed training and full-recording validation."""

import math
from collections.abc import Mapping

import numpy as np


LEGACY_EVENT_TARGET_MODE = "binary_two_frame"
TRIANGULAR_EVENT_TARGET_MODE = "triangular"
DEFAULT_EVENT_TARGET_HALF_WIDTH = 0.04
EVENT_TARGET_MODES = (LEGACY_EVENT_TARGET_MODE, TRIANGULAR_EVENT_TARGET_MODE)


def validate_event_target_policy(mode, half_width):
    if mode not in EVENT_TARGET_MODES:
        raise ValueError(f"Event target mode must be one of {EVENT_TARGET_MODES}.")
    if not isinstance(half_width, (int, float)) or not math.isfinite(half_width) or half_width <= 0:
        raise ValueError("Event target half-width must be positive and finite.")


def _field(note, name, default=None):
    return note.get(name, default) if isinstance(note, Mapping) else getattr(note, name, default)


def build_note_event_targets(frame_times, notes, *, event_target_mode=LEGACY_EVENT_TARGET_MODE,
                             event_target_half_width=DEFAULT_EVENT_TARGET_HALF_WIDTH,
                             window_start=0.0, duration=None, frames_per_second=50,
                             include_velocity=True):
    """Sample note events at absolute frame times, retaining off-window tails.

    Triangles use the original event timestamps. Overlapping events take their
    pointwise maximum; onset velocity follows the strongest contributor, with
    earlier onsets winning ties. Callers extend sustain before this function.
    """
    validate_event_target_policy(event_target_mode, event_target_half_width)
    times = np.asarray(frame_times, dtype=np.float64)
    if times.ndim != 1 or not np.isfinite(times).all() or np.any(np.diff(times) < 0):
        raise ValueError("Frame times must be a finite sorted one-dimensional array.")
    targets = {head: np.zeros((len(times), 88), dtype=np.float32) for head in ("onset", "offset")}
    if include_velocity:
        targets["velocity"] = np.zeros_like(targets["onset"])
        velocity_strength = np.zeros_like(targets["onset"])
    if not len(times):
        return targets
    if event_target_mode == LEGACY_EVENT_TARGET_MODE:
        end = window_start + duration if duration is not None else times[-1] + 1 / frames_per_second
        for note in notes:
            column = int(_field(note, "pitch")) - 21
            if not 0 <= column < 88:
                continue
            for head, time in (("onset", _field(note, "start")), ("offset", _field(note, "end"))):
                if window_start <= time < end:
                    first = min(len(times) - 1, round((time - window_start) * frames_per_second))
                    targets[head][first:first + 2, column] = 1
                    if head == "onset" and include_velocity:
                        targets["velocity"][first:first + 2, column] = _field(note, "velocity", 100) / 127
        return targets
    for note in sorted(notes, key=lambda value: _field(value, "start")):
        column = int(_field(note, "pitch")) - 21
        if not 0 <= column < 88:
            continue
        for head, time in (("onset", _field(note, "start")), ("offset", _field(note, "end"))):
            if time + event_target_half_width < times[0] or time - event_target_half_width > times[-1]:
                continue
            first = int(np.searchsorted(times, time - event_target_half_width, side="left"))
            last = int(np.searchsorted(times, time + event_target_half_width, side="right"))
            values = np.maximum(0, 1 - np.abs(times[first:last] - time) / event_target_half_width).astype(np.float32)
            # Round-off at a zero-valued support edge must not create a
            # positive target (and an otherwise unsupported AvgF pitch).
            tolerance = np.finfo(np.float32).eps
            values[values <= tolerance] = 0
            existing = targets[head][first:last, column]
            if head == "onset" and include_velocity:
                owner_strength = velocity_strength[first:last, column]
                stronger = values > owner_strength + tolerance
                targets["velocity"][first:last, column][stronger] = _field(note, "velocity", 100) / 127
                owner_strength[stronger] = values[stronger]
            np.maximum(existing, values, out=existing)
    return targets


def build_pedal_event_targets(frame_times, pedals, *, event_target_mode=LEGACY_EVENT_TARGET_MODE,
                              event_target_half_width=DEFAULT_EVENT_TARGET_HALF_WIDTH,
                              window_start=0.0, duration=None, frames_per_second=50):
    """Sample sustain-pedal down/up events, supporting triangular regression targets."""
    validate_event_target_policy(event_target_mode, event_target_half_width)
    times = np.asarray(frame_times, dtype=np.float64)
    if times.ndim != 1 or not np.isfinite(times).all() or np.any(np.diff(times) < 0):
        raise ValueError("Frame times must be a finite sorted one-dimensional array.")
    targets = {head: np.zeros((len(times), 1), dtype=np.float32) for head in ("pedal_onset", "pedal_offset")}
    if not len(times):
        return targets
    if event_target_mode == LEGACY_EVENT_TARGET_MODE:
        end = window_start + duration if duration is not None else times[-1] + 1 / frames_per_second
        event_frames = max(1, round(0.04 * frames_per_second))
        for pedal in pedals:
            for head, time in (("pedal_onset", _field(pedal, "start")), ("pedal_offset", _field(pedal, "end"))):
                if window_start <= time < end:
                    first = min(len(times) - 1, round((time - window_start) * frames_per_second))
                    targets[head][first:first + event_frames, 0] = 1
        return targets
    tolerance = np.finfo(np.float32).eps
    for pedal in sorted(pedals, key=lambda value: _field(value, "start")):
        for head, time in (("pedal_onset", _field(pedal, "start")), ("pedal_offset", _field(pedal, "end"))):
            if time + event_target_half_width < times[0] or time - event_target_half_width > times[-1]:
                continue
            first = int(np.searchsorted(times, time - event_target_half_width, side="left"))
            last = int(np.searchsorted(times, time + event_target_half_width, side="right"))
            values = np.maximum(0, 1 - np.abs(times[first:last] - time) / event_target_half_width).astype(np.float32)
            values[values <= tolerance] = 0
            existing = targets[head][first:last, 0]
            np.maximum(existing, values, out=existing)
    return targets
