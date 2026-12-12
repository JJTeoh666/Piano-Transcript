"""Data structures shared by the sheet-music quantizer, engraver and MusicXML writer."""

import math
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

# Ticks per quarter note. 24 holds 32nds (3), 16ths (6), eighth triplets (8) and 8ths (12).
DIVISIONS = 24
GRIDS = ("8th", "16th", "16th + triplets", "32nd", "32nd + triplets")
# How the tracked beats are refined from the notes before quantizing (see sheet/refit.py).
BEAT_REFITS = ("off", "iterative", "sequential")
# Labels for the beat refit choice in the app.
BEAT_REFIT_LABELS = {"off": "Off", "iterative": "Iterative refit", "sequential": "Sequential refit"}
TIME_SIGNATURES = ((2, 4), (3, 4), (4, 4), (2, 2), (3, 8), (6, 8), (9, 8), (12, 8))


@dataclass
class ScoreSettings:
    bpm: float = 120.0
    key_fifths: int = 0
    mode: str = "major"
    time_signature: tuple[int, int] = (4, 4)
    offset_seconds: float = 0.0
    grid: str = "32nd + triplets"
    hand_split: int = 60
    min_note_ms: float = 20.0
    min_velocity: int = 0
    title: str = "Piano transcription"
    # Tracked beat times (seconds). When given, the grid follows them (rubato) instead of a
    # constant tempo; ``bpm`` then chooses the beat level (e.g. double it to use half beats).
    beat_times: tuple[float, ...] = ()
    # Under the sustain pedal, write each note only until the next note in its hand
    # (the pedal holds the sound) instead of as long tied notes in a second voice.
    pedal_simplify: bool = True
    # Let note ends move up to one grid step to the end that needs the fewest tied values.
    simplify_durations: bool = True
    # Optional per-note neural hand assignments (start_s, pitch, hand: 0=RH, 1=LH), e.g. from PM2S.
    hands: tuple[tuple[float, int, int], ...] = ()
    # Optional time-varying local key-signature segments (start_s, fifths) for modulation-aware spelling.
    key_changes: tuple[tuple[float, int], ...] = ()
    # Tempo-constraint strength used during beat/bar analysis (0 = off, 1 = default, 2 = strict).
    constraint_weight: float = 1.0
    # Refine tracked beats from the played notes before snapping: "off", "iterative"
    # (whole-piece snap-and-refit) or "sequential" (snap-and-update from the start).
    beat_refit: str = "off"

    def validate(self) -> None:
        if not 20 <= self.bpm <= 300:
            raise ValueError("Tempo must be between 20 and 300 BPM.")
        if not -7 <= self.key_fifths <= 7 or self.mode not in ("major", "minor"):
            raise ValueError("Choose a key from the list.")
        if tuple(self.time_signature) not in TIME_SIGNATURES:
            raise ValueError("Choose a time signature from the list.")
        if self.grid not in GRIDS:
            raise ValueError("Choose a rhythm grid from the list.")
        if not 21 <= self.hand_split <= 108:
            raise ValueError("Hand split must be a piano key (A0 to C8).")
        if not 0 <= self.min_note_ms <= 1000 or not 0 <= self.min_velocity <= 127:
            raise ValueError("Minimum note length or velocity is out of range.")
        if not 0.0 <= self.constraint_weight <= 20.0:
            raise ValueError("Tempo constraint weight must be between 0.0 and 20.0.")
        if self.beat_refit not in BEAT_REFITS:
            raise ValueError("Choose a beat refit mode from the list.")

    @property
    def compound(self) -> bool:
        numerator, denominator = self.time_signature
        return denominator == 8 and numerator % 3 == 0

    @property
    def bar_ticks(self) -> int:
        numerator, denominator = self.time_signature
        return numerator * DIVISIONS * 4 // denominator

    @property
    def beat_ticks(self) -> int:
        """Rhythmic grouping unit: a quarter, or a dotted quarter in compound meter."""
        return DIVISIONS * 3 // 2 if self.compound else DIVISIONS

    @property
    def seconds_per_tick(self) -> float:
        return 60.0 / self.bpm / DIVISIONS

    @property
    def beat_bpm(self) -> float:
        """Beats (of ``beat_ticks``) per minute."""
        return self.bpm * DIVISIONS / self.beat_ticks


# Beat-level changes the tracked beats can follow: halves/doubles, thirds/triples, and 3:2 (simple <-> compound).
SIMPLE_RATIOS = [Fraction(n, d) for n, d in ((1, 1), (2, 1), (1, 2), (3, 1), (1, 3), (4, 1), (1, 4), (3, 2), (2, 3))]


class TimeMap:
    """Maps performance seconds to score ticks: a constant tempo or a tracked beat list."""

    def __init__(self, settings: ScoreSettings) -> None:
        self.beat_ticks = settings.beat_ticks
        self.shift = 0  # ticks added (pickup bars in front)
        self.beats = self._beats(settings)
        if self.beats is None:
            self.origin = settings.offset_seconds
            self.per_tick = settings.seconds_per_tick
        else:
            self.origin = int(np.argmin(np.abs(self.beats - settings.offset_seconds)))

    @staticmethod
    def _beats(settings: ScoreSettings) -> np.ndarray | None:
        beats = np.asarray(settings.beat_times, dtype=float)
        if len(beats) < 4 or np.any(np.diff(beats) <= 0):
            return None
        tracked = 60.0 / float(np.median(np.diff(beats)))
        ratio = settings.beat_bpm / tracked
        best = min(SIMPLE_RATIOS, key=lambda value: abs(math.log(ratio / float(value))))
        if abs(math.log(ratio / float(best))) > 0.04:
            return None  # tempo set by hand: use it as a constant tempo
        if best.numerator > 1:  # subdivide each beat
            steps = best.numerator
            parts = [beats[i] + (beats[i + 1] - beats[i]) * k / steps
                     for i in range(len(beats) - 1) for k in range(steps)]
            beats = np.array(parts + [beats[-1]])
        if best.denominator > 1:  # merge beats, keeping the one at the first downbeat
            anchor = int(np.argmin(np.abs(beats - settings.offset_seconds)))
            beats = beats[anchor % best.denominator::best.denominator]
        return beats if len(beats) >= 2 else None

    @property
    def follows_beats(self) -> bool:
        return self.beats is not None

    def ticks(self, seconds) -> np.ndarray:
        seconds = np.asarray(seconds, dtype=float)
        if self.beats is None:
            return (seconds - self.origin) / self.per_tick + self.shift
        beats = self.beats
        index = np.interp(seconds, beats, np.arange(len(beats)))
        before = seconds < beats[0]
        after = seconds > beats[-1]
        index = np.where(before, (seconds - beats[0]) / (beats[1] - beats[0]), index)
        index = np.where(after, len(beats) - 1 + (seconds - beats[-1]) / (beats[-1] - beats[-2]), index)
        return (index - self.origin) * self.beat_ticks + self.shift

    def seconds(self, ticks) -> np.ndarray:
        ticks = np.asarray(ticks, dtype=float) - self.shift
        if self.beats is None:
            return self.origin + ticks * self.per_tick
        beats = self.beats
        index = ticks / self.beat_ticks + self.origin
        inside = np.interp(index, np.arange(len(beats)), beats)
        before = beats[0] + index * (beats[1] - beats[0])
        after = beats[-1] + (index - len(beats) + 1) * (beats[-1] - beats[-2])
        return np.where(index < 0, before, np.where(index > len(beats) - 1, after, inside))

    def quarter_bpm_at(self, tick: float) -> float:
        """Local tempo (quarter notes per minute) around ``tick``."""
        span = self.beat_ticks
        seconds = float(self.seconds(tick + span) - self.seconds(tick))
        return 60.0 * span / DIVISIONS / seconds if seconds > 0 else 0.0


@dataclass
class QNote:
    """A note snapped to the rhythmic grid, in absolute ticks."""
    pitch: int
    start: int
    end: int
    velocity: int = 80
    hand: int | None = None  # 0 = right hand, 1 = left hand, None = heuristic split


@dataclass
class Spelled:
    pitch: int
    step: str
    alter: int
    octave: int
    accidental: str | None = None  # sharp, flat, natural, double-sharp, flat-flat

    @property
    def diatonic(self) -> int:
        return self.octave * 7 + "CDEFGAB".index(self.step)


@dataclass
class Event:
    """One notated note, chord or rest inside a measure."""
    offset: int
    duration: int
    pitches: list[int]
    note_type: str
    dots: int = 0
    triplet: bool = False
    tuplet: str | None = None          # start / stop for the triplet bracket
    ties_in: set[int] = field(default_factory=set)
    ties_out: set[int] = field(default_factory=set)
    beams: list[str] = field(default_factory=list)  # per beam level
    spelled: list[Spelled] = field(default_factory=list)
    measure_rest: bool = False
    hidden: bool = False
    velocity: int = 80

    @property
    def is_rest(self) -> bool:
        return not self.pitches


@dataclass
class Measure:
    number: int
    start: int
    length: int
    # Metrical position of this measure's first tick inside a full bar (non-zero only for a pickup).
    phase: int = 0
    # (staff, voice) -> events; staff 1 is treble (right hand), 2 is bass.
    voices: dict[tuple[int, int], list[Event]] = field(default_factory=dict)


@dataclass
class Score:
    settings: ScoreSettings
    measures: list[Measure]
    offset_seconds: float
    pedals: list[tuple[int, int]] = field(default_factory=list)
    triplet_beats: set[int] = field(default_factory=set)
    dropped_notes: int = 0
    time_map: TimeMap | None = None

    def tick_seconds(self, tick: float) -> float:
        if self.time_map is not None:
            return float(self.time_map.seconds(tick))
        return self.offset_seconds + tick * self.settings.seconds_per_tick

    def seconds_tick(self, seconds: float) -> float:
        if self.time_map is not None:
            return float(self.time_map.ticks(seconds))
        return (seconds - self.offset_seconds) / self.settings.seconds_per_tick

    @property
    def note_count(self) -> int:
        """Number of struck notes (tied continuations are not counted again)."""
        return sum(len(set(event.pitches) - event.ties_in) for measure in self.measures
                   for events in measure.voices.values() for event in events)
