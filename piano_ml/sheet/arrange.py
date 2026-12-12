"""Turn grid-snapped notes into hands, voices, measures and notatable durations."""

from bisect import bisect_right
from dataclasses import dataclass, field

from .model import DIVISIONS, Event, Measure, QNote, Score, ScoreSettings, Spelled
from .quantize import COMPOUND_BEAT, DUPLE_STEP, THIRTY_SECOND_STEP, TRIPLET_STEP, quantize
from .spelling import AccidentalState, spell_pitch, spell_pitch_in_context

SIMPLE_VALUES = {96: ("whole", 0), 72: ("half", 1), 48: ("half", 0), 36: ("quarter", 1),
                 24: ("quarter", 0), 18: ("eighth", 1), 12: ("eighth", 0),
                 9: ("16th", 1), 6: ("16th", 0), 3: ("32nd", 0)}
COMPOUND_VALUES = {144: ("whole", 1), 72: ("half", 1), 36: ("quarter", 1), 24: ("quarter", 0),
                   18: ("eighth", 1), 12: ("eighth", 0),
                   9: ("16th", 1), 6: ("16th", 0), 3: ("32nd", 0)}
TRIPLET_VALUES = {16: ("quarter", 0), 8: ("eighth", 0)}
BEAM_LEVELS = {"eighth": 1, "16th": 2, "32nd": 3}


@dataclass
class Segment:
    start: int
    end: int
    pitches: list[int]
    velocity: int = 80
    ties_in: set[int] = field(default_factory=set)
    ties_out: set[int] = field(default_factory=set)


# ---------------------------------------------------------------- hands and voices

def split_hands(notes: list[QNote], split: int) -> tuple[list[QNote], list[QNote]]:
    """Assign each onset group to the hands, honouring neural hand tags when present."""
    right, left = [], []
    centers = [split + 7.0, split - 12.0]
    groups: dict[int, list[QNote]] = {}
    for note in notes:
        groups.setdefault(note.start, []).append(note)
    for start in sorted(groups):
        group = sorted(groups[start], key=lambda item: item.pitch)
        assigned_right = [n for n in group if n.hand == 0]
        assigned_left = [n for n in group if n.hand == 1]
        unknown = [n for n in group if n.hand is None]
        if unknown:
            best, best_cost = 0, float("inf")
            for cut in range(len(unknown) + 1):
                low, high = unknown[:cut], unknown[cut:]
                # Readability first: notes stay on their side of the split unless a hand overflows.
                cost = 3 * sum(max(0, note.pitch - split + 1) for note in low)
                cost += 3 * sum(max(0, split - note.pitch) for note in high)
                for hand_notes, center in ((high + assigned_right, centers[0]), (low + assigned_left, centers[1])):
                    if hand_notes:
                        pitches = sorted(n.pitch for n in hand_notes)
                        span = pitches[-1] - pitches[0]
                        cost += max(0, span - 16) + 12 * max(0, len(hand_notes) - 5)
                        cost += 0.25 * abs(sum(pitches) / len(pitches) - center)
                if cost < best_cost:
                    best, best_cost = cut, cost
            assigned_left.extend(unknown[:best])
            assigned_right.extend(unknown[best:])
        left.extend(assigned_left)
        right.extend(assigned_right)
        if assigned_right:
            centers[0] = 0.7 * centers[0] + 0.3 * sum(n.pitch for n in assigned_right) / len(assigned_right)
        if assigned_left:
            centers[1] = 0.7 * centers[1] + 0.3 * sum(n.pitch for n in assigned_left) / len(assigned_left)
    return right, left


SPAN_SEMITONES = 12  # widest interval one hand can hold down while playing on


def _pedal_span(note: QNote, pedals: list[tuple[int, int]], beat: int, step: int) -> tuple[int, int] | None:
    """The pedal interval that sustains ``note``, if any."""
    for start, end in pedals:
        if start <= note.start < end:
            return start, end
    # Syncopated (legato) pedalling: the pedal goes down up to a beat after the strike,
    # while the key is still down.
    for start, end in pedals:
        if note.start < start <= note.start + beat and note.end > start + step:
            return start, end
    return None


def _strong(position: int, settings: ScoreSettings) -> bool:
    """Downbeat, or the middle of a four-beat bar (beat 3 of 4/4, beat 3 of 12/8)."""
    bar = settings.bar_ticks
    beats = bar // settings.beat_ticks
    return position % bar == 0 or (beats % 2 == 0 and beats >= 4 and position % (bar // 2) == 0)


def _pieces(start: int, end: int, settings: ScoreSettings, triplet_beats: set[int]) -> int:
    """How many tied values notate [start, end), bar lines included."""
    bar = settings.bar_ticks
    count = 0
    while start < end:
        bar_start = start // bar * bar
        piece_end = min(end, bar_start + bar)
        count += len(Meter(settings, triplet_beats, bar_start).split(start - bar_start, piece_end - bar_start))
        start = piece_end
    return count


def _single_value_end(start: int, low: int, high: int, settings: ScoreSettings,
                      triplet_beats: set[int], step: int) -> int | None:
    """Latest end in [low, high] that notates [start, end) as one untied value."""
    end = high - (high - start) % step
    while end >= low:
        if end > start and _pieces(start, end, settings, triplet_beats) == 1:
            return end
        end -= step
    return None


def _cleanest_end(start: int, preferred: int, low: int, high: int, settings: ScoreSettings,
                  triplet_beats: set[int], step: int) -> int:
    """End in [low, high] with the fewest tied pieces, nearest ``preferred`` among those."""
    best = (_pieces(start, preferred, settings, triplet_beats), 0, preferred)
    end = low + (start - low) % step
    while end <= high:
        if end > start:
            candidate = (_pieces(start, end, settings, triplet_beats), abs(end - preferred), end)
            best = min(best, candidate)
        end += step
    return best[2]


def pedal_simplify(notes: list[QNote], pedals: list[tuple[int, int]], settings: ScoreSettings,
                   triplet_beats: set[int] = frozenset(), anchors: bool = False,
                   thirty_second_beats: set[int] = frozenset()) -> list[QNote]:
    """Choose written lengths for notes the sustain pedal is holding.

    Transcriptions end a note when its sound stops, which under the pedal is the pedal
    lift, not the finger release. The "Ped." line already tells the player to sustain,
    so the written length is free to be anything up to that sound end:

    * Normally a pedalled note is written up to the next onset in its hand (cutting
      overlaps, filling gaps up to half a beat), never past the pedal lift or the next
      bar line (legato pedalling lifts just after the bar line, which used to leave a
      tied eighth on the other side). A note that ends in silence takes the end within
      half a beat that needs the fewest tied values (3¼ beats from the downbeat becomes a
      dotted half; 2¼ beats from beat 2 becomes quarter-tied-quarter, not three pieces).
    * With ``anchors`` (the left hand), the lowest sounding note struck on a strong beat stays
      held when the hand could really keep it down: every later note it would sound
      under is within an octave. It is written as one untied value (half, dotted half,
      whole...) and becomes voice 2 under the moving line. Bass under a wide broken-chord
      accompaniment cannot be held by the fingers, so it is cut like the rest and the
      pattern reads as one beamed line.
    """
    if not notes or not pedals:
        return notes
    step = DUPLE_STEP[settings.grid]
    beat = settings.beat_ticks
    bar = settings.bar_ticks
    onsets = sorted({note.start for note in notes})
    ordered = sorted(notes, key=lambda item: item.start)
    starts = [note.start for note in ordered]

    def lowest_sounding(note: QNote) -> bool:
        # A bass anchor is the lowest note the hand has sounding, not an inner arpeggio
        # note struck while a lower bass still rings.
        earlier = ordered[:bisect_right(starts, note.start)]
        return all(other.pitch >= note.pitch for other in earlier if other.end > note.start)

    shortened = []
    for note in notes:
        beat_idx = note.start // (COMPOUND_BEAT if settings.compound else DIVISIONS)
        note_step = THIRTY_SECOND_STEP if beat_idx in thirty_second_beats else step
        span = _pedal_span(note, pedals, beat, note_step)
        if span is None:
            shortened.append(note)
            continue
        index = bisect_right(onsets, note.start)
        following = onsets[index] if index < len(onsets) else None
        barline = (note.start // bar + 1) * bar
        cap = min(max(note.end, span[1]), barline)
        target = cap if following is None else min(following, cap)
        if anchors and following is not None and following < cap and _strong(note.start, settings) \
                and lowest_sounding(note):
            under = ordered[bisect_right(starts, note.start):bisect_right(starts, cap - 1)]
            if all(abs(other.pitch - note.pitch) <= SPAN_SEMITONES for other in under):
                held = _single_value_end(note.start, following + beat // 2, cap, settings, triplet_beats, note_step)
                if held is not None:
                    shortened.append(QNote(note.pitch, note.start, held, note.velocity))
                    continue
        # Cut held notes back; stretch released ones only over a short gap, so a staccato
        # chord before a silence is not turned into tied values across the rest.
        end = target if note.end >= target or target - note.end <= beat // 2 else note.end
        if end != following:
            # Ending in silence (released, or at the pedal lift / bar line): the exact end is
            # free under the pedal, so take the fewest tied values within half a beat of it.
            limit = min(end + beat // 2, barline, following if following is not None else barline)
            end = _cleanest_end(note.start, end, max(note.start + note_step, end - beat // 2), limit,
                                settings, triplet_beats, note_step)
        shortened.append(QNote(note.pitch, note.start, max(end, note.start + note_step), note.velocity))
    return shortened


def _on_grid(tick: int, step: int, triplet_beats: set[int],
             thirty_second_beats: set[int] = frozenset(), compound: bool = False) -> bool:
    if compound:
        if tick // COMPOUND_BEAT in thirty_second_beats:
            return tick % THIRTY_SECOND_STEP == 0
        return tick % step == 0
    beat = tick // DIVISIONS
    if beat in triplet_beats:
        return (tick - beat * DIVISIONS) % TRIPLET_STEP == 0
    if beat in thirty_second_beats:
        return tick % THIRTY_SECOND_STEP == 0
    return tick % step == 0


def simplify_ends(notes: list[QNote], settings: ScoreSettings, triplet_beats: set[int],
                  thirty_second_beats: set[int] = frozenset()) -> list[QNote]:
    """Move each note's end by up to one grid step to the position with the fewest ties.

    Key releases are far less precise than key strikes (and matter less to a reader), so
    a release a sixteenth before a beat should not print as a quarter tied to a dotted
    eighth plus a sixteenth rest: the end with the fewest tied values wins, then the one
    nearest the played release. Starts never move, and a note never runs into the next
    strike of the same key.
    """
    step = DUPLE_STEP[settings.grid]
    reach = max(step, TRIPLET_STEP)
    by_pitch: dict[int, list[int]] = {}
    for note in notes:
        by_pitch.setdefault(note.pitch, []).append(note.start)
    for starts in by_pitch.values():
        starts.sort()
    cleaned = []
    for note in notes:
        starts = by_pitch[note.pitch]
        later = starts[bisect_right(starts, note.start):]
        ceiling = later[0] if later else 1 << 30
        best = (_pieces(note.start, note.end, settings, triplet_beats), 0, note.end)
        if best[0] > 1:
            for end in range(note.end - reach, note.end + reach + 1):
                if end <= note.start or end > ceiling or end == note.end or \
                        not _on_grid(end, step, triplet_beats, thirty_second_beats, settings.compound):
                    continue
                best = min(best, (_pieces(note.start, end, settings, triplet_beats), abs(end - note.end), end))
        cleaned.append(QNote(note.pitch, note.start, best[2], note.velocity) if best[2] != note.end else note)
    return cleaned


def split_voices(notes: list[QNote], beat: int,
                 thirty_second_beats: set[int] = frozenset(),
                 settings: ScoreSettings | None = None) -> tuple[list[Segment], list[Segment]]:
    """Voice 1 carries the moving line; long notes held under it move to voice 2."""
    groups: dict[int, list[QNote]] = {}
    for note in notes:
        groups.setdefault(note.start, []).append(note)
    starts = sorted(groups)
    voices: dict[int, list[tuple[int, list[QNote]]]] = {1: [], 2: []}
    busy = {1: 0, 2: 0}  # each voice is occupied by a held note until this tick
    for index, start in enumerate(starts):
        group = groups[start]
        following = starts[index + 1] if index + 1 < len(starts) else None
        # The moving line ends at the next onset or at the group's shortest note.
        short = min(min(n.end for n in group), following if following is not None else 1 << 30)
        held = [n for n in group if n.end >= short + beat // 2 and n.end - start >= 2 * (short - start)]
        moving = [n for n in group if n not in held]
        if held and (moving or following is not None):
            # Held notes take the upper voice when they sound above the line that moves on.
            reference = moving or groups[following]
            hold = 1 if _mean(held) >= _mean(reference) else 2
            move = 3 - hold
            if busy[hold] <= start and (not moving or busy[move] <= start):
                voices[hold].append((start, held))
                busy[hold] = max(n.end for n in held)
                if moving:
                    voices[move].append((start, moving))
                continue
        voice = 1 if busy[1] <= start else 2 if busy[2] <= start else 1
        voices[voice].append((start, group))
    if not voices[2]:
        return _chords(voices[1], thirty_second_beats, settings), []
    if not voices[1]:
        return _chords(voices[2], thirty_second_beats, settings), []
    return _chords(voices[1], thirty_second_beats, settings), _chords(voices[2], thirty_second_beats, settings)


def _mean(notes: list[QNote]) -> float:
    return sum(n.pitch for n in notes) / len(notes)


def _chords(groups: list[tuple[int, list[QNote]]],
            thirty_second_beats: set[int] = frozenset(),
            settings: ScoreSettings | None = None) -> list[Segment]:
    segments = []
    beat_unit = (COMPOUND_BEAT if settings.compound else DIVISIONS) if settings is not None else DIVISIONS
    keep_32nd_rest = settings is not None and (
        settings.grid == "32nd" or THIRTY_SECOND_STEP * settings.seconds_per_tick >= 0.08
    )
    for index, (start, group) in enumerate(groups):
        end = max(note.end for note in group)
        if index + 1 < len(groups):
            following = groups[index + 1][0]
            end = min(end, following)  # one line per voice: no overlaps
            gap = following - end
            # Short breaks between notes are articulation, not written rests — unless it is
            # a deliberate 32nd-note rest inside a 32nd-note beat at slow tempo or explicit 32nd grid.
            in_32nd = gap == THIRTY_SECOND_STEP and keep_32nd_rest and (end // beat_unit) in thirty_second_beats
            if not in_32nd and 0 < gap <= 12 and (
                    gap <= 3 or (gap <= 6 and end - start >= 6) or gap * 2 <= end - start):
                end = following
        velocity = max(note.velocity for note in group)
        segments.append(Segment(start, end, sorted(note.pitch for note in group), velocity))
    return segments


# ---------------------------------------------------------------- durations

class Meter:
    def __init__(self, settings: ScoreSettings, triplet_beats: set[int], measure_start: int) -> None:
        self.bar = settings.bar_ticks
        self.compound = settings.compound
        self.beat = settings.beat_ticks
        self.triplets = triplet_beats
        self.start = measure_start

    def triplet_at(self, position: int) -> bool:
        return not self.compound and (self.start + position) // DIVISIONS in self.triplets

    def allowed(self, position: int, value: int) -> bool:
        end = position + value
        if self.compound:
            if value % 36 == 0:
                return position % value == 0 or (value == 36 and position % 36 == 0)
            if value == 24:
                return position % 36 in (0, 12)
            if value == 9:
                return position // 12 == (end - 1) // 12 and position % 12 == 0
            if value == 3:
                return True
            return position // 36 == (end - 1) // 36 and position % (12 if value >= 12 else 6) == 0
        if end % DIVISIONS and self.triplet_at(end):
            return False  # a duple value cannot end inside a triplet beat
        if value == 96:
            return position == 0 and self.bar == 96
        if value == 72:
            return position == 0 and self.bar in (72, 96)
        if value == 48:
            return position % 48 == 0 if self.bar != 72 else position % 24 == 0
        if value == 36:
            return position % 24 == 0 and (self.bar != 96 or end <= 48 or position >= 48)
        if value == 24:
            if position % 24 == 0:
                return True
            return position % 24 == 12 and position // 48 == (end - 1) // 48 and self.bar != 72
        if value == 18:
            return position % 24 in (0, 6) and position // 24 == (end - 1) // 24
        if value == 12:
            return position % 12 == 0 or (position % 24 == 6 and end % 24 <= 18)
        if value == 9:
            return position % 12 == 0 and position // 12 == (end - 1) // 12
        if value == 6:
            return position % 6 == 0 or (position % 12 == 3 and end % 12 <= 9)
        return True

    def split(self, start: int, end: int) -> list[tuple[int, int, str, int, bool]]:
        """(offset, length, type, dots, triplet) pieces covering [start, end)."""
        pieces = []
        position = start
        table = COMPOUND_VALUES if self.compound else SIMPLE_VALUES
        while position < end:
            beat_end = (position // DIVISIONS + 1) * DIVISIONS
            if self.triplet_at(position) and (position % DIVISIONS or end < beat_end):
                limit = min(end, beat_end)
                value = 16 if position % DIVISIONS in (0, 8) and position + 16 <= limit else 8
                if position + value > limit:
                    value = limit - position
                note_type, dots = TRIPLET_VALUES.get(value, ("eighth", 0))
                pieces.append((position, value, note_type, dots, True))
                position += value
                continue
            for value, (note_type, dots) in table.items():
                if position + value <= end and self.allowed(position, value):
                    pieces.append((position, value, note_type, dots, False))
                    position += value
                    break
            else:  # off-grid remainder (should not happen); keep the score consistent
                value = min(end - position, 3)
                pieces.append((position, value, "32nd", 0, False))
                position += value
        return pieces


# ---------------------------------------------------------------- measures

def _fill(segments: list[Segment], total: int) -> list[Segment]:
    """Insert rests so the voice covers [0, total)."""
    filled, position = [], 0
    for segment in segments:
        if segment.start > position:
            filled.append(Segment(position, segment.start, []))
        if segment.end > segment.start:
            filled.append(segment)
            position = segment.end
    if position < total:
        filled.append(Segment(position, total, []))
    return filled


def _measure_events(segments: list[Segment], start: int, length: int, meter: Meter,
                    hidden_rests: bool, phase: int = 0) -> list[Event]:
    """Events of one measure. ``phase`` > 0 marks a pickup that begins ``phase`` ticks into the bar."""
    events: list[Event] = []
    end = start + length
    for segment in segments:
        if segment.end <= start or segment.start >= end:
            continue
        piece_start, piece_end = max(start, segment.start), min(end, segment.end)
        ties_in = set(segment.pitches) if piece_start > segment.start else set(segment.ties_in)
        ties_out = set(segment.pitches) if piece_end < segment.end else set(segment.ties_out)
        if not segment.pitches and piece_start == start and piece_end == end:
            events.append(Event(0, length, [], "whole", measure_rest=True, hidden=hidden_rests))
            continue
        pieces = meter.split(piece_start - start + phase, piece_end - start + phase)
        for index, (offset, value, note_type, dots, triplet) in enumerate(pieces):
            events.append(Event(
                offset - phase, value, list(segment.pitches), note_type, dots, triplet,
                ties_in=ties_in if index == 0 else set(segment.pitches),
                ties_out=ties_out if index == len(pieces) - 1 else set(segment.pitches),
                hidden=hidden_rests and not segment.pitches, velocity=segment.velocity))
    return events


def _beam(events: list[Event], unit: int, phase: int = 0) -> None:
    group: list[Event] = []

    def flush():
        if len(group) >= 2:
            for index, event in enumerate(group):
                event.beams = ["begin" if index == 0 else "end" if index == len(group) - 1 else "continue"]
            for level in (2, 3):
                for index, event in enumerate(group):
                    if BEAM_LEVELS.get(event.note_type, 0) < level:
                        continue
                    before = index > 0 and BEAM_LEVELS.get(group[index - 1].note_type, 0) >= level
                    after = index + 1 < len(group) and BEAM_LEVELS.get(group[index + 1].note_type, 0) >= level
                    if before and after:
                        event.beams.append("continue")
                    elif after:
                        event.beams.append("begin")
                    elif before:
                        event.beams.append("end")
                    else:
                        event.beams.append("forward hook" if index == 0 else "backward hook")
        group.clear()

    current = None
    for event in events:
        beamable = not event.is_rest and event.note_type in BEAM_LEVELS
        slot = (event.offset + phase) // unit
        last = (event.offset + phase + event.duration - 1) // unit
        if not beamable or slot != current or last != slot:
            flush()
            current = slot if beamable else None
        if beamable and last == slot:
            group.append(event)
    flush()


def _tuplets(events: list[Event], phase: int = 0) -> None:
    beats: dict[int, list[Event]] = {}
    for event in events:
        if event.triplet:
            beats.setdefault((event.offset + phase) // DIVISIONS, []).append(event)
    for members in beats.values():
        members[0].tuplet = "start"
        members[-1].tuplet = "stop" if len(members) > 1 else "start"
        if len(members) == 1:
            members[0].tuplet = "single"


def build_score(result: dict, settings: ScoreSettings) -> Score:
    quantized = quantize(result, settings)
    bar = settings.bar_ticks
    right, left = split_hands(quantized.notes, settings.hand_split)
    if settings.pedal_simplify and quantized.pedals:
        right = pedal_simplify(right, quantized.pedals, settings, quantized.triplet_beats,
                               thirty_second_beats=quantized.thirty_second_beats)
        left = pedal_simplify(left, quantized.pedals, settings, quantized.triplet_beats, anchors=True,
                              thirty_second_beats=quantized.thirty_second_beats)
    if settings.simplify_durations:
        right = simplify_ends(right, settings, quantized.triplet_beats, quantized.thirty_second_beats)
        left = simplify_ends(left, settings, quantized.triplet_beats, quantized.thirty_second_beats)
    last = max((note.end for note in right + left), default=0)
    first = min((note.start for note in quantized.notes), default=0)
    measures_count = max(1, -(-last // bar))
    total = measures_count * bar
    streams: dict[tuple[int, int], list[Segment]] = {}
    for staff, notes in ((1, right), (2, left)):
        upper, lower = split_voices(notes, settings.beat_ticks, quantized.thirty_second_beats, settings)
        streams[(staff, 1)] = _fill(upper, total)
        if lower:
            streams[(staff, 2)] = _fill(lower, total)
    # The score starts at the first note: silent bars in front are skipped and an
    # off-downbeat first note opens a pickup (anacrusis) measure numbered 0.
    spans = []
    phase = first % bar
    if phase:
        spans.append((0, first, bar - phase, phase))
    for index in range(-(-first // bar), measures_count):
        spans.append((len(spans) + (0 if phase else 1), index * bar, bar, 0))
    measures = []
    for number, start, length, phase in spans:
        meter = Meter(settings, quantized.triplet_beats, start - phase)
        measure = Measure(number, start, length, phase)
        for (staff, voice), segments in streams.items():
            has_notes = any(s.pitches and s.start < start + length and s.end > start for s in segments)
            if voice == 2 and not has_notes:
                continue
            events = _measure_events(segments, start, length, meter, hidden_rests=voice == 2, phase=phase)
            _beam(events, settings.beat_ticks, phase)
            _tuplets(events, phase)
            measure.voices[(staff, voice)] = events
        measures.append(measure)
    _spell(measures, settings, quantized.time_map)
    return Score(settings, measures, quantized.offset_seconds, quantized.pedals,
                 quantized.triplet_beats, quantized.dropped, quantized.time_map)


def _local_key(measure_seconds: float, settings: ScoreSettings) -> tuple[int, str]:
    """Return (fifths, mode) active at ``measure_seconds`` for enharmonic spelling."""
    if not settings.key_changes:
        return settings.key_fifths, settings.mode
    active = settings.key_fifths
    for start, fifths in settings.key_changes:
        if start <= measure_seconds + 0.05:
            active = fifths
        else:
            break
    mode = settings.mode if active == settings.key_fifths else "major"
    return active, mode


def _spell(measures: list[Measure], settings: ScoreSettings, time_map=None) -> None:
    # Build per-(staff, voice) sounding event sequences for chromatic voice-leading context.
    voice_events: dict[tuple[int, int], list[Event]] = {}
    for measure in measures:
        for key, events in measure.voices.items():
            for event in events:
                if event.pitches:
                    voice_events.setdefault(key, []).append(event)
    neighbor_pitches: dict[int, tuple[list[int], list[int]]] = {}
    for events in voice_events.values():
        for idx, event in enumerate(events):
            prev_p = events[idx - 1].pitches if idx > 0 else []
            next_p = events[idx + 1].pitches if idx + 1 < len(events) else []
            neighbor_pitches[id(event)] = (prev_p, next_p)

    for staff in (1, 2):
        state = AccidentalState(settings.key_fifths)
        tied_spelling: dict[tuple[int, int], tuple[str, int, int]] = {}  # (voice, pitch) -> (step, alter, octave)
        for measure in measures:
            state.reset()
            measure_sec = float(time_map.seconds(measure.start)) if time_map is not None else (
                settings.offset_seconds + measure.start * settings.seconds_per_tick)
            local_fifths, local_mode = _local_key(measure_sec, settings)
            timeline = sorted(((event.offset, voice, event) for (s, voice), events in measure.voices.items()
                               if s == staff for event in events), key=lambda item: (item[0], item[1]))
            for _offset, voice, event in timeline:
                prev_p, next_p = neighbor_pitches.get(id(event), ([], []))
                spelled_list = []
                for pitch in event.pitches:
                    if pitch in event.ties_in and (voice, pitch) in tied_spelling:
                        step, alter, octave = tied_spelling[(voice, pitch)]
                        spelled = Spelled(pitch, step, alter, octave)
                    else:
                        spelled = spell_pitch_in_context(
                            pitch, local_fifths, local_mode,
                            chord_pitches=event.pitches, next_pitches=next_p, prev_pitches=prev_p,
                        )
                    spelled = state.apply(spelled, tied=pitch in event.ties_in)
                    if pitch in event.ties_out:
                        tied_spelling[(voice, pitch)] = (spelled.step, spelled.alter, spelled.octave)
                    else:
                        tied_spelling.pop((voice, pitch), None)
                    spelled_list.append(spelled)
                event.spelled = spelled_list
