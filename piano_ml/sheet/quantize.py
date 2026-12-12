"""Snap timed detections to a metrical grid chosen by tempo and offset."""

import math
from dataclasses import dataclass, field

from .model import DIVISIONS, QNote, ScoreSettings, TimeMap
from .refit import refit_beats

DUPLE_STEP = {"8th": 12, "16th": 6, "16th + triplets": 6, "32nd": 3, "32nd + triplets": 6}
TRIPLET_STEP = 8
THIRTY_SECOND_STEP = 3
EIGHTH_STEP = 12


@dataclass
class Quantized:
    notes: list[QNote]
    offset_seconds: float
    triplet_beats: set[int] = field(default_factory=set)
    thirty_second_beats: set[int] = field(default_factory=set)
    dropped: int = 0
    pedals: list[tuple[int, int]] = field(default_factory=list)
    time_map: TimeMap | None = None


def _snap(value: float, step: int) -> int:
    return int(math.floor(value / step + 0.5)) * step


def _snap_in_beat(tick: float, triplet_beats: set[int], step: int,
                  eighth_beats: set[int] = frozenset(),
                  thirty_second_beats: set[int] = frozenset(),
                  compound: bool = False) -> int:
    if compound:
        compound_beat = int(math.floor(tick / COMPOUND_BEAT + 1e-9))
        if compound_beat in thirty_second_beats:
            return _snap(tick - compound_beat * COMPOUND_BEAT, THIRTY_SECOND_STEP) + compound_beat * COMPOUND_BEAT
        if compound_beat in eighth_beats:
            return _snap(tick - compound_beat * COMPOUND_BEAT, EIGHTH_STEP) + compound_beat * COMPOUND_BEAT
        return _snap(tick, step)
    beat = int(math.floor(tick / DIVISIONS + 1e-9))
    if beat in triplet_beats:
        return _snap(tick - beat * DIVISIONS, TRIPLET_STEP) + beat * DIVISIONS
    if beat in thirty_second_beats:
        return _snap(tick - beat * DIVISIONS, THIRTY_SECOND_STEP) + beat * DIVISIONS
    # Rounding may land on a beat boundary, which is valid in all grids.
    return _snap(tick, step)


# Per-beat rhythm reading selection --------------------------------------------------
# Positions inside a quarter beat in ticks (DIVISIONS = 24):
# duple 16th slots 6, 12, 18; eighth-triplet slots 8, 16; 32nd slots 3, 6, 9, 12, 15, 18, 21.
DUPLE_SLOTS = (6.0, 12.0, 18.0)
TRIPLET_SLOTS = (8.0, 16.0)
THIRTY_SECOND_SLOTS = (3.0, 6.0, 9.0, 12.0, 15.0, 18.0, 21.0)
ODD_32ND_SLOTS = frozenset((3.0, 9.0, 15.0, 21.0))
SLOT_SIGMA = 2.0  # ticks of timing spread allowed around a slot (uneven playing + jitter)
# How unusual each pattern of inner onsets is (in squared-sigma units).
DUPLE_PATTERNS = {(): 0.0, (12.0,): 0.0, (6.0, 12.0, 18.0): 0.0, (12.0, 18.0): 0.3, (18.0,): 0.6,
                  (6.0, 12.0): 0.6, (6.0,): 1.5, (6.0, 18.0): 2.5}
TRIPLET_PATTERNS = {(): 0.0, (8.0, 16.0): 0.0, (16.0,): 0.6, (8.0,): 1.0}
TRIPLET_PRIORITY = 0.8    # bonus for the triplet reading of a beat with inner onsets
THIRTY_SECOND_SLOT_COST = 0.9      # per odd-32nd onset paired with a 32nd neighbour (run, dotted-16th+32nd)
THIRTY_SECOND_ISOLATED_COST = 3.2  # per floating odd-32nd onset (prevents uneven triplets turning into 32nds)
THIRTY_SECOND_BIAS = -1.2          # slight bias against 32nd grid unless clearly needed
SWITCH_COST = 2.0      # changing between readings; keeps passages together
UNFIT = 50.0           # two onsets on one slot, or a pattern the reading cannot write
BEAT_SHIFTS = tuple(k * 0.5 for k in range(-5, 6))  # ticks a beat's onsets may share (rush/drag)
SHIFT_SCALE = 1.0      # ticks: cost of a shared shift is (shift / SHIFT_SCALE)^2
HEAD_WINDOW = 3.0      # ticks: an onset this close to the beat line is the beat's own strike
GAP_WEIGHT = 1.0       # weight of onset-spacing mismatch against the reading's slot spacing


def _clusters(positions: list[float], merge_ticks: float = 1.4) -> list[float]:
    """Merge near-simultaneous onsets (chords, both hands) while keeping 32nd notes (3 ticks) separate."""
    merged: list[list[float]] = []
    for position in sorted(positions):
        if merged and position - merged[-1][-1] <= merge_ticks:
            merged[-1].append(position)
        else:
            merged.append([position])
    return [sum(group) / len(group) for group in merged]


def _reading_cost(clusters: list[float], slots: tuple[float, ...], patterns,
                  head: float | None = None, gap_weight: float = 0.0) -> float:
    cost, used = 0.0, []
    for position in clusters:
        slot = min(slots, key=lambda value: abs(value - position))
        if slot in used:
            return UNFIT
        used.append(slot)
        cost += ((position - slot) / SLOT_SIGMA) ** 2
    # Spacing between consecutive onsets (from the beat strike, when there is one) does not
    # depend on where the beat line sits: 6:6:12 is sixteenths-and-eighth, 8:8:8 a triplet.
    chain = ([(head, 0.0)] if head is not None else []) + list(zip(clusters, used))
    for (a, slot_a), (b, slot_b) in zip(chain, chain[1:]):
        cost += gap_weight * (((b - a) - (slot_b - slot_a)) / SLOT_SIGMA) ** 2
    used = tuple(sorted(used))
    return cost + (patterns(used) if callable(patterns) else patterns.get(used, UNFIT))


def _beat_row(positions: list[float], beat_len: int, readings: list[tuple]) -> list[float] | None:
    """Cost of each reading for one beat, or None when the beat has no inner onsets.

    The beat's onsets may share a small shift (rushed or dragged against the beat line);
    each reading takes the shift that suits it best, paying for the shift and for the
    beat strike moving off beat 0. So a rushed eighth + two sixteenths stays duple.
    """
    if not _clusters([p for p in positions if 2.0 < p < beat_len - 2.0]):
        return None
    row = [UNFIT] * len(readings)
    # The shift and the spacing check decide sixteenths vs triplets in a quarter beat.
    # Compound eighths are often played unevenly on purpose, so there both stay off.
    simple = beat_len == DIVISIONS
    gap_weight = GAP_WEIGHT if simple else 0.0
    struck = simple and any(-HEAD_WINDOW <= p <= HEAD_WINDOW for p in positions)
    for shift in BEAT_SHIFTS if struck else (0.0,):
        # Only a beat with its own strike near the line may shift: the strike anchors it.
        moved = [p - shift for p in positions]
        inner = _clusters([p for p in moved if 2.0 < p < beat_len - 2.0])
        heads = [p for p in moved if -HEAD_WINDOW <= p <= HEAD_WINDOW]
        head = min(heads, key=abs) if heads else None
        base = (shift / SHIFT_SCALE) ** 2 + ((head / SLOT_SIGMA) ** 2 if head is not None else 0.0)
        for index, (slots, patterns, bonus) in enumerate(readings):
            if not inner:
                cost = 0.0
            elif len(inner) > len(slots):
                # More onsets than the reading has slots. The finest reading (listed first)
                # stays neutral: it snaps them to its grid, as before. Coarser ones cannot
                # write the beat at all and get no bonus.
                cost = 0.0 if index == 0 else UNFIT
            else:
                cost = _reading_cost(inner, slots, patterns, head, gap_weight)
                if cost < UNFIT:
                    cost -= bonus
            row[index] = min(row[index], cost + base if cost < UNFIT else cost)
    return row


def _choose_readings(starts: list[float], beat_len: int, readings: list[tuple]) -> dict[int, int]:
    """Per beat, the index of the reading (slots, pattern costs, bonus) that fits best.

    The first reading must be the finest grid (it absorbs beats too dense for any reading).

    Every beat is scored under each reading (distance of its onset clusters to the
    reading's slots plus how unusual the resulting pattern is, minus the reading's
    bonus); a pass over the whole piece (Viterbi, a change of reading costs
    SWITCH_COST) lets an ambiguous beat follow its neighbours.
    """
    by_beat: dict[int, list[float]] = {}
    for start in starts:
        beat = int(math.floor(start / beat_len + 1 / 6))  # tolerate early hits
        by_beat.setdefault(beat, []).append(start - beat * beat_len)
    if not by_beat:
        return {}
    first, last = min(by_beat), max(by_beat)
    count = len(readings)
    costs = []
    for beat in range(first, last + 1):
        row = _beat_row(by_beat.get(beat, []), beat_len, readings)
        if row is None:
            costs.append([0.0] * count)
            continue
        costs.append(row)
    total = list(costs[0])
    back = []
    for row in costs[1:]:
        choice, new = [], []
        for state in range(count):
            options = [total[previous] + (0 if previous == state else SWITCH_COST) for previous in range(count)]
            best = min(range(count), key=options.__getitem__)
            choice.append(best)
            new.append(options[best] + row[state])
        back.append(choice)
        total = new
    state = min(range(count), key=total.__getitem__)
    states = [state]
    for choice in reversed(back):
        state = choice[state]
        states.append(state)
    states.reverse()
    # Beats without inner onsets only carry the context; they keep the plain grid.
    return {first + index: state for index, state in enumerate(states) if any(costs[index])}


def _thirty_second_pattern_cost(used: tuple[float, ...], odd_slots: frozenset[float], beat_len: int) -> float:
    odd = [slot for slot in used if slot in odd_slots]
    if not odd:
        return 1.5  # no 32nd-only slot used: let the 16th/8th reading handle this beat
    # A genuine 32nd figure (run, turn, 32nd pair, dotted-16th + 32nd) pairs an odd 32nd
    # slot with another inner onset 3 ticks away; bare beat-0/next-beat jitter does not count.
    inner_set = set(used)
    cost = 0.0
    for slot in odd:
        paired = (slot - THIRTY_SECOND_STEP) in inner_set or (slot + THIRTY_SECOND_STEP) in inner_set
        cost += THIRTY_SECOND_SLOT_COST if paired else THIRTY_SECOND_ISOLATED_COST
    return cost


def choose_triplet_beats(starts: list[float]) -> set[int]:
    """Quarter beats to write as eighth-note triplets (triplets come first).

    The triplet reading gets TRIPLET_PRIORITY as a bonus and ties go to it, so a triplet
    passage played unevenly stays in triplets, while a beat that clearly holds sixteenths
    or a plain eighth stays duple.
    """
    readings = [(DUPLE_SLOTS, DUPLE_PATTERNS, 0.0), (TRIPLET_SLOTS, TRIPLET_PATTERNS, TRIPLET_PRIORITY + 1e-6)]
    return {beat for beat, state in _choose_readings(starts, DIVISIONS, readings).items() if state == 1}


def choose_simple_beats(starts: list[float], allow_triplets: bool = True,
                        allow_32nd: bool = True) -> tuple[set[int], set[int]]:
    """Return (triplet_beats, thirty_second_beats) for a simple meter."""
    if not allow_32nd:
        return (choose_triplet_beats(starts) if allow_triplets else set()), set()
    readings: list[tuple] = [
        (THIRTY_SECOND_SLOTS, lambda used: _thirty_second_pattern_cost(used, ODD_32ND_SLOTS, DIVISIONS),
         THIRTY_SECOND_BIAS),
        (DUPLE_SLOTS, DUPLE_PATTERNS, 0.0),
    ]
    if allow_triplets:
        readings.append((TRIPLET_SLOTS, TRIPLET_PATTERNS, TRIPLET_PRIORITY + 1e-6))
    chosen = _choose_readings(starts, DIVISIONS, readings)
    thirty_second = {beat for beat, state in chosen.items() if state == 0}
    triplets = {beat for beat, state in chosen.items() if state == 2} if allow_triplets else set()
    return triplets, thirty_second


# In 6/8 and 12/8 the beat (36 ticks) holds three eighths (slots 12, 24); sixteenths
# (6, 18, 30) and 32nds (3, 9, 15, 21, 27, 33) need clear timing evidence.
COMPOUND_BEAT = 36
EIGHTH_SLOTS = (12.0, 24.0)
SIXTEENTH_SLOTS = (6.0, 12.0, 18.0, 24.0, 30.0)
COMPOUND_32ND_SLOTS = tuple(float(k) for k in range(3, COMPOUND_BEAT, 3))
COMPOUND_ODD_32ND = frozenset(float(k) for k in range(3, COMPOUND_BEAT, 6))
SIXTEENTH_NOTE_COST = 0.8


def choose_eighth_beats(starts: list[float]) -> set[int]:
    """Dotted-quarter beats (index of 36 ticks) of a compound meter written in eighths only."""
    readings = [(SIXTEENTH_SLOTS, lambda used: SIXTEENTH_NOTE_COST * sum(slot in (6.0, 18.0, 30.0) for slot in used), 0.0),
                (EIGHTH_SLOTS, lambda used: 0.0, 0.5)]
    return {beat for beat, state in _choose_readings(starts, COMPOUND_BEAT, readings).items() if state == 1}


def choose_compound_beats(starts: list[float], allow_32nd: bool = True) -> tuple[set[int], set[int]]:
    """Return (eighth_beats, thirty_second_beats) in compound-beat indices (36 ticks)."""
    if not allow_32nd:
        return choose_eighth_beats(starts), set()
    readings = [
        (COMPOUND_32ND_SLOTS, lambda used: _thirty_second_pattern_cost(used, COMPOUND_ODD_32ND, COMPOUND_BEAT),
         THIRTY_SECOND_BIAS),
        (SIXTEENTH_SLOTS, lambda used: SIXTEENTH_NOTE_COST * sum(slot in (6.0, 18.0, 30.0) for slot in used), 0.0),
        (EIGHTH_SLOTS, lambda used: 0.0, 0.5),
    ]
    chosen = _choose_readings(starts, COMPOUND_BEAT, readings)
    thirty_second = {beat for beat, state in chosen.items() if state == 0}
    eighths = {beat for beat, state in chosen.items() if state == 2}
    return eighths, thirty_second


def _hand_lookup(hands: tuple[tuple[float, int, int], ...]) -> dict[tuple[float, int], list[int]]:
    table: dict[tuple[float, int], list[int]] = {}
    for start, pitch, hand in hands:
        table.setdefault((round(float(start), 4), int(pitch)), []).append(int(hand))
    return table


def _take_hand(table: dict[tuple[float, int], list[int]], note: dict) -> int | None:
    if not table:
        return None
    key = (round(float(note["start"]), 4), int(note["pitch"]))
    values = table.get(key)
    if values:
        return values.pop(0)
    return None


def _hand_streams(ticks: list[tuple[float, float, dict, int | None]], split: int) -> list[list[float]]:
    """Separate onset streams by hand so cross-hand asynchrony does not create fake 32nds."""
    right, left = [], []
    for start, _end, note, hand in ticks:
        is_left = (hand == 1) if hand is not None else (note["pitch"] < split)
        (left if is_left else right).append(start)
    return [stream for stream in (right, left) if stream]


def _inner_count(streams: list[list[float]], beat: int, beat_len: int) -> int:
    lo, hi = beat * beat_len + 1.8, (beat + 1) * beat_len - 1.8
    return max((len(_clusters([s - beat * beat_len for s in stream if lo < s < hi])) for stream in streams), default=0)


def quantize(result: dict, settings: ScoreSettings) -> Quantized:
    settings.validate()
    step = DUPLE_STEP[settings.grid]
    raw = []
    dropped = 0
    for note in result.get("notes", []):
        if (note["end"] - note["start"]) * 1000 < settings.min_note_ms or \
                note.get("velocity", 127) < settings.min_velocity:
            dropped += 1
            continue
        raw.append(note)
    time_map = TimeMap(settings)
    if raw and time_map.follows_beats and settings.beat_refit != "off":
        time_map.beats = refit_beats(time_map.beats, raw, settings.beat_ticks, settings.beat_refit)
    if raw:
        # Notes before the first bar line become a pickup: add whole bars in front.
        earliest = float(time_map.ticks(min(note["start"] for note in raw)))
        if earliest < -step / 2:
            time_map.shift = settings.bar_ticks * math.ceil((-earliest - step / 2) / settings.bar_ticks)
    hand_table = _hand_lookup(settings.hands)
    starts = time_map.ticks([note["start"] for note in raw]) if raw else []
    ends = time_map.ticks([note["end"] for note in raw]) if raw else []
    ticks = [(float(start), float(end), note, _take_hand(hand_table, note))
             for start, end, note in zip(starts, ends, raw)]
    offset = float(time_map.seconds(0))
    triplet_beats: set[int] = set()
    thirty_second_beats: set[int] = set()
    eighth_beats: set[int] = set()
    streams = _hand_streams(ticks, settings.hand_split)
    start_list = [start for start, _end, _note, _hand in ticks]
    if not settings.compound:
        if settings.grid == "32nd + triplets":
            for stream in streams:
                t_set, s_set = choose_simple_beats(stream, allow_triplets=True, allow_32nd=True)
                triplet_beats |= t_set
                thirty_second_beats |= s_set
            overlap = triplet_beats & thirty_second_beats
            for beat in overlap:
                if _inner_count(streams, beat, DIVISIONS) >= 3:
                    triplet_beats.discard(beat)
                else:
                    thirty_second_beats.discard(beat)
        elif settings.grid == "16th + triplets":
            for stream in streams:
                triplet_beats |= choose_triplet_beats(stream)
        elif settings.grid == "32nd":
            thirty_second_beats = {int(math.floor(s / DIVISIONS + 1e-9)) for s in start_list}
    else:
        if settings.grid == "32nd + triplets":
            eighth_sets = []
            for stream in streams:
                e_set, s_set = choose_compound_beats(stream, allow_32nd=True)
                eighth_sets.append(e_set)
                thirty_second_beats |= s_set
            if eighth_sets:
                eighth_beats = set.intersection(*eighth_sets) - thirty_second_beats
        elif settings.grid == "32nd":
            thirty_second_beats = {int(math.floor(s / COMPOUND_BEAT + 1e-9)) for s in start_list}
        elif step < EIGHTH_STEP:
            eighth_sets = [choose_eighth_beats(stream) for stream in streams]
            if eighth_sets:
                eighth_beats = set.intersection(*eighth_sets)
    snapped: dict[tuple[int, int], QNote] = {}
    for start, end, note, hand in ticks:
        start_tick = max(0, _snap_in_beat(start, triplet_beats, step, eighth_beats,
                                          thirty_second_beats, settings.compound))
        end_tick = _snap_in_beat(end, triplet_beats, step, eighth_beats,
                                 thirty_second_beats, settings.compound)
        if settings.compound:
            cbeat = start_tick // COMPOUND_BEAT
            minimum = THIRTY_SECOND_STEP if cbeat in thirty_second_beats else (
                EIGHTH_STEP if cbeat in eighth_beats else step)
        else:
            qbeat = start_tick // DIVISIONS
            minimum = TRIPLET_STEP if qbeat in triplet_beats else (
                THIRTY_SECOND_STEP if qbeat in thirty_second_beats else step)
        end_tick = max(end_tick, start_tick + minimum)
        key = (note["pitch"], start_tick)
        velocity = int(note.get("velocity", 80))
        if key in snapped:  # repeated detection of the same key on one grid point
            snapped[key].end = max(snapped[key].end, end_tick)
            snapped[key].velocity = max(snapped[key].velocity, velocity)
            if snapped[key].hand is None and hand is not None:
                snapped[key].hand = hand
            continue
        snapped[key] = QNote(note["pitch"], start_tick, end_tick, velocity, hand=hand)
    notes = sorted(snapped.values(), key=lambda item: (item.start, item.pitch))
    # Same key struck again before release: end the earlier note there.
    last_by_pitch: dict[int, QNote] = {}
    for item in notes:
        previous = last_by_pitch.get(item.pitch)
        if previous is not None and previous.end > item.start:
            previous.end = item.start
        last_by_pitch[item.pitch] = item
    pedals = []
    for pedal in result.get("pedals", []):
        start = max(0, _snap(float(time_map.ticks(pedal["start"])), step))
        end = _snap(float(time_map.ticks(pedal["end"])), step)
        if end > start:
            pedals.append((start, end))
    return Quantized(notes, offset, triplet_beats, thirty_second_beats, dropped, pedals, time_map)
