"""Write a Score as a Standard MIDI File (format 1): the notes as written on the staff.

Track 0 holds the tempo map, time and key signature; track 1 is the right hand (treble
staff), track 2 the left hand (bass staff) with the sustain pedal (CC 64). Tied notes are
joined into one note. When the score follows tracked beats, the tempo changes per measure
as in the MusicXML playback, so the file lines up with the recording.
"""

from pathlib import Path

from .model import DIVISIONS, Score

PPQ = 480                     # MIDI ticks per quarter note
SCALE = PPQ // DIVISIONS      # score ticks (24 per quarter) to MIDI ticks
TEMPO_STEP = 0.02             # write a new tempo when a measure differs by more than 2 %


def _vlq(value: int) -> bytes:
    """MIDI variable-length quantity."""
    value = max(0, int(value))
    out = [value & 0x7F]
    value >>= 7
    while value:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    return bytes(reversed(out))


def _track(events: list[tuple[int, int, bytes]]) -> bytes:
    """Track chunk from (tick, order, message) events; ``order`` sorts events at one tick."""
    body = bytearray()
    now = 0
    for tick, _order, message in sorted(events, key=lambda item: (item[0], item[1])):
        body += _vlq(tick - now) + message
        now = tick
    body += _vlq(0) + b"\xff\x2f\x00"  # end of track
    return b"MTrk" + len(body).to_bytes(4, "big") + bytes(body)


def _meta(kind: int, data: bytes) -> bytes:
    return bytes([0xFF, kind]) + _vlq(len(data)) + data


def _tempo(bpm: float) -> bytes:
    return _meta(0x51, int(round(60_000_000 / bpm)).to_bytes(3, "big"))


def score_notes(score: Score) -> list[tuple[int, int, int, int, int]]:
    """Written notes as (staff, pitch, start, end, velocity) in score ticks, ties joined."""
    notes: list[list[int]] = []
    open_notes: dict[tuple[int, int], list[int]] = {}
    for measure in score.measures:
        for (staff, _voice), events in sorted(measure.voices.items()):
            for event in events:
                if event.is_rest or event.hidden:
                    continue
                start = measure.start + event.offset
                end = start + event.duration
                for pitch in event.pitches:
                    key = (staff, pitch)
                    current = open_notes.get(key)
                    if pitch in event.ties_in and current is not None and current[3] >= start:
                        current[3] = max(current[3], end)
                    else:
                        current = [staff, pitch, start, end, int(event.velocity)]
                        notes.append(current)
                        open_notes[key] = current
    return sorted((tuple(note) for note in notes), key=lambda note: (note[2], note[1]))


def _tempo_events(score: Score) -> list[tuple[int, int, bytes]]:
    settings = score.settings
    events = [(0, 0, _tempo(settings.bpm))]
    if score.time_map is None or not score.time_map.follows_beats:
        return events
    written = settings.bpm
    for measure in score.measures:
        seconds = score.tick_seconds(measure.start + measure.length) - score.tick_seconds(measure.start)
        if seconds <= 0:
            continue
        local = 60.0 * measure.length / DIVISIONS / seconds
        if 20.0 <= local <= 400.0 and abs(local / written - 1) > TEMPO_STEP:
            events.append((measure.start * SCALE, 0, _tempo(local)))
            written = local
    return events


def score_to_midi(score: Score) -> bytes:
    settings = score.settings
    numerator, denominator = settings.time_signature
    conductor = _tempo_events(score)
    conductor.append((0, 1, _meta(0x58, bytes([numerator, denominator.bit_length() - 1, 24, 8]))))
    conductor.append((0, 1, _meta(0x59, bytes([settings.key_fifths & 0xFF, 1 if settings.mode == "minor" else 0]))))
    conductor.append((0, 1, _meta(0x03, settings.title.encode("utf-8")[:120])))
    hands: dict[int, list[tuple[int, int, bytes]]] = {1: [], 2: []}
    for staff, name in ((1, b"Right hand"), (2, b"Left hand")):
        hands[staff] += [(0, 0, _meta(0x03, name)), (0, 1, bytes([0xC0, 0]))]  # acoustic grand piano
    for staff, pitch, start, end, velocity in score_notes(score):
        track = hands[1 if staff == 1 else 2]
        velocity = min(127, max(1, velocity))
        track.append((start * SCALE, 3, bytes([0x90, pitch, velocity])))
        track.append((end * SCALE, 2, bytes([0x80, pitch, 0])))  # note-offs before note-ons at a tick
    for start, end in score.pedals or ():
        if end > start:
            hands[2].append((int(start) * SCALE, 1, bytes([0xB0, 64, 127])))
            hands[2].append((int(end) * SCALE, 0, bytes([0xB0, 64, 0])))  # a lift comes before a press
    header = b"MThd" + (6).to_bytes(4, "big") + (1).to_bytes(2, "big") + (3).to_bytes(2, "big") + PPQ.to_bytes(2, "big")
    return header + _track(conductor) + _track(hands[1]) + _track(hands[2])


def write_midi(score: Score, path: str | Path) -> Path:
    path = Path(path)
    path.write_bytes(score_to_midi(score))
    return path
