"""Write a Score as uncompressed MusicXML 4.0 (score-partwise)."""

import xml.etree.ElementTree as ET
from pathlib import Path

from .model import DIVISIONS, Event, Score

_DOCTYPE = ('<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" '
            '"http://www.musicxml.org/dtds/partwise.dtd">')


def _sub(parent, tag, text=None, **attributes):
    element = ET.SubElement(parent, tag, {key.replace("_", "-"): str(value) for key, value in attributes.items()})
    if text is not None:
        element.text = str(text)
    return element


def _event_xml(measure_xml, event: Event, staff: int, voice: int) -> None:
    pitches = event.spelled or [None]
    for index, spelled in enumerate(pitches):
        note = _sub(measure_xml, "note", print_object="no") if event.hidden else _sub(measure_xml, "note")
        if index:
            _sub(note, "chord")
        if spelled is None:
            _sub(note, "rest", **({"measure": "yes"} if event.measure_rest else {}))
        else:
            pitch = _sub(note, "pitch")
            _sub(pitch, "step", spelled.step)
            if spelled.alter:
                _sub(pitch, "alter", spelled.alter)
            _sub(pitch, "octave", spelled.octave)
        _sub(note, "duration", event.duration)
        tie_stop = spelled is not None and spelled.pitch in event.ties_in
        tie_start = spelled is not None and spelled.pitch in event.ties_out
        if tie_stop:
            _sub(note, "tie", type="stop")
        if tie_start:
            _sub(note, "tie", type="start")
        _sub(note, "voice", voice if staff == 1 else voice + 4)
        if not event.measure_rest:
            _sub(note, "type", event.note_type)
            for _ in range(event.dots):
                _sub(note, "dot")
        if spelled is not None and spelled.accidental:
            _sub(note, "accidental", spelled.accidental)
        if event.triplet:
            modification = _sub(note, "time-modification")
            _sub(modification, "actual-notes", 3)
            _sub(modification, "normal-notes", 2)
        _sub(note, "staff", staff)
        if index == 0:
            for level, beam in enumerate(event.beams, start=1):
                _sub(note, "beam", beam, number=level)
        notations = []
        if tie_stop:
            notations.append(("tied", {"type": "stop"}))
        if tie_start:
            notations.append(("tied", {"type": "start"}))
        if index == 0 and event.tuplet in ("start", "single"):
            notations.append(("tuplet", {"type": "start", "bracket": "no"}))
        if index == 0 and event.tuplet in ("stop", "single"):
            notations.append(("tuplet", {"type": "stop"}))
        if notations:
            parent = _sub(note, "notations")
            for tag, attributes in notations:
                _sub(parent, tag, **attributes)


def score_to_musicxml(score: Score) -> str:
    settings = score.settings
    root = ET.Element("score-partwise", version="4.0")
    work = _sub(root, "work")
    _sub(work, "work-title", settings.title)
    identification = _sub(root, "identification")
    encoding = _sub(identification, "encoding")
    _sub(encoding, "software", "Piano Notes Studio")
    part_list = _sub(root, "part-list")
    score_part = _sub(part_list, "score-part", id="P1")
    _sub(score_part, "part-name", "Piano")
    part = _sub(root, "part", id="P1")
    numerator, denominator = settings.time_signature
    written = settings.bpm
    score_end = score.measures[-1].start + score.measures[-1].length if score.measures else 0
    pedal_marks = _pedal_marks(score.pedals, score_end)
    for index, measure in enumerate(score.measures):
        measure_xml = _sub(part, "measure", number=measure.number,
                           **({"implicit": "yes"} if measure.phase else {}))
        if index == 0:
            attributes = _sub(measure_xml, "attributes")
            _sub(attributes, "divisions", DIVISIONS)
            key = _sub(attributes, "key")
            _sub(key, "fifths", settings.key_fifths)
            _sub(key, "mode", settings.mode)
            time = _sub(attributes, "time")
            _sub(time, "beats", numerator)
            _sub(time, "beat-type", denominator)
            _sub(attributes, "staves", 2)
            for number, (sign, line) in ((1, ("G", 2)), (2, ("F", 4))):
                clef = _sub(attributes, "clef", number=number)
                _sub(clef, "sign", sign)
                _sub(clef, "line", line)
            direction = _sub(measure_xml, "direction", placement="above")
            direction_type = _sub(direction, "direction-type")
            metronome = _sub(direction_type, "metronome")
            if settings.compound:
                _sub(metronome, "beat-unit", "quarter")
                _sub(metronome, "beat-unit-dot")
                _sub(metronome, "per-minute", round(settings.bpm / 1.5))
            else:
                _sub(metronome, "beat-unit", "quarter")
                _sub(metronome, "per-minute", round(settings.bpm))
            _sub(direction, "staff", 1)
            _sub(direction, "sound", tempo=round(settings.bpm, 2))
        local = _measure_tempo(score, measure)
        if local and (written is None or abs(local / written - 1) > 0.02):
            _sub(measure_xml, "sound", tempo=round(local, 1))  # playback follows the performance
            written = local
        first = True
        last = measure is score.measures[-1]
        marks = _measure_pedal_marks(pedal_marks, measure, last)
        pedal_voice = _pedal_voice(measure) if marks else None
        for (staff, voice) in sorted(measure.voices):
            if not first:
                backup = _sub(measure_xml, "backup")
                _sub(backup, "duration", measure.length)
            first = False
            events = measure.voices[(staff, voice)]
            for event in events:
                if (staff, voice) == pedal_voice:
                    while marks and (marks[0][0] < event.offset + event.duration or event is events[-1]):
                        position, kind = marks.pop(0)
                        _pedal_xml(measure_xml, kind, position - event.offset)
                _event_xml(measure_xml, event, staff, voice)
        if measure is score.measures[-1]:
            barline = _sub(measure_xml, "barline", location="right")
            _sub(barline, "bar-style", "light-heavy")
    ET.indent(root, space="  ")
    body = ET.tostring(root, encoding="unicode")
    return '<?xml version="1.0" encoding="UTF-8" standalone="no"?>\n' + _DOCTYPE + "\n" + body + "\n"


def _pedal_marks(pedals, score_end: int) -> list[tuple[int, str]]:
    """Sustain pedal presses and lifts in score ticks; a lift comes before a press at the same tick.

    A pedal still down after the last note is lifted at the final bar line.
    """
    marks = []
    for start, end in sorted(pedals or ()):
        end = min(int(end), score_end)
        if end > start:
            marks.append((int(start), "start"))
            marks.append((end, "stop"))
    return sorted(marks, key=lambda mark: (mark[0], mark[1] != "stop"))


def _measure_pedal_marks(marks, measure, last: bool) -> list[tuple[int, str]]:
    """Marks inside ``measure`` as (tick from the measure start, kind); the last one keeps its end."""
    end = measure.start + measure.length
    return [(tick - measure.start, kind) for tick, kind in marks
            if measure.start <= tick < end or (last and tick == end)]


def _pedal_voice(measure):
    """The voice the pedal marks ride on: the first bass-staff voice (marks print below it)."""
    bass = sorted(key for key in measure.voices if key[0] == 2)
    return bass[0] if bass else (sorted(measure.voices)[0] if measure.voices else None)


def _pedal_xml(measure_xml, kind: str, offset: int) -> None:
    """A "Ped." line press or lift, ``offset`` ticks after the next note; it also drives playback."""
    direction = _sub(measure_xml, "direction", placement="below")
    direction_type = _sub(direction, "direction-type")
    _sub(direction_type, "pedal", type=kind, line="yes", sign="yes" if kind == "start" else "no")
    if offset:
        _sub(direction, "offset", offset, sound="yes")
    _sub(direction, "staff", 2)
    _sub(direction, "sound", damper_pedal="yes" if kind == "start" else "no")


def _measure_tempo(score: Score, measure) -> float | None:
    """Quarter-note BPM over a measure when the score follows tracked beats."""
    if score.time_map is None or not score.time_map.follows_beats:
        return None
    seconds = score.tick_seconds(measure.start + measure.length) - score.tick_seconds(measure.start)
    return 60.0 * measure.length / DIVISIONS / seconds if seconds > 0 else None


def write_musicxml(score: Score, path: str | Path) -> Path:
    path = Path(path)
    path.write_text(score_to_musicxml(score), encoding="utf-8")
    return path
