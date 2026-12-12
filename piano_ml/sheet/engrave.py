"""Matplotlib engraver for a quantized grand-staff Score.

Coordinates are in staff spaces: the treble staff's bottom line of a system is
at y0 and its top line at y0 + 4; the bass staff spans y0 - 10 .. y0 - 6.
"""

import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Ellipse, PathPatch, Polygon
from matplotlib.path import Path
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D

from ..plot_fonts import plot_font_families
from ..score import music_font
from .model import DIVISIONS, Event, Measure, Score
from .spelling import ACCIDENTAL_SYMBOLS, key_name, key_signature_positions, staff_position

INK = "#111827"
MUTED = "#667085"
ACCENT = "#126b60"
PAGE_WIDTH = 100.0
SYSTEM_HEIGHT = 30.0
TOP_MARGIN = 14.0
HEAD_W, HEAD_H = 1.3, 1.0
STEM = 3.5
REST_GLYPHS = {"whole": "\U0001d13b", "half": "\U0001d13c", "quarter": "\U0001d13d",
               "eighth": "\U0001d13e", "16th": "\U0001d13f", "32nd": "\U0001d140"}
FILLED = {"quarter", "eighth", "16th", "32nd"}
FLAGS = {"eighth": 1, "16th": 2, "32nd": 3}


@dataclass
class SheetOptions:
    systems_per_page: int = 4
    note_names: bool = False
    pedal_marks: bool = True
    dynamics: bool = False
    page_width: float = PAGE_WIDTH  # staff spaces; wider pages fit more measures per system
    compact: bool = False  # small header band (for the embedded Staff tab)


@dataclass
class System:
    measures: list[Measure]
    header: float
    columns: dict[tuple[int, int], float] = field(default_factory=dict)  # (measure, offset) -> x
    bars: list[float] = field(default_factory=list)  # x of each measure's right barline


# ---------------------------------------------------------------- glyphs

@lru_cache(maxsize=64)
def _glyph_path(char: str, music: bool = True):
    font = music_font() if music else None
    properties = font if font is not None else FontProperties(family="DejaVu Sans")
    path = TextPath((0, 0), char, size=1, prop=properties)
    box = path.get_extents()
    return path, box


def glyph(char: str, x: float, y: float, height: float, *, anchor: str = "center", color: str = INK,
          music: bool = True, zorder: float = 3) -> PathPatch:
    """A font glyph scaled to `height` data units with its box centred (or left-aligned) on x."""
    path, box = _glyph_path(char, music)
    scale = height / max(box.height, 1e-6)
    left = x - box.width * scale / 2 if anchor == "center" else x
    transform = Affine2D().translate(-box.x0, -box.y0).scale(scale).translate(left, y - height / 2)
    return PathPatch(transform.transform_path(path), facecolor=color, edgecolor="none", zorder=zorder)


def glyph_width(char: str, height: float, music: bool = True) -> float:
    _path, box = _glyph_path(char, music)
    return box.width * height / max(box.height, 1e-6)


# ---------------------------------------------------------------- layout

def _spacing(ticks: int) -> float:
    return 1.3 + 1.25 * math.log2(1 + ticks / (DIVISIONS / 4))


def _measure_columns(measure: Measure) -> list[tuple[int, float]]:
    """Natural (unjustified) width needed after each onset column in a measure."""
    onsets: dict[int, float] = {}
    for events in measure.voices.values():
        for event in events:
            if event.hidden or event.measure_rest:
                continue
            extra = 0.0
            if any(s.accidental for s in event.spelled):
                extra += 1.1 * min(2, sum(1 for s in event.spelled if s.accidental))
            if event.dots:
                extra += 0.4
            onsets[event.offset] = max(onsets.get(event.offset, 0.0), extra)
    if not onsets:
        return [(0, 0.0)]
    return sorted(onsets.items())


def measure_width(measure: Measure) -> float:
    columns = _measure_columns(measure)
    width = 1.2
    for index, (offset, extra) in enumerate(columns):
        following = columns[index + 1][0] if index + 1 < len(columns) else measure.length
        width += extra + _spacing(following - offset)
    return max(width + 0.4, 7.0)


def header_width(score: Score, first: bool) -> float:
    fifths = abs(score.settings.key_fifths)
    width = 4.2 + (0.95 * fifths + 0.6 if fifths else 0)
    return width + (2.6 if first else 0)


def layout(score: Score, page_width: float = PAGE_WIDTH) -> list[System]:
    systems: list[System] = []
    current: list[Measure] = []
    widths: list[float] = []
    first = True
    for measure in score.measures:
        width = measure_width(measure)
        available = page_width - header_width(score, first)
        if current and sum(widths) + width > available:
            systems.append(_justify(score, current, widths, first, stretch=True, page_width=page_width))
            current, widths, first = [], [], False
        current.append(measure)
        widths.append(width)
    if current:
        available = page_width - header_width(score, first)
        stretch = sum(widths) > 0.6 * available
        systems.append(_justify(score, current, widths, first, stretch=stretch, page_width=page_width))
    return systems


def _justify(score: Score, measures: list[Measure], widths: list[float], first: bool, stretch: bool,
             page_width: float = PAGE_WIDTH) -> System:
    header = header_width(score, first)
    available = page_width - header
    scale = available / sum(widths) if stretch or sum(widths) > available else 1.0
    system = System(measures, header)
    x = header
    for measure, width in zip(measures, widths):
        columns = _measure_columns(measure)
        natural = [extra + _spacing((columns[i + 1][0] if i + 1 < len(columns) else measure.length) - offset)
                   for i, (offset, extra) in enumerate(columns)]
        inner = width * scale - 1.2 * scale
        factor = inner / max(sum(natural) + 0.4, 1e-6)
        position = x + 1.2 * scale
        for (offset, extra), natural_width in zip(columns, natural):
            system.columns[(measure.number, offset)] = position + extra * factor
            position += natural_width * factor
        x += width * scale
        system.bars.append(x)
    return system


def _event_x(system: System, measure: Measure, event: Event) -> float:
    key = (measure.number, event.offset)
    if key in system.columns:
        return system.columns[key]
    # Hidden/measure rests: interpolate between known columns.
    points = sorted((offset, x) for (number, offset), x in system.columns.items() if number == measure.number)
    index = system.measures.index(measure)
    left = system.bars[index - 1] if index else system.header
    offsets = [0] + [offset for offset, _ in points] + [measure.length]
    xs = [left + 1.2] + [x for _, x in points] + [system.bars[index] - 1.0]
    return float(np.interp(event.offset, offsets, xs))


def tick_to_x(system: System, tick: float) -> float:
    points = [(measure.start + offset, x) for (number, offset), x in system.columns.items()
              for measure in system.measures if measure.number == number]
    for index, measure in enumerate(system.measures):
        left = system.bars[index - 1] if index else system.header
        points.extend([(measure.start, left + 0.6), (measure.start + measure.length, system.bars[index] - 0.3)])
    points.sort()
    return float(np.interp(tick, [p[0] for p in points], [p[1] for p in points]))


def page_count(score: Score, options: SheetOptions) -> int:
    return max(1, math.ceil(len(layout(score, options.page_width)) / options.systems_per_page))


def top_margin(options: SheetOptions) -> float:
    return 6.0 if options.compact else TOP_MARGIN


def page_height(options: SheetOptions) -> float:
    return top_margin(options) + options.systems_per_page * SYSTEM_HEIGHT


@dataclass
class PageView:
    """What one drawn page shows, for cursors and click-to-seek."""
    axis: object
    page: int
    pages: int
    rows: list[tuple[System, float]]  # (system, y of its top treble line)
    first_system: int  # index of rows[0] in the whole layout


def locate_tick(systems: list[System], tick: float, systems_per_page: int) -> tuple[int, int, float]:
    """(page, system index, x) where ``tick`` is drawn."""
    index = 0
    for number, system in enumerate(systems):
        if system.measures[0].start <= tick:
            index = number
    system = systems[index]
    return index // systems_per_page, index, tick_to_x(system, tick)


def x_to_tick(system: System, x: float) -> float:
    points = sorted({(tick_to_x(system, tick), tick) for tick in _system_ticks(system)})
    return float(np.interp(x, [p[0] for p in points], [p[1] for p in points]))


def _system_ticks(system: System) -> list[float]:
    ticks = [measure.start + offset for (number, offset) in system.columns
             for measure in system.measures if measure.number == number]
    for measure in system.measures:
        ticks.extend([measure.start, measure.start + measure.length])
    return sorted(set(ticks))


# ---------------------------------------------------------------- drawing

class _Ink:
    def __init__(self) -> None:
        self.lines: list = []
        self.widths: list = []
        self.patches: list = []
        self.hollow: list = []

    def line(self, x1, y1, x2, y2, width=1.0):
        self.lines.append([(x1, y1), (x2, y2)])
        self.widths.append(width)

    def flush(self, axis):
        if self.lines:
            axis.add_collection(LineCollection(self.lines, colors=INK, linewidths=self.widths,
                                               capstyle="butt", zorder=2))
        if self.patches:
            axis.add_collection(PatchCollection(self.patches, match_original=True, zorder=3))
        if self.hollow:
            axis.add_collection(PatchCollection(self.hollow, match_original=True, zorder=4))


def _clef(ink: _Ink, x: float, y0: float) -> None:
    font = music_font()
    if font is None:
        return
    ink.patches.append(glyph("\U0001d11e", x + 1.2, y0 + 1.6, 7.2))
    ink.patches.append(glyph("\U0001d122", x + 1.2, y0 - 10 + 2.6, 3.3))


def _accidental_glyph(ink: _Ink, kind: str, x: float, y: float) -> None:
    symbol = ACCIDENTAL_SYMBOLS[kind]
    height = {"sharp": 2.6, "natural": 2.6, "flat": 2.3}.get(kind, 1.2)
    centre = y + (0.55 if kind == "flat" else 0)
    ink.patches.append(glyph(symbol, x, centre, height))


def _system_frame(axis, ink: _Ink, score: Score, system: System, y0: float, first: bool) -> None:
    right = system.bars[-1] if system.bars else PAGE_WIDTH
    for bottom in (y0, y0 - 10):
        for line in range(5):
            ink.line(0, bottom + line, right, bottom + line, 0.7)
    ink.line(0, y0 - 10, 0, y0 + 4, 1.2)
    brace = Path([(-0.2, y0 + 4), (-1.4, y0 + 3), (-0.3, y0 - 1.5), (-1.0, y0 - 3),
                  (-0.3, y0 - 4.5), (-1.4, y0 - 9), (-0.2, y0 - 10)],
                 [Path.MOVETO, Path.CURVE3, Path.CURVE3, Path.CURVE3, Path.CURVE3, Path.CURVE3, Path.CURVE3])
    axis.add_patch(PathPatch(brace, fill=False, linewidth=2.2, color=INK, capstyle="round"))
    _clef(ink, 0.4, y0)
    x = 3.8
    for staff, bottom in ((1, y0), (2, y0 - 10)):
        for index, (position, kind) in enumerate(key_signature_positions(score.settings.key_fifths, staff)):
            _accidental_glyph(ink, kind, x + 0.5 + index * 0.95, bottom + position)
    x += (0.95 * abs(score.settings.key_fifths) + 0.6) if score.settings.key_fifths else 0
    if first:
        numerator, denominator = score.settings.time_signature
        for bottom in (y0, y0 - 10):
            ink.patches.append(glyph(str(numerator), x + 1.0, bottom + 3, 2.0, music=False))
            ink.patches.append(glyph(str(denominator), x + 1.0, bottom + 1, 2.0, music=False))
    for index, bar in enumerate(system.bars):
        final = system.measures[index] is score.measures[-1]
        ink.line(bar, y0 - 10, bar, y0 + 4, 0.9)
        if final:
            ink.line(bar - 0.6, y0 - 10, bar - 0.6, y0 + 4, 0.9)
            axis.add_patch(Polygon([(bar - 0.35, y0 - 10), (bar, y0 - 10), (bar, y0 + 4), (bar - 0.35, y0 + 4)],
                                   closed=True, facecolor=INK, edgecolor="none"))
    if system.measures[0] is not score.measures[0]:  # the opening system carries no number
        axis.text(0.2, y0 + 5.6, str(system.measures[0].number), fontsize=7, color=MUTED,
                  fontfamily=plot_font_families())


@dataclass
class _Placed:
    event: Event
    x: float
    ys: list[float]
    direction: int
    staff_bottom: float
    stem_x: float = 0.0
    stem_end: float = 0.0
    stem_start: float | None = None
    shifted: dict = field(default_factory=dict)


def _direction(measure: Measure, staff: int, voice: int, positions: list[float]) -> int:
    if (staff, 2) in measure.voices:
        return 1 if voice == 1 else -1
    if not positions:
        return 1
    middle = 2
    farthest = max(positions, key=lambda p: abs(p - middle))
    return -1 if farthest >= middle else 1


def _draw_voice(axis, ink: _Ink, system: System, measure: Measure, staff: int, voice: int,
                events: list[Event], y0: float, ties: dict, options: SheetOptions) -> None:
    bottom = y0 if staff == 1 else y0 - 10
    placed: list[_Placed] = []
    groups: list[list[_Placed]] = []
    group: list[_Placed] = []
    for event in events:
        if event.hidden:
            continue
        x = _event_x(system, measure, event)
        positions = [staff_position(spelled, staff) for spelled in event.spelled]
        item = _Placed(event, x, [bottom + p for p in positions], _direction(measure, staff, voice, positions), bottom)
        placed.append(item)
        if event.beams and event.beams[0] in ("begin", "continue", "end"):
            group.append(item)
            if event.beams[0] == "end":
                groups.append(group)
                group = []
    if group:
        groups.append(group)
    for members in groups:  # one stem direction per beam group
        if (staff, 2) not in measure.voices:
            positions = [y - bottom for item in members for y in item.ys]
            farthest = max(positions, key=lambda p: abs(p - 2))
            direction = -1 if farthest >= 2 else 1
            for item in members:
                item.direction = direction
    for item in placed:
        if item.event.is_rest:
            _draw_rest(ink, item, measure, staff, voice, system)
        else:
            _draw_chord(axis, ink, item, options)
    for members in groups:
        _draw_beams(ink, members)
    for item in placed:
        if not item.event.is_rest and not item.event.beams and item.event.note_type in FLAGS:
            _draw_flags(ink, item)
    _draw_tuplets(axis, placed)
    for item in placed:
        _draw_ties(ink, item, staff, voice, system, ties)


def _block(ink: _Ink, x: float, low: float, high: float, half_width: float = 0.65) -> None:
    ink.patches.append(Polygon([(x - half_width, low), (x + half_width, low), (x + half_width, high),
                                (x - half_width, high)], closed=True, facecolor=INK, edgecolor="none"))


def _draw_rest(ink: _Ink, item: _Placed, measure: Measure, staff: int, voice: int, system: System) -> None:
    event = item.event
    lift = 2.0 if (staff, 2) in measure.voices and voice == 1 else 0.0
    base = item.staff_bottom + lift
    if event.measure_rest:
        index = system.measures.index(measure)
        left = system.bars[index - 1] if index else system.header
        _block(ink, (left + system.bars[index]) / 2, base + 2.5, base + 3.0)
        return
    x = item.x + HEAD_W / 2
    char = REST_GLYPHS[event.note_type]
    if event.note_type == "whole":
        _block(ink, x, base + 2.5, base + 3.0)  # hangs from the fourth line
    elif event.note_type == "half":
        _block(ink, x, base + 2.0, base + 2.5)  # sits on the middle line
    elif event.note_type == "quarter":
        ink.patches.append(glyph(char, x, base + 2.0, 2.9))
    elif event.note_type == "eighth":
        ink.patches.append(glyph(char, x, base + 2.0, 1.9))
    elif event.note_type == "32nd":
        ink.patches.append(glyph(char, x, base + 1.6, 3.6))
    else:
        ink.patches.append(glyph(char, x, base + 1.6, 2.9))
    for dot in range(event.dots):
        ink.patches.append(Ellipse((x + 1.0 + 0.5 * dot, base + 2.5), 0.32, 0.32, facecolor=INK, edgecolor="none"))


def _draw_chord(axis, ink: _Ink, item: _Placed, options: SheetOptions) -> None:
    event = item.event
    direction = item.direction
    cx = item.x + HEAD_W / 2
    order = sorted(range(len(item.ys)), key=lambda i: item.ys[i], reverse=direction < 0)
    previous_y, previous_shifted = None, False
    for index in order:
        y = item.ys[index]
        shifted = previous_y is not None and abs(y - previous_y) < 0.75 and not previous_shifted
        item.shifted[index] = shifted
        previous_y, previous_shifted = y, shifted
    filled = event.note_type in FILLED
    whole = event.note_type == "whole"
    for index, y in enumerate(item.ys):
        x = cx + (direction * (HEAD_W - 0.1) if item.shifted[index] else 0)
        width = HEAD_W * (1.15 if whole else 1)
        head = Ellipse((x, y), width, HEAD_H * 0.92, angle=0 if whole else 20,
                       facecolor=INK if filled else "white", edgecolor=INK,
                       linewidth=1.6 if not filled else 0.5, zorder=4)
        (ink.patches if filled else ink.hollow).append(head)
        local = y - item.staff_bottom
        for ledger in range(-1, math.floor(local) - 1, -1) if local <= -1 else ():
            ink.line(x - width / 2 - 0.4, item.staff_bottom + ledger, x + width / 2 + 0.4, item.staff_bottom + ledger, 0.8)
        for ledger in range(5, math.floor(local) + 1) if local >= 5 else ():
            ink.line(x - width / 2 - 0.4, item.staff_bottom + ledger, x + width / 2 + 0.4, item.staff_bottom + ledger, 0.8)
        for dot in range(event.dots):
            dot_y = y if (local * 2) % 2 == 1 else y + 0.5
            right = cx + HEAD_W / 2 + (HEAD_W if any(item.shifted.values()) and direction > 0 else 0)
            ink.patches.append(Ellipse((right + 0.55 + 0.5 * dot, dot_y), 0.32, 0.32, facecolor=INK, edgecolor="none"))
    accidentals = sorted(((y, s.accidental) for y, s in zip(item.ys, event.spelled) if s.accidental),
                         key=lambda pair: -pair[0])
    columns: list[float] = []
    left_edge = cx - HEAD_W / 2 - (HEAD_W if direction < 0 and any(item.shifted.values()) else 0)
    for y, kind in accidentals:
        column = next((c for c, last in enumerate(columns) if last - y >= 3.0), len(columns))
        if column == len(columns):
            columns.append(y)
        columns[column] = y
        _accidental_glyph(ink, kind, left_edge - 0.75 - column * 1.0, y)
    if options.note_names:
        names = " ".join(s.step + ACCIDENTAL_SYMBOLS.get(s.accidental or "", "") for s in
                         sorted(event.spelled, key=lambda s: -s.pitch) if s.pitch not in event.ties_in)
        if names:
            low = min(item.ys + [item.staff_bottom - 0.5])
            axis.text(cx, low - 1.6, names, fontsize=5.5, color=ACCENT, ha="center", va="top",
                      fontfamily=plot_font_families())
    if whole:
        return
    item.stem_x = cx + (HEAD_W / 2 - 0.05) * direction
    stem_len = STEM + (0.6 if event.note_type == "32nd" else 0.0)
    if direction > 0:
        item.stem_end = max(item.ys) + stem_len
        start = min(item.ys)
    else:
        item.stem_end = min(item.ys) - stem_len
        start = max(item.ys)
    # Stems reach the middle line when notes sit far outside the staff.
    middle = item.staff_bottom + 2
    if direction > 0 and item.stem_end < middle:
        item.stem_end = middle
    if direction < 0 and item.stem_end > middle:
        item.stem_end = middle
    item.stem_start = start
    if not event.beams:
        ink.line(item.stem_x, start, item.stem_x, item.stem_end, 1.0)


def _draw_beams(ink: _Ink, members: list[_Placed]) -> None:
    notes = [item for item in members if not item.event.is_rest and item.stem_start is not None]
    if len(notes) < 2:
        for item in notes:
            ink.line(item.stem_x, item.stem_start, item.stem_x, item.stem_end, 1.0)
            _draw_flags(ink, item)
        return
    direction = notes[0].direction
    first, last = notes[0], notes[-1]
    reference = (lambda item: max(item.ys)) if direction > 0 else (lambda item: min(item.ys))
    run = last.stem_x - first.stem_x
    slope = 0.0 if run <= 0 else (reference(last) - reference(first)) / run
    slope = max(-0.12, min(0.12, slope * 0.5))
    max_beams = max((len(item.event.beams) for item in notes), default=1)
    stem_len = STEM + (0.6 if max_beams >= 3 else 0.0)
    offset = max(direction * (reference(item) + direction * stem_len - (reference(first) + slope * (item.stem_x - first.stem_x)))
                 for item in notes)
    def beam_y(x):
        return reference(first) + slope * (x - first.stem_x) + direction * offset
    # Keep the beam reaching the middle line for notes far outside the staff.
    for item in notes:
        end = beam_y(item.stem_x)
        ink.line(item.stem_x, item.stem_start, item.stem_x, end, 1.0)
        item.stem_end = end
    thickness = (0.42 if max_beams >= 3 else 0.5) * direction
    step_y = 0.68 if max_beams >= 3 else 0.8
    def bar(x1, x2, level):
        shift = -direction * step_y * level
        y1, y2 = beam_y(x1) + shift, beam_y(x2) + shift
        ink.patches.append(Polygon([(x1 - 0.05, y1), (x2 + 0.05, y2), (x2 + 0.05, y2 - thickness),
                                    (x1 - 0.05, y1 - thickness)], closed=True, facecolor=INK, edgecolor="none"))
    bar(first.stem_x, last.stem_x, 0)
    for level in (1, 2):
        start_x = None
        for item in notes:
            state = item.event.beams[level] if len(item.event.beams) > level else None
            if state == "begin":
                start_x = item.stem_x
            elif state == "end" and start_x is not None:
                bar(start_x, item.stem_x, level)
                start_x = None
            elif state == "forward hook":
                bar(item.stem_x, item.stem_x + 1.1, level)
            elif state == "backward hook":
                bar(item.stem_x - 1.1, item.stem_x, level)


def _draw_flags(ink: _Ink, item: _Placed) -> None:
    if item.stem_start is None:
        return
    direction = item.direction
    x = item.stem_x
    ink.line(x, item.stem_start, x, item.stem_end, 1.0)
    count = FLAGS.get(item.event.note_type, 0)
    gap = 0.72 if count >= 3 else 0.9
    for flag in range(count):
        tip = item.stem_end - direction * flag * gap
        d = -direction  # flags hang back toward the note head
        path = Path([(x, tip), (x + 0.15, tip + d * 0.9), (x + 1.45, tip + d * 1.2), (x + 0.95, tip + d * 2.9),
                     (x + 1.15, tip + d * 1.7), (x + 0.35, tip + d * 1.4), (x, tip + d * 1.05),
                     (x, tip)],
                    [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CURVE4,
                     Path.CLOSEPOLY])
        ink.patches.append(PathPatch(path, facecolor=INK, edgecolor=INK, linewidth=0.3))


def _draw_tuplets(axis, placed: list[_Placed]) -> None:
    group: list[_Placed] = []
    for item in placed:
        if item.event.tuplet in ("start", "single"):
            group = [item]
        elif group:
            group.append(item)
        if item.event.tuplet in ("stop", "single") and group:
            notes = [g for g in group if not g.event.is_rest and g.stem_start is not None]
            direction = notes[0].direction if notes else 1
            x = (group[0].x + group[-1].x) / 2 + HEAD_W / 2
            if notes:
                extreme = max(n.stem_end for n in notes) if direction > 0 else min(n.stem_end for n in notes)
            else:
                extreme = group[0].staff_bottom + (5 if direction > 0 else -1)
            axis.text(x, extreme + direction * 0.9, "3", fontsize=7, style="italic", ha="center",
                      va="bottom" if direction > 0 else "top", color=INK, fontfamily=plot_font_families())
            group = []


def _tie_arc(ink: _Ink, x1: float, x2: float, y: float, direction: int) -> None:
    side = -1 if direction > 0 else 1
    span = max(0.6, x2 - x1)
    height = min(1.2, 0.35 + span * 0.06)
    path = Path([(x1, y + side * 0.55), (x1 + span * 0.25, y + side * (0.55 + height)),
                 (x2 - span * 0.25, y + side * (0.55 + height)), (x2, y + side * 0.55),
                 (x2 - span * 0.25, y + side * (0.35 + height)), (x1 + span * 0.25, y + side * (0.35 + height)),
                 (x1, y + side * 0.55)],
                [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CURVE4])
    ink.patches.append(PathPatch(path, facecolor=INK, edgecolor=INK, linewidth=0.3))


def _draw_ties(ink: _Ink, item: _Placed, staff: int, voice: int, system: System, ties: dict) -> None:
    event = item.event
    cx = item.x + HEAD_W / 2
    for spelled, y in zip(event.spelled, item.ys):
        key = (staff, voice, spelled.pitch)
        if spelled.pitch in event.ties_in:
            start = ties.pop(key, None)
            if start is not None:
                _tie_arc(ink, start[0], cx - 0.55, y, start[2])
            else:  # continued from the previous system
                _tie_arc(ink, system.header - 0.8, cx - 0.55, y, item.direction)
        if spelled.pitch in event.ties_out:
            ties[key] = (cx + 0.55, y, item.direction)


def _finish_ties(ink: _Ink, ties: dict, right: float) -> None:
    for x, y, direction in ties.values():
        _tie_arc(ink, x, right + 0.6, y, direction)
    ties.clear()


def _dynamic(velocity: float) -> str:
    for limit, mark in ((40, "pp"), (55, "p"), (68, "mp"), (82, "mf"), (100, "f")):
        if velocity < limit:
            return mark
    return "ff"


def draw_sheet(figure, score: Score, page: int = 0, options: SheetOptions | None = None) -> tuple[int, int]:
    """Draw one page of the score. Returns (page, pages)."""
    view = draw_page(figure, score, page, options)
    return view.page, view.pages


def draw_page(figure, score: Score, page: int = 0, options: SheetOptions | None = None,
              systems: list[System] | None = None, axes_rect=(0.03, 0.01, 0.94, 0.98)) -> PageView:
    """Draw one page; ``systems`` may be a cached ``layout`` result for the same page width."""
    options = options or SheetOptions()
    systems = systems if systems is not None else layout(score, options.page_width)
    pages = max(1, math.ceil(len(systems) / options.systems_per_page))
    page = max(0, min(page, pages - 1))
    shown = systems[page * options.systems_per_page:(page + 1) * options.systems_per_page]
    height = page_height(options)
    width = options.page_width
    figure.clear()
    figure.set_facecolor("white")
    axis = figure.add_axes(list(axes_rect))
    axis.set_xlim(-2.5, width + 1.0)
    axis.set_ylim(-height, 0)
    axis.set_aspect("equal", adjustable="box")
    axis.axis("off")
    settings = score.settings
    family = plot_font_families()
    if options.compact:
        axis.text(width, -1.6, f"{settings.title}  ·  {key_name(settings.key_fifths, settings.mode)}  ·  "
                  f"{settings.time_signature[0]}/{settings.time_signature[1]}  ·  page {page + 1}/{pages}",
                  ha="right", va="center", fontsize=7.5, color=MUTED, fontfamily=family)
    elif page == 0:
        axis.text(width / 2, -3.5, settings.title, ha="center", va="center", fontsize=15,
                  color=INK, fontfamily=family)
        axis.text(width, -7.2, f"{key_name(settings.key_fifths, settings.mode)}  ·  "
                  f"{settings.time_signature[0]}/{settings.time_signature[1]}", ha="right", va="center",
                  fontsize=7.5, color=MUTED, fontfamily=family)
    else:
        axis.text(width, -3.0, f"{settings.title}  ·  page {page + 1}", ha="right", va="center",
                  fontsize=7.5, color=MUTED, fontfamily=family)
    rows: list[tuple[System, float]] = []
    ink = _Ink()
    previous_dynamic = None
    for index, system in enumerate(shown):
        first_system = page == 0 and index == 0
        y0 = -top_margin(options) - index * SYSTEM_HEIGHT - 9.0
        rows.append((system, y0))
        if first_system:
            beat_note = "♩." if settings.compound else "♩"
            tempo = settings.bpm / 1.5 if settings.compound else settings.bpm
            axis.text(system.header, y0 + 7.6, f"{beat_note} = {round(tempo)}", fontsize=9, color=INK,
                      fontfamily=["Segoe UI Symbol", *family], va="center")
        _system_frame(axis, ink, score, system, y0, system is systems[0])
        ties: dict = {}
        for measure in system.measures:
            for (staff, voice) in sorted(measure.voices):
                _draw_voice(axis, ink, system, measure, staff, voice, measure.voices[(staff, voice)], y0, ties, options)
            if options.dynamics:
                velocities = [e.velocity for events in measure.voices.values() for e in events
                              if e.pitches and not e.ties_in.issuperset(e.pitches)]
                if velocities:
                    mark = _dynamic(float(np.mean(velocities)))
                    if mark != previous_dynamic:
                        axis.text(_event_x(system, measure, measure.voices[(1, 1)][0]) if (1, 1) in measure.voices
                                  else system.columns.get((measure.number, 0), system.header),
                                  y0 - 3.0, mark, fontsize=8.5, style="italic", weight="bold",
                                  color=INK, fontfamily=["Times New Roman", "serif"], va="center")
                        previous_dynamic = mark
        _finish_ties(ink, ties, system.bars[-1])
        if options.pedal_marks and score.pedals:
            first_tick = system.measures[0].start
            last_tick = system.measures[-1].start + system.measures[-1].length
            y = y0 - 10 - 5.2
            for start, end in score.pedals:
                if end <= first_tick or start >= last_tick:
                    continue
                x1 = tick_to_x(system, max(start, first_tick))
                x2 = tick_to_x(system, min(end, last_tick))
                if start >= first_tick:
                    axis.text(x1, y, "Ped.", fontsize=6.5, style="italic", color=MUTED, va="center",
                              fontfamily=["Times New Roman", "serif"])
                    x1 += 3.0
                if x2 > x1:
                    axis.plot([x1, x2], [y - 0.4, y - 0.4], color=MUTED, linewidth=0.6)
                if end <= last_tick:
                    axis.plot([x2, x2], [y - 0.4, y + 0.6], color=MUTED, linewidth=0.6)
    ink.flush(axis)
    return PageView(axis, page, pages, rows, page * options.systems_per_page)
