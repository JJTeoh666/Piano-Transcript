"""Key signatures and key-aware pitch spelling."""

from .model import Spelled

STEPS = "CDEFGAB"
NATURAL_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
SHARP_ORDER = "FCGDAEB"
FLAT_ORDER = "BEADGCF"
MAJOR_NAMES = {-7: "C♭", -6: "G♭", -5: "D♭", -4: "A♭", -3: "E♭", -2: "B♭", -1: "F", 0: "C",
               1: "G", 2: "D", 3: "A", 4: "E", 5: "B", 6: "F♯", 7: "C♯"}
MINOR_NAMES = {-7: "A♭", -6: "E♭", -5: "B♭", -4: "F", -3: "C", -2: "G", -1: "D", 0: "A",
               1: "E", 2: "B", 3: "F♯", 4: "C♯", 5: "G♯", 6: "D♯", 7: "A♯"}
# Common keys offered in the window (C♭/C♯ majors and their relatives are rare).
KEY_CHOICES = [(fifths, mode) for mode in ("major", "minor") for fifths in range(-6, 7)]
ACCIDENTAL_SYMBOLS = {"sharp": "♯", "flat": "♭", "natural": "♮", "double-sharp": "𝄪", "flat-flat": "𝄫"}
_ALTER_NAMES = {1: "sharp", -1: "flat", 0: "natural", 2: "double-sharp", -2: "flat-flat"}


def key_name(fifths: int, mode: str) -> str:
    return f"{(MAJOR_NAMES if mode == 'major' else MINOR_NAMES)[fifths]} {mode}"


def parse_key_name(text: str) -> tuple[int, str]:
    for fifths, mode in KEY_CHOICES:
        if key_name(fifths, mode) == text:
            return fifths, mode
    raise ValueError(f"Unknown key: {text}")


def tonic_pc(fifths: int, mode: str) -> int:
    major = (fifths * 7) % 12
    return major if mode == "major" else (major + 9) % 12


def fifths_for_tonic(pc: int, mode: str) -> int:
    """Signature with the fewest accidentals for a tonic pitch class."""
    options = [fifths for fifths in range(-6, 7) if tonic_pc(fifths, mode) == pc % 12]
    return min(options, key=lambda fifths: (abs(fifths), fifths < 0))


def key_alters(fifths: int) -> dict[str, int]:
    alters = dict.fromkeys(STEPS, 0)
    for step in (SHARP_ORDER[:fifths] if fifths > 0 else FLAT_ORDER[:-fifths]):
        alters[step] = 1 if fifths > 0 else -1
    return alters


def _spelling_table(fifths: int, mode: str) -> dict[int, tuple[str, int]]:
    alters = key_alters(fifths)
    table = {(NATURAL_PC[step] + alter) % 12: (step, alter) for step, alter in alters.items()}
    if mode == "minor":
        # Raised 6th and leading tone: G♯ and F♯ in A minor.
        tonic = STEPS.index(next(step for step, alter in alters.items()
                                 if (NATURAL_PC[step] + alter) % 12 == tonic_pc(fifths, mode)))
        for degree in (5, 6):
            step = STEPS[(tonic + degree) % 7]
            raised = alters[step] + 1
            table.setdefault((NATURAL_PC[step] + raised) % 12, (step, raised))
    prefer_sharps = fifths > 0 or (fifths == 0 and mode == "major")
    for pc in range(12):
        if pc in table:
            continue
        natural = next((step for step in STEPS if NATURAL_PC[step] == pc), None)
        if natural is not None:
            table[pc] = (natural, 0)
            continue
        sharp = next(step for step in STEPS if (NATURAL_PC[step] + 1) % 12 == pc)
        flat = next(step for step in STEPS if (NATURAL_PC[step] - 1) % 12 == pc)
        if prefer_sharps:
            table[pc] = (sharp, 1)
        else:
            table[pc] = (flat, -1)
    if fifths == 0 and mode == "major":
        table[10] = ("B", -1)  # B♭ is the usual chromatic note in C major.
    return table


def spell_pitch(pitch: int, fifths: int, mode: str) -> Spelled:
    step, alter = _spelling_table(fifths, mode)[pitch % 12]
    natural = pitch - alter
    return Spelled(pitch, step, alter, natural // 12 - 1)


def _enharmonic_choices(pc: int) -> list[tuple[str, int]]:
    """Standard (step, alter) spellings for a pitch class with |alter| <= 1."""
    choices = []
    for step in STEPS:
        diff = (pc - NATURAL_PC[step]) % 12
        if diff == 0:
            choices.append((step, 0))
        elif diff == 1:
            choices.append((step, 1))
        elif diff == 11:
            choices.append((step, -1))
    return choices


def spell_pitch_in_context(pitch: int, fifths: int, mode: str, *,
                           chord_pitches: list[int] | None = None,
                           next_pitches: list[int] | None = None,
                           prev_pitches: list[int] | None = None) -> Spelled:
    """Spell a pitch using key context plus chord thirds and chromatic voice-leading.

    Diatonic notes in ``(fifths, mode)`` keep their key spelling. Chromatic notes choose
    between standard sharp/flat spellings to form stacked thirds in chords (e.g. C–E♭–G,
    D–F♯–A) and resolve chromatic half-steps cleanly (C♯→D, E♭→D).
    """
    alters = key_alters(fifths)
    diatonic = {(NATURAL_PC[step] + alter) % 12: (step, alter) for step, alter in alters.items()}
    pc = pitch % 12
    if pc in diatonic:
        step, alter = diatonic[pc]
        return Spelled(pitch, step, alter, (pitch - alter) // 12 - 1)
    default_step, default_alter = _spelling_table(fifths, mode)[pc]
    choices = _enharmonic_choices(pc)
    if (default_step, default_alter) not in choices:
        choices.append((default_step, default_alter))

    def score(choice: tuple[str, int]) -> float:
        step, alter = choice
        idx = STEPS.index(step)
        value = 0.0
        if choice == (default_step, default_alter):
            value += 0.6  # tie-breaker toward the key's default chromatic spelling
        if abs(alter) > 1:
            value -= 1.5
        # Chord harmony: reward forming a diatonic third (letter distance 2 or 5 mod 7)
        # with a simultaneous diatonic chord tone a minor/major third away.
        if chord_pitches:
            for other in chord_pitches:
                if other == pitch:
                    continue
                opc = other % 12
                if opc not in diatonic:
                    continue
                ostep = diatonic[opc][0]
                semis = (other - pitch) % 12
                step_dist = (STEPS.index(ostep) - idx) % 7
                if semis in (3, 4) and step_dist == 2:
                    value += 2.0
                elif semis in (8, 9) and step_dist == 5:
                    value += 2.0
                elif semis in (3, 4, 8, 9) and step_dist in (1, 3, 4, 6):
                    value -= 1.0  # avoid diminished 4th / augmented 2nd inside a triad
        # Chromatic voice-leading: +1 semitone resolution prefers raised/sharp spelling
        # (resolving to the next letter name); -1 semitone prefers lowered/flat spelling.
        if next_pitches:
            if (pitch + 1) in next_pitches:
                target = diatonic.get((pitch + 1) % 12)
                if target is not None and (STEPS.index(target[0]) - idx) % 7 == 1:
                    value += 1.6
                elif alter > 0:
                    value += 0.8
            if (pitch - 1) in next_pitches:
                target = diatonic.get((pitch - 1) % 12)
                if target is not None and (idx - STEPS.index(target[0])) % 7 == 1:
                    value += 1.6
                elif alter < 0:
                    value += 0.8
        if prev_pitches:
            if (pitch - 1) in prev_pitches:
                if alter > 0:
                    value += 0.4  # ascending chromatic line (C -> C# -> D)
            if (pitch + 1) in prev_pitches:
                if alter < 0:
                    value += 0.4  # descending chromatic line (E -> Eb -> D)
        return value

    step, alter = max(choices, key=score)
    natural = pitch - alter
    return Spelled(pitch, step, alter, natural // 12 - 1)


class AccidentalState:
    """Tracks which accidentals are in force within one measure of one staff."""

    def __init__(self, fifths: int) -> None:
        self.key = key_alters(fifths)
        self.current: dict[tuple[str, int], int] = {}

    def reset(self) -> None:
        self.current.clear()

    def apply(self, spelled: Spelled, tied: bool = False) -> Spelled:
        key = (spelled.step, spelled.octave)
        in_force = self.current.get(key, self.key[spelled.step])
        if tied:
            return spelled
        if spelled.alter != in_force:
            spelled.accidental = _ALTER_NAMES[spelled.alter]
            self.current[key] = spelled.alter
        return spelled


def staff_position(spelled: Spelled, staff: int) -> float:
    """Vertical position in staff spaces: 0 is the bottom line, 4 the top line."""
    bottom = 30 if staff == 1 else 18  # E4 for treble, G2 for bass
    return (spelled.diatonic - bottom) / 2


def key_signature_positions(fifths: int, staff: int) -> list[tuple[float, str]]:
    sharps = (4, 2.5, 4.5, 3, 1.5, 3.5, 2)
    flats = (2, 3.5, 1.5, 3, 1, 2.5, 0.5)
    shift = 0 if staff == 1 else -1
    if fifths > 0:
        return [(y + shift, "sharp") for y in sharps[:fifths]]
    return [(y + shift, "flat") for y in flats[:-fifths]]
