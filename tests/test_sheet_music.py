import random

import numpy as np
import tkinter as tk
import unittest
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from piano_ml.decode import pitch_name
from piano_ml.sheet import ScoreSettings, build_score, score_to_musicxml, suggest
from piano_ml.sheet.analyze import detect_keys
from piano_ml.sheet.arrange import Meter
from piano_ml.sheet.engrave import SheetOptions, draw_sheet
from piano_ml.sheet.quantize import choose_eighth_beats, choose_triplet_beats, quantize
from piano_ml.sheet.spelling import AccidentalState, spell_pitch
from piano_ml.viewer import read_prediction

PROJECT = Path(__file__).resolve().parent.parent


def note(pitch, start, end, velocity=80):
    return {"pitch": pitch, "name": pitch_name(pitch), "start": start, "end": end,
            "velocity": velocity, "confidence": 1.0}


def result_from(notes, pedals=()):
    duration = max((n["end"] for n in notes), default=1.0) + 0.5
    return {"duration": duration, "notes": notes, "chords": [],
            "pedals": [{"start": a, "end": b} for a, b in pedals]}


def beats(bpm, events, offset=0.5, jitter=0.0, seed=3):
    """events: (pitch, beat, length in beats)."""
    rng = random.Random(seed)
    period = 60 / bpm
    notes = []
    for pitch, beat, length in events:
        shift = rng.uniform(-jitter, jitter)
        notes.append(note(pitch, offset + beat * period + shift,
                          offset + (beat + length) * period - 0.02 + shift, 95 if beat % 1 == 0 else 70))
    return result_from(notes)


def check_measures(test, score):
    for measure in score.measures:
        for key, events in measure.voices.items():
            if any(event.measure_rest for event in events):
                test.assertEqual(len(events), 1)
                continue
            position = 0
            for event in events:
                test.assertEqual(event.offset, position, (measure.number, key))
                position += event.duration
            test.assertEqual(position, measure.length, (measure.number, key))


SCALE = [(60 + step, index, 1) for index, step in enumerate((0, 2, 4, 5, 7, 9, 11, 12))]


class AnalyzeTest(unittest.TestCase):
    def test_c_major_scale_with_tonic_triads(self):
        events = SCALE + [(48, 0, 4), (52, 0, 4), (55, 0, 4), (48, 4, 4), (52, 4, 4), (55, 4, 4)]
        self.assertEqual(detect_keys(beats(100, events)["notes"])[0].name, "C major")

    def test_a_minor_with_leading_tone(self):
        melody = [(69, 0, 1), (71, 1, 1), (72, 2, 1), (74, 3, 1), (76, 4, 1), (72, 5, 1), (68, 6, 1),
                  (69, 7, 2), (57, 0, 4), (64, 0, 4), (52, 4, 2), (56, 4, 2), (45, 6, 3)]
        self.assertEqual(detect_keys(beats(90, melody)["notes"])[0].name, "A minor")

    def test_tempo_and_downbeat_from_jittered_quarters_and_eighths(self):
        events = []
        for bar in range(8):
            events += [(60, bar * 4, 1), (64, bar * 4 + 1, 0.5), (65, bar * 4 + 1.5, 0.5),
                       (67, bar * 4 + 2, 1), (64, bar * 4 + 3, 1), (36, bar * 4, 2)]
        found = suggest(beats(100, events, offset=0.73, jitter=0.02))
        self.assertAlmostEqual(found.bpm, 100, delta=2)
        self.assertAlmostEqual(found.offset_seconds, 0.73, delta=0.05)


    def test_bars_realign_after_a_beat_the_tracker_invented(self):
        from piano_ml.sheet.analyze import realign_bars
        # 4/4 accents; an extra empty beat is inserted after beat 17 (a held pause).
        accents = [1.5 if i % 4 == 0 else -0.5 for i in range(18)]
        accents += [-1.0] + [1.5 if (i + 2) % 4 == 0 else -0.5 for i in range(18)]  # beats 3, 4, then bar 6
        beats = np.arange(len(accents) + 1, dtype=float) * 0.5
        onset_times = np.array([b for i, b in enumerate(beats[:-1]) if i != 18])
        fixed, phase = realign_bars(beats, np.array(accents), 4, 0, onset_times)
        self.assertEqual(len(fixed), len(beats) - 1)
        self.assertNotIn(9.0, fixed)  # the empty beat is gone
        self.assertEqual(phase, 0)
        # Without a shift in the accents nothing changes.
        steady = np.array([1.5 if i % 4 == 0 else -0.5 for i in range(36)])
        same, _ = realign_bars(beats[:37], steady, 4, 0, beats[:36])
        np.testing.assert_array_equal(same, beats[:37])


class QuantizeTest(unittest.TestCase):
    def test_jittered_eighths_snap_and_chords_share_ticks(self):
        events = [(60 + i, i * 0.5, 0.5) for i in range(8)] + [(48, 0, 2), (52, 0, 2)]
        settings = ScoreSettings(bpm=120, offset_seconds=0.5)
        quantized = quantize(beats(120, events, jitter=0.03), settings)
        starts = sorted({n.start for n in quantized.notes})
        self.assertEqual(starts, [i * 12 for i in range(8)])
        self.assertEqual(sorted(n.pitch for n in quantized.notes if n.start == 0), [48, 52, 60])

    def test_repeated_key_is_cut_at_the_next_strike(self):
        result = result_from([note(60, 0.0, 1.2), note(60, 0.5, 1.0)])
        notes = quantize(result, ScoreSettings(bpm=120)).notes
        self.assertEqual([(n.start, n.end) for n in notes], [(0, 24), (24, 48)])

    def test_notes_before_offset_become_a_pickup_bar(self):
        result = beats(120, [(67, -1, 1), (72, 0, 4)], offset=2.0)
        settings = ScoreSettings(bpm=120, offset_seconds=2.0)
        quantized = quantize(result, settings)
        self.assertAlmostEqual(quantized.offset_seconds, 0.0)
        self.assertEqual(sorted(n.start for n in quantized.notes), [72, 96])

    def test_triplets_are_detected_only_with_the_triplet_grid(self):
        events = [(60 + i, i / 3, 1 / 3) for i in range(3)] + [(64, 1, 1)]
        result = beats(90, events)
        plain = quantize(result, ScoreSettings(bpm=90, offset_seconds=0.5, grid="16th"))
        triplet = quantize(result, ScoreSettings(bpm=90, offset_seconds=0.5, grid="16th + triplets"))
        self.assertEqual(triplet.triplet_beats, {0})
        self.assertEqual(sorted(n.start for n in triplet.notes), [0, 8, 16, 24])
        self.assertEqual(plain.triplet_beats, set())


    def test_triplets_come_first_even_when_played_unevenly(self):
        # A triplet passage whose 2nd and 3rd notes lean late/early by 0.05 beat (common
        # in real playing) sits between the triplet and sixteenth grids.
        events = []
        for beat in range(8):
            events += [(60, beat, 0.3), (64, beat + 1 / 3 + 0.05, 0.3), (67, beat + 2 / 3 - 0.05, 0.3)]
        quantized = quantize(beats(90, events), ScoreSettings(bpm=90, offset_seconds=0.5))
        self.assertEqual(quantized.triplet_beats, set(range(8)))
        self.assertEqual(sorted({n.start % 24 for n in quantized.notes}), [0, 8, 16])

    def test_sixteenths_and_eighths_stay_duple_and_a_lone_triplet_beat_is_kept(self):
        events = []
        for beat in range(8):
            if beat == 5:
                events += [(72, beat + k / 3, 1 / 3) for k in range(3)]
            elif beat % 2:
                events += [(72, beat + k / 4, 1 / 4) for k in range(4)]
            else:
                events += [(72, beat, 1 / 2), (74, beat + 1 / 2, 1 / 2)]
        quantized = quantize(beats(90, events, jitter=0.01), ScoreSettings(bpm=90, offset_seconds=0.5))
        self.assertEqual(quantized.triplet_beats, {5})
        self.assertEqual(quantized.thirty_second_beats, set())

    def test_choose_triplet_beats_follows_its_neighbours_on_an_ambiguous_beat(self):
        clear = [b * 24 + p for b in range(3) for p in (0, 8, 16)]
        ambiguous = [72, 89.2]  # one inner onset between 18 (dotted) and 16 (triplet)
        self.assertEqual(choose_triplet_beats(clear + ambiguous), {0, 1, 2, 3})
        duple = [b * 24 + p for b in range(3) for p in (0, 6, 12, 18)]
        self.assertEqual(choose_triplet_beats(duple + ambiguous), set())

    def test_compound_meter_prefers_eighths_over_sixteenths(self):
        # 6/8 eighths with uneven timing (inner eighths 0.09 beat early/late).
        starts = [b * 36 + p for b in range(6) for p in (0, 15.2, 20.8)]
        self.assertEqual(choose_eighth_beats(starts), set(range(6)))
        sixteenths = [b * 36 + p for b in range(6) for p in (0, 6, 12, 18, 24, 30)]
        self.assertEqual(choose_eighth_beats(sixteenths), set())

    def test_demisemiquavers_run_and_dotted_16th_32nd_are_recognized(self):
        # Beat 0: 8 demisemiquavers (32nd notes); beat 1: dotted 16th + 32nd + eighth; beats 2-3: quarters.
        events = [(60 + k, k / 8, 1 / 8) for k in range(8)]
        events += [(72, 1.0, 0.375), (74, 1.375, 0.125), (76, 1.5, 0.5), (72, 2.0, 1.0), (67, 3.0, 1.0)]
        result = beats(80, events, offset=0.0)
        score = build_score(result, ScoreSettings(bpm=80, offset_seconds=0.0, grid="32nd + triplets"))
        check_measures(self, score)
        treble = [e for e in score.measures[0].voices[(1, 1)] if e.pitches]
        self.assertEqual([e.note_type for e in treble[:8]], ["32nd"] * 8)
        self.assertTrue(all(len(e.beams) == 3 for e in treble[:8]))
        # Beat 1: dotted 16th + 32nd (with 3rd-level backward hook) + eighth.
        self.assertEqual((treble[8].note_type, treble[8].dots), ("16th", 1))
        self.assertEqual((treble[9].note_type, treble[9].dots), ("32nd", 0))
        self.assertEqual(treble[9].beams[2], "backward hook")
        xml = score_to_musicxml(score)
        root = ET.fromstring(xml.split("\n", 2)[2])
        self.assertEqual(root.findtext("part/measure/attributes/divisions"), "24")
        self.assertGreaterEqual(len(root.findall(".//type[.='32nd']")), 9)
        self.assertGreaterEqual(len(root.findall(".//beam[@number='3']")), 9)
        # Engraving 32nd notes (beamed, flagged, and rest) produces no warnings.
        figure = Figure(figsize=(8.5, 11))
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            draw_sheet(figure, score, 0, SheetOptions())
            FigureCanvasAgg(figure).draw()

    def test_isolated_32nd_note_and_rest_render_cleanly(self):
        # Single 32nd note on beat 1 followed by rests (tests 3 flags and 32nd rest glyph).
        result = beats(80, [(72, 0.0, 0.125), (72, 1.0, 1.0)], offset=0.0)
        score = build_score(result, ScoreSettings(bpm=80, offset_seconds=0.0, grid="32nd",
                                                  simplify_durations=False))
        check_measures(self, score)
        events = score.measures[0].voices[(1, 1)]
        self.assertEqual(events[0].note_type, "32nd")
        self.assertEqual(events[0].beams, [])
        self.assertTrue(any(e.is_rest and e.note_type == "32nd" for e in events))
        figure = Figure(figsize=(8.5, 11))
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            draw_sheet(figure, score, 0, SheetOptions())
            FigureCanvasAgg(figure).draw()


class ArrangeTest(unittest.TestCase):
    def test_note_across_barline_is_tied_and_measures_are_full(self):
        result = beats(120, [(72, 3, 2), (60, 0, 1)], offset=0.0)
        score = build_score(result, ScoreSettings(bpm=120))
        check_measures(self, score)
        first, second = (m.voices[(1, 1)] for m in score.measures[:2])
        self.assertEqual(first[-1].pitches, [72])
        self.assertIn(72, first[-1].ties_out)
        self.assertIn(72, second[0].ties_in)
        self.assertEqual(score.note_count, 2)

    def test_empty_measures_use_a_whole_bar_rest(self):
        score = build_score(beats(120, [(72, 0, 1), (60, 8, 1)], offset=0.0), ScoreSettings(bpm=120))
        self.assertTrue(score.measures[1].voices[(1, 1)][0].measure_rest)

    def test_dotted_quarter_and_syncopation_values(self):
        meter = Meter(ScoreSettings(), set(), 0)
        self.assertEqual([p[1:4] for p in meter.split(0, 36)], [(36, "quarter", 1)])
        self.assertEqual([p[1] for p in meter.split(24, 72)], [24, 24])  # no half note over beat 3
        self.assertEqual([p[1] for p in meter.split(12, 36)], [24])      # 8th-quarter-8th
        self.assertEqual([p[1:4] for p in meter.split(0, 9)], [(9, "16th", 1)])  # dotted 16th
        self.assertEqual([p[1:4] for p in meter.split(9, 12)], [(3, "32nd", 0)])  # demisemiquaver

    def test_six_eight_groups_eighths_by_dotted_quarter(self):
        events = [(60 + i, i * 0.5, 0.5) for i in range(6)]
        score = build_score(beats(120, events, offset=0.0), ScoreSettings(bpm=120, time_signature=(6, 8)))
        check_measures(self, score)
        beams = [e.beams[0] for e in score.measures[0].voices[(1, 1)]]
        self.assertEqual(beams, ["begin", "continue", "end", "begin", "continue", "end"])

    def test_hands_split_around_middle_c_and_long_bass_moves_to_second_voice(self):
        events = [(74, 0, 1), (76, 1, 1), (78, 2, 1), (79, 3, 1), (38, 0, 4), (57, 0, 1)]
        score = build_score(beats(100, events, offset=0.0), ScoreSettings(bpm=100))
        measure = score.measures[0]
        treble = {p for e in measure.voices[(1, 1)] for p in e.pitches}
        bass = {p for key, events in measure.voices.items() if key[0] == 2 for e in events for p in e.pitches}
        self.assertEqual(treble, {74, 76, 78, 79})
        self.assertEqual(bass, {38, 57})
        self.assertEqual(measure.voices[(2, 2)][0].note_type, "whole")


    def test_notes_under_the_pedal_end_at_the_next_onset_in_their_hand(self):
        # Left-hand broken chord whose keys are held through the bar (the pedal case in
        # real transcriptions): long overlapping notes tied over the bar line.
        events = [(43, 0, 6), (50, 1, 5), (55, 2, 4), (59, 3, 3), (43, 4, 4), (50, 5, 3), (55, 6, 2), (59, 7, 1),
                  (79, 0, 4), (79, 4, 4)]
        result = beats(100, events, offset=0.0)
        result["pedals"] = [{"start": 0.0, "end": 2.35}, {"start": 2.4, "end": 4.8}]
        plain = build_score(result, ScoreSettings(bpm=100, pedal_simplify=False))
        pedalled = build_score(result, ScoreSettings(bpm=100))

        def bass(score):
            return [e for m in score.measures for key, events in m.voices.items() if key[0] == 2
                    for e in events if e.pitches]

        self.assertTrue(any(key == (2, 2) for m in plain.measures for key in m.voices))
        self.assertTrue(any(e.ties_out for e in bass(plain)))
        self.assertFalse(any(key == (2, 2) for m in pedalled.measures for key in m.voices))
        self.assertFalse(any(e.ties_out for e in bass(pedalled)))
        self.assertEqual([e.note_type for e in bass(pedalled)], ["quarter"] * 8)
        # Notes outside any pedal keep their key-up length.
        result["pedals"] = [{"start": 2.4, "end": 4.8}]
        half = build_score(result, ScoreSettings(bpm=100))
        self.assertTrue(any(key == (2, 2) for key in half.measures[0].voices))


    def test_pedalled_bass_on_a_strong_beat_is_one_untied_value_when_the_hand_can_hold_it(self):
        # C3 on beat 1 with an accompaniment inside an octave above it; sounding ends run
        # to the pedal lift just after the bar line (legato pedalling).
        events = [(48, 0, 4.4), (52, 1, 3.4), (55, 2, 2.4), (59, 3, 1.4), (48, 4, 2), (55, 6, 2), (76, 0, 8)]
        result = beats(100, events, offset=0.0)
        result["pedals"] = [{"start": 0.0, "end": 2.6}, {"start": 2.62, "end": 4.8}]
        score = build_score(result, ScoreSettings(bpm=100))
        first = score.measures[0]
        held = [e for e in first.voices[(2, 2)] if e.pitches]
        self.assertEqual([(e.pitches, e.note_type, e.ties_out) for e in held], [([48], "whole", set())])
        self.assertEqual([e.note_type for e in first.voices[(2, 1)] if e.pitches], ["quarter"] * 3)
        bass = [e for m in score.measures for key, events in m.voices.items() if key[0] == 2 for e in events]
        self.assertFalse(any(e.ties_out for e in bass))

    def test_pedalled_bass_under_a_wide_arpeggio_is_cut_and_a_late_pedal_still_counts(self):
        # G2 under a broken chord reaching B3 (16 semitones): fingers cannot hold it.
        # The pedal goes down half a beat after the strike.
        events = [(43, 0, 4), (50, 1, 3), (55, 2, 2), (59, 3, 1)]
        result = beats(100, events, offset=0.0)
        result["pedals"] = [{"start": 0.3, "end": 2.4}]
        score = build_score(result, ScoreSettings(bpm=100))
        measure = score.measures[0]
        self.assertNotIn((2, 2), measure.voices)
        self.assertEqual([(e.pitches, e.note_type) for e in measure.voices[(2, 1)] if e.pitches],
                         [([43], "quarter"), ([50], "quarter"), ([55], "quarter"), ([59], "quarter")])


    def test_note_end_moves_one_step_to_avoid_a_tied_fragment(self):
        # Released a sixteenth before beat 3: quarter tied to dotted eighth + 16th rest.
        # The cleanup writes a dotted quarter... or a half; never the tied fragment.
        result = beats(100, [(72, 0, 1.75), (76, 3, 1)], offset=0.0)
        plain = build_score(result, ScoreSettings(bpm=100, simplify_durations=False))
        clean = build_score(result, ScoreSettings(bpm=100))
        first = lambda score: [e for e in score.measures[0].voices[(1, 1)] if e.pitches][0]
        self.assertTrue(first(plain).ties_out)
        self.assertFalse(first(clean).ties_out)
        self.assertIn(first(clean).duration, (36, 48))


class SpellingTest(unittest.TestCase):
    def test_key_aware_spelling_and_accidentals(self):
        state = AccidentalState(2)  # D major
        self.assertIsNone(state.apply(spell_pitch(66, 2, "major")).accidental)
        flat = spell_pitch(70, -1, "major")
        self.assertEqual((flat.step, flat.alter), ("B", -1))
        self.assertEqual((spell_pitch(68, 0, "minor").step, spell_pitch(68, 0, "minor").alter), ("G", 1))
        state = AccidentalState(-2)  # B-flat major
        first = state.apply(spell_pitch(61, -2, "major"))
        again = state.apply(spell_pitch(61, -2, "major"))
        self.assertEqual((first.step, first.accidental, again.accidental), ("D", "flat", None))
        natural = state.apply(spell_pitch(71, -2, "major"))
        self.assertEqual(natural.accidental, "natural")
        state.reset()
        self.assertEqual(state.apply(spell_pitch(61, -2, "major")).accidental, "flat")


class MusicXmlTest(unittest.TestCase):
    def test_musicxml_parses_and_every_voice_fills_its_measure(self):
        events = [(74, 0, 1), (76, 1, 0.5), (78, 1.5, 0.5), (79, 2, 1.5), (78, 3.5, 0.75), (81, 4.25, 3)]
        events += [(50, 0, 2), (57, 0, 2), (43, 2, 2), (45, 4, 4)]
        score = build_score(beats(96, events, offset=0.0, jitter=0.015),
                            ScoreSettings(bpm=96, key_fifths=2, title="Test"))
        root = ET.fromstring(score_to_musicxml(score).split("\n", 2)[2])
        self.assertEqual(root.findtext("part/measure/attributes/key/fifths"), "2")
        struck = 0
        for measure in root.iter("measure"):
            per_voice = {}
            for element in measure:
                if element.tag == "note" and element.find("chord") is None:
                    voice = element.findtext("voice")
                    per_voice[voice] = per_voice.get(voice, 0) + int(element.findtext("duration"))
                if element.tag == "note" and element.find("pitch") is not None and \
                        element.find("tie[@type='stop']") is None:
                    struck += 1
            self.assertTrue(per_voice)
            self.assertTrue(all(total == 96 for total in per_voice.values()), per_voice)
        self.assertEqual(struck, len(events))


class EngraveTest(unittest.TestCase):
    def render(self, result, **settings):
        score = build_score(result, ScoreSettings(**settings))
        figure = Figure(figsize=(8.5, 11))
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            page, pages = draw_sheet(figure, score, 0, SheetOptions(note_names=True, dynamics=True))
            FigureCanvasAgg(figure).draw()
        return page, pages

    def test_empty_result(self):
        self.assertEqual(self.render(result_from([])), (0, 1))

    def test_dense_chords_with_accidentals_and_triplets(self):
        events = []
        for bar in range(12):
            for beat in range(4):
                events += [(61 + bar % 5, bar * 4 + beat, 1), (66 + bar % 3, bar * 4 + beat, 1),
                           (70, bar * 4 + beat, 0.5), (39 + bar % 7, bar * 4 + beat, 0.25)]
        events += [(84 + i, 48 + i / 3, 1 / 3) for i in range(3)]
        result = beats(110, events, jitter=0.01)
        result["pedals"] = [{"start": 0.5, "end": 4.0}, {"start": 4.2, "end": 12.0}]
        page, pages = self.render(result, bpm=110, offset_seconds=0.5, key_fifths=-3, grid="16th + triplets")
        self.assertGreaterEqual(pages, 2)

    def test_saved_result_json(self):
        path = PROJECT / "diagnostics" / "bytedance-desktop-result.json"
        if not path.is_file():
            self.skipTest("Saved result fixture not available.")
        result = read_prediction(path)
        found = suggest(result)
        self.render(result, bpm=found.bpm, offset_seconds=found.offset_seconds,
                    key_fifths=found.key.fifths, mode=found.key.mode)


if __name__ == "__main__":
    unittest.main()


class StartAtFirstNoteTest(unittest.TestCase):
    def settings(self, **extra):
        values = dict(bpm=120, key_fifths=0, mode="major", time_signature=(4, 4), offset_seconds=0.0, grid="16th")
        values.update(extra)
        return ScoreSettings(**values)

    def first_sounding(self, measure):
        return min(event.offset for events in measure.voices.values() for event in events if event.pitches)

    def test_off_beat_first_note_opens_a_pickup_measure(self):
        # Downbeat at 0 s; the tune starts on beat 4 (1.5 s) — a quarter-note pickup.
        result = result_from([note(67, 1.5, 1.95), note(72, 2.0, 3.9), note(48, 2.0, 3.9)])
        score = build_score(result, self.settings())
        first = score.measures[0]
        self.assertEqual((first.number, first.length, first.phase), (0, 24, 72))
        self.assertEqual(self.first_sounding(first), 0)
        self.assertEqual(score.measures[1].number, 1)
        check_measures(self, score)
        root = ET.fromstring(score_to_musicxml(score))
        self.assertEqual(root.find("part/measure").get("implicit"), "yes")

    def test_leading_silence_is_skipped(self):
        result = result_from([note(60, 6.0, 6.45), note(64, 6.5, 6.95)])
        score = build_score(result, self.settings())
        self.assertEqual(score.measures[0].number, 1)
        self.assertEqual(score.measures[0].phase, 0)
        self.assertEqual(self.first_sounding(score.measures[0]), 0)
        self.assertAlmostEqual(score.tick_seconds(score.measures[0].start), 6.0)

    def test_pickup_off_the_beat_keeps_beams_on_beats(self):
        # First note on the last 8th of the bar, then two 8ths on beat 1.
        result = result_from([note(67, 1.75, 1.99), note(69, 2.0, 2.24), note(71, 2.25, 2.49)])
        score = build_score(result, self.settings())
        pickup = score.measures[0]
        self.assertEqual(pickup.length, 12)
        events = [event for event in pickup.voices[(1, 1)] if event.pitches]
        self.assertEqual(events[0].beams, [])
        check_measures(self, score)


class StaffPageMappingTest(unittest.TestCase):
    def test_ticks_round_trip_through_page_positions(self):
        from piano_ml.sheet.engrave import layout, locate_tick, x_to_tick
        events = [(60 + (i % 8), i, 1) for i in range(64)]
        score = build_score(beats(120, events), ScoreSettings(bpm=120, key_fifths=0, mode="major",
                                                              time_signature=(4, 4), offset_seconds=0.5))
        systems = layout(score, 120)
        self.assertGreater(len(systems), 1)
        for tick in (0, 12, 100, 300, 500):
            page, index, x = locate_tick(systems, tick, 2)
            self.assertEqual(page, index // 2)
            self.assertAlmostEqual(x_to_tick(systems[index], x), tick, delta=0.5)


class MuseScoreTest(unittest.TestCase):
    def test_finder_honours_override_and_temp_path_is_safe(self):
        import os
        from unittest.mock import patch
        from piano_ml.sheet.musescore import find_musescore, temporary_score_path
        with patch.dict(os.environ, {"PIANO_MUSESCORE": __file__}):
            self.assertEqual(find_musescore(), Path(__file__))
        path = temporary_score_path('My: "song"/take 1')
        self.assertEqual(path.suffix, ".musicxml")
        self.assertNotIn(":", path.name)


def rubato(events, bpm, curve, offset=0.4, per_beat=1):
    """events: (pitch, beat, length, velocity); tempo multiplier ``curve(beat)``; returns result + beat times."""
    times, t, beat = [], offset, 0.0
    total = max(b + l for _p, b, l, _v in events) + 2
    for index in range(int(total * per_beat) + 2):
        times.append(t)
        t += 60 / bpm / per_beat / curve(index / per_beat)
    times = np.array(times)
    at = lambda b: float(np.interp(b * per_beat, np.arange(len(times)), times))
    notes = [note(p, at(b), at(b + l) - 0.02, v) for p, b, l, v in events]
    return result_from(notes), times


class MeterAndTempoMapTest(unittest.TestCase):
    def test_waltz_is_three_four(self):
        events = []
        for bar in range(16):
            root = (48, 53, 55, 48)[bar % 4]
            events += [(root, bar * 3, 1, 100), (root + 16, bar * 3 + 1, 1, 60), (root + 19, bar * 3 + 1, 1, 60),
                       (root + 16, bar * 3 + 2, 1, 60), (root + 19, bar * 3 + 2, 1, 60),
                       (root + 28, bar * 3, 2, 90), (root + 26, bar * 3 + 2, 1, 75)]
        result, _beats = rubato(events, 132, lambda b: 1.0)
        found = suggest(result)
        self.assertEqual(found.time_signature, (3, 4))
        self.assertAlmostEqual(found.bpm, 132, delta=4)
        self.assertAlmostEqual(found.offset_seconds, 0.4, delta=0.05)

    def test_compound_arpeggios_are_six_eight(self):
        events = []
        for bar in range(16):
            root = (48, 53, 55, 48)[bar % 4]
            for beat in range(2):
                start = bar * 2 + beat
                events += [(root, start, 1 / 3, 95 if beat == 0 else 75), (root + 7, start + 1 / 3, 1 / 3, 60),
                           (root + 12, start + 2 / 3, 1 / 3, 60), (root + 24, start, 1, 85)]
        result, _beats = rubato(events, 66, lambda b: 1.0)  # dotted-quarter beats
        found = suggest(result)
        self.assertEqual(found.time_signature, (6, 8))
        self.assertAlmostEqual(found.bpm, 66 * 1.5, delta=4)  # quarter-note BPM

    def test_tracked_beats_follow_an_accelerando(self):
        events = [(60 + (i % 5) * 2, i / 2, 0.5, 90 if i % 8 == 0 else 70) for i in range(96)]
        events += [(48, bar * 4, 4, 95) for bar in range(12)]
        result, truth = rubato(events, 80, lambda b: 1 + 0.5 * b / 48)  # 80 -> 120 BPM
        found = suggest(result, (4, 4))
        self.assertGreater(found.tempo_range[1] - found.tempo_range[0], 20)
        base = dict(bpm=found.bpm, key_fifths=0, mode="major", offset_seconds=found.offset_seconds)
        follow = build_score(result, ScoreSettings(**base, beat_times=tuple(found.beat_times)))
        constant = build_score(result, ScoreSettings(**base))
        self.assertTrue(follow.time_map.follows_beats)
        check_measures(self, follow)

        def residual(score):
            starts = sorted(n["start"] for n in result["notes"])
            return float(np.median([abs(score.tick_seconds(round(score.seconds_tick(t) / 6) * 6) - t)
                                    for t in starts]))
        self.assertLess(residual(follow), 0.02)
        self.assertLess(residual(follow), residual(constant) / 2)
        xml = score_to_musicxml(follow)
        self.assertGreater(xml.count("<sound tempo="), 3)  # playback follows the performance

    def test_time_map_beat_levels_and_manual_tempo(self):
        from piano_ml.sheet.model import TimeMap
        beats = tuple(0.5 + 0.5 * i for i in range(20))  # 120 BPM
        same = TimeMap(ScoreSettings(bpm=120, offset_seconds=0.5, beat_times=beats))
        self.assertTrue(same.follows_beats)
        self.assertAlmostEqual(float(same.ticks(1.5)), 48)
        self.assertAlmostEqual(float(same.seconds(same.ticks(3.3))), 3.3)
        doubled = TimeMap(ScoreSettings(bpm=240, offset_seconds=0.5, beat_times=beats))
        self.assertEqual(len(doubled.beats), 2 * len(beats) - 1)
        six_eight = TimeMap(ScoreSettings(bpm=120, time_signature=(6, 8), offset_seconds=0.5, beat_times=beats))
        self.assertAlmostEqual(float(np.median(np.diff(six_eight.beats))), 0.75)  # three eighths
        manual = TimeMap(ScoreSettings(bpm=97, offset_seconds=0.5, beat_times=beats))
        self.assertFalse(manual.follows_beats)

    def test_key_probabilities_report_close_calls(self):
        clear = beats(100, SCALE + [(48, 0, 4), (52, 0, 4), (55, 0, 4), (48, 4, 4), (52, 4, 4), (55, 4, 4)])
        keys = detect_keys(clear["notes"])
        self.assertEqual(keys[0].name, "C major")
        self.assertGreater(keys[0].probability, keys[1].probability)
        self.assertLessEqual(sum(k.probability for k in keys), 1.0 + 1e-9)
        # Pedal-held bass roots count for their sounding length.
        short_bass = [note(45, t, t + 0.1) for t in (0, 2, 4, 6)] + \
            [note(p, t + 0.5, t + 0.7) for t in (0, 2, 4, 6) for p in (69, 72, 76)]
        pedals = [(t, t + 1.9) for t in (0, 2, 4, 6)]
        with_pedal = detect_keys(short_bass, [{"start": a, "end": b} for a, b in pedals])
        self.assertEqual(with_pedal[0].name, "A minor")

    def test_constrain_beats_fixes_isolated_drop_and_jitter_but_keeps_tempo_change(self):
        from piano_ml.sheet.analyze import constrain_beats, realign_bars, _split_double_bars, _clamp_steady_bars
        # Steady 120 BPM (0.5 s beats) with one missed beat (1.0 s gap) while music plays.
        steady = np.arange(0.0, 12.0, 0.5)
        onsets = np.arange(0.0, 12.0, 0.25)
        missed = np.delete(steady, 10)  # gap of 1.0 s between 4.5 and 5.5
        repaired = constrain_beats(missed, onsets, per_bar=4)
        np.testing.assert_allclose(np.diff(repaired), 0.5, atol=0.05)

        # Asymmetric short+long jitter pair (0.15 s + 0.85 s = 1.0 s) gets recentered.
        jittered = steady.copy()
        jittered[10] -= 0.35
        fixed_jitter = constrain_beats(jittered, onsets, per_bar=4)
        self.assertEqual(len(fixed_jitter), len(steady))
        self.assertTrue(np.all((np.diff(fixed_jitter) >= 0.41) & (np.diff(fixed_jitter) <= 0.61)))

        # Genuine section tempo change (0.5 s -> 0.85 s) is preserved, not subdivided.
        shifted = np.concatenate([np.arange(0.0, 5.0, 0.5), 5.0 + np.arange(0.0, 10.2, 0.85)])
        kept = constrain_beats(shifted, shifted, per_bar=4)
        self.assertEqual(len(kept), len(shifted))

        # realign_bars must not delete a steady playing beat to chase a 1-bar stray downbeat.
        accents = np.array([1.0 if i % 2 == 0 else -0.5 for i in range(len(steady) - 1)], dtype=float)
        accents[11] = 10.0  # stray off-phase downbeat in 2/4
        aligned, _phase = realign_bars(steady, accents, per_bar=2, phase=0, onset_times=steady)
        self.assertLess(float(np.max(np.diff(aligned))), 0.65)

        # Whole missed 2x bar is subdivided into 2 bars without shifting later downbeats.
        double_bar = np.concatenate([np.arange(0.0, 4.0, 0.5), np.array([4.0, 5.0, 6.0, 7.0]),
                                     np.arange(8.0, 14.0, 0.5)])
        split, phase = _split_double_bars(double_bar, 0, per_bar=4, onset_times=np.arange(0.0, 14.0, 0.5))
        self.assertEqual(phase, 0)
        bar_durs = np.diff(split[phase::4])
        self.assertTrue(np.all((bar_durs >= 1.8) & (bar_durs <= 2.2)), bar_durs)

        # Interior beat sag inside a steady bar is clamped within +-20% without moving bar lines.
        sagged = steady.copy()
        sagged[5] -= 0.14  # bar 1 has normal 2.0 s total, but beat intervals [0.36, 0.64, 0.50, 0.50]
        clamped = _clamp_steady_bars(sagged, 0, per_bar=4)
        np.testing.assert_allclose(clamped[0::4], steady[0::4])  # bar lines untouched
        bar1_dt = np.diff(clamped[4:9])
        self.assertTrue(np.all((bar1_dt >= 0.5 / 1.21) & (bar1_dt <= 0.5 * 1.21)), bar1_dt)

        # Model downbeats are never deleted or shifted by constrain_beats.
        dbs = steady[0::4]
        db_jitter = steady.copy()
        db_jitter[8] -= 0.20  # beat 8 is a model downbeat
        protected = constrain_beats(db_jitter, onsets, per_bar=4, downbeats=db_jitter[0::4])
        self.assertAlmostEqual(float(np.min(np.abs(protected - db_jitter[8]))), 0.0, places=4)

    def test_neural_hand_assignments_override_pitch_split(self):
        # G3 (55) tagged RH (0) and E4 (64) tagged LH (1): opposite of default C4 split.
        result = result_from([note(55, 0.0, 0.45), note(64, 0.0, 0.45)])
        hands = ((0.0, 55, 0), (0.0, 64, 1))
        score = build_score(result, ScoreSettings(bpm=120, offset_seconds=0.0, hands=hands))
        check_measures(self, score)
        treble = {p for e in score.measures[0].voices[(1, 1)] for p in e.pitches}
        bass = {p for e in score.measures[0].voices[(2, 1)] for p in e.pitches}
        self.assertEqual(treble, {55})
        self.assertEqual(bass, {64})

    def test_context_spelling_chords_voice_leading_and_local_keys(self):
        # Bar 1 (C major): C minor triad (C-Eb-G) + ascending C->C#->D + descending D->Db->C.
        # Bar 2 (modulates to Eb major via key_changes): Eb + Ab + Bb spell with flats.
        events = [
            (60, 0, 1), (63, 0, 1), (67, 0, 1),  # C minor triad -> Eb
            (60, 1, 0.5), (61, 1.5, 0.5), (62, 2, 1),  # C -> C# -> D
            (62, 3, 0.5), (61, 3.5, 0.5),  # D -> Db (resolving to C in bar 2? wait, use bar 2 beat 0 = C)
            (60, 4, 1), (63, 5, 1), (68, 6, 1), (70, 7, 1),  # bar 2 in Eb major: C, Eb, Ab, Bb
        ]
        result = beats(120, events, offset=0.0)
        score = build_score(result, ScoreSettings(bpm=120, offset_seconds=0.0, key_fifths=0, mode="major",
                                                  key_changes=((0.0, 0), (2.0, -3))))
        check_measures(self, score)
        m0 = [e for e in score.measures[0].voices[(1, 1)] if e.pitches]
        triad = {s.pitch: (s.step, s.alter) for s in m0[0].spelled}
        self.assertEqual(triad[63], ("E", -1))  # Eb in C minor triad
        self.assertEqual((m0[2].spelled[0].step, m0[2].spelled[0].alter), ("C", 1))  # C# -> D
        self.assertEqual((m0[5].spelled[0].step, m0[5].spelled[0].alter), ("D", -1))  # D -> Db -> C
        m1 = [e for e in score.measures[1].voices[(1, 1)] if e.pitches]
        self.assertEqual([(e.spelled[0].step, e.spelled[0].alter, e.spelled[0].accidental) for e in m1[1:4]],
                         [("E", -1, "flat"), ("A", -1, "flat"), ("B", -1, "flat")])

    def test_two_two_and_three_eight_meters_engrave_and_export(self):
        for sig in ((2, 2), (3, 8)):
            result = beats(100, [(60, 0, 0.5), (62, 0.5, 0.5), (64, 1.0, 0.5), (65, 1.5, 0.5),
                                 (48, 0, 1.5)], offset=0.0)
            score = build_score(result, ScoreSettings(bpm=100, offset_seconds=0.0, time_signature=sig))
            check_measures(self, score)
            xml = score_to_musicxml(score)
            root = ET.fromstring(xml.split("\n", 2)[2])
            self.assertEqual(root.findtext("part/measure/attributes/time/beats"), str(sig[0]))
            self.assertEqual(root.findtext("part/measure/attributes/time/beat-type"), str(sig[1]))
            figure = Figure(figsize=(8.5, 11))
            with warnings.catch_warnings():
                warnings.simplefilter("error", UserWarning)
                draw_sheet(figure, score, 0, SheetOptions())
                FigureCanvasAgg(figure).draw()

    def test_deliberate_32nd_rest_is_preserved_at_slow_tempo(self):
        # At 60 BPM, a 32nd note/rest is 125 ms (>= 80 ms): 32nd note + 32nd rest + 16th note.
        result = result_from([note(72, 0.0, 0.12), note(74, 0.25, 0.49), note(76, 0.5, 1.0)])
        score = build_score(result, ScoreSettings(bpm=60, offset_seconds=0.0, grid="32nd",
                                                  simplify_durations=False))
        check_measures(self, score)
        events = score.measures[0].voices[(1, 1)]
        self.assertEqual((events[0].note_type, events[0].is_rest), ("32nd", False))
        self.assertEqual((events[1].note_type, events[1].is_rest), ("32nd", True))

    def test_constraint_weight_scales_or_disables_tempo_constraints(self):
        from piano_ml.sheet.analyze import constraint_params, finish_suggestion, realign_bars, _onsets, KeyGuess
        off = constraint_params(0.0)
        default = constraint_params(1.0)
        strict = constraint_params(2.0)
        self.assertFalse(off["enabled"])
        self.assertAlmostEqual(default["max_ratio"], 1.20)
        self.assertAlmostEqual(default["neighbor_tol"], 1.25)
        self.assertAlmostEqual(default["dp_tightness"], 60.0)
        self.assertAlmostEqual(strict["max_ratio"], 1.10)
        self.assertGreater(strict["dp_tightness"], default["dp_tightness"])

        # Same sagged bar: weight=0 keeps raw sag; weight=2 clamps within +-10%.
        steady = np.arange(0.0, 12.0, 0.5)
        sagged = steady.copy()
        sagged[5] -= 0.14  # intervals [0.36, 0.64, 0.50, 0.50] inside bar 1
        notes = [note(60, float(t), float(t) + 0.45) for t in sagged[:-1]]
        onsets = _onsets(notes)
        keys = [KeyGuess(0, "major", 1.0, 1.0)]
        unconstrained = finish_suggestion(onsets, notes, sagged, keys, (4, 4), 1.0, phase=0, constraint_weight=0.0)
        tight = finish_suggestion(onsets, notes, sagged, keys, (4, 4), 1.0, phase=0, constraint_weight=2.0)
        self.assertGreater(float(np.max(np.diff(unconstrained.beat_times))), 0.60)
        self.assertLessEqual(float(np.max(np.diff(tight.beat_times))), 0.5 * 1.11)

        # realign_bars with weight=0 allows deleting a playing beat when accents strongly shift.
        accents = np.array([2.0 if i % 4 == 0 else -1.0 for i in range(12)] +
                           [2.0 if (i - 1) % 4 == 0 else -1.0 for i in range(12)], dtype=float)
        raw_realigned, _ = realign_bars(steady[:25], accents, per_bar=4, phase=0,
                                        onset_times=steady[:24], constraint_weight=0.0)
        strict_realigned, _ = realign_bars(steady[:25], accents, per_bar=4, phase=0,
                                           onset_times=steady[:24], constraint_weight=1.0)
        self.assertLess(len(raw_realigned), len(steady[:25]))
        self.assertEqual(len(strict_realigned), len(steady[:25]))

        # Higher weights (2 -> 10) progressively flatten whole-bar tempo jumps without drifting.
        bumpy = np.cumsum([0.0] + [0.5] * 8 + [0.75] * 4 + [0.5] * 8)  # 1.5x slower bar in middle
        bumpy_notes = [note(60, float(t), float(t) + 0.4) for t in bumpy[:-1]]
        bumpy_onsets = _onsets(bumpy_notes)
        s1 = finish_suggestion(bumpy_onsets, bumpy_notes, bumpy, keys, (4, 4), 1.0, phase=0, constraint_weight=1.0)
        s5 = finish_suggestion(bumpy_onsets, bumpy_notes, bumpy, keys, (4, 4), 1.0, phase=0, constraint_weight=5.0)
        s10 = finish_suggestion(bumpy_onsets, bumpy_notes, bumpy, keys, (4, 4), 1.0, phase=0, constraint_weight=10.0)
        spread = lambda sugg: float(np.max(np.diff(sugg.beat_times)) / np.min(np.diff(sugg.beat_times)))
        self.assertGreater(spread(s1), spread(s5))
        self.assertGreater(spread(s5), spread(s10))
        self.assertLess(spread(s10), 1.10)
        # Anchor-preserving: mean timestamp stays centered on the performance.
        self.assertAlmostEqual(float(np.mean(s10.beat_times)), float(np.mean(bumpy)), delta=0.15)
