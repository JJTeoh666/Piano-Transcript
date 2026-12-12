"""Continuous V12.3 event targets and unchanged legacy target behavior."""

import unittest
from unittest.mock import patch

import numpy as np

from piano_ml.avgf import event_targets
from piano_ml.data import MaestroWindows
from piano_ml.event_targets import (DEFAULT_EVENT_TARGET_HALF_WIDTH, LEGACY_EVENT_TARGET_MODE,
                                    TRIANGULAR_EVENT_TARGET_MODE, build_note_event_targets,
                                    validate_event_target_policy)
from piano_ml.midi import Note, Pedal


class ContinuousTargetsTest(unittest.TestCase):
    def dataset(self, notes, pedals=(), *, duration=1., windows_per_file=1, **kwargs):
        row = {"audio_filename": "audio.wav", "midi_filename": "audio.midi", "duration": str(duration)}
        with patch("piano_ml.data.load_records", return_value=[row]):
            dataset = MaestroWindows(".", "validation", seconds=1, windows_per_file=windows_per_file,
                                     multi_target=True, **kwargs)
        dataset._performances["audio.midi"] = list(notes), list(pedals)
        return dataset

    def continuous(self, times, notes, **kwargs):
        return build_note_event_targets(times, notes, event_target_mode=TRIANGULAR_EVENT_TARGET_MODE, **kwargs)

    def test_ideal_offgrid_triangle_and_velocity_follow_unrounded_times(self):
        times = np.arange(5) / 50
        target = self.continuous(times, [Note(60, .01, .07, 64)])
        np.testing.assert_allclose(target["onset"][:, 39], [.75, .75, .25, 0, 0], atol=1e-7)
        np.testing.assert_allclose(target["offset"][:, 39], [0, 0, .25, .75, .75], atol=1e-7)
        np.testing.assert_allclose(target["velocity"][:3, 39], 64 / 127)
        np.testing.assert_array_equal(target["velocity"][3:, 39], 0)
        ongrid = self.continuous(times, [Note(60, .04, .12)])
        np.testing.assert_allclose(ongrid["onset"][:, 39], [0, .5, 1, .5, 0], atol=1e-7)

    def test_overlapping_events_use_max_and_earlier_velocity_on_equal_strength(self):
        notes = [Note(60, .03, .13, 100), Note(60, .01, .11, 40)]
        original = list(notes)
        times = np.array([0, .02, .04, .06])
        target = self.continuous(times, notes)
        np.testing.assert_allclose(target["onset"][:, 39], [.75, .75, .75, .25], atol=1e-7)
        np.testing.assert_allclose(target["velocity"][:, 39], [40 / 127, 40 / 127, 100 / 127, 100 / 127])
        self.assertEqual(notes, original)
        reverse = self.continuous(times, list(reversed(notes)))
        np.testing.assert_array_equal(target["onset"], reverse["onset"])
        np.testing.assert_array_equal(target["velocity"], reverse["velocity"])
        self.assertTrue(np.all((target["onset"] >= 0) & (target["onset"] <= 1)))

    @patch("piano_ml.data.read_wav_window", return_value=np.zeros(16000, np.float32))
    def test_window_boundary_tails_and_complete_timeline_targets_match(self, read_audio):
        notes = [Note(60, .49, .8), Note(61, 1.51, 1.7),
                 Note(62, .1, .49), Note(63, .1, 1.51)]
        dataset = self.dataset(notes, duration=3., windows_per_file=2, event_target_mode="triangular")
        _, window = dataset[0]  # 0.5--1.5 s, including both endpoint frames.
        self.assertAlmostEqual(float(window["onset"][0, 39]), .75, places=6)
        self.assertAlmostEqual(float(window["offset"][0, 41]), .75, places=6)
        self.assertAlmostEqual(float(window["onset"][-1, 40]), .75, places=6)
        self.assertAlmostEqual(float(window["offset"][-1, 42]), .75, places=6)
        references = [{"pitch": note.pitch, "start": note.start, "end": note.end} for note in notes]
        full = event_targets(np.zeros((151, 88), bool), references, 3., event_target_mode="triangular")
        for head in ("onset", "offset"):
            np.testing.assert_allclose(window[head], full[head][25:76], atol=1e-6)
        self.assertFalse(any(note["pitch"] == 62 for note in window["reference_notes"]))

    def test_full_recording_keeps_tails_from_event_centers_outside_clip(self):
        frame = np.zeros((50, 88), bool)
        notes = [{"pitch": 60, "start": -.01, "end": 1.01}]
        target = event_targets(frame, notes, 1., event_target_mode="triangular")
        self.assertIs(target["frame"], frame)
        self.assertEqual(set(target), {"frame", "onset", "offset"})
        self.assertAlmostEqual(float(target["onset"][0, 39]), .75, places=6)
        self.assertAlmostEqual(float(target["offset"][-1, 39]), .25, places=6)
        legacy = event_targets(frame, notes, 1.)
        self.assertEqual(legacy["onset"].sum(), 0)
        self.assertEqual(legacy["offset"].sum(), 0)

    @patch("piano_ml.data.read_wav_window", return_value=np.zeros(16000, np.float32))
    def test_sustain_extension_precedes_continuous_offsets_and_pedals_stay_binary(self, read_audio):
        notes, pedals = [Note(60, .105, .3, 90)], [Pedal(.2, .805)]
        triangle = self.dataset(notes, pedals, note_duration="sustain_extended", pedal_events=True,
                                event_target_mode="triangular")
        binary = self.dataset(notes, pedals, note_duration="sustain_extended", pedal_events=True)
        _, continuous = triangle[0]
        _, legacy = binary[0]
        self.assertAlmostEqual(continuous["reference_notes"][0]["end"], .805)
        self.assertEqual(continuous["offset"][15, 39], 0)
        np.testing.assert_allclose(continuous["offset"][39:43, 39], [.375, .875, .625, .125], atol=1e-6)
        for head in ("frame", "pedal", "pedal_onset", "pedal_offset"):
            np.testing.assert_array_equal(continuous[head], legacy[head])
            self.assertTrue(np.isin(continuous[head], [0, 1]).all())
        np.testing.assert_array_equal(np.flatnonzero(legacy["onset"][:, 39]), [5, 6])
        np.testing.assert_array_equal(np.flatnonzero(legacy["offset"][:, 39]), [40, 41])
        support = continuous["onset"][:, 39] > 0
        np.testing.assert_allclose(continuous["velocity"][support, 39], 90 / 127)
        np.testing.assert_array_equal(continuous["velocity"][~support, 39], 0)

    @patch("piano_ml.data.read_wav_window", return_value=np.zeros(16000, np.float32))
    def test_legacy_defaults_and_explicit_mode_are_identical(self, read_audio):
        notes = [Note(60, .11, .505, 70), Note(60, .12, .8, 90), Note(62, .99, 1.2)]
        pedals = [Pedal(.15, .7)]
        _, defaults = self.dataset(notes, pedals, pedal_events=True)[0]
        _, explicit = self.dataset(notes, pedals, pedal_events=True,
                                    event_target_mode=LEGACY_EVENT_TARGET_MODE)[0]
        for head in defaults:
            if head == "reference_notes":
                self.assertEqual(defaults[head], explicit[head])
            else:
                np.testing.assert_array_equal(defaults[head], explicit[head])
        references = [{"pitch": note.pitch, "start": note.start, "end": note.end} for note in notes]
        full = event_targets(defaults["frame"], references, 1.)
        for head in ("onset", "offset"):
            np.testing.assert_array_equal(defaults[head], full[head])

    def test_width_validation_empty_targets_and_custom_width(self):
        self.assertEqual(DEFAULT_EVENT_TARGET_HALF_WIDTH, .04)
        for width in (0, -.04, float("inf"), float("nan")):
            with self.subTest(width=width), self.assertRaisesRegex(ValueError, "half-width"):
                validate_event_target_policy("triangular", width)
        with self.assertRaisesRegex(ValueError, "target mode"):
            validate_event_target_policy("unknown", .04)
        empty = self.continuous(np.array([]), [Note(60, 0, 1)])
        self.assertTrue(all(value.shape == (0, 88) for value in empty.values()))
        wider = self.continuous(np.arange(5) / 50, [Note(60, .04, .12)], event_target_half_width=.08)
        np.testing.assert_allclose(wider["onset"][:, 39], [.5, .75, 1, .75, .5])

    def test_support_edge_roundoff_and_velocity_near_ties_are_stable(self):
        edge = self.continuous(np.array([.14]), [Note(60, .18, .3, 90)])
        self.assertEqual(float(edge["onset"][0, 39]), 0)
        self.assertEqual(float(edge["velocity"][0, 39]), 0)
        near_tie = self.continuous(np.array([.02]), [Note(60, .01, .1, 40),
                                                   Note(60, .029999997, .2, 100)])
        self.assertAlmostEqual(float(near_tie["velocity"][0, 39]), 40 / 127)
        stronger = self.continuous(np.array([.02]), [Note(60, .01, .1, 40), Note(60, .029, .2, 100)])
        self.assertAlmostEqual(float(stronger["velocity"][0, 39]), 100 / 127)
        chained = self.continuous(np.array([.02]), [Note(60, 0, .1, 40),
            Note(60, .000000004, .2, 70), Note(60, .000000008, .3, 100)])
        self.assertAlmostEqual(float(chained["velocity"][0, 39]), 100 / 127)


if __name__ == "__main__":
    unittest.main()
