import unittest

import numpy as np

from benchmarks.sheet_analysis import synth
from piano_ml.sheet import pm2s_backend


class PM2SBackendTest(unittest.TestCase):
    """Adapter logic with known outputs; the real models only run when they are set up."""

    def test_note_sequence_is_sorted_pitch_onset_duration_velocity(self):
        notes = [{"pitch": 64, "start": 1.0, "end": 1.5, "velocity": 70},
                 {"pitch": 60, "start": 0.5, "end": 0.5, "velocity": 80}]
        seq = pm2s_backend.note_sequence(notes)
        self.assertEqual(seq.shape, (2, 4))
        np.testing.assert_allclose(seq[0], [60, 0.5, 1e-3, 80])  # zero-length note kept, tiny duration
        np.testing.assert_allclose(seq[1], [64, 1.0, 0.5, 70])

    def test_key_signature_is_the_one_held_longest(self):
        changes = [(0.0, "Eb"), (10.0, "Bb"), (12.0, "Eb"), (30.0, "Cm")]
        self.assertEqual(pm2s_backend.key_signature(changes, 40.0), -3)
        self.assertEqual(pm2s_backend.key_signature([(0.0, "F#")], 5.0), 6)
        self.assertIsNone(pm2s_backend.key_signature([], 5.0))

    def test_tracked_beats_bars_and_key_give_the_suggestion(self):
        piece = synth.make(6)  # 4/4
        beats, downbeats = np.asarray(piece["beats"]), np.asarray(piece["downbeats"])
        tracked = {"beats": beats, "downbeats": downbeats, "time_signature": "4/4",
                   "keys": [(0.0, "Ab")], "hands": np.zeros(len(piece["result"]["notes"]), int)}
        found = pm2s_backend.suggest_from_notes(piece["result"], tracked=tracked)
        self.assertEqual(found.time_signature, (4, 4))
        self.assertEqual(found.key.fifths, -4)
        hits = sum(np.min(np.abs(downbeats - d)) < 0.05 for d in found.downbeat_times)
        self.assertGreater(hits, 0.8 * len(found.downbeat_times))

    @unittest.skipUnless(pm2s_backend.available(), "PM2S is not set up in third_party/PM2S")
    def test_models_run_on_a_synthetic_piece(self):
        piece = synth.make(6)
        found = pm2s_backend.track(piece["result"]["notes"])
        self.assertGreater(len(found["beats"]), 8)
        self.assertIn(found["time_signature"], ("3/4", "4/4"))
        self.assertEqual(len(found["hands"]), len(piece["result"]["notes"]))
        suggestion = pm2s_backend.suggest_from_notes(piece["result"], tracked=found)
        self.assertGreater(len(suggestion.beat_times), 8)


class CombinedSuggestionTest(unittest.TestCase):
    def test_beat_this_bars_with_the_pm2s_key(self):
        piece = synth.make(6)
        beats, downbeats = np.asarray(piece["beats"]), np.asarray(piece["downbeats"])
        latency = pm2s_backend.neural_beats.AUDIO_LATENCY
        symbolic = {"beats": beats[::2], "downbeats": downbeats, "time_signature": "4/4",
                    "keys": [(0.0, "E")], "hands": np.zeros(0, int)}
        found = pm2s_backend.suggest_combined(piece["result"], tracked=symbolic,
                                              audio_tracked=(beats + latency, downbeats + latency))
        self.assertEqual(found.key.fifths, 4)
        self.assertAlmostEqual(float(np.median(np.diff(found.beat_times))), float(np.median(np.diff(beats))), places=2)
        notes_only = pm2s_backend.suggest_combined(piece["result"], tracked=symbolic)
        self.assertAlmostEqual(float(np.median(np.diff(notes_only.beat_times))),
                               float(np.median(np.diff(beats[::2]))), places=2)


class AppOptionTest(unittest.TestCase):

    def test_selective_tasks_in_combined_and_24_to_44_promotion(self):
        from unittest import mock
        piece = synth.make(6)  # 4/4
        beats, downbeats = np.asarray(piece["beats"]), np.asarray(piece["downbeats"])
        latency = pm2s_backend.neural_beats.AUDIO_LATENCY
        hands = np.zeros(len(piece["result"]["notes"]), int)
        # Combined with audio calls track with only key_signature + hand_part.
        with mock.patch.object(pm2s_backend, "track", return_value={
            "beats": np.zeros(0), "downbeats": np.zeros(0), "time_signature": None,
            "keys": [(0.0, "G"), (5.0, "D")], "hands": hands,
        }) as mocked:
            found = pm2s_backend.suggest_combined(piece["result"],
                                                  audio_tracked=(beats + latency, downbeats + latency))
        mocked.assert_called_once_with(piece["result"]["notes"], tasks=("key_signature", "hand_part"))
        self.assertEqual(len(found.hands), len(piece["result"]["notes"]))
        self.assertEqual(found.key_changes, ((0.0, 1), (5.0, 2)))
        # PM2S 2-beat bars with time_signature == "4/4" promote to (4, 4).
        half_bars = beats[::2]
        symbolic = {"beats": beats, "downbeats": half_bars, "time_signature": "4/4",
                    "keys": [(0.0, "C")], "hands": hands}
        promoted = pm2s_backend.suggest_from_notes(piece["result"], tracked=symbolic)
        self.assertEqual(promoted.time_signature, (4, 4))


if __name__ == "__main__":
    unittest.main()
