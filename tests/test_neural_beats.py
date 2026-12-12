import unittest

import numpy as np

from benchmarks.sheet_analysis import synth
from piano_ml.sheet import analyze, neural_beats


class NeuralBeatsTest(unittest.TestCase):
    """Adapter logic, fed with known beats so neither the model nor its weights are needed."""

    def test_split_slow_beats_only_when_slow_and_crowded(self):
        beats = np.arange(0, 20, 1.2)  # 50 BPM
        crowded = np.arange(0, 20, 0.2)  # 6 notes per beat
        split = neural_beats.split_slow_beats(beats, crowded)
        np.testing.assert_allclose(np.diff(split), 0.6)
        sparse = np.arange(0, 20, 0.6)  # 2 notes per beat stay as they are
        self.assertIs(neural_beats.split_slow_beats(beats, sparse), beats)
        fast = np.arange(0, 20, 0.8)  # 75 BPM is not split
        self.assertIs(neural_beats.split_slow_beats(fast, crowded), fast)

    def test_choose_downbeats_keeps_the_subset_nearest_the_analyzer(self):
        beats = np.arange(0, 16, 1.0)
        model = np.arange(0, 16, 2.0)  # model bars of 2 beats in a 4/4 piece
        kept = neural_beats.choose_downbeats(beats, model, 4, [2.0, 6.0, 10.0])
        np.testing.assert_allclose(kept, [2.0, 6.0, 10.0, 14.0])

    def test_true_beats_give_the_true_bars(self):
        piece = synth.make(6)  # 4/4
        beats, downbeats = np.asarray(piece["beats"]), np.asarray(piece["downbeats"])
        latency = neural_beats.AUDIO_LATENCY
        found = neural_beats.suggest_from_audio(piece["result"], None, tracked=(beats + latency, downbeats + latency))
        self.assertEqual(found.time_signature, tuple(piece["meter"]))
        hits = sum(np.min(np.abs(downbeats - d)) < 0.05 for d in found.downbeat_times)
        self.assertGreater(hits, 0.8 * len(found.downbeat_times))

    def test_model_pulse_is_kept_when_the_analyzer_doubles_it(self):
        piece = synth.make(6)
        beats, downbeats = np.asarray(piece["beats"]), np.asarray(piece["downbeats"])
        latency = neural_beats.AUDIO_LATENCY
        slow = beats[::2]  # the model hears half notes; bars of 2 of them
        found = neural_beats.suggest_from_audio(piece["result"], None, tracked=(slow + latency, downbeats + latency))
        self.assertAlmostEqual(float(np.median(np.diff(found.beat_times))), float(np.median(np.diff(slow))), places=2)
        self.assertEqual(found.time_signature, (2, 4))

    def test_downbeat_on_every_beat_takes_the_analyzer_bar_length(self):
        piece = synth.make(6)
        beats = np.asarray(piece["beats"])
        latency = neural_beats.AUDIO_LATENCY
        found = neural_beats.suggest_from_audio(piece["result"], None, tracked=(beats + latency, beats + latency))
        reference = analyze.suggest(piece["result"])
        self.assertEqual(found.time_signature[0], reference.time_signature[0])
        np.testing.assert_allclose(np.median(np.diff(found.beat_times)), np.median(np.diff(beats)), rtol=0.05)

    def test_too_few_model_beats_fall_back_to_the_analyzer(self):
        piece = synth.make(6)
        reference = analyze.suggest(piece["result"])
        found = neural_beats.suggest_from_audio(piece["result"], None, tracked=(np.arange(3.0), np.arange(0, 3.0, 2)))
        self.assertEqual(found.beat_times, reference.beat_times)

if __name__ == "__main__":
    unittest.main()
