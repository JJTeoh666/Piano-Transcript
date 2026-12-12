import unittest

import numpy as np

from benchmarks.sheet_analysis import __main__ as bench
from benchmarks.sheet_analysis import asap, beat_decode, maestro, previous_analyzer, synth, transcribed, triplets
from piano_ml.sheet import analyze


class SheetBenchmarkTest(unittest.TestCase):
    def test_synthetic_pieces_are_deterministic_and_consistent(self):
        first, again = synth.make(5), synth.make(5)
        self.assertEqual(first["result"]["notes"], again["result"]["notes"])
        beats = np.asarray(first["beats"])
        self.assertTrue(np.all(np.diff(beats) > 0))
        self.assertTrue(set(np.round(first["downbeats"], 6)) <= set(np.round(beats, 6)))

    def test_metrics_and_both_analyzers_run(self):
        self.assertAlmostEqual(bench.f_measure([1, 2, 3], [1.02, 2.0, 3.5]), 2 / 3)
        stats, rows = bench.synthetic(analyze, 3)
        self.assertEqual(len(rows), 3)
        self.assertTrue(0 <= stats["beatf1"] <= 1)
        old, _ = bench.synthetic(previous_analyzer, 3)
        self.assertEqual(set(old), set(stats))

    def test_asap_alignment_and_tempo_classes(self):
        rng = np.random.default_rng(0)
        beats = np.cumsum(rng.uniform(0.4, 0.6, 60))
        onsets = np.sort(np.concatenate([beats + 12.34, rng.uniform(0, 50, 80)]))
        shift, fit = asap.alignment(onsets, beats, guess=11.0)
        self.assertAlmostEqual(shift, 12.34, delta=0.002)
        self.assertGreater(fit, 0.95)
        self.assertEqual(asap.tempo_class(126, 63), "double")
        self.assertEqual(asap.tempo_class(31, 63), "half")
        self.assertEqual(asap.tempo_class(65, 63), "ok")
        self.assertEqual(asap.tempo_class(90, 63), "other")
        self.assertAlmostEqual(asap.quarters_per_beat("6/8", 2), 1.5)
        self.assertAlmostEqual(asap.quarters_per_beat("2/2", 2), 2.0)
        self.assertTrue(asap.meter_ok((2, 2), (4, 4)))
        self.assertFalse(asap.meter_ok((3, 4), (4, 4)))

    def test_title_keys(self):
        self.assertEqual(maestro.title_key("Sonata in B-flat Minor, Op. 35"), (10, "minor"))
        self.assertEqual(maestro.title_key("Etude in C-sharp major"), (1, "major"))
        self.assertIsNone(maestro.title_key("Kreisleriana, Op. 16"))

    def test_triplet_benchmark_scores_the_triplet_grid_with_true_beats(self):
        piece = triplets.make(1)
        from piano_ml.sheet import ScoreSettings
        settings = ScoreSettings(bpm=piece["bpm"], beat_times=tuple(piece["beats"]),
                                 offset_seconds=float(piece["beats"][0]))
        counts = triplets.score_piece(piece, settings)
        self.assertGreater(counts["triplet"] + counts["duple"], 20)
        self.assertGreaterEqual(counts["duple_ok"], 0.9 * counts["duple"])
        self.assertGreaterEqual(counts["triplet_ok"], 0.8 * counts["triplet"])

    def test_frame_decoders_recover_steady_beats_and_bars(self):
        frames = 1500
        beat, down = np.full(frames, 0.002), np.full(frames, 0.002)
        for i, t in enumerate(range(10, frames - 5, 25)):  # 120 BPM at 50 fps, bars of 3
            beat[t - 1:t + 2] = (0.4, 0.99, 0.4)
            if i % 3 == 0:
                down[t - 1:t + 2] = (0.3, 0.95, 0.3)
        truth = np.arange(10, frames - 5, 25) / 50
        beats, downbeats = beat_decode.peaks(beat, down)
        np.testing.assert_allclose(beats, truth)
        np.testing.assert_allclose(downbeats, truth[::3])
        decoded = beat_decode.decode(beat, down)
        self.assertEqual(decoded.beats_per_bar, 3)
        self.assertGreater(bench.f_measure(decoded.beats, truth), 0.98)
        self.assertGreater(bench.f_measure(decoded.downbeats, truth[::3]), 0.95)

    def test_transcribed_note_f_measure(self):
        truth = [{"pitch": 60, "start": 0.0}, {"pitch": 64, "start": 0.5}, {"pitch": 67, "start": 1.0}]
        found = [{"pitch": 60, "start": 0.03}, {"pitch": 64, "start": 0.6}, {"pitch": 67, "start": 1.0},
                 {"pitch": 67, "start": 1.02}]
        self.assertAlmostEqual(transcribed.note_f1(found, truth), 2 * 2 / 7)
        self.assertEqual(transcribed.note_f1(truth, truth), 1.0)
