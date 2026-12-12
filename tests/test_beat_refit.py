import unittest

import numpy as np

from piano_ml.sheet import BEAT_REFIT_LABELS, BEAT_REFITS, ScoreSettings
from piano_ml.sheet.quantize import choose_triplet_beats, quantize
from piano_ml.sheet.refit import attacks, refit_beats


def _notes(beats: np.ndarray, pattern=(0.0, 0.25, 0.5, 0.75), lag: float = 0.0) -> list[dict]:
    """Sixteenths on every beat, played ``lag`` seconds late."""
    notes = []
    for left, right in zip(beats[:-1], beats[1:]):
        for position in pattern:
            start = left + position * (right - left) + lag
            notes.append({"pitch": 72, "start": float(start), "end": float(start + 0.1), "velocity": 80})
        notes.append({"pitch": 48, "start": float(left + lag), "end": float(right + lag - 0.02), "velocity": 70})
    return notes


class RefitTest(unittest.TestCase):
    def setUp(self):
        self.true_beats = 0.5 + 0.5 * np.arange(33)
        # The tracker lags 60 ms behind a rushed passage (beats 10-17).
        self.tracked = self.true_beats.copy()
        self.tracked[10:18] += 0.06
        self.notes = _notes(self.true_beats)

    def test_off_returns_the_tracked_beats(self):
        np.testing.assert_array_equal(refit_beats(self.tracked, self.notes, 24, "off"), self.tracked)

    def test_refits_pull_lagging_beats_onto_the_notes(self):
        before = np.abs(self.tracked - self.true_beats)[10:18].max()
        for mode in ("iterative", "sequential"):
            refit = refit_beats(self.tracked, self.notes, 24, mode)
            self.assertEqual(len(refit), len(self.tracked), mode)  # the beat count never changes
            self.assertTrue(np.all(np.diff(refit) > 0), mode)
            after = np.abs(refit - self.true_beats)[10:18].max()
            self.assertLess(after, before * 0.6, mode)

    def test_iterative_ignores_one_stray_note(self):
        notes = self.notes + [{"pitch": 90, "start": float(self.true_beats[20] + 0.09), "end": 11.0, "velocity": 40}]
        refit = refit_beats(self.true_beats, notes, 24, "iterative")
        self.assertLess(np.abs(refit - self.true_beats).max(), 0.02)

    def test_chords_merge_into_one_heavier_attack(self):
        times, weights = attacks([{"pitch": p, "start": 1.0 + 0.01 * k, "end": 2.0, "velocity": 80}
                                  for k, p in enumerate((48, 60, 64))])
        self.assertEqual(len(times), 1)
        self.assertGreater(weights[0], 1.0)

    def test_quantize_writes_rushed_sixteenths_as_sixteenths_after_refit(self):
        for mode in BEAT_REFITS:
            settings = ScoreSettings(bpm=120, grid="16th + triplets", beat_times=tuple(self.tracked),
                                     offset_seconds=float(self.tracked[0]), beat_refit=mode)
            quantized = quantize({"notes": self.notes}, settings)
            self.assertFalse(quantized.triplet_beats, mode)
            if mode != "off":
                starts = sorted(note.start for note in quantized.notes if note.pitch == 72)
                self.assertTrue(all(start % 6 == 0 for start in starts), mode)

    def test_settings_reject_an_unknown_mode(self):
        with self.assertRaises(ValueError):
            ScoreSettings(beat_refit="bogus").validate()
        self.assertEqual(set(BEAT_REFIT_LABELS), set(BEAT_REFITS))


class RushedTripletTest(unittest.TestCase):
    def test_rushed_eighth_and_two_sixteenths_stay_duple(self):
        # 8th + two 16ths (0, 12, 18) played 2 ticks early against the beat line.
        beats = [b * 24 + p - 2 for b in range(4) for p in (0, 12, 18)]
        self.assertEqual(choose_triplet_beats(beats), set())

    def test_dragged_two_sixteenths_and_eighth_stay_duple(self):
        beats = [b * 24 + p + 2 for b in range(4) for p in (0, 6, 12)]
        self.assertEqual(choose_triplet_beats(beats), set())

    def test_refit_puts_dragged_sixteenths_on_their_slots(self):
        true_beats = 0.5 + 0.5 * np.arange(17)
        notes = _notes(true_beats, pattern=(0.0, 0.25, 0.5))
        early = tuple(true_beats - 0.04)  # beat line 40 ms ahead of the playing
        settings = ScoreSettings(bpm=120, grid="32nd + triplets", beat_times=early,
                                 offset_seconds=early[0], beat_refit="iterative")
        quantized = quantize({"notes": notes}, settings)
        self.assertFalse(quantized.triplet_beats)
        self.assertTrue(all(note.start % 6 == 0 for note in quantized.notes))

    def test_real_triplets_stay_triplets_when_rushed(self):
        beats = [b * 24 + p - 2 for b in range(4) for p in (0, 8, 16)]
        self.assertEqual(choose_triplet_beats(beats), {0, 1, 2, 3})


if __name__ == "__main__":
    unittest.main()
