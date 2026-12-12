"""Event and prediction indexes used to find notes at a time (kept from the old app's performance tests)."""

import random
import unittest
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
import numpy as np

from piano_ml.score import draw_staff
from piano_ml.viewer import EventIndex, PredictionIndex, active_at


class EventIndexTest(unittest.TestCase):
    def test_matches_scan_for_unsorted_events_long_holds_and_arbitrary_seeks(self):
        randomizer = random.Random(42)
        notes = [{"name": f"note{index % 88}", "pitch": 21 + index % 88,
                  "start": randomizer.randrange(0, 1000) / 10,
                  "end": 0} for index in range(1500)]
        for note in notes:
            note["end"] = note["start"] + randomizer.randrange(1, 100) / 10
        notes.extend(({"name": "held", "pitch": 21, "start": 0, "end": 120},
                      {"name": "repeated", "pitch": 60, "start": 10, "end": 11},
                      {"name": "repeated", "pitch": 60, "start": 10, "end": 11}))
        result = {"notes": notes, "chords": notes[::20]}
        index = PredictionIndex(result)
        for seconds in (0, 10, 11, 120, -1, 25, 119, 50, 5, *[randomizer.random() * 120 for _ in range(80)]):
            self.assertEqual(index.active_at(seconds), active_at(result, seconds))
        for start, end in ((0, 4), (10, 14), (100, 120), (11, 11), (8, 3)):
            expected = [event for event in notes if event["start"] < end and event["end"] > start] if end > start else []
            self.assertEqual(index.notes.overlapping(start, end), expected)
            expected = [event for event in notes if start <= event["start"] < end]
            self.assertEqual(index.notes.starting_between(start, end), expected)
        self.assertEqual(EventIndex([]).at(0), [])

    def test_indexed_staff_keeps_notes_crossing_page_boundaries(self):
        result = {"duration": 12, "notes": [
            {"pitch": 24, "name": "C1", "start": 0, "end": 12},
            {"pitch": 60, "name": "C4", "start": 3.9, "end": 4.5},
            {"pitch": 65, "name": "F4", "start": 8, "end": 9}],
            "chords": [{"name": "C", "start": 4, "end": 5}]}
        images = []
        for index in (None, PredictionIndex(result)):
            figure = Figure(figsize=(8, 4))
            canvas = FigureCanvasAgg(figure)
            draw_staff(figure, result, page=1, names=True, event_index=index)
            canvas.draw()
            images.append(np.asarray(canvas.buffer_rgba()).copy())
        np.testing.assert_array_equal(*images)


if __name__ == "__main__":
    unittest.main()
