import importlib.util
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from piano_ml.sheet import ScoreSettings, build_score, score_to_midi, score_to_musicxml, write_midi
from piano_ml.sheet.midi import score_notes


def _result(pedals):
    """Quarter notes at 120 BPM (0.5 s each), right hand C5 and left hand C3 every half note."""
    notes = [{"pitch": 72, "start": 0.5 * k, "end": 0.5 * k + 0.45, "velocity": 80} for k in range(16)]
    notes += [{"pitch": 48, "start": 1.0 * k, "end": 1.0 * k + 0.95, "velocity": 70} for k in range(8)]
    return {"duration": 8.5, "notes": notes, "chords": [], "pedals": pedals}


def _settings():
    return ScoreSettings(bpm=120, offset_seconds=0.0, grid="16th", title="Export test")


def _pedal_positions(xml: str) -> list[tuple[int, str]]:
    """(absolute tick, type) of every <pedal>, following the MusicXML time cursor."""
    root = ET.fromstring(xml.split("\n", 2)[2])
    found, measure_start = [], 0
    for measure in root.iter("measure"):
        cursor = longest = 0
        for child in measure:
            if child.tag == "note" and child.find("chord") is None:
                cursor += int(child.findtext("duration"))
            elif child.tag == "backup":
                cursor -= int(child.findtext("duration"))
            elif child.tag == "forward":
                cursor += int(child.findtext("duration"))
            elif child.tag == "direction":
                offset = int(child.findtext("offset") or 0)
                for pedal in child.iter("pedal"):
                    found.append((measure_start + cursor + offset, pedal.get("type")))
            longest = max(longest, cursor)
        measure_start += longest
    return found


class PedalMusicXmlTest(unittest.TestCase):
    def test_pedals_are_written_where_the_score_has_them(self):
        # Pedal down at 0.25 s (tick 12), up at 1.5 s (tick 72); again 2.0 s - 4.75 s (96 - 228).
        score = build_score(_result([{"start": 0.25, "end": 1.5}, {"start": 2.0, "end": 4.75}]), _settings())
        self.assertTrue(score.pedals)
        expected = sorted([(start, "start") for start, _ in score.pedals] + [(end, "stop") for _, end in score.pedals])
        self.assertEqual(sorted(_pedal_positions(score_to_musicxml(score))), expected)

    def test_pedal_marks_print_below_the_bass_and_drive_playback(self):
        score = build_score(_result([{"start": 0.0, "end": 1.9}]), _settings())
        root = ET.fromstring(score_to_musicxml(score).split("\n", 2)[2])
        directions = [d for d in root.iter("direction") if d.find("direction-type/pedal") is not None]
        self.assertTrue(directions)
        for direction in directions:
            self.assertEqual(direction.get("placement"), "below")
            self.assertEqual(direction.findtext("staff"), "2")
            kind = direction.find("direction-type/pedal").get("type")
            self.assertEqual(direction.find("sound").get("damper-pedal"), "yes" if kind == "start" else "no")

    def test_pedal_lift_on_the_last_bar_line_is_kept(self):
        score = build_score(_result([{"start": 6.0, "end": 9.0}]), _settings())
        end = score.measures[-1].start + score.measures[-1].length
        kinds = _pedal_positions(score_to_musicxml(score))
        self.assertIn("stop", [kind for _tick, kind in kinds])
        self.assertLessEqual(max(tick for tick, _kind in kinds), end)

    def test_no_pedal_no_marks(self):
        score = build_score(_result([]), _settings())
        self.assertNotIn("<pedal", score_to_musicxml(score))


class MidiExportTest(unittest.TestCase):
    def setUp(self):
        self.score = build_score(_result([{"start": 0.25, "end": 1.5}]), _settings())

    def test_file_starts_with_a_format_1_header_and_three_tracks(self):
        data = score_to_midi(self.score)
        self.assertEqual(data[:4], b"MThd")
        self.assertEqual(int.from_bytes(data[8:10], "big"), 1)
        self.assertEqual(int.from_bytes(data[10:12], "big"), 3)
        self.assertEqual(data.count(b"MTrk"), 3)

    def test_tied_notes_become_one_note(self):
        notes = score_notes(self.score)
        self.assertEqual(sum(1 for note in notes if note[1] == 72), 16)
        self.assertEqual(sum(1 for note in notes if note[1] == 48), 8)

    @unittest.skipUnless(importlib.util.find_spec("mido"), "mido not installed")
    def test_mido_reads_notes_pedal_and_tempo(self):
        import mido
        with tempfile.TemporaryDirectory() as folder:
            path = write_midi(self.score, Path(folder) / "export.mid")
            midi = mido.MidiFile(path)
        self.assertEqual([track.name for track in midi.tracks], ["Export test", "Right hand", "Left hand"])
        ons = [msg for track in midi.tracks for msg in track if msg.type == "note_on" and msg.velocity]
        self.assertEqual(len(ons), 24)
        pedal = [msg.value for msg in midi.tracks[2] if msg.type == "control_change" and msg.control == 64]
        self.assertEqual(pedal, [127, 0])
        tempo = [msg.tempo for msg in midi.tracks[0] if msg.type == "set_tempo"]
        self.assertEqual(tempo[0], 500000)  # 120 BPM
        self.assertAlmostEqual(midi.length, 8.0, delta=0.6)


if __name__ == "__main__":
    unittest.main()
