"""Known-case scoring and comparison readiness; no trained-model quality run."""

import csv
import io
import json
import tempfile
import unittest
import wave
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from diagnostics.compare_v121_v122 import (ARCHITECTURES, activity_counts,
    checkpoint_metadata, compare, empty_totals, onset_pairs, parser,
    pedal_offset_counts, score_recording, summarize)
from piano_ml.midi import Note, Pedal
from piano_ml.thresholds import Thresholds


def note(pitch, start, end):
    return {"pitch": pitch, "start": start, "end": end}


class ModelComparisonTest(unittest.TestCase):
    def test_known_note_duration_and_pedal_metrics(self):
        reference = [note(60, .2, 1.2), note(64, .4, .9)]
        predicted = [note(60, .22, .72), note(64, .42, .92), note(70, .5, .8)]
        reference_pedals = [{"start": .2, "end": 1.2}]
        predicted_pedals = [{"start": .22, "end": 1.22}]
        activity = np.zeros((100, 1), dtype=np.float32)
        activity[10:60] = 1
        totals, exclusions = score_recording(reference, reference_pedals,
            {"notes": predicted, "pedals": predicted_pedals}, {"pedal": activity}, 2)
        result = summarize(totals)
        self.assertAlmostEqual(result["onset"]["f1"], .8)
        self.assertAlmostEqual(result["note"]["f1"], .4)
        self.assertEqual(result["note_duration"]["onset_matched_notes"], 2)
        self.assertAlmostEqual(result["note_duration"]["mae_seconds"], .25)
        self.assertAlmostEqual(result["note_duration"]["median_signed_seconds"], -.25)
        self.assertAlmostEqual(result["note_duration"]["median_predicted_reference_ratio"], .75)
        for name in ("pedal_activity", "pedal_interval", "pedal_onset", "pedal_offset"):
            self.assertEqual(result[name]["f1"], 1)
        self.assertTrue(all(value == 0 for value in exclusions.values()))

    def test_unique_matching_preserves_cardinality_then_closest_onsets(self):
        # Greedy closest-first could consume the only match for the first note.
        reference = [note(60, .1, 1), note(60, .15, 1)]
        predicted = [note(60, .14, 1), note(60, .19, 1)]
        pairs = onset_pairs(reference, predicted)
        self.assertEqual(len(pairs), 2)
        self.assertEqual([(actual["start"], guess["start"]) for actual, guess in pairs],
                         [(.1, .14), (.15, .19)])
        pairs = onset_pairs([note(60, .1, 1)], [note(60, .14, 1), note(60, .11, 1)])
        self.assertEqual(pairs[0][1]["start"], .11)
        self.assertEqual(onset_pairs([note(60, .1, 1)], [note(61, .1, 1)]), [])

    def test_clipped_boundary_notes_pedals_and_empty_statistics(self):
        reference = [note(60, .01, .5), note(62, .5, 1.5), note(64, .2, .6)]
        predicted = list(reference)
        pedals = [{"start": .5, "end": 1.5}]
        totals, exclusions = score_recording(reference, pedals,
            {"notes": predicted, "pedals": pedals}, {"pedal": np.ones((50, 1))}, 1, clipped=True)
        self.assertEqual(tuple(totals["note"]), (1, 0, 0))
        self.assertEqual(exclusions, {"reference_notes": 2, "predicted_notes": 2,
                                      "reference_pedals": 1, "predicted_pedals": 1})
        self.assertEqual(tuple(totals["pedal_activity"]), (25, 25, 0))
        empty = summarize(empty_totals())
        self.assertEqual(empty["onset"]["f1"], 0)
        self.assertIsNone(empty["note_duration"]["mae_seconds"])
        self.assertIsNone(empty["note_duration"]["median_predicted_reference_ratio"])
        self.assertEqual(pedal_offset_counts([], []), (0, 0, 0))
        scored, _ = score_recording([], [], {"notes": [], "pedals": []},
                                    {"pedal": np.zeros((50, 1))}, 1)
        self.assertEqual(summarize(scored), empty)

    def test_pedal_offset_reference_duration_tolerance_and_grid(self):
        reference = [{"start": 1., "end": 2.}]
        self.assertEqual(pedal_offset_counts(reference, [{"start": 9., "end": 2.2}]), (1, 0, 0))
        self.assertEqual(pedal_offset_counts(reference, [{"start": 1., "end": 2.21}]), (0, 1, 1))
        self.assertEqual(activity_counts(np.ones((4, 1)), [{"start": .02, "end": .06}], .06),
                         (2, 1, 0))
        with self.assertRaises(ValueError):
            activity_counts(np.ones((4, 2)), [], 1)

    def test_checkpoint_guards_and_missing_models_fail_before_dataset_work(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = {version: root / f"v{version}.pt" for version in ARCHITECTURES}
            for version, path in paths.items():
                torch.save({"epoch": 1, "model_version": version,
                            "model_config": {"architecture": ARCHITECTURES[version],
                                             "note_duration": "sustain_extended"}}, path)
            self.assertEqual(checkpoint_metadata(paths["12.1"], "12.1")["completed_epoch"], 1)
            for epoch in (None, 0, True):
                torch.save({"epoch": epoch, "model_version": "12.2",
                            "model_config": {"architecture": ARCHITECTURES["12.2"],
                                             "note_duration": "sustain_extended"}}, paths["12.2"])
                with self.assertRaisesRegex(ValueError, "completed epoch"):
                    checkpoint_metadata(paths["12.2"], "12.2")
            with self.assertRaisesRegex(ValueError, "Expected a V12.2"):
                checkpoint_metadata(paths["12.1"], "12.2")
            args = parser().parse_args(["--v121", str(paths["12.1"]), "--v122", str(root / "missing.pt")])
            with patch("diagnostics.compare_v121_v122.load_records") as records:
                with self.assertRaisesRegex(FileNotFoundError, "Train V12.2 before comparing"):
                    compare(args)
                records.assert_not_called()
            args.v122 = paths["12.2"]
            with patch("diagnostics.compare_v121_v122.load_model") as load:
                with self.assertRaisesRegex(ValueError, "completed epoch"):
                    compare(args)
                load.assert_not_called()
            args.output = paths["12.1"]
            with self.assertRaisesRegex(ValueError, "overwrite"):
                compare(args)

    def test_shared_clips_threshold_policy_sorted_records_and_json(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("b", "a"):
                with wave.open(str(root / f"{name}.wav"), "wb") as stream:
                    stream.setnchannels(1)
                    stream.setsampwidth(2)
                    stream.setframerate(16000)
                    stream.writeframes(np.zeros(32000, dtype="<i2").tobytes())
                (root / f"{name}.midi").write_bytes(b"mock-midi")
            with (root / "maestro-v3.0.0.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=("split", "audio_filename", "midi_filename"))
                writer.writeheader()
                writer.writerows({"split": "validation", "audio_filename": f"{name}.wav",
                                  "midi_filename": f"{name}.midi"} for name in ("b", "a"))
            paths = {version: root / f"v{version}.pt" for version in ARCHITECTURES}
            models = {}
            for index, (version, path) in enumerate(paths.items()):
                torch.save({"epoch": 2, "model_version": version,
                            "model_config": {"architecture": ARCHITECTURES[version],
                                             "note_duration": "sustain_extended"}}, path)
                models[str(path)] = SimpleNamespace(model_version=version, architecture=ARCHITECTURES[version],
                    decoding_thresholds=Thresholds(frame=.5 + index * .1, onset=.5, offset=.5), parameters=lambda: [])
            args = parser().parse_args(["--data", str(root), "--v121", str(paths["12.1"]),
                "--v122", str(paths["12.2"]), "--device", "cpu", "--seconds", "1", "--max-files", "2",
                "--output", str(root / "comparison.json")])
            probabilities = {head: np.zeros((50, 1 if head.startswith("pedal") else 88), dtype=np.float32)
                             for head in ("frame", "onset", "offset", "velocity", "pedal", "pedal_onset", "pedal_offset")}
            probabilities["frame"][10:40, 39] = .9
            probabilities["onset"][10, 39] = .9
            probabilities["offset"][40, 39] = .9
            probabilities["pedal"][10:40] = .9
            probabilities["pedal_onset"][10] = .9
            probabilities["pedal_offset"][40] = .9
            input_paths = []

            def predict(audio, model, device, **options):
                with wave.open(str(audio), "rb") as stream:
                    self.assertEqual(stream.getnframes(), 16000)
                self.assertEqual(options, {"context_seconds": 1., "overlap_blend": "crop"})
                input_paths.append((str(audio), model.model_version))
                return 1., probabilities

            with patch("diagnostics.compare_v121_v122.load_model", side_effect=lambda path, device: models[str(path)]), \
                    patch("diagnostics.compare_v121_v122.read_performance",
                          return_value=([Note(60, .2, .4)], [Pedal(.2, .8)])), \
                    patch("diagnostics.compare_v121_v122.predict_probabilities", side_effect=predict) as inference, \
                    redirect_stdout(io.StringIO()):
                result = compare(args)
            self.assertEqual(inference.call_count, 4)
            self.assertEqual(input_paths[0][0], input_paths[1][0])
            self.assertEqual(input_paths[2][0], input_paths[3][0])
            self.assertEqual([version for _, version in input_paths], ["12.1", "12.2", "12.2", "12.1"])
            self.assertEqual([item["audio_filename"] for item in result["recordings"]], ["a.wav", "b.wav"])
            self.assertEqual(result["recording_count"], 2)
            self.assertEqual(result["audio_seconds"], 2)
            self.assertEqual(result["models"]["12.1"]["note"]["f1"], 1)
            self.assertEqual(result["models"]["12.2"]["note"]["f1"], 1)
            self.assertAlmostEqual(result["models"]["12.1"]["note_duration"]["mae_seconds"], 0)
            self.assertEqual(result["models"]["12.2"]["thresholds"]["frame"], .6)
            self.assertEqual(json.loads(args.output.read_text())["recording_count"], 2)
            self.assertEqual(result["configuration"]["release_frames"], 3)


if __name__ == "__main__":
    unittest.main()
