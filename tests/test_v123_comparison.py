"""Comparison-harness readiness using known events and mocked model inference."""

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

from diagnostics import compare_v121_v122 as common
from diagnostics.compare_v122_v123 import (ARCHITECTURES, compare, duplicate_event_count,
    empty_totals, parser, repeated_reference_notes, score_recording, summarize)
from piano_ml.midi import Note, Pedal
from piano_ml.policies import default_event_policy
from piano_ml.thresholds import Thresholds


def note(pitch, start, end):
    return {"pitch": pitch, "start": start, "end": end}


class V123ComparisonTest(unittest.TestCase):
    def test_duplicate_candidates_count_all_close_pairs_without_claiming_errors(self):
        predicted = [note(60, .1, .5), note(60, .14, .5), note(60, .16, .5),
                     note(61, .14, .5), note(60, .3, .5)]
        self.assertEqual(duplicate_event_count(predicted), 3)
        self.assertEqual(duplicate_event_count([]), 0)
        self.assertEqual(duplicate_event_count([note(60, .1, .5), note(60, .1, .5)]), 1)
        self.assertEqual(duplicate_event_count([note(60, .1, .5), note(60, .161, .5)]), 0)

    def test_repeated_note_recall_uses_unique_maximum_matching(self):
        reference = [note(60, .1, .5), note(60, .15, .5), note(60, .4, .6), note(61, .1, .5)]
        self.assertEqual(len(repeated_reference_notes(reference)), 2)
        predicted = [note(60, .14, .5), note(60, .19, .5)]
        totals, _ = score_recording(reference, [], {"notes": predicted, "pedals": []},
                                    {"pedal": np.zeros((50, 1))}, 1.)
        result = summarize(totals)
        self.assertEqual(result["repeated_note_reference_count"], 2)
        self.assertEqual(result["repeated_note_matched_count"], 2)
        self.assertEqual(result["repeated_note_recall"], 1.)
        totals, _ = score_recording(reference, [], {"notes": predicted[:1], "pedals": []},
                                    {"pedal": np.zeros((50, 1))}, 1.)
        self.assertEqual(summarize(totals)["repeated_note_recall"], .5)

    def test_timing_errors_duration_and_clip_exclusions_share_matching(self):
        reference = [note(60, .2, .8), note(64, .4, .7)]
        predicted = [note(60, .22, .6), note(64, .39, .73)]
        totals, exclusions = score_recording(reference, [], {"notes": predicted, "pedals": []},
                                            {"pedal": np.zeros((50, 1))}, 1.)
        result = summarize(totals)
        self.assertEqual(result["note_timing"]["onset_matched_notes"], 2)
        self.assertAlmostEqual(result["note_timing"]["onset_mae_seconds"], .015)
        self.assertAlmostEqual(result["note_timing"]["offset_mae_seconds"], .115)
        self.assertAlmostEqual(result["note_duration"]["mae_seconds"], .13)
        self.assertTrue(all(count == 0 for count in exclusions.values()))
        clipped_reference = [note(60, .01, .5), note(60, .05, .5), note(60, .5, 1.4)]
        clipped, exclusions = score_recording(clipped_reference, [],
            {"notes": clipped_reference, "pedals": []}, {"pedal": np.zeros((50, 1))}, 1., clipped=True)
        self.assertEqual(exclusions["reference_notes"], 3)
        self.assertEqual(summarize(clipped)["duplicate_event_count"], 0)
        self.assertIsNone(summarize(clipped)["repeated_note_recall"])
        empty = summarize(empty_totals())
        self.assertIsNone(empty["note_timing"]["onset_mae_seconds"])
        self.assertIsNone(empty["note_timing"]["offset_mae_seconds"])
        self.assertIsNone(empty["repeated_note_recall"])

    def checkpoints(self, root):
        paths, models = {}, {}
        for index, (version, architecture) in enumerate(ARCHITECTURES.items()):
            path = root / f"v{version}.pt"
            policy = default_event_policy(architecture)
            saved = {"epoch": 2, "model_version": version,
                     "model_config": {"architecture": architecture, "note_duration": "sustain_extended"},
                     "event_policy": policy}
            torch.save(saved, path)
            paths[version] = path
            models[str(path)] = SimpleNamespace(model_version=version, architecture=architecture,
                event_policy=policy, decoding_thresholds=Thresholds(frame=.55 + index * .1, onset=.5, offset=.5),
                parameters=lambda: [])
        return paths, models

    def test_guards_reject_missing_wrong_version_and_untrained_before_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths, _ = self.checkpoints(root)
            args = parser().parse_args(["--v122", str(paths["12.2"]), "--v123", str(root / "missing.pt")])
            with patch.object(common, "load_records") as records, \
                    self.assertRaisesRegex(FileNotFoundError, "Train V12.3 before comparing"):
                compare(args)
            records.assert_not_called()
            args.v123 = paths["12.2"]
            with patch.object(common, "load_records") as records, \
                    self.assertRaisesRegex(ValueError, "Expected a V12.3"):
                compare(args)
            records.assert_not_called()
            args.v123 = paths["12.3"]
            untrained = torch.load(args.v123, weights_only=True)
            untrained["epoch"] = 0
            torch.save(untrained, args.v123)
            with patch.object(common, "load_model") as loader, \
                    self.assertRaisesRegex(ValueError, "completed epoch"):
                compare(args)
            loader.assert_not_called()
            args.output = paths["12.2"]
            with self.assertRaisesRegex(ValueError, "overwrite"):
                compare(args)

    def test_common_runner_uses_identical_sorted_clips_and_each_saved_policy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("b", "a"):
                with wave.open(str(root / f"{name}.wav"), "wb") as audio:
                    audio.setnchannels(1)
                    audio.setsampwidth(2)
                    audio.setframerate(16000)
                    audio.writeframes(np.zeros(32000, dtype="<i2").tobytes())
                (root / f"{name}.midi").write_bytes(b"mock-midi")
            with (root / "maestro-v3.0.0.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=("split", "audio_filename", "midi_filename"))
                writer.writeheader()
                writer.writerows({"split": "validation", "audio_filename": f"{name}.wav",
                                  "midi_filename": f"{name}.midi"} for name in ("b", "a"))
            paths, models = self.checkpoints(root)
            args = parser().parse_args(["--data", str(root), "--v122", str(paths["12.2"]),
                "--v123", str(paths["12.3"]), "--device", "cpu", "--seconds", "1", "--max-files", "2",
                "--output", str(root / "comparison.json")])
            probabilities = {head: np.zeros((50, 1 if head.startswith("pedal") else 88), np.float32)
                             for head in common.HEADS}
            probabilities["frame"][10:40, 39] = .9
            probabilities["onset"][[10, 15], 39] = .9
            probabilities["offset"][[15, 40], 39] = .9
            probabilities["pedal"][10:40] = .9
            probabilities["pedal_onset"][10] = .9
            probabilities["pedal_offset"][40] = .9
            inputs = []

            def predict(audio, model, device, **options):
                with wave.open(str(audio), "rb") as source:
                    self.assertEqual(source.getnframes(), 16000)
                self.assertEqual(options, {"context_seconds": 1., "overlap_blend": "crop"})
                inputs.append((str(audio), model.model_version, Path(audio).read_bytes()))
                return 1., probabilities

            with patch.object(common, "load_model", side_effect=lambda path, device: models[str(path)]), \
                    patch.object(common, "read_performance", return_value=(
                        [Note(60, .2, .25), Note(60, .3, .35)], [Pedal(.2, .8)])), \
                    patch.object(common, "predict_probabilities", side_effect=predict), \
                    patch.object(common, "decode_outputs", wraps=common.decode_outputs) as decode, \
                    redirect_stdout(io.StringIO()):
                result = compare(args)
            self.assertEqual([item[1] for item in inputs], ["12.2", "12.3", "12.3", "12.2"])
            self.assertEqual(inputs[0][0], inputs[1][0])
            self.assertEqual(inputs[0][2], inputs[1][2])
            self.assertEqual(inputs[2][0], inputs[3][0])
            self.assertEqual([call.kwargs["decoder_profile"] for call in decode.call_args_list],
                             ["legacy", "triangular_peaks_v1", "triangular_peaks_v1", "legacy"])
            self.assertEqual([item["audio_filename"] for item in result["recordings"]], ["a.wav", "b.wav"])
            self.assertEqual(result["recording_count"], 2)
            self.assertEqual(result["audio_seconds"], 2)
            for version in ARCHITECTURES:
                model = result["models"][version]
                self.assertEqual(model["note"]["f1"], 1)
                self.assertEqual(model["repeated_note_recall"], 1)
                self.assertEqual(model["duplicate_event_count"], 0)
                self.assertAlmostEqual(model["note_timing"]["onset_mae_seconds"], 0)
                self.assertGreaterEqual(model["inference_seconds"], 0)
            self.assertAlmostEqual(result["models"]["12.3"]["thresholds"]["frame"], .65)
            self.assertEqual(result["models"]["12.3"]["event_policy"]["event_target_mode"], "triangular")
            self.assertIn("not confirmed false positives", result["metric_definitions"]["duplicate_event_count"])
            self.assertEqual(json.loads(args.output.read_text())["recording_count"], 2)
            with patch.object(common, "load_model", side_effect=lambda path, device: models[str(path)]), \
                    patch.object(common, "read_performance", return_value=([], [])), \
                    patch.object(common, "predict_probabilities", return_value=(1.1, probabilities)), \
                    redirect_stdout(io.StringIO()), \
                    self.assertRaisesRegex(RuntimeError, "shared audio input"):
                compare(args)


if __name__ == "__main__":
    unittest.main()
