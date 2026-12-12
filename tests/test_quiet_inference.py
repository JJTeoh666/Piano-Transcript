"""Absolute-time input gain and post-decoding velocity correction."""

import copy
import math
import tempfile
import threading
import unittest
import wave
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from piano_ml.data import read_wav_window
from piano_ml.inference import predict_probabilities, transcribe_audio
from piano_ml.normalization import QuietGainProfile, build_quiet_gain_profile
from tests.test_inference_overlap import AudioMarkerModel
from tests.test_v128_inference import MarkerModel


class QuietInferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def audio(self, duration):
        samples = np.round(500 * (1 + np.sin(np.arange(round(duration * 16000)) / 8000))).astype("<i2")
        path = self.root / "audio.wav"
        with wave.open(str(path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(samples.tobytes())
        return path, samples.astype(np.float32) / 32768

    def test_prepared_profile_alignment_for_both_grids_and_every_overlap_setting(self):
        for duration in (.001, 4, 8.03):
            path, samples = self.audio(duration)
            # A changing curve exposes local-time restarts at chunk boundaries.
            stat = path.stat()
            profile = QuietGainProfile(path, stat.st_size, stat.st_mtime_ns, duration, len(samples),
                                       np.linspace(1, 3, math.ceil(len(samples) / 160) + 1))
            gained = profile.apply(samples, 0)
            for hop, context, blend in product((160, 320), (0, .5, 1, 1.5, 2), ("crop", "weighted", "equal")):
                with self.subTest(duration=duration, hop=hop, context=context, blend=blend):
                    model = MarkerModel(hop)
                    actual_duration, outputs = predict_probabilities(path, model, torch.device("cpu"),
                        context_seconds=context, overlap_blend=blend, normalization_profile=profile)
                    self.assertEqual(actual_duration, duration)
                    self.assertEqual(len(model.calls), math.ceil(duration / 4))
                    expected = torch.tensor(gained[::hop]).sigmoid().numpy()
                    for values in outputs.values():
                        np.testing.assert_allclose(values[:, 0], expected, rtol=0, atol=1e-7)

    def test_disabled_path_is_numerically_identical_and_does_not_preprocess(self):
        path, _ = self.audio(8.03)
        for blend in ("crop", "weighted", "equal"):
            original, disabled = MarkerModel(320), MarkerModel(320)
            first = predict_probabilities(path, original, torch.device("cpu"), overlap_blend=blend)[1]
            second = predict_probabilities(path, disabled, torch.device("cpu"), overlap_blend=blend,
                                           normalization_profile=None)[1]
            self.assertEqual(original.calls, disabled.calls)
            for head in first:
                np.testing.assert_array_equal(first[head], second[head])
        with patch("piano_ml.inference.load_model", return_value=MarkerModel(320)), \
                patch("piano_ml.inference.build_quiet_gain_profile") as build, \
                patch("piano_ml.inference.decode_outputs", return_value={"notes": [], "chords": []}):
            result = transcribe_audio(path, "fake.pt", device="cpu", normalize_quiet=False)
        build.assert_not_called()
        self.assertFalse(result["inference_config"]["quiet_normalization"]["enabled"])

    def test_profile_built_once_decode_once_and_correction_changes_only_velocity(self):
        path, samples = self.audio(8.03)
        profile = build_quiet_gain_profile(path)
        events = {"notes": [{"pitch": 60, "name": "C4", "start": 4.015, "end": 6.1,
                             "confidence": .8, "velocity": 80},
                            {"pitch": 62, "name": "D4", "start": .12, "end": .8}],
                  "chords": [{"name": "C", "start": 4, "end": 6}],
                  "pedals": [{"start": 3.1, "end": 6.2}]}
        results = []
        for compensate in (False, True):
            model = MarkerModel(320)
            with patch("piano_ml.inference.load_model", return_value=model), \
                    patch("piano_ml.inference.build_quiet_gain_profile", return_value=profile) as build, \
                    patch("piano_ml.inference.decode_outputs", side_effect=lambda *a, **k: copy.deepcopy(events)) as decode:
                result = transcribe_audio(path, "fake.pt", device="cpu", normalize_quiet=True,
                                          compensate_velocity=compensate, overlap_blend="weighted")
            build.assert_called_once_with(path, None)
            decode.assert_called_once()
            self.assertEqual(len(model.calls), 3)
            metadata = result["inference_config"]["quiet_normalization"]
            self.assertTrue(metadata["enabled"])
            self.assertEqual(metadata["compensate_velocity"], compensate)
            self.assertEqual(metadata["algorithm"], "quiet_gain_v1")
            self.assertLessEqual(metadata["max_applied_gain"], 10 ** (12 / 20) + 1e-6)
            note = result["notes"][0]
            self.assertAlmostEqual(note["input_gain_ratio"], profile.gain_at(4.015))
            self.assertEqual(note["velocity_uncompensated"], 80)
            expected = max(1, round(80 / note["input_gain_ratio"])) if compensate else 80
            self.assertEqual(note["velocity"], expected)
            self.assertEqual(result["notes"][1], events["notes"][1])
            results.append(result)
        first, second = copy.deepcopy(results)
        for value in (first, second):
            value["notes"][0].pop("velocity")
            value["inference_config"]["quiet_normalization"].pop("compensate_velocity")
        self.assertEqual(first, second)
        np.testing.assert_array_equal(samples, read_wav_window(path))

    def test_legacy_frame_only_model_and_cancellation(self):
        path, _ = self.audio(.2)
        model = AudioMarkerModel("frame")
        events = {"notes": [{"name": "C4", "pitch": 60, "start": 0, "end": .1}], "chords": []}
        with patch("piano_ml.inference.load_model", return_value=model), \
                patch("piano_ml.inference.decode", return_value=copy.deepcopy(events)) as decoder:
            result = transcribe_audio(path, "legacy.pt", device="cpu", normalize_quiet=True)
        decoder.assert_called_once()
        self.assertEqual(result["notes"], events["notes"])
        self.assertEqual(len(model.inputs), 1)
        cancel = threading.Event()
        cancel.set()
        model = MarkerModel(160)
        with patch("piano_ml.inference.load_model", return_value=model), self.assertRaises(InterruptedError):
            transcribe_audio(path, "fake.pt", device="cpu", normalize_quiet=True, cancel=cancel)
        self.assertEqual(model.calls, [])
        with self.assertRaisesRegex(ValueError, "prepared"):
            predict_probabilities(path, model, torch.device("cpu"), normalization_profile={})


if __name__ == "__main__":
    unittest.main()
