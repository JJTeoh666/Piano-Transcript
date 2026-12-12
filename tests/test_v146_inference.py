"""Four-GRU V14.6 coordinated inference, metadata, note_f_avg evaluation and 20 ms compatibility."""

import copy
import io
import math
import threading
import unittest
import wave
from argparse import Namespace
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np
import torch

from piano_ml.avgf import event_targets
from piano_ml.evaluation import evaluate
from piano_ml.inference import inference_context, load_model, predict_probabilities, transcribe_audio
from piano_ml.model import HOP_LENGTH, SAMPLE_RATE, V146_ARCHITECTURE, build_model
from piano_ml.normalization import QuietGainProfile
from piano_ml.policies import default_event_policy
from tests import test_v11_pipeline as v11
from tests.test_v128_inference import MarkerModel


class V146MarkerModel(MarkerModel):
    def __init__(self):
        super().__init__(320)
        self.architecture = V146_ARCHITECTURE
        self.model_version = "14.6"
        self.config["architecture"] = self.architecture
        self.event_policy = default_event_policy(self.architecture)


class V146InferenceTest(unittest.TestCase):
    setUp = v11.V11PipelineTest.setUp
    tearDown = v11.V11PipelineTest.tearDown

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def audio(self, duration):
        samples = (np.arange(round(duration * SAMPLE_RATE)) // 320).astype("<i2")
        path = self.root / "markers.wav"
        with wave.open(str(path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(SAMPLE_RATE)
            wav.writeframes(samples.tobytes())
        expected = torch.from_numpy(samples[::320].astype(np.float32) / 32768).sigmoid().numpy()
        return path, expected

    def test_saved_v146_checkpoint_load_and_timing_guards(self):
        model = build_model(dict(architecture=V146_ARCHITECTURE, feature_width=16, hidden_size=8,
                                 gru_layers=1, head_width=16, offset_refine_width=16, frame_refine_hidden=8))
        path = self.root / "model.pt"
        saved = {"model": model.state_dict(), "model_config": model.config,
                 "sample_rate": 16000, "hop_length": 320, "event_policy": default_event_policy(V146_ARCHITECTURE)}
        torch.save(saved, path)
        loaded = load_model(path, torch.device("cpu"))
        self.assertEqual(loaded.model_version, "14.6")
        self.assertEqual(loaded.config["hop_length"], 320)
        self.assertEqual(loaded.config["residual_skip"], "normalized_projected")
        with torch.no_grad():
            output = loaded(torch.zeros(1, 64000))
        self.assertEqual(output["frame"].shape[1], 201)
        for metadata in ({"hop_length": 160}, {"sample_rate": 22050}):
            torch.save({**saved, **metadata}, path)
            with self.assertRaisesRegex(ValueError, "(?i)(hop|timing|sample)"):
                load_model(path, torch.device("cpu"))

    def test_transcribe_normalization_and_velocity_correction(self):
        path, _ = self.audio(8.03)
        samples = round(8.03 * SAMPLE_RATE)
        stat = path.stat()
        profile = QuietGainProfile(path, stat.st_size, stat.st_mtime_ns, 8.03, samples,
                                   np.full(math.ceil(samples / 160) + 1, 2., np.float32))
        decoded = {"notes": [{"pitch": 60, "start": .1, "end": .8, "confidence": .8, "velocity": 80}],
                   "chords": [{"name": "C", "start": .1, "end": .8}],
                   "pedals": [{"start": .12, "end": .9}]}
        marker = V146MarkerModel()
        with patch("piano_ml.inference.load_model", return_value=marker), \
                patch("piano_ml.inference.build_quiet_gain_profile", return_value=profile), \
                patch("piano_ml.inference.decode_outputs", side_effect=lambda *a, **k: copy.deepcopy(decoded)):
            result = transcribe_audio(path, "v146.pt", device="cpu", normalize_quiet=True,
                                      compensate_velocity=True, overlap_blend="weighted")
        self.assertEqual((result["model_version"], result["hop_length"]), ("14.6", 320))
        self.assertEqual(result["notes"][0]["velocity"], 40)

    def test_window_full_evaluation_and_tuned_calibration_retain_v146_metadata(self):
        model = build_model(dict(architecture=V146_ARCHITECTURE, feature_width=16, hidden_size=8,
                                 gru_layers=1, head_width=16, offset_refine_width=16, frame_refine_hidden=8))
        source = self.root / "source.pt"
        policy = default_event_policy(V146_ARCHITECTURE)
        torch.save({"model": model.state_dict(), "model_config": model.config, "event_policy": policy,
                    "sample_rate": 16000, "hop_length": 320}, source)
        args = Namespace(data=str(self.root), checkpoint=str(source), split="validation", threshold=None,
                         thresholds=None, frame_threshold=.55, selection_metric="auto", full_recordings=False,
                         min_note_seconds=None, seconds=1, max_files=None, windows_per_file=1, batch_size=1,
                         workers=0, device="cpu", calibrate_output=str(self.root / "calibrated.pt"), output=None)
        for full in (False, True):
            args.full_recordings = full
            with patch("piano_ml.evaluation.event_targets", wraps=event_targets) as targets, redirect_stdout(io.StringIO()):
                report = evaluate(args)
            self.assertEqual((report["sample_rate"], report["hop_length"]), (16000, 320))
            self.assertEqual((report["model_version"], report["selection_metric"], report["selection_mode"]),
                             ("14.6", "note_f_avg", "max"))
            self.assertTrue(np.isfinite(report["avgf_loss"]))
            self.assertTrue(np.isfinite(report["note_f_avg"]))
            if full:
                targets.assert_called_once()
        saved = torch.load(args.calibrate_output, weights_only=True)
        self.assertEqual((saved["format_version"], saved["sample_rate"], saved["hop_length"]), (41, 16000, 320))
        self.assertEqual(load_model(args.calibrate_output, torch.device("cpu")).model_version, "14.6")


if __name__ == "__main__":
    unittest.main()
