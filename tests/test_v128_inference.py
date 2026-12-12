"""Per-model 10 ms inference, stitching and evaluation timebases."""

import io
import math
import threading
import unittest
import wave
from argparse import Namespace
from contextlib import redirect_stdout
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from piano_ml.avgf import event_targets
from piano_ml.evaluation import evaluate
from piano_ml.inference import inference_context, load_model, predict_probabilities, transcribe_audio
from piano_ml.model import (HOP_LENGTH, SAMPLE_RATE, V127_ARCHITECTURE, V128_ARCHITECTURE, build_model)
from piano_ml.policies import default_event_policy
from tests import test_v11_pipeline as v11


class MarkerModel:
    """Copy frame markers through all seven heads without expensive recognition."""
    def __init__(self, hop_length=160):
        self.hop_length = hop_length
        self.architecture = V128_ARCHITECTURE if hop_length == 160 else V127_ARCHITECTURE
        self.model_version = "12.8" if hop_length == 160 else "12.7"
        self.config = {"architecture": self.architecture, "hop_length": hop_length,
                       "release_frames": 6 if hop_length == 160 else 3}
        self.threshold_module = SimpleNamespace(betas=(1, 2, 3, 4, 5))
        self.calls = []

    def __call__(self, samples):
        self.calls.append(samples.shape[1])
        values = samples[:, ::self.hop_length]
        count = samples.shape[1] // self.hop_length + 1
        values = torch.nn.functional.pad(values, (0, count - values.shape[1]))[:, :, None]
        return {head: values.expand(-1, -1, 1 if head.startswith("pedal") else 88)
                for head in ("frame", "onset", "offset", "velocity", "pedal", "pedal_onset", "pedal_offset")}


class V128InferenceTest(unittest.TestCase):
    setUp = v11.V11PipelineTest.setUp
    tearDown = v11.V11PipelineTest.tearDown

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def audio(self, duration):
        samples = (np.arange(round(duration * SAMPLE_RATE)) // 160).astype("<i2")
        path = self.root / "markers.wav"
        with wave.open(str(path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(SAMPLE_RATE)
            wav.writeframes(samples.tobytes())
        expected = torch.from_numpy(samples[::160].astype(np.float32) / 32768).sigmoid().numpy()
        return path, expected

    def test_all_overlap_modes_grids_partial_sections_and_endpoint_exclusion(self):
        for duration, context, blend in product((.001, .1, 3.99, 4, 4.01, 8, 8.001, 8.03),
                                                 (0, .5, 1, 1.5, 2), ("crop", "weighted", "equal")):
            with self.subTest(duration=duration, context=context, blend=blend):
                path, expected = self.audio(duration)
                model = MarkerModel()
                actual_duration, output = predict_probabilities(path, model, torch.device("cpu"),
                                                                context_seconds=context, overlap_blend=blend)
                self.assertEqual(actual_duration, duration)
                self.assertEqual(len(model.calls), math.ceil(duration / 4))
                for head, probabilities in output.items():
                    self.assertEqual(probabilities.shape, (len(expected), 1 if head.startswith("pedal") else 88))
                    np.testing.assert_allclose(probabilities[:, 0], expected, rtol=0, atol=1e-7)
                    self.assertTrue(np.isfinite(probabilities).all())
        self.assertEqual(HOP_LENGTH, 320)

    def test_known_unequal_probabilities_have_expected_weights_for_every_head(self):
        path, _ = self.audio(8.03)

        class Unequal(MarkerModel):
            def __call__(self, samples):
                output = super().__call__(samples)
                value = .2 if len(self.calls) == 1 else .8
                return {head: torch.cat((torch.full_like(logits[:, :-1], torch.logit(torch.tensor(value))),
                                         torch.full_like(logits[:, -1:], 20)), dim=1)
                        for head, logits in output.items()}

        for blend in ("weighted", "equal"):
            model = Unequal()
            _, output = predict_probabilities(path, model, torch.device("cpu"), context_seconds=1,
                                               overlap_blend=blend)
            for head, values in output.items():
                for time, later in ((2.99, 0), (3, 0), (3.5, .25), (4, .5), (4.5, .75), (5, 1)):
                    with self.subTest(blend=blend, head=head, time=time):
                        ratio = (.5 if 3 <= time < 5 else later) if blend == "equal" else later
                        self.assertAlmostEqual(float(values[round(time / .01), 0]), .2 + .6 * ratio, places=6)

    def test_context_rounding_and_legacy_new_legacy_models_are_isolated(self):
        path, _ = self.audio(8.03)
        old = MarkerModel(320)
        first_duration, first = predict_probabilities(path, old, torch.device("cpu"), context_seconds=.015)
        self.assertEqual(inference_context(old, .015), .02)
        new = MarkerModel()
        self.assertEqual(inference_context(new, .015), .02)
        self.assertEqual(inference_context(new, .025), .02)
        self.assertEqual(inference_context(new, .014), .01)
        self.assertEqual(inference_context(old, .014), .02)
        predict_probabilities(path, new, torch.device("cpu"), context_seconds=.014, overlap_blend="weighted")
        second_duration, second = predict_probabilities(path, old, torch.device("cpu"), context_seconds=.015)
        self.assertEqual(first_duration, second_duration)
        for head in first:
            np.testing.assert_array_equal(first[head], second[head])
        self.assertEqual(HOP_LENGTH, 320)

    def test_transcribe_records_grid_and_decodes_once_after_stitching(self):
        path, _ = self.audio(8.03)
        model = MarkerModel()
        model.event_policy = default_event_policy(V128_ARCHITECTURE)
        for blend in ("crop", "weighted", "equal"):
            with self.subTest(blend=blend), patch("piano_ml.inference.load_model", return_value=model), \
                    patch("piano_ml.inference.decode_outputs", return_value={"notes": [], "chords": [], "pedals": []}) as decoder:
                result = transcribe_audio(path, "fake.pt", device="cpu", context_seconds=1, overlap_blend=blend)
                decoder.assert_called_once()
                self.assertEqual(decoder.call_args.kwargs["hop_length"], 160)
                self.assertEqual(decoder.call_args.kwargs["release_frames"], 6)
                self.assertEqual(decoder.call_args.args[0]["frame"].shape, (803, 88))
                self.assertEqual((result["sample_rate"], result["hop_length"]), (16000, 160))
                self.assertEqual(result["inference_config"]["hop_length"], 160)
                self.assertEqual(result["inference_config"]["overlap_blend"], blend)
                self.assertEqual(result["model_version"], "12.8")

    def test_cancellation_in_every_mode_and_zero_overlap_identity(self):
        path, _ = self.audio(8.03)
        reference = predict_probabilities(path, MarkerModel(), torch.device("cpu"), context_seconds=0)[1]
        for blend in ("crop", "weighted", "equal"):
            _, output = predict_probabilities(path, MarkerModel(), torch.device("cpu"), context_seconds=0,
                                               overlap_blend=blend)
            for head in output:
                np.testing.assert_array_equal(output[head], reference[head])
            cancel = threading.Event()
            model = MarkerModel()
            with self.assertRaises(InterruptedError):
                predict_probabilities(path, model, torch.device("cpu"), context_seconds=2,
                                      overlap_blend=blend, progress=lambda *_: cancel.set(), cancel=cancel)
            self.assertEqual(len(model.calls), 1)

    def test_checkpoint_timing_roundtrip_guards_and_missing_legacy_grid(self):
        for architecture, hop in ((V127_ARCHITECTURE, 320), (V128_ARCHITECTURE, 160)):
            model = build_model(dict(architecture=architecture, feature_width=16, hidden_size=8, gru_layers=1))
            path = self.root / "model.pt"
            saved = {"model": model.state_dict(), "model_config": model.config,
                     "sample_rate": 16000, "hop_length": hop}
            torch.save(saved, path)
            loaded = load_model(path, torch.device("cpu"))
            self.assertEqual(inference_context(loaded, .014), .01 if hop == 160 else .02)
            for key, wrong in (("hop_length", 320 if hop == 160 else 160), ("sample_rate", 22050)):
                with self.subTest(architecture=architecture, key=key):
                    torch.save({**saved, key: wrong}, path)
                    with self.assertRaisesRegex(ValueError, "(?i)(hop|timing|sample)"):
                        load_model(path, torch.device("cpu"))
            saved.pop("sample_rate")
            saved.pop("hop_length")
            torch.save(saved, path)
            loaded = load_model(path, torch.device("cpu"))
            with torch.no_grad():
                output = loaded(torch.zeros(1, 64000))
            self.assertEqual(output["frame"].shape[1], 401 if hop == 160 else 201)

    def test_full_recording_avgf_targets_use_100fps_and_four_frame_binary_events(self):
        notes = [{"pitch": 60, "start": .105, "end": .505, "velocity": 100}]
        truth = np.zeros((100, 88), dtype=np.float32)
        targets = event_targets(truth, notes, 1, frames_per_second=100, event_target_mode="triangular")
        self.assertAlmostEqual(float(targets["onset"][10, 39]), .875)
        self.assertAlmostEqual(float(targets["onset"][11, 39]), .875)
        self.assertEqual(np.flatnonzero(targets["onset"][:, 39]).tolist(), list(range(7, 15)))
        binary = event_targets(truth, notes, 1, frames_per_second=100)
        self.assertEqual(np.flatnonzero(binary["onset"][:, 39]).tolist(), [10, 11, 12, 13])
        old = event_targets(truth[:50], notes, 1)
        self.assertEqual(np.flatnonzero(old["onset"][:, 39]).tolist(), [5, 6])

    def test_window_and_full_evaluation_report_timing_and_calibration_preserves_it(self):
        model = build_model(dict(architecture=V128_ARCHITECTURE, feature_width=16, hidden_size=8, gru_layers=1))
        source = self.root / "source.pt"
        policy = default_event_policy(V128_ARCHITECTURE)
        torch.save({"model": model.state_dict(), "model_config": model.config, "event_policy": policy,
                    "sample_rate": 16000, "hop_length": 160}, source)
        args = Namespace(data=str(self.root), checkpoint=str(source), split="validation", threshold=None,
                         thresholds=None, frame_threshold=.55, selection_metric="auto", full_recordings=False,
                         min_note_seconds=None, seconds=1, max_files=None, windows_per_file=1, batch_size=1,
                         workers=0, device="cpu", calibrate_output=str(self.root / "calibrated.pt"), output=None)
        for full in (False, True):
            args.full_recordings = full
            with patch("piano_ml.evaluation.event_targets", wraps=event_targets) as targets, redirect_stdout(io.StringIO()):
                report = evaluate(args)
            self.assertEqual((report["sample_rate"], report["hop_length"]), (16000, 160))
            self.assertEqual((report["model_version"], report["selection_metric"], report["selection_mode"]),
                             ("12.8", "avgf_loss", "min"))
            self.assertEqual(report["avgf_betas"], [1, 2, 3, 4, 5])
            self.assertTrue(np.isfinite(report["avgf_loss"]))
            if full:
                targets.assert_called_once()
                self.assertEqual(targets.call_args.kwargs["frames_per_second"], 100)
                self.assertEqual(targets.call_args.args[0].shape, (100, 88))
        saved = torch.load(args.calibrate_output, weights_only=True)
        self.assertEqual((saved["format_version"], saved["sample_rate"], saved["hop_length"]), (23, 16000, 160))
        self.assertEqual(load_model(args.calibrate_output, torch.device("cpu")).model_version, "12.8")


if __name__ == "__main__":
    unittest.main()
