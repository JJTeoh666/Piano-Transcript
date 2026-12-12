"""Four-GRU V14.5 coordinated inference, metadata and 20 ms compatibility."""

import io
import copy
import math
import threading
import unittest
import wave
from argparse import Namespace
from contextlib import redirect_stdout
from itertools import product
from unittest.mock import patch

import numpy as np
import torch

from piano_ml.avgf import event_targets
from piano_ml.evaluation import evaluate
from piano_ml.inference import inference_context, load_model, predict_probabilities, transcribe_audio
from piano_ml.model import HOP_LENGTH, SAMPLE_RATE, V127_ARCHITECTURE, V128_ARCHITECTURE, V145_ARCHITECTURE, build_model
from piano_ml.policies import default_event_policy
from piano_ml.normalization import QuietGainProfile
from tests import test_v11_pipeline as v11
from tests.test_v128_inference import MarkerModel


class FourGRUNoBypassMarkerModel(MarkerModel):
    def __init__(self):
        super().__init__(320)
        self.architecture = V145_ARCHITECTURE
        self.model_version = "14.5"
        self.config["architecture"] = self.architecture
        self.event_policy = default_event_policy(self.architecture)


class V145InferenceTest(unittest.TestCase):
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

    def test_overlap_modes_partial_sections_and_endpoint_exclusion_use_twenty_ms(self):
        for duration, context, blend in product((.001, .1, 3.99, 4, 4.01, 8, 8.001, 8.03),
                                                 (0, .5, 1, 1.5, 2), ("crop", "weighted", "equal")):
            with self.subTest(duration=duration, context=context, blend=blend):
                path, expected = self.audio(duration)
                model = FourGRUNoBypassMarkerModel()
                actual_duration, output = predict_probabilities(path, model, torch.device("cpu"),
                                                                context_seconds=context, overlap_blend=blend)
                self.assertEqual(actual_duration, duration)
                self.assertEqual(len(model.calls), math.ceil(duration / 4))
                for head, values in output.items():
                    self.assertEqual(values.shape, (len(expected), 1 if head.startswith("pedal") else 88))
                    np.testing.assert_allclose(values[:, 0], expected, rtol=0, atol=1e-7)
        self.assertEqual(HOP_LENGTH, 320)

    def test_known_weighted_and_equal_averages_for_every_head(self):
        path, _ = self.audio(8.03)

        class Unequal(FourGRUNoBypassMarkerModel):
            def __call__(self, samples):
                outputs = super().__call__(samples)
                value = .2 if len(self.calls) == 1 else .8
                return {head: torch.cat((torch.full_like(logits[:, :-1], torch.logit(torch.tensor(value))),
                                         torch.full_like(logits[:, -1:], 20)), dim=1)
                        for head, logits in outputs.items()}

        for blend in ("weighted", "equal"):
            _, output = predict_probabilities(path, Unequal(), torch.device("cpu"), context_seconds=1,
                                               overlap_blend=blend)
            for head, values in output.items():
                for time, later in ((2.98, 0), (3, 0), (3.5, .25), (4, .5), (4.5, .75), (5, 1)):
                    ratio = (.5 if 3 <= time < 5 else later) if blend == "equal" else later
                    with self.subTest(blend=blend, head=head, time=time):
                        self.assertAlmostEqual(float(values[round(time / .02), 0]), .2 + .6 * ratio, places=6)

    def test_v127_v13_v128_v127_models_keep_independent_grids(self):
        path, _ = self.audio(8.03)
        old = MarkerModel(320)
        first = predict_probabilities(path, old, torch.device("cpu"), context_seconds=.015)[1]
        single = FourGRUNoBypassMarkerModel()
        self.assertEqual(inference_context(single, .014), .02)
        for other in (single, MarkerModel(160)):
            predict_probabilities(path, other, torch.device("cpu"), context_seconds=.014, overlap_blend="weighted")
        second = predict_probabilities(path, old, torch.device("cpu"), context_seconds=.015)[1]
        for head in first:
            np.testing.assert_array_equal(first[head], second[head])
        self.assertEqual(HOP_LENGTH, 320)

    def test_zero_overlap_cancellation_and_decode_once_with_explicit_grid_metadata(self):
        path, _ = self.audio(8.03)
        reference = predict_probabilities(path, FourGRUNoBypassMarkerModel(), torch.device("cpu"), context_seconds=0)[1]
        for blend in ("crop", "weighted", "equal"):
            output = predict_probabilities(path, FourGRUNoBypassMarkerModel(), torch.device("cpu"),
                                           context_seconds=0, overlap_blend=blend)[1]
            for head in output:
                np.testing.assert_array_equal(output[head], reference[head])
            cancel = threading.Event()
            model = FourGRUNoBypassMarkerModel()
            with self.assertRaises(InterruptedError):
                predict_probabilities(path, model, torch.device("cpu"), overlap_blend=blend,
                                      cancel=cancel, progress=lambda *_: cancel.set())
            self.assertEqual(len(model.calls), 1)
            with patch("piano_ml.inference.load_model", return_value=FourGRUNoBypassMarkerModel()), \
                    patch("piano_ml.inference.decode_outputs", return_value={"notes": [], "chords": []}) as decoder:
                result = transcribe_audio(path, "fake.pt", device="cpu", context_seconds=1, overlap_blend=blend)
            decoder.assert_called_once()
            self.assertEqual(decoder.call_args.kwargs["hop_length"], 320)
            self.assertEqual(decoder.call_args.kwargs["release_frames"], 3)
            self.assertEqual(decoder.call_args.args[0]["frame"].shape, (402, 88))
            self.assertEqual((result["sample_rate"], result["hop_length"]), (16000, 320))
            self.assertEqual(result["inference_config"]["hop_length"], 320)
            self.assertEqual(result["inference_config"]["overlap_blend"], blend)
            self.assertEqual(result["model_version"], "14.5")
            self.assertEqual(result["event_decoder"]["onset_peak_distance_frames"], 2)

    def test_saved_v145_checkpoint_load_and_timing_guards(self):
        model = build_model(dict(architecture=V145_ARCHITECTURE, feature_width=16, hidden_size=8, gru_layers=1, head_width=16, offset_refine_width=16, frame_refine_hidden=8))
        path = self.root / "model.pt"
        saved = {"model": model.state_dict(), "model_config": model.config,
                 "sample_rate": 16000, "hop_length": 320, "event_policy": default_event_policy(V145_ARCHITECTURE)}
        torch.save(saved, path)
        loaded = load_model(path, torch.device("cpu"))
        self.assertEqual(loaded.model_version, "14.5")
        self.assertEqual(loaded.config["hop_length"], 320)
        self.assertEqual(loaded.config["short_fft"], 2048)
        self.assertEqual(loaded.config["long_fft"], 8192)
        self.assertNotIn("fft_size", loaded.config)
        self.assertEqual(loaded.config["offset_refine_width"], 16)
        self.assertEqual(loaded.config["frame_refine_hidden"], 8)
        self.assertEqual(loaded.config["coordination_policy"], "detached_cross_task_residual_v1")
        with torch.no_grad():
            output = loaded(torch.zeros(1, 64000))
        self.assertEqual(output["frame"].shape[1], 201)
        for metadata in ({"hop_length": 160}, {"sample_rate": 22050},
                         {"training_config": {"hop_length": 160}}):
            torch.save({**saved, **metadata}, path)
            with self.assertRaisesRegex(ValueError, "(?i)(hop|timing|sample)"):
                load_model(path, torch.device("cpu"))

    def test_normalization_and_velocity_correction_keep_v145_grid_and_events(self):
        path, _ = self.audio(8.03)
        samples = round(8.03 * SAMPLE_RATE)
        stat = path.stat()
        profile = QuietGainProfile(path, stat.st_size, stat.st_mtime_ns, 8.03, samples,
                                   np.full(math.ceil(samples / 160) + 1, 2., np.float32))
        decoded = {"notes": [{"pitch": 60, "start": .1, "end": .8,
                               "confidence": .8, "velocity": 80}],
                   "chords": [{"name": "C", "start": .1, "end": .8}],
                   "pedals": [{"start": .12, "end": .9}]}
        for blend in ("crop", "weighted", "equal"):
            results = []
            for correction in (False, True):
                marker = FourGRUNoBypassMarkerModel()
                with patch("piano_ml.inference.load_model", return_value=marker), \
                        patch("piano_ml.inference.build_quiet_gain_profile", return_value=profile) as prepare, \
                        patch("piano_ml.inference.decode_outputs", side_effect=lambda *a, **k: copy.deepcopy(decoded)) as decoder:
                    result = transcribe_audio(path, "v145.pt", device="cpu", normalize_quiet=True,
                                              compensate_velocity=correction, overlap_blend=blend)
                prepare.assert_called_once()
                decoder.assert_called_once()
                self.assertEqual(len(marker.calls), 3)
                self.assertEqual((result["model_version"], result["hop_length"]), ("14.5", 320))
                self.assertEqual(result["notes"][0]["input_gain_ratio"], 2.)
                self.assertEqual(result["notes"][0]["velocity_uncompensated"], 80)
                self.assertEqual(result["notes"][0]["velocity"], 40 if correction else 80)
                self.assertEqual(result["pedals"], decoded["pedals"])
                results.append(result)
            for result in results:
                result["notes"][0].pop("velocity")
                result["inference_config"]["quiet_normalization"].pop("compensate_velocity")
            self.assertEqual(results[0], results[1])

    def test_window_full_evaluation_and_calibrated_checkpoint_retain_twenty_ms(self):
        model = build_model(dict(architecture=V145_ARCHITECTURE, feature_width=16, hidden_size=8, gru_layers=1, head_width=16, offset_refine_width=16, frame_refine_hidden=8))
        source = self.root / "source.pt"
        policy = default_event_policy(V145_ARCHITECTURE)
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
                             ("14.5", "avgf_loss", "min"))
            self.assertEqual(report["avgf_betas"], [1, 2, 3, 4, 5])
            self.assertEqual(report["event_policy"], policy)
            self.assertTrue(np.isfinite(report["avgf_loss"]))
            if full:
                targets.assert_called_once()
                self.assertEqual(targets.call_args.kwargs["frames_per_second"], 50)
                self.assertEqual(targets.call_args.args[0].shape, (50, 88))
        saved = torch.load(args.calibrate_output, weights_only=True)
        self.assertEqual((saved["format_version"], saved["sample_rate"], saved["hop_length"]), (40, 16000, 320))
        self.assertEqual(load_model(args.calibrate_output, torch.device("cpu")).model_version, "14.5")


if __name__ == "__main__":
    unittest.main()
