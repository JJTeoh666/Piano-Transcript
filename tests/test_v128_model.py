"""V12.8's unchanged graph, isolated timebase and 100 FPS target grid."""

import io
import unittest
from unittest.mock import patch

import numpy as np
import torch

from piano_ml import model as models
from piano_ml.avgf import event_targets
from piano_ml.data import MaestroWindows
from piano_ml.midi import Note, Pedal
from piano_ml.model import (DirectCNNHead10msSustainPianoNet, DirectCNNHeadSustainPianoNet,
                            V128_ARCHITECTURE, build_model, model_config)
from piano_ml.timing import (duration_frames, model_hop_length,
                             validate_checkpoint_timing, validate_hop_length)
from tests import test_v127_model as v127


class V128ModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    @staticmethod
    def small(**options):
        config = dict(feature_width=16, hidden_size=8, gru_layers=1,
                      dropout=0, rnn_backend="native")
        config.update(options)
        return DirectCNNHead10msSustainPianoNet(**config)

    assert_gradients = v127.V127ModelTest.assert_gradients
    test_heads_read_normalized_gru_and_raw_right_cnn_directly = (
        v127.V127ModelTest.test_heads_read_normalized_gru_and_raw_right_cnn_directly)
    test_each_head_has_independent_gradients_and_correct_shared_paths = (
        v127.V127ModelTest.test_each_head_has_independent_gradients_and_correct_shared_paths)
    test_frame_velocity_ignore_right_context_and_events_use_it = (
        v127.V127ModelTest.test_frame_velocity_ignore_right_context_and_events_use_it)
    test_linear_encoders_process_frames_independently = (
        v127.V127ModelTest.test_linear_encoders_process_frames_independently)

    def test_default_budget_four_seconds_gradients_and_optimizer(self):
        torch.manual_seed(128)
        model = DirectCNNHead10msSustainPianoNet(rnn_backend="native")
        self.assertEqual(model.architecture, V128_ARCHITECTURE)
        self.assertEqual(model.model_version, "12.8")
        self.assertEqual(models.checkpoint_format_version(V128_ARCHITECTURE), 23)
        self.assertEqual(models.default_selection_metric(V128_ARCHITECTURE), "avgf_loss")
        self.assertEqual(model.threshold_module.betas, (1, 2, 3, 4, 5))
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 20058318)
        self.assertEqual(model.config["release_frames"], 6)
        self.assertEqual(model_hop_length(model), 160)
        for absent in ("event_fan", "event_skip", "frame_cnn", "onset_cnn", "offset_cnn", "pedal_cnn"):
            self.assertFalse(hasattr(model, absent))
        with torch.device("meta"):
            old = DirectCNNHeadSustainPianoNet()
        self.assertEqual({key: tuple(value.shape) for key, value in old.state_dict().items()},
                         {key: tuple(value.shape) for key, value in model.state_dict().items()})
        outputs = model(torch.randn(1, 64000) * .1)
        self.assertEqual(set(outputs), {"frame", "onset", "offset", "velocity", "pedal", "pedal_onset", "pedal_offset"})
        for name, value in outputs.items():
            self.assertEqual(value.shape, (1, 401, 1 if name.startswith("pedal") else 88))
        v127.V127ModelTest.objective(model, outputs).backward()
        for name, parameter in model.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
                self.assertGreater(float(parameter.grad.abs().sum()), 0)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0003)
        before = model.onset_head.weight.detach().clone()
        optimizer.step()
        self.assertFalse(torch.equal(before, model.onset_head.weight))

    def test_spectrum_context_amplitude_odd_and_short_alignment(self):
        model = self.small().eval()
        time = torch.arange(32000) / 16000
        wave = (.2 * torch.sin(2 * torch.pi * 437.5 * time))[None]
        short, long = model.short_spectrum(wave), model.long_spectrum(wave)
        self.assertEqual(short.shape, (1, 1025, 201))
        self.assertEqual(long.shape, (1, 4097, 201))
        self.assertAlmostEqual(float(short[0, 56, 100]), .1, places=5)
        self.assertAlmostEqual(float(long[0, 224, 100]), .1, places=5)
        torch.testing.assert_close(model.short_spectrum(wave * 3), short * 3, atol=1e-6, rtol=1e-3)
        torch.testing.assert_close(model.long_spectrum(wave * 3), long * 3, atol=1e-6, rtol=1e-3)
        self.assertEqual(model.short_stft.n_fft / 16000, .128)
        self.assertEqual(model.long_stft.n_fft / 16000, .512)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            self.assertEqual(model.short_spectrum(wave).dtype, torch.float32)
            self.assertEqual(model.long_spectrum(wave).dtype, torch.float32)
        for samples in (1, 159, 160, 161, 319, 320, 321, 16001):
            with torch.no_grad():
                outputs = model(torch.randn(1, samples) * .1)
            for head, value in outputs.items():
                self.assertEqual(value.shape, (1, samples // 160 + 1, 1 if head.startswith("pedal") else 88))
                self.assertTrue(torch.isfinite(value).all())

    def test_grid_isolation_legacy_to_new_to_legacy_and_roundtrip(self):
        old = DirectCNNHeadSustainPianoNet(feature_width=16, hidden_size=8,
                                         gru_layers=1, dropout=0).eval()
        wave = torch.randn(1, 3201) * .1
        with torch.no_grad():
            before = old(wave)
            new = self.small().eval()
            new(wave)
            buffer = io.BytesIO()
            torch.save({"model_config": model_config(new), "model": new.state_dict(),
                        "sample_rate": 16000, "hop_length": 160}, buffer)
            buffer.seek(0)
            saved = torch.load(buffer, weights_only=True)
            restored = build_model(saved["model_config"]).eval()
            restored.load_state_dict(saved["model"], strict=True)
            validate_checkpoint_timing(saved, restored)
            expected, actual, after = new(wave), restored(wave), old(wave)
        self.assertEqual(model_hop_length(old), 320)
        self.assertNotIn("hop_length", old.config)
        self.assertEqual(old.config["release_frames"], 3)
        self.assertEqual(models.HOP_LENGTH, 320)
        self.assertEqual(old.short_stft.hop_length, 320)
        self.assertEqual(new.short_stft.hop_length, 160)
        for name in before:
            torch.testing.assert_close(before[name], after[name], atol=0, rtol=0)
            torch.testing.assert_close(expected[name], actual[name], atol=0, rtol=0)
            self.assertEqual(before[name].shape[1], 11)
            self.assertEqual(actual[name].shape[1], 21)

    def test_fixed_hop_and_checkpoint_guards(self):
        model = self.small()
        validate_checkpoint_timing({}, model)
        validate_checkpoint_timing({"hop_length": 160}, model)
        for saved in ({"hop_length": 320}, {"hop_length": 0}, {"sample_rate": 44100},
                      {"model_config": {"hop_length": 320}}, {"model_config": {"sample_rate": 44100}},
                      {"training_config": {"hop_length": 320}},
                      {"training_config": {"sample_rate": 22050}}):
            with self.subTest(saved=saved), self.assertRaises(ValueError):
                validate_checkpoint_timing(saved, model)
        for invalid in (0, -1, True, 160., "160", None):
            with self.subTest(hop=invalid), self.assertRaises(ValueError):
                validate_hop_length(invalid)
        for invalid in (320, 80):
            with self.assertRaisesRegex(ValueError, "fixed 160"):
                self.small(hop_length=invalid)
        for option in ("event_width", "event_fan_layers", "fan_window"):
            with self.assertRaises(TypeError):
                self.small(**{option: 16})
        for milliseconds, frames in ((20, 2), (40, 4), (60, 6), (100, 10)):
            self.assertEqual(duration_frames(milliseconds, 160), frames)
            self.assertEqual(duration_frames(milliseconds, 320), frames // 2)


class V128DataTest(unittest.TestCase):
    def dataset(self, notes, pedals=(), *, seconds=4, duration=4, windows=1, hop=160, **options):
        row = {"audio_filename": "audio.wav", "midi_filename": "audio.midi", "duration": str(duration)}
        with patch("piano_ml.data.load_records", return_value=[row]):
            data = MaestroWindows(".", "validation", seconds=seconds, windows_per_file=windows,
                                  multi_target=True, pedal_events=True, note_duration="sustain_extended",
                                  hop_length=hop, **options)
        data._performances["audio.midi"] = list(notes), list(pedals)
        return data

    @patch("piano_ml.data.read_wav_window", return_value=np.zeros(64000, np.float32))
    def test_401_targets_align_sustain_triangles_pedals_and_full_recording(self, audio):
        notes, pedals = [Note(60, .105, .3, 90)], [Pedal(.2, .805)]
        data = self.dataset(notes, pedals, event_target_mode="triangular")
        _, target = data[0]
        for name, values in target.items():
            if name != "reference_notes":
                self.assertEqual(values.shape, (401, 1 if name.startswith("pedal") else 88))
        self.assertEqual(target["reference_notes"][0]["end"], .805)
        np.testing.assert_allclose(target["onset"][7:15, 39], [.125, .375, .625, .875, .875, .625, .375, .125])
        self.assertTrue(np.isin(target["pedal"], [0, 1]).all())
        np.testing.assert_array_equal(np.flatnonzero(target["pedal_onset"][:, 0]), [20, 21, 22, 23])
        np.testing.assert_array_equal(np.flatnonzero(target["pedal_offset"][:, 0]), [80, 81, 82, 83])
        full = event_targets(target["frame"], target["reference_notes"], 4.,
                             frames_per_second=100, event_target_mode="triangular")
        for head in ("frame", "onset", "offset"):
            np.testing.assert_allclose(target[head], full[head], atol=1e-6)

    @patch("piano_ml.data.read_wav_window", return_value=np.zeros(16000, np.float32))
    def test_boundary_tails_complete_performance_and_legacy_pedal_grid(self, audio):
        notes = [Note(60, .495, .8), Note(61, 1.505, 1.7), Note(62, .1, .495)]
        data = self.dataset(notes, seconds=1, duration=3, windows=2, event_target_mode="triangular")
        _, target = data[0]  # .5--1.5 seconds
        self.assertEqual(target["frame"].shape[0], 101)
        self.assertAlmostEqual(float(target["onset"][0, 39]), .875)
        self.assertAlmostEqual(float(target["offset"][0, 41]), .875)
        self.assertAlmostEqual(float(target["onset"][-1, 40]), .875)
        refs = [{"pitch": note.pitch, "start": note.start, "end": note.end} for note in notes]
        full = event_targets(np.zeros((301, 88)), refs, 3., frames_per_second=100, event_target_mode="triangular")
        for head in ("onset", "offset"):
            np.testing.assert_allclose(target[head], full[head][50:151], atol=1e-6)
        legacy = self.dataset([Note(60, .1, .6)], [Pedal(.2, .8)], seconds=1, duration=1, hop=320)
        _, old = legacy[0]
        self.assertEqual(old["frame"].shape[0], 51)
        np.testing.assert_array_equal(np.flatnonzero(old["pedal_onset"][:, 0]), [10, 11])
        np.testing.assert_array_equal(np.flatnonzero(old["onset"][:, 39]), [5, 6])


if __name__ == "__main__":
    unittest.main()
