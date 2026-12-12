"""Recording-wide gain behavior, bounded preprocessing and velocity arithmetic."""

import tempfile
import threading
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

from piano_ml.data import read_wav_window
from piano_ml.normalization import (CONTROL_HOP, MAX_GAIN_DB, QuietGainProfile,
                                     build_quiet_gain_profile, compensate_note_velocities)


class QuietNormalizationTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def wav(self, samples, rate=16000, name="input.wav"):
        path = self.root / name
        samples = np.asarray(samples)
        channels = samples.shape[1] if samples.ndim == 2 else 1
        with wave.open(str(path), "wb") as output:
            output.setnchannels(channels)
            output.setsampwidth(2)
            output.setframerate(rate)
            output.writeframes(np.rint(np.clip(samples, -1, 32767 / 32768) * 32768).astype("<i2").tobytes())
        return path

    def constant_profile(self, path, gain=2.):
        with wave.open(str(path), "rb") as audio:
            duration = audio.getnframes() / audio.getframerate()
            count = (audio.getnframes() * 16000 + audio.getframerate() - 1) // audio.getframerate()
        stat = path.stat()
        return QuietGainProfile(path, stat.st_size, stat.st_mtime_ns, duration, count,
                                 np.full(int(np.ceil(count / CONTROL_HOP)) + 1, gain))

    def test_known_rms_gain_target_and_maximum(self):
        for level, expected in ((.02, 10 ** (-24 / 20) / .02), (.005, 10 ** (12 / 20)), (.2, 1.)):
            path = self.wav(np.full(32000, level))
            profile = build_quiet_gain_profile(path)
            # Account for the actual 16-bit PCM value used for statistics.
            actual = float(read_wav_window(path)[0])
            wanted = np.clip(10 ** (-24 / 20) / actual, 1, 10 ** (12 / 20))
            self.assertAlmostEqual(profile.gain_at(1), wanted, places=5)
            self.assertAlmostEqual(profile.gain_at(1), expected, delta=.005)
            self.assertLessEqual(float(profile.gains.max()), 10 ** (MAX_GAIN_DB / 20) + 1e-6)
            self.assertEqual(profile.gain_at(-.1), 1)
            self.assertEqual(profile.gain_at(2.1), 1)

    def test_silence_noise_floor_soft_gate_and_short_files(self):
        for count in (1, 159, 160, 161, 15999):
            for level in (0., .0002):
                profile = build_quiet_gain_profile(self.wav(np.full(count, level)))
                np.testing.assert_array_equal(profile.gains, 1)
        below = build_quiet_gain_profile(self.wav(np.full(16000, 10 ** (-61 / 20))))
        between = build_quiet_gain_profile(self.wav(np.full(16000, 10 ** (-55 / 20))))
        above = build_quiet_gain_profile(self.wav(np.full(16000, 10 ** (-49 / 20))))
        self.assertEqual(below.gain_at(.5), 1)
        self.assertGreater(between.gain_at(.5), 1)
        self.assertLess(between.gain_at(.5), above.gain_at(.5))

    def test_loud_sections_unchanged_and_smooth_transition(self):
        path = self.wav(np.concatenate((np.full(16000, .2), np.full(32000, .01), np.full(16000, .2))))
        samples = read_wav_window(path)
        profile = build_quiet_gain_profile(path)
        normalized = profile.apply(samples, 0)
        np.testing.assert_array_equal(normalized[:16000], samples[:16000])
        np.testing.assert_array_equal(normalized[-16000:], samples[-16000:])
        self.assertGreater(profile.gain_at(2), 3.9)
        gains = profile._at_samples(np.arange(len(samples)))
        self.assertLess(float(np.max(np.abs(np.diff(gains)))), .01)

    def test_peak_protection_never_introduces_clipping(self):
        for peak in (.8, .99):
            samples = np.full(48000, .01)
            samples[24000] = peak
            path = self.wav(samples)
            original = read_wav_window(path)
            profile = build_quiet_gain_profile(path)
            boosted = profile.apply(original, 0)
            self.assertLessEqual(float(np.max(np.abs(boosted))), max(.98, float(np.max(np.abs(original)))) + 1e-6)
            self.assertAlmostEqual(float(boosted[24000]), .98 if peak < .98 else float(original[24000]), places=5)

    def test_streamed_profile_and_sample_slices_agree(self):
        time = np.arange(16000 * 8) / 16000
        samples = np.sin(2 * np.pi * 220 * time) * (.02 + .015 * np.sin(2 * np.pi * time / 3))
        path = self.wav(samples)
        with patch("piano_ml.normalization.read_wav_window", wraps=read_wav_window) as read:
            streamed = build_quiet_gain_profile(path, block_seconds=.3)
        self.assertTrue(all(call.args[2] < 1.02 for call in read.call_args_list))
        complete = build_quiet_gain_profile(path, block_seconds=30)
        np.testing.assert_allclose(streamed.gains, complete.gains, rtol=1e-6, atol=1e-6)
        original = read_wav_window(path)
        whole = streamed.apply(original, 0)
        for start in (0, .5, 1.1, 3.5, 7.9):
            first = round(start * 16000)
            length = min(8000, len(original) - first)
            np.testing.assert_array_equal(streamed.apply(original[first:first + length], start), whole[first:first + length])
        np.testing.assert_array_equal(streamed.apply(np.zeros(16000, dtype=np.float32), 8), 0)

    def test_resampled_stereo_profile_is_block_independent(self):
        for rate in (22050, 44100, 48000):
            time = np.arange(rate * 2) / rate
            mono = .07 * np.sin(2 * np.pi * 330 * time)
            path = self.wav(np.column_stack((mono, mono * .5)), rate)
            short = build_quiet_gain_profile(path, block_seconds=.17)
            long = build_quiet_gain_profile(path)
            np.testing.assert_allclose(short.gains, long.gains, atol=1e-5, rtol=1e-5)

    def test_stream_blocks_do_not_shift_source_samples_due_to_float_rounding(self):
        # Enough duration to exercise the default 30-second boundary as well.
        samples = np.random.default_rng(4).normal(size=37 * 16000) * .04
        path = self.wav(samples)
        short = build_quiet_gain_profile(path, block_seconds=.17)
        default = build_quiet_gain_profile(path)
        self.assertTrue(np.all((default.gains > 1) & (default.gains < 3)))
        np.testing.assert_allclose(short.gains, default.gains, atol=1e-6, rtol=0)

    def test_cancellation_empty_audio_and_profile_identity(self):
        path = self.wav(np.full(32000, .01))
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(InterruptedError):
            build_quiet_gain_profile(path, cancel)
        cancel.clear()
        def read_and_cancel(*args):
            value = read_wav_window(*args)
            cancel.set()
            return value
        with patch("piano_ml.normalization.read_wav_window", side_effect=read_and_cancel) as read:
            with self.assertRaises(InterruptedError):
                build_quiet_gain_profile(path, cancel)
            self.assertEqual(read.call_count, 1)
        with self.assertRaisesRegex(ValueError, "empty"):
            build_quiet_gain_profile(self.wav([]))
        path = self.wav(np.full(32000, .01))
        profile = build_quiet_gain_profile(path)
        other = self.wav(np.full(32000, .01), name="other.wav")
        with self.assertRaisesRegex(ValueError, "does not match"):
            profile.check_source(other, 2)
        with path.open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaises(ValueError):
            profile.check_source(path, 2)

    def test_velocity_correction_preserves_raw_value_and_is_idempotent(self):
        profile = self.constant_profile(self.wav(np.full(32000, .01)), 2)
        notes = [{"start": .5, "end": 1., "pitch": 60, "velocity": 80, "confidence": .9},
                 {"start": 0., "end": 1., "pitch": 61, "velocity": 1},
                 {"start": 0., "end": 1., "pitch": 62}]
        legacy = dict(notes[-1])
        compensate_note_velocities(notes, profile)
        self.assertEqual(notes[0]["velocity"], 40)
        self.assertEqual(notes[0]["velocity_uncompensated"], 80)
        self.assertEqual(notes[0]["input_gain_ratio"], 2)
        self.assertEqual(notes[1]["velocity"], 1)
        self.assertEqual(notes[-1], legacy)
        compensate_note_velocities(notes, profile)
        self.assertEqual(notes[0]["velocity"], 40)
        compensate_note_velocities(notes, profile, False)
        self.assertEqual(notes[0]["velocity"], 80)
        self.assertEqual((notes[0]["start"], notes[0]["end"], notes[0]["confidence"]), (.5, 1., .9))
        unity = self.constant_profile(profile.source, 1)
        compensate_note_velocities(notes, unity)
        self.assertEqual(notes[0]["velocity"], 80)


if __name__ == "__main__":
    unittest.main()
