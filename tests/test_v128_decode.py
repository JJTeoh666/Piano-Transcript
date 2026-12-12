"""V12.8 keeps decoder durations while doubling the prediction rate."""

import unittest
from unittest.mock import patch

import numpy as np
from scipy.signal import find_peaks

from piano_ml.calibration import Calibration
from piano_ml.decode import (DecodeCache, _accepted_onsets, decode_outputs,
                             decode_pedal_events, decoder_policy)
from piano_ml.event_targets import build_note_event_targets
from piano_ml.midi import Note
from piano_ml.thresholds import Thresholds


PROFILE = "triangular_peaks_v1"
HOP = 160
COLUMN = 39


class V128DecoderTest(unittest.TestCase):
    @staticmethod
    def outputs(frames=101):
        result = {head: np.zeros((frames, 88), np.float32)
                  for head in ("frame", "onset", "offset", "velocity")}
        result["frame"][:, COLUMN] = .9
        result["velocity"][:] = .7
        return result

    def run_decoder(self, output, duration=1., **kwargs):
        return decode_outputs(output, duration, .5, decoder_profile=PROFILE,
                              hop_length=HOP, release_frames=6, include_chords=False,
                              **kwargs)

    def test_ideal_triangles_recover_all_between_frame_phases(self):
        times = np.arange(101, dtype=np.float64) * .01
        for onset_phase in (0., .001, .0025, .005, .0075, .009):
            for offset_phase in (0., .001, .0025, .005, .0075, .009):
                note = Note(60, .2 + onset_phase, .6 + offset_phase, 89)
                output = self.outputs()
                output.update(build_note_event_targets(times, [note], event_target_mode="triangular",
                                                        event_target_half_width=.04))
                with self.subTest(onset=onset_phase, offset=offset_phase):
                    result = self.run_decoder(output)
                    self.assertEqual(len(result["notes"]), 1)
                    actual = result["notes"][0]
                    self.assertLessEqual(abs(actual["start"] - note.start), .0005 + 1e-9)
                    self.assertLessEqual(abs(actual["end"] - note.end), .0005 + 1e-9)
                    self.assertEqual(actual["velocity"], 89)
                    self.assertEqual(result, self.run_decoder(output,
                        _cache=DecodeCache(output, PROFILE, HOP)))

    def test_onset_peak_distance_is_four_frames_but_offsets_have_no_distance(self):
        output = self.outputs()
        for head in ("onset", "offset"):
            output[head][[10, 12, 14], COLUMN] = .9
        cache = DecodeCache(output, PROFILE, HOP)
        self.assertEqual(cache.peaks("onset", .5)[COLUMN].tolist(), [10, 14])
        self.assertEqual(cache.peaks("offset", .5)[COLUMN].tolist(), [10, 12, 14])
        self.assertEqual(DecodeCache(output, PROFILE).peaks("onset", .5)[COLUMN].tolist(),
                         [10, 12, 14])

    def test_frame_support_covers_minus_twenty_through_plus_forty_ms(self):
        for activity, supported in ((7, False), (8, True), (10, True), (14, True), (15, False)):
            output = self.outputs()
            output["frame"][:] = 0
            output["frame"][activity, COLUMN] = 1
            cache = DecodeCache(output, PROFILE, HOP)
            with self.subTest(activity=activity):
                self.assertEqual(cache.start_strength[10, COLUMN] >= .5, supported)
        self.assertEqual((cache.support_before, cache.support_after), (2, 4))

    def test_six_frame_release_persistence_and_cached_agreement(self):
        for silent_frames, expected_end in ((5, 1.), (6, .2)):
            output = self.outputs()
            output["onset"][10, COLUMN] = .9
            output["frame"][20:20 + silent_frames, COLUMN] = 0
            result = self.run_decoder(output)
            self.assertEqual(result["notes"][0]["end"], expected_end)
            self.assertEqual(result, self.run_decoder(output,
                _cache=DecodeCache(output, PROFILE, HOP)))

    def test_duplicate_radius_keeps_sixty_ms_and_deep_valley_repetitions(self):
        for second, expected in ((16, [10]), (17, [10, 17])):
            curve = np.zeros(101)
            curve[10:second + 1] = .8
            curve[10], curve[second] = 1., .9
            self.assertEqual(_accepted_onsets(curve, [10, second], np.ones(101), .5, HOP), expected)
        output = self.outputs()
        output["onset"][[10, 14], COLUMN] = .9
        result = self.run_decoder(output)
        self.assertEqual([(note["start"], note["end"]) for note in result["notes"]],
                         [(.1, .14), (.14, 1.)])

    def test_flat_peak_midpoint_and_recording_boundary_clamps(self):
        output = self.outputs()
        output["onset"][20:22, COLUMN] = .9
        output["offset"][60:62, COLUMN] = .9
        note = self.run_decoder(output)["notes"][0]
        self.assertEqual((note["start"], note["end"]), (.205, .605))
        output["onset"][:] = 0
        output["offset"][:] = 0
        output["onset"][0, COLUMN] = .9
        output["offset"][-1, COLUMN] = .9
        note = self.run_decoder(output, duration=.9736)["notes"][0]
        self.assertEqual((note["start"], note["end"]), (0., .9736))
        self.assertEqual(self.run_decoder(self.outputs(0), duration=0), {"notes": [], "chords": []})
        short = self.outputs(1)
        short["onset"][0, COLUMN] = .9
        self.assertEqual(self.run_decoder(short, duration=.01, min_note_seconds=0)["notes"][0]["end"], .01)

    def test_five_sample_median_preserves_twenty_ms_radius(self):
        for pulse_frames, expected_count in ((2, 0), (3, 1)):
            frame = np.zeros((101, 88), np.float32)
            frame[10:10 + pulse_frames, COLUMN] = .9
            result = decode_outputs({"frame": frame}, 1., .5, min_note_seconds=0,
                                    include_chords=False, hop_length=HOP)
            self.assertEqual(len(result["notes"]), expected_count)

    def test_pedal_guidance_peak_distance_and_ten_frame_release(self):
        zeros = np.zeros((101, 1), np.float32)
        for gap, expected in ((9, [{"start": 0., "end": 1.}]),
                              (10, [{"start": 0., "end": .2}, {"start": .3, "end": 1.}])):
            down = np.ones((101, 1), np.float32)
            down[20:20 + gap] = 0
            self.assertEqual(decode_pedal_events(down, 1., zeros, zeros, HOP), expected)
        down, onset = zeros.copy(), zeros.copy()
        down[14:80] = .9
        onset[10] = .8
        with patch("piano_ml.decode.find_peaks", wraps=find_peaks) as peaks:
            result = decode_pedal_events(down, 1., onset, zeros, HOP)
        self.assertEqual(result, [{"start": .1, "end": .8}])
        self.assertEqual([call.kwargs["distance"] for call in peaks.call_args_list], [4, 4])

    def test_cache_grid_guards_and_legacy_policy_stability(self):
        output = self.outputs()
        with self.assertRaisesRegex(ValueError, "timing grid"):
            self.run_decoder(output, _cache=DecodeCache(output, PROFILE))
        self.assertEqual(decoder_policy(), {"profile": "legacy"})
        old, new = decoder_policy(PROFILE), decoder_policy(PROFILE, HOP)
        self.assertEqual(old["onset_peak_distance_frames"], 2)
        self.assertNotIn("hop_length", old)
        self.assertEqual(new["onset_peak_distance_frames"], 4)
        self.assertEqual(new["hop_length"], HOP)
        self.assertEqual(new["max_shift_frames"], .5)
        for invalid in (0, -1, 160.5, True):
            with self.subTest(hop_length=invalid), self.assertRaises(ValueError):
                decode_outputs(output, 1., .5, hop_length=invalid)

    def test_random_cached_uncached_agreement_all_heads_and_profiles(self):
        rng = np.random.default_rng(128)
        for length in (1, 3, 101, 401):
            output = {head: rng.random((length, 88), dtype=np.float32)
                      for head in ("frame", "onset", "offset", "velocity")}
            output.update({head: rng.random((length, 1), dtype=np.float32)
                           for head in ("pedal", "pedal_onset", "pedal_offset")})
            for profile in ("legacy", PROFILE):
                cache = DecodeCache(output, profile, HOP)
                kwargs = dict(duration=length * .01, threshold=.5, release_frames=6,
                              include_chords=False, hop_length=HOP, decoder_profile=profile)
                self.assertEqual(decode_outputs(output, **kwargs),
                                 decode_outputs(output, _cache=cache, **kwargs))

    def test_calibration_decodes_on_selected_grid(self):
        output = self.outputs()
        output["onset"][20, COLUMN] = .9
        output["offset"][60, COLUMN] = .9
        calibration = Calibration([Thresholds()], release_frames=6,
                                  decoder_profile=PROFILE, hop_length=HOP)
        calibration.add(output, output["frame"] >= .5,
                        [{"pitch": 60, "start": .2, "end": .6}], 1.)
        result = calibration.results()
        self.assertEqual(result["onset_f1"], 1.)
        self.assertEqual(result["note_f1"], 1.)


if __name__ == "__main__":
    unittest.main()
