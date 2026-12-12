"""Optional note-release hysteresis, timing and legacy decoder compatibility."""

import json
import unittest

import numpy as np

from piano_ml.calibration import Calibration
from piano_ml.decode import DecodeCache, decode_outputs
from piano_ml.decoder_settings import normalize_release_settings
from piano_ml.thresholds import Thresholds


COLUMN = 39
PROFILE = "triangular_peaks_v1"


class ReleaseHysteresisTest(unittest.TestCase):
    @staticmethod
    def outputs(frames=101):
        result = {key: np.zeros((frames, 88), np.float32)
                  for key in ("frame", "onset", "offset", "velocity")}
        result["frame"][:, COLUMN] = .9
        result["onset"][5, COLUMN] = .9
        result["velocity"][:] = .7
        return result

    @staticmethod
    def decode(output, **options):
        options = {"decoder_profile": PROFILE, "release_frames": 3,
                   "include_chords": False, **options}
        return decode_outputs(output, options.pop("duration", 2.), .5, **options)

    def test_missing_and_none_overrides_retain_exact_legacy_results(self):
        output = self.outputs()
        output["frame"][30:32, COLUMN] = .1
        output["offset"][70, COLUMN] = .9
        for profile in ("legacy", PROFILE):
            for frame_only in (False, True):
                values = {"frame": output["frame"]} if frame_only else output
                original = self.decode(values, decoder_profile=profile)
                explicit = self.decode(values, decoder_profile=profile,
                                       release_threshold=None, release_ms=None, include_termination=False)
                self.assertEqual(original, explicit)
                self.assertTrue(all("end_reason" not in note for note in original["notes"]))
                if not frame_only:
                    cached = self.decode(values, decoder_profile=profile,
                                         _cache=DecodeCache(values, profile))
                    self.assertEqual(original, cached)

    def test_lower_release_threshold_preserves_quiet_sustain_without_changing_start(self):
        output = self.outputs()
        output["frame"][50:75, COLUMN] = .4
        output["frame"][75:, COLUMN] = .1
        output["offset"][75, COLUMN] = .9
        original = self.decode(output)["notes"][0]
        held = self.decode(output, release_threshold=.3, include_termination=True)["notes"][0]
        self.assertEqual((original["start"], original["end"]), (.1, 1.))
        self.assertEqual((held["start"], held["end"]), (.1, 1.5))
        self.assertEqual(held["velocity"], original["velocity"])
        self.assertEqual(held["end_reason"], "offset_peak")
        self.assertEqual(held["end_frame"], 75)
        self.assertAlmostEqual(held["end_strength"], .9, places=6)

    def test_persistence_bridges_short_gaps_and_backdates_a_real_release(self):
        output = self.outputs()
        output["frame"][30:34, COLUMN] = .1
        output["frame"][70:, COLUMN] = .1
        self.assertEqual(self.decode(output)["notes"][0]["end"], .6)
        held = self.decode(output, release_ms=100, include_termination=True)["notes"][0]
        self.assertEqual(held["end"], 1.4)
        self.assertEqual((held["end_reason"], held["end_frame"]), ("frame_gap", 70))

    def test_offset_peak_wins_before_gap_and_on_confirmation_ties(self):
        output = self.outputs()
        output["frame"][50:, COLUMN] = .1
        output["offset"][52, COLUMN] = .9
        note = self.decode(output, include_termination=True)["notes"][0]
        self.assertEqual((note["end"], note["end_reason"]), (1.04, "offset_peak"))
        output["offset"][:] = 0
        output["offset"][45, COLUMN] = .9
        note = self.decode(output, release_threshold=.2, release_ms=160,
                           include_termination=True)["notes"][0]
        self.assertEqual((note["end"], note["end_reason"]), (.9, "offset_peak"))

    def test_repeated_strike_cap_and_recording_boundary_remain_authoritative(self):
        output = self.outputs()
        output["onset"][7, COLUMN] = .9
        notes = self.decode(output, release_threshold=.2, release_ms=160,
                            include_termination=True)["notes"]
        self.assertEqual([(note["start"], note["end"], note["end_reason"]) for note in notes],
                         [(.1, .14, "repeated_strike"), (.14, 2., "recording_end")])
        silent = {key: np.zeros_like(value) for key, value in output.items()}
        self.assertEqual(self.decode(silent, release_threshold=.2, release_ms=160)["notes"], [])

    def test_ten_and_twenty_ms_grids_use_same_physical_persistence(self):
        for hop in (160, 320):
            step = hop / 16000
            frames = round(2 / step) + 1
            output = self.outputs(frames)
            output["onset"][:] = 0
            output["onset"][round(.1 / step), COLUMN] = .9
            output["frame"][round(.6 / step):round(.68 / step), COLUMN] = .1
            output["frame"][round(1.4 / step):, COLUMN] = .1
            held = self.decode(output, release_ms=100, hop_length=hop,
                               include_termination=True)["notes"][0]
            self.assertEqual((held["start"], held["end"], held["end_reason"]), (.1, 1.4, "frame_gap"))

    def test_cache_and_uncached_agree_across_profiles_and_release_choices(self):
        output = self.outputs()
        output["frame"][25:29, COLUMN] = .4
        output["frame"][65:, COLUMN] = .1
        output["offset"][80, COLUMN] = .9
        for profile in ("legacy", PROFILE):
            cache = DecodeCache(output, profile)
            for threshold in (None, .5, .4, .2):
                for milliseconds in (None, 20, 60, 100, 160):
                    options = dict(decoder_profile=profile, release_threshold=threshold,
                                   release_ms=milliseconds, include_termination=True)
                    self.assertEqual(self.decode(output, **options),
                                     self.decode(output, _cache=cache, **options))
            self.assertGreater(len(cache._gaps), 4)

    def test_frame_only_checkpoints_can_opt_into_release_hysteresis(self):
        output = self.outputs()
        output["frame"][:5] = 0
        output["frame"][50:75, COLUMN] = .4
        output["frame"][75:, COLUMN] = .1
        frame_only = {"frame": output["frame"]}
        original = self.decode(frame_only)["notes"][0]
        held = self.decode(frame_only, release_threshold=.3, release_ms=100,
                           include_termination=True)["notes"][0]
        self.assertEqual(original["end"], 1.)
        self.assertEqual((held["start"], held["end"], held["end_reason"]), (.1, 1.5, "frame_gap"))

    def test_calibration_release_settings_change_notes_but_not_frame_counts(self):
        output = self.outputs()
        output["frame"][50:75, COLUMN] = .4
        output["frame"][75:, COLUMN] = .1
        output["offset"][75, COLUMN] = .9
        reference = [{"pitch": 60, "start": .1, "end": 1.5}]
        truth = np.zeros_like(output["frame"], dtype=bool)
        truth[5:75, COLUMN] = 1
        original = Calibration([Thresholds()], release_frames=3, decoder_profile=PROFILE)
        held = Calibration([Thresholds()], release_frames=3, decoder_profile=PROFILE,
                           release_threshold=.3, release_ms=100, include_termination=True)
        for calibration in (original, held):
            calibration.add(output, truth, reference, 2.)
        self.assertEqual(original.counts[Thresholds()]["frame"].tolist(),
                         held.counts[Thresholds()]["frame"].tolist())
        self.assertEqual(original.results("note_f1")["note_f1"], 0)
        self.assertEqual(held.results("note_f1")["note_f1"], 1)

    def test_settings_validation_json_roundtrip_and_invalid_hysteresis(self):
        self.assertEqual(normalize_release_settings(), {})
        self.assertEqual(normalize_release_settings({"release_ms": None}), {})
        settings = {"release_threshold": .3, "release_ms": 100}
        self.assertEqual(normalize_release_settings(json.loads(json.dumps(settings))), settings)
        for invalid in ({"unknown": 1}, {"release_threshold": .05}, {"release_threshold": .95},
                        {"release_ms": 0}, {"release_ms": -1}, {"release_ms": float("inf")},
                        {"release_threshold": float("nan")}, {"release_threshold": True},
                        {"release_ms": "100"}, [1, 2]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                normalize_release_settings(invalid)
        with self.assertRaisesRegex(ValueError, "must not exceed"):
            self.decode(self.outputs(), release_threshold=.6)
        with self.assertRaises(ValueError):
            self.decode(self.outputs(), include_termination="yes")


if __name__ == "__main__":
    unittest.main()
