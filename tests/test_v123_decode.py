"""V12.3 local timing refinement and conservative same-pitch consolidation."""

import unittest

import numpy as np

from piano_ml.decode import DecodeCache, _accepted_onsets, decode, decode_outputs, decoder_policy
from piano_ml.event_targets import build_note_event_targets
from piano_ml.midi import Note


PROFILE = "triangular_peaks_v1"
PITCH = 39


class V123DecoderTest(unittest.TestCase):
    @staticmethod
    def outputs(frames=51):
        result = {head: np.zeros((frames, 88), np.float32)
                  for head in ("frame", "onset", "offset", "velocity")}
        result["frame"][:, PITCH] = .9
        result["velocity"][:] = .7
        return result

    @staticmethod
    def run_decoder(outputs, duration=1., **options):
        return decode_outputs(outputs, duration, .5, decoder_profile=PROFILE,
                              include_chords=False, **options)

    def test_local_triangular_interpolation_of_ideal_off_grid_events(self):
        output = self.outputs()
        output["onset"][9:12, PITCH] = [.4, .8, .6]
        output["offset"][29:32, PITCH] = [.6, .8, .4]
        result = self.run_decoder(output)
        self.assertEqual(len(result["notes"]), 1)
        note = result["notes"][0]
        self.assertEqual((note["start"], note["end"]), (.205, .595))
        self.assertEqual(note["velocity"], 89)
        legacy = decode_outputs(output, 1., .5, include_chords=False)
        self.assertEqual((legacy["notes"][0]["start"], legacy["notes"][0]["end"]), (.2, .6))
        direct = decode(output["frame"], 1., .5, min_note_seconds=.04,
                        onset_probabilities=output["onset"], offset_probabilities=output["offset"],
                        velocity_probabilities=output["velocity"], include_chords=False,
                        decoder_profile=PROFILE)
        self.assertEqual(direct, result)

    def test_generated_triangular_targets_recover_original_midi_times_at_all_subframe_phases(self):
        phases = (0., .001, .005, .009, .010, .015, .019)
        frame_times = np.arange(51, dtype=np.float64) * .02
        for onset_phase in phases:
            for offset_phase in phases:
                reference = Note(PITCH + 21, .2 + onset_phase, .6 + offset_phase, 89)
                output = self.outputs()
                output.update(build_note_event_targets(
                    frame_times, [reference], event_target_mode="triangular",
                    event_target_half_width=.04))
                with self.subTest(onset_phase=onset_phase, offset_phase=offset_phase):
                    result = self.run_decoder(output)
                    self.assertEqual(len(result["notes"]), 1)
                    note = result["notes"][0]
                    self.assertLessEqual(abs(note["start"] - reference.start), .0005 + 1e-9)
                    self.assertLessEqual(abs(note["end"] - reference.end), .0005 + 1e-9)
                    self.assertEqual(note["velocity"], 89)
                    self.assertEqual(result, self.run_decoder(output, _cache=DecodeCache(output, PROFILE)))

    def test_even_and_odd_plateaus_produce_one_event_at_their_midpoint(self):
        output = self.outputs()
        output["onset"][10:12, PITCH] = .8
        output["offset"][30:34, PITCH] = .8
        notes = self.run_decoder(output)["notes"]
        self.assertEqual([(note["start"], note["end"]) for note in notes], [(.21, .63)])
        output["onset"][10:13, PITCH] = .8
        output["offset"][30:35, PITCH] = .8
        notes = self.run_decoder(output)["notes"]
        self.assertEqual([(note["start"], note["end"]) for note in notes], [(.22, .64)])

    def test_shallow_duplicates_keep_the_strongest_and_earlier_equal_peak(self):
        for heights, expected_start in (([.8, .7, .9], .132), ([.9, .8, .9], .109)):
            with self.subTest(heights=heights):
                output = self.outputs()
                output["onset"][5:8, PITCH] = heights
                notes = self.run_decoder(output)["notes"]
                self.assertEqual(len(notes), 1)
                self.assertEqual(notes[0]["start"], expected_start)

    def test_deep_valley_preserves_forty_ms_repeated_strikes(self):
        output = self.outputs()
        output["onset"][[5, 7], PITCH] = .9
        notes = self.run_decoder(output)["notes"]
        self.assertEqual([(note["start"], note["end"]) for note in notes], [(.1, .14), (.14, 1.)])

    def test_consolidation_is_nontransitive_and_has_an_inclusive_sixty_ms_limit(self):
        output = self.outputs()
        output["onset"][5:10, PITCH] = [.95, .8, .9, .8, .85]
        notes = self.run_decoder(output)["notes"]
        self.assertEqual(len(notes), 2)  # Suppressed middle peak cannot suppress the last.
        output["onset"][7, PITCH] = .99
        self.assertEqual(len(self.run_decoder(output)["notes"]), 1)
        for second, count in ((8, 1), (9, 2)):
            with self.subTest(second=second):
                output = self.outputs()
                output["onset"][5:second + 1, PITCH] = .8
                output["onset"][5, PITCH], output["onset"][second, PITCH] = 1., .9
                self.assertEqual(len(self.run_decoder(output)["notes"]), count)

    def test_bounded_neighbor_consolidation_matches_reference_and_scales_to_long_recordings(self):
        def reference(curve, candidates, strength, threshold):
            supported = [int(index) for index in candidates if strength[index] >= threshold]
            accepted = []
            for index in sorted(supported, key=lambda position: (-float(curve[position]), position)):
                for previous in accepted:
                    left, right = sorted((index, previous))
                    if abs(index - previous) <= 3 and np.min(curve[left:right + 1]) >= .75 * min(
                            float(curve[index]), float(curve[previous])):
                        break
                else:
                    accepted.append(index)
            return sorted(accepted)

        rng = np.random.default_rng(1234)
        for trial in range(8):
            curve = rng.choice([.4, .55, .7, .9], 401).astype(np.float32)
            strength = rng.random(401)
            candidates = np.arange(1, 400, 2)
            rng.shuffle(candidates)
            with self.subTest(trial=trial):
                self.assertEqual(_accepted_onsets(curve, candidates, strength, .5),
                                 reference(curve, candidates, strength, .5))
        # Widely spaced candidates exercise full-recording scale without a
        # wall-clock assertion or a quadratic reference calculation.
        candidates = np.arange(1, 80001, 4)
        curve = np.zeros(80002, np.float32)
        curve[candidates] = .9
        self.assertEqual(_accepted_onsets(curve, candidates, np.ones_like(curve), .5), candidates.tolist())

    def test_frame_rejected_peaks_neither_suppress_nor_truncate_accepted_onsets(self):
        output = self.outputs()
        output["frame"][6:10, PITCH] = 0
        output["onset"][5:8, PITCH] = [.8, .7, .9]
        notes = self.run_decoder(output, release_frames=8)["notes"]
        self.assertEqual(len(notes), 1)
        self.assertEqual((notes[0]["start"], notes[0]["end"]), (.109, 1.))
        legacy = decode_outputs(output, 1., .5, include_chords=False, release_frames=8)
        self.assertEqual(legacy["notes"][0]["end"], .14)

    def test_each_pitch_is_independent_and_ends_cap_at_refined_next_onsets(self):
        output = self.outputs()
        output["onset"][5, PITCH] = .9
        output["onset"][14:17, PITCH] = [.4, .8, .6]
        output["frame"][:, PITCH + 1] = .9
        output["onset"][[5, 7], PITCH + 1] = .9
        notes = self.run_decoder(output)["notes"]
        first_pitch = [note for note in notes if note["pitch"] == PITCH + 21]
        other_pitch = [note for note in notes if note["pitch"] == PITCH + 22]
        self.assertEqual([(note["start"], note["end"]) for note in first_pitch], [(.1, .305), (.305, 1.)])
        self.assertEqual([(note["start"], note["end"]) for note in other_pitch], [(.1, .14), (.14, 1.)])

    def test_borders_duration_clamping_minimum_duration_and_frame_fallback(self):
        output = self.outputs()
        output["onset"][0, PITCH] = .8
        output["offset"][-1, PITCH] = .8
        notes = self.run_decoder(output, duration=.973)["notes"]
        self.assertEqual([(note["start"], note["end"]) for note in notes], [(0., .973)])
        self.assertEqual(self.run_decoder(output, duration=.9736)["notes"][0]["end"], .9736)
        output["onset"][:] = 0
        output["onset"][-1, PITCH] = .8
        self.assertEqual(self.run_decoder(output, duration=.973)["notes"], [])
        output["onset"][:] = 0
        output["onset"][2, PITCH] = .8
        output["offset"][:] = 0
        output["frame"][10:, PITCH] = 0
        self.assertEqual(self.run_decoder(output)["notes"][0]["end"], .2)
        self.assertEqual(self.run_decoder(output, min_note_seconds=.3)["notes"], [])
        output["onset"][:] = 0
        self.assertEqual(self.run_decoder(output)["notes"], [])
        output = self.outputs(1)
        output["onset"][0, PITCH] = .8
        self.assertEqual(self.run_decoder(output, duration=.02, min_note_seconds=0)["notes"][0]["end"], .02)
        self.assertEqual(self.run_decoder(output, duration=0)["notes"], [])
        self.assertEqual(self.run_decoder(self.outputs(0), duration=0), {"notes": [], "chords": []})

    def test_cached_and_uncached_match_with_short_recordings_pedals_and_pitch_thresholds(self):
        rng = np.random.default_rng(123)
        scalar_options = [dict(threshold=value, onset_threshold=value, offset_threshold=value)
                          for value in (.35, .5, .8)]
        scalar_options.append({key: tuple(rng.choice([.35, .5, .8], 88))
                               for key in ("threshold", "onset_threshold", "offset_threshold")})
        for length, releases in ((1, 3), (3, 5), (51, 2), (51, 3), (201, 3)):
            output = {head: rng.choice([0, .2, .35, .5, .65, .9, 1], (length, 88)).astype(np.float32)
                      for head in ("frame", "onset", "offset", "velocity")}
            for head in ("pedal", "pedal_onset", "pedal_offset"):
                output[head] = rng.random((length, 1), dtype=np.float32)
            cache = DecodeCache(output, PROFILE)
            for thresholds in scalar_options:
                for details in (False, True):
                    options = dict(duration=length * .02, release_frames=releases, include_details=details,
                                   include_chords=False, decoder_profile=PROFILE, **thresholds)
                    self.assertEqual(decode_outputs(output, **options), decode_outputs(output, _cache=cache, **options))
            output.pop("offset")
            cache = DecodeCache(output, PROFILE)
            options = dict(duration=length * .02, threshold=.5, decoder_profile=PROFILE, release_frames=releases)
            self.assertEqual(decode_outputs(output, **options), decode_outputs(output, _cache=cache, **options))

    def test_legacy_default_pedal_outputs_and_frame_only_behavior_are_unchanged(self):
        output = self.outputs()
        output["onset"][10, PITCH] = .9
        output["offset"][30, PITCH] = .9
        for head in ("pedal", "pedal_onset", "pedal_offset"):
            output[head] = np.zeros((51, 1), np.float32)
        output["pedal"][5:45] = .9
        output["pedal_onset"][5] = .8
        output["pedal_offset"][40] = .8
        legacy = decode_outputs(output, 1., .5)
        self.assertEqual(legacy, decode_outputs(output, 1., .5, decoder_profile="legacy"))
        self.assertEqual(legacy, decode_outputs(output, 1., .5, _cache=DecodeCache(output)))
        self.assertEqual(legacy["pedals"], self.run_decoder(output)["pedals"])
        frames = {"frame": output["frame"]}
        self.assertEqual(decode_outputs(frames, 1., .5),
                         decode_outputs(frames, 1., .5, decoder_profile=PROFILE))

    def test_fixed_policy_validation_and_cache_profile_mismatch(self):
        self.assertEqual(decoder_policy(), {"profile": "legacy"})
        policy = decoder_policy(PROFILE)
        self.assertEqual(policy["onset_peak_distance_frames"], 2)
        self.assertEqual(policy["onset_consolidation_valley_ratio"], .75)
        policy["onset_consolidation_valley_ratio"] = 0
        self.assertEqual(decoder_policy(PROFILE)["onset_consolidation_valley_ratio"], .75)
        output = self.outputs()
        for action in (lambda: decoder_policy("unknown"), lambda: DecodeCache(output, "unknown"),
                       lambda: decode_outputs(output, 1., .5, decoder_profile="unknown"),
                       lambda: self.run_decoder(output, _cache=DecodeCache(output))):
            with self.assertRaisesRegex(ValueError, "[Pp]rofile"):
                action()
        for duration in (-1., float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "duration"):
                self.run_decoder(output, duration=duration)


if __name__ == "__main__":
    unittest.main()
