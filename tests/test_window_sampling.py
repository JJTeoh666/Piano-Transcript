"""Controlled clip coverage, independent augmentation streams and exact resume."""

import io
import json
import math
import random
import unittest
import wave
from collections import Counter
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler

from piano_ml.data import MaestroWindows, augment_audio, collate_windows
from piano_ml.sampling import SAMPLING_POLICY_VERSION, resolve_sampling_policy
from piano_ml.training import train
from tests import test_v141_pipeline as fixture


POLICY = {"algorithm": "clip_gain_db_v1", "gain_db": [-12., 6.], "peak_ceiling": .98}


def old_augment(audio, policy=None, return_metadata=False):
    """Frozen pre-experiment behavior, including global RNG draw ordering."""
    output = audio.copy()
    if random.random() < .4:
        delay = random.randint(240, 960)
        for multiple, decay in ((1, .10), (2, .05)):
            shift = delay * multiple
            if shift < len(output):
                output[shift:] += decay * audio[:-shift]
    rms = float(np.sqrt(np.mean(output ** 2)))
    if rms > 1e-6 and random.random() < .5:
        noise = np.random.normal(0, rms * 10 ** (-random.uniform(25, 40) / 20), len(output))
        output += noise.astype(np.float32)
    if policy is None:
        output *= 10 ** (random.uniform(-6, 3) / 20)
        result = np.clip(output, -1, 1).astype(np.float32)
        return (result, None) if return_metadata else result
    requested_db = random.uniform(*policy["gain_db"])
    requested = 10 ** (requested_db / 20)
    peak = float(np.max(np.abs(output))) if len(output) else 0.
    applied = min(requested, .98 / peak) if peak else requested
    result = (output * applied).astype(np.float32)
    metadata = {"requested_db": requested_db, "applied_db": 20 * math.log10(applied)}
    return (result, metadata) if return_metadata else result


class WindowSamplingTest(unittest.TestCase):
    setUp = fixture.V141PipelineTest.setUp
    tearDown = fixture.V141PipelineTest.tearDown

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def dataset(self, policy="stratified-jitter", **changes):
        options = dict(seconds=.25, windows_per_file=32, random_windows=True,
                       multi_target=True, window_sampling=policy, sampling_seed=42)
        return MaestroWindows(self.root, "train", **{**options, **changes})

    def write_nonzero_audio(self):
        t = np.arange(16000) / 16000
        samples = (1200 * np.sin(2 * np.pi * 130 * t) + 300 * t).astype("<i2")
        for row in self.dataset().records:
            with wave.open(str(self.root / row["audio_filename"]), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(16000)
                handle.writeframes(samples.tobytes())

    def test_stratified_bins_exact_record_contributions_and_short_recordings(self):
        data = self.dataset()
        data.set_epoch(7)
        starts = [data.window_start(i) for i in range(len(data))]
        for i, start in enumerate(starts):
            slot = i % 32
            self.assertGreaterEqual(start, slot * .75 / 32)
            self.assertLess(start, (slot + 1) * .75 / 32)
        order = list(RandomSampler(data, generator=torch.Generator().manual_seed(42)))
        self.assertEqual(Counter(i // 32 for i in order), {0: 32, 1: 32})
        self.assertEqual(len(set(starts[:32])), 32)
        short = self.dataset(seconds=4)
        self.assertTrue(all(short.window_start(i) == 0 for i in range(len(short))))
        self.assertEqual(short[0][0].shape, (64000,))

    def test_deterministic_independent_of_order_epoch_and_record_order(self):
        for policy in ("uniform", "stratified-jitter"):
            data = self.dataset(policy)
            data.set_epoch(12)
            before = [data.window_start(i) for i in range(len(data))]
            for i in reversed(range(len(data))):
                self.assertEqual(before[i], data.window_start(i))
            copy = self.dataset(policy)
            copy.set_epoch(12)
            self.assertEqual(before, [copy.window_start(i) for i in range(len(copy))])
            copy.records.reverse()
            self.assertEqual(before[32:], [copy.window_start(i) for i in range(32)])
            copy.set_epoch(13)
            self.assertNotEqual(before[32:], [copy.window_start(i) for i in range(32)])

    def test_same_gain_draws_separate_streams_and_unchanged_global_rngs(self):
        self.write_nonzero_audio()
        first = self.dataset("uniform", augment=True, augmentation_policy=POLICY)
        second = self.dataset("stratified-jitter", augment=True, augmentation_policy=POLICY)
        first.set_epoch(3); second.set_epoch(3)
        random.seed(91); np.random.seed(92)
        py_state, np_state = random.getstate(), np.random.get_state()
        for index in (1, 7, 23, 35):
            a, b = first[index], second[index]
            self.assertEqual(a[1]["augmentation"]["requested_db"], b[1]["augmentation"]["requested_db"])
            np.testing.assert_array_equal(a[0], first[index][0])
            self.assertLessEqual(float(np.max(np.abs(a[0]))), .980001)
        self.assertEqual(random.getstate(), py_state)
        actual_np = np.random.get_state()
        self.assertEqual(actual_np[0], np_state[0])
        np.testing.assert_array_equal(actual_np[1], np_state[1])
        self.assertEqual(actual_np[2:], np_state[2:])

    def test_same_start_keeps_targets_velocity_and_augmented_waveform(self):
        self.write_nonzero_audio()
        first = self.dataset("uniform", augment=True, augmentation_policy=POLICY)
        second = self.dataset("stratified-jitter", augment=True, augmentation_policy=POLICY)
        first.set_epoch(8); second.set_epoch(8)
        first.window_start = lambda index: .1
        second.window_start = lambda index: .1
        a, b = first[3], second[3]
        np.testing.assert_array_equal(a[0], b[0])
        for key in a[1]:
            if isinstance(a[1][key], np.ndarray):
                np.testing.assert_array_equal(a[1][key], b[1][key])
            else:
                self.assertEqual(a[1][key], b[1][key])

    def test_worker_and_single_process_outputs_agree(self):
        self.write_nonzero_audio()
        for policy in ("uniform", "stratified-jitter"):
            data = self.dataset(policy, windows_per_file=4, augment=True, augmentation_policy=POLICY)
            data.set_epoch(4)
            def collect(workers):
                return list(DataLoader(data, batch_size=2, num_workers=workers, collate_fn=collate_windows))
            one, workers = collect(0), collect(1)
            for (wave_a, target_a), (wave_b, target_b) in zip(one, workers):
                torch.testing.assert_close(wave_a, wave_b, rtol=0, atol=0)
                for key in target_a:
                    if isinstance(target_a[key], torch.Tensor):
                        torch.testing.assert_close(target_a[key], target_b[key], rtol=0, atol=0)
                    elif key == "augmentation":
                        for value in target_a[key]:
                            torch.testing.assert_close(target_a[key][value], target_b[key][value], rtol=0, atol=0)
                    else:
                        self.assertEqual(target_a[key], target_b[key])

    def test_omission_preserves_legacy_rng_and_augmentation_exactly(self):
        self.write_nonzero_audio()
        data = self.dataset(None)
        random.seed(29)
        expected = random.uniform(0, .75)
        expected_state = random.getstate()
        random.seed(29)
        with patch("piano_ml.data.read_wav_window", return_value=np.zeros(4000, np.float32)) as read:
            data[0]
        self.assertEqual(read.call_args.args[1], expected)
        self.assertEqual(random.getstate(), expected_state)
        audio = np.sin(np.arange(16000, dtype=np.float32) * .013) * .2
        for policy in (None, POLICY):
            for seed in (0, 1, 4, 19):
                random.seed(seed); np.random.seed(seed)
                expected, expected_meta = old_augment(audio, policy, True)
                py_state, np_state = random.getstate(), np.random.get_state()
                random.seed(seed); np.random.seed(seed)
                actual, actual_meta = augment_audio(audio, policy=policy, return_metadata=True)
                np.testing.assert_array_equal(actual, expected)
                self.assertEqual(actual_meta, expected_meta)
                self.assertEqual(random.getstate(), py_state)
                np.testing.assert_array_equal(np.random.get_state()[1], np_state[1])

    def test_invalid_policies_and_resume_changes_fail_clearly(self):
        for changes in ({"window_sampling": "other"}, {"random_windows": False},
                        {"bass_sampling": .1}, {"sampling_seed": True},
                        {"sampling_policy_version": "other"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.dataset(**changes)
        with self.assertRaises(ValueError):
            MaestroWindows(self.root, "validation", random_windows=True, window_sampling="uniform")
        data = self.dataset()
        for epoch in (-1, True, 2.5):
            with self.assertRaises(ValueError): data.set_epoch(epoch)
        self.assertEqual(resolve_sampling_policy(None, {}, resume=True, seed=42), {})
        saved = resolve_sampling_policy("uniform", {}, seed=42)
        self.assertEqual(resolve_sampling_policy(None, saved, resume=True, seed=42), saved)
        self.assertEqual(saved["sampling_policy_version"], SAMPLING_POLICY_VERSION)
        for kwargs in ({"requested": "uniform", "prior": {}},
                       {"requested": "stratified-jitter", "prior": saved},
                       {"requested": None, "prior": saved, "seed": 43}):
            with self.assertRaises(ValueError):
                resolve_sampling_policy(**{**{"resume": True, "seed": 42}, **kwargs})

    def test_preflight_falls_back_only_after_cuda_oom(self):
        from diagnostics.v14_sampling_preflight import choose_batch_pair
        for outcomes, expected_calls, selected in (
                (["passed"], [(12, 1)], 12),
                (["cuda_oom", "passed"], [(12, 1), (6, 2)], 6),
                (["failed"], [(12, 1)], None),
                (["cuda_oom", "cuda_oom"], [(12, 1), (6, 2)], None)):
            with self.subTest(outcomes=outcomes):
                with patch("diagnostics.v14_sampling_preflight.optimizer_trial") as trial:
                    trial.side_effect = [{"status": status} for status in outcomes]
                    result = choose_batch_pair(trial)
                self.assertEqual([call.args for call in trial.call_args_list], expected_calls)
                self.assertEqual(result.get("selected_batch_size"), selected)
                self.assertEqual(result["status"], "passed" if selected else "failed")


class WindowSamplingTrainingTest(unittest.TestCase):
    setUp = fixture.V141PipelineTest.setUp
    tearDown = fixture.V141PipelineTest.tearDown
    options = fixture.V141PipelineTest.options

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_training_resume_restores_sampler_and_all_model_updates_exactly(self):
        continuous, split = self.root / "continuous.pt", self.root / "split.pt"
        def run(output, **changes):
            with redirect_stdout(io.StringIO()):
                train(self.options(output, **changes))
            return torch.load(output.with_name(output.stem + ".last.pt"), weights_only=True)
        a = run(continuous, epochs=2, window_sampling="stratified-jitter")
        run(split, epochs=1, window_sampling="stratified-jitter")
        b = run(split, epochs=1, resume=str(split.with_name("split.last.pt")),
                window_sampling=None, architecture="auto", feature_width=None,
                hidden_size=None, head_width=None, gru_layers=None)
        self.assertEqual(a["epoch"], b["epoch"])
        for key in a["model"]:
            torch.testing.assert_close(a["model"][key], b["model"][key], rtol=0, atol=0)
        self.assertEqual(a["scheduler"], b["scheduler"])
        self.assertEqual(a["optimizer_steps_total"], b["optimizer_steps_total"])
        for value in (a, b):
            self.assertEqual(value["training_config"]["window_sampling"], "stratified-jitter")
            self.assertEqual(value["training_config"]["sampling_seed"], 42)
            self.assertEqual(value["training_config"]["initial_lr"], .0003)
            self.assertEqual(value["training_config"]["selection_metric"], "avgf_loss")
            self.assertEqual(value["training_config"]["run_start_epoch"], 0)
        row = json.loads(split.with_suffix(".history.jsonl").read_text(encoding="utf-8").splitlines()[-1])
        self.assertEqual(row["sampling_policy_version"], SAMPLING_POLICY_VERSION)
        with self.assertRaisesRegex(ValueError, "Changing window sampling"):
            run(split, resume=str(split.with_name("split.last.pt")), window_sampling="uniform")


if __name__ == "__main__":
    unittest.main()
