"""V16: shared frequency-attention encoder with 88 learned key queries on V15.3's pipeline."""

import argparse
import unittest

import torch

from piano_ml.architecture_catalog import ARCHITECTURES, v15_training_defaults
from piano_ml.inference import inference_chunk_seconds, load_model
from piano_ml.model import (N_NOTES, REFINED_ARCHITECTURES, V153_ARCHITECTURE, V16_ARCHITECTURE,
                            V16FrequencyEncoder, build_model, checkpoint_format_version,
                            default_selection_metric)
from piano_ml.orthogonal import resolve_orthogonal
from piano_ml.policies import default_event_policy
from tests import test_v142_pipeline as fixtures

SMALL = dict(architecture=V16_ARCHITECTURE, freq_bins=32, cnn2d_channels=[8, 8, 16, 8],
             feature_width=32, hidden_size=8, head_width=16, offset_refine_width=16,
             frame_refine_hidden=8, onset_refine_hidden=8, rnn_backend="native")


class V16ModelTest(unittest.TestCase):
    def test_outputs_match_v153_contract(self):
        model = build_model(dict(SMALL)).eval()
        with torch.no_grad():
            outputs = model(torch.randn(2, 16000))
        self.assertEqual(set(outputs), {"frame", "velocity", "onset", "offset", "pedal", "pedal_onset", "pedal_offset"})
        self.assertEqual(outputs["onset"].shape, (2, 51, N_NOTES))
        self.assertEqual(outputs["pedal"].shape, (2, 51, 1))
        self.assertEqual(model.model_version, "16")
        self.assertEqual(model.config["attention_heads"], 4)
        self.assertEqual(model.config["attention_layers"], 2)

    def test_config_round_trip_and_registrations(self):
        model = build_model(dict(SMALL))
        rebuilt = build_model(dict(model.config))
        rebuilt.load_state_dict(model.state_dict())
        self.assertEqual(checkpoint_format_version(V16_ARCHITECTURE), 45)
        self.assertEqual(default_selection_metric(V16_ARCHITECTURE), "note_f_avg")
        self.assertIn(V16_ARCHITECTURE, REFINED_ARCHITECTURES)
        self.assertEqual(ARCHITECTURES["16"], V16_ARCHITECTURE)
        self.assertEqual(default_event_policy(V16_ARCHITECTURE), default_event_policy(V153_ARCHITECTURE))
        defaults = v15_training_defaults("16")
        self.assertNotIn("orthogonal_regularization", defaults)
        self.assertEqual((defaults["seconds"], defaults["batch_size"], defaults["accumulation_steps"]), (6.0, 8, 2))

    def test_rejects_invalid_dimensions_and_attention_settings(self):
        with self.assertRaises(ValueError):
            build_model({**SMALL, "cnn2d_channels": [8, 8, 16]})
        with self.assertRaises(ValueError):
            build_model({**SMALL, "cnn2d_channels": [8, 8, 12, 8]})
        with self.assertRaises(ValueError):
            build_model({**SMALL, "attention_layers": 3})

    def test_harmonic_prior_peaks_at_fundamental_and_partials(self):
        prior = V16FrequencyEncoder.harmonic_bias(256)
        self.assertEqual(prior.shape, (N_NOTES, 128))
        a4 = 69 - 21
        best = int(prior[a4].argmax())
        position = torch.linspace(0, 1, 256, dtype=torch.float64)
        centers = (27.5 * (8000 / 27.5) ** position).reshape(-1, 2).log2().mean(dim=1).exp2()
        self.assertLess(abs(12 * torch.log2(centers[best] / 440.0)), 1.0)
        octave = int(torch.argmin((centers.log2() - torch.log2(torch.tensor(880.0, dtype=torch.float64))).abs()))
        self.assertGreater(float(prior[a4, octave]), -1.5)
        self.assertEqual(float(prior[a4].min()), -3.5)
        a1 = 33 - 21  # A1: harmonics 5–8 (275–440 Hz) must be in the prior
        h6 = int(torch.argmin((centers.log2() - torch.log2(torch.tensor(330.0, dtype=torch.float64))).abs()))
        self.assertGreater(float(prior[a1, h6]), -3.0)

    def test_key_bias_is_per_head_with_open_head_and_zero_delta(self):
        from piano_ml.model import V16FrequencyEncoder as E
        encoder = E(256, (8, 8), 16, 4, 1, 0.0)
        self.assertEqual(tuple(encoder.harmonic_prior.shape), (4, N_NOTES, 128))
        self.assertEqual(float(encoder.harmonic_prior[-1].abs().max()), 0.0)
        self.assertEqual(float(encoder.key_bias_delta.abs().max()), 0.0)

    def test_orthogonal_regularization_does_not_apply(self):
        self.assertEqual(resolve_orthogonal(argparse.Namespace(), {}, V16_ARCHITECTURE), {})
        with self.assertRaisesRegex(ValueError, "V16"):
            resolve_orthogonal(argparse.Namespace(orthogonal_weight=.002), {}, V16_ARCHITECTURE)

    def test_architecture_inspector_draws_shared_encoder(self):
        from piano_ml.architecture_inspect import inspect_architecture
        result = inspect_architecture({"id": "default-v16", "version": "16", "kind": "defaults",
                                       "model_config": {"architecture": V16_ARCHITECTURE}})
        ids = [node["id"] for node in result["graph"]]
        for expected in ("encoder.stem.1", "encoder.frequency_attention.1", "encoder.key_output",
                         "onset_residual.key_projection", "onset_refine_temporal"):
            self.assertIn(expected, ids)
        self.assertEqual((result["version"], result["format_version"]), ("16", 45))


class V16ColabTest(unittest.TestCase):
    def test_readme_publishes_v16_colab_cells(self):
        from pathlib import Path
        from piano_ml.colab_commands import colab_catalog
        catalog = colab_catalog(Path(__file__).resolve().parents[1].joinpath("README.md").read_text(encoding="utf-8"))
        versions = {item["version"]: item for item in catalog["versions"]}
        cells = versions["V16"]["cells"]
        code = "\n".join(cell["code"] for cell in cells)
        self.assertEqual(len(cells), 4)
        for expected in ("piano-code-v16.tar", "maestro-data-v16.tar",
                         "--model-version 16", "maestro-v16-2026-12-04.json", "piano-v16-colab.last.pt"):
            self.assertIn(expected, code)


class V16TrainingTest(unittest.TestCase):
    setUp = fixtures.V142PipelineTest.setUp
    tearDown = fixtures.V142PipelineTest.tearDown
    run_training = fixtures.V142PipelineTest.run_training

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def options(self, output, **changes):
        defaults = dict(architecture="auto", freq_bins=32, cnn2d_channels=[8, 8, 16, 8],
                        seconds=None, lr_horizon=100, rnn_backend="native")
        return fixtures.V142PipelineTest.options(self, output, **{**defaults, **changes})

    def test_v16_starts_fresh_and_resumes_with_six_second_windows(self):
        out = self.root / "v16.pt"
        saved = self.run_training(out, model_version="16")
        self.assertEqual((saved["epoch"], saved["format_version"], saved["model_version"]), (1, 45, "16"))
        self.assertEqual(saved["model_config"]["architecture"], V16_ARCHITECTURE)
        self.assertEqual((saved["model_config"]["short_fft"], saved["model_config"]["long_fft"]), (2048, 4096))
        self.assertEqual(saved["event_policy"]["pedal_event_target_mode"], "triangular")
        self.assertEqual((saved["training_config"]["positive_weight"], saved["training_config"]["event_weight"]), (2.0, 4.0))
        self.assertEqual(saved["training_config"]["seconds"], 6)
        self.assertNotIn("orthogonal_regularization", saved["training_config"])
        self.assertEqual(saved["training_config"]["training_profile"], "v13.8.1")
        self.assertEqual(inference_chunk_seconds(load_model(out, torch.device("cpu"))), 6)
        resumed = self.run_training(out, resume=str(out.with_suffix(".last.pt")), cnn2d_channels=None, lr_horizon=None)
        self.assertEqual((resumed["epoch"], resumed["model_version"]), (2, "16"))

    def test_v16_is_version_isolated(self):
        source = self.root / "v153.pt"
        self.run_training(source, model_version="15.3", cnn2d_channels=None)
        with self.assertRaisesRegex(ValueError, "version-isolated"):
            self.run_training(self.root / "v16.pt", model_version="16", init_from=str(source))


if __name__ == "__main__":
    unittest.main()


class V16WeightDecayExclusionTest(unittest.TestCase):
    def test_position_queries_and_bias_delta_are_not_decayed(self):
        from piano_ml.training import NO_DECAY_PARAMETER_NAMES
        model = build_model(dict(SMALL))
        names = {name.rsplit(".", 1)[-1] for name, _ in model.named_parameters()}
        self.assertTrue({"position", "key_queries", "key_bias_delta"} <= names)
        self.assertEqual(NO_DECAY_PARAMETER_NAMES, {"position", "key_queries", "key_bias_delta"})
