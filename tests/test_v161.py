"""V16.1: 10 ms grid, 8192 long FFT, onset/velocity transient stem, weighted losses, EMA."""

import argparse
import math
import unittest

import torch

from piano_ml.architecture_catalog import ARCHITECTURES, v15_training_defaults
from piano_ml.ema import ModelEMA
import numpy as np

from piano_ml.event_targets import build_note_event_targets
from piano_ml.inference import inference_chunk_seconds, load_model
from piano_ml.model import (KEY_QUERY_ARCHITECTURES, N_NOTES, REFINED_ARCHITECTURES, V16_ARCHITECTURE,
                            V161_ARCHITECTURE, V161TransientStem, build_model,
                            checkpoint_format_version)
from piano_ml.orthogonal import resolve_orthogonal
from piano_ml.policies import default_event_policy
from piano_ml.timing import model_hop_length
from piano_ml.training import (quiet_onset_weights, resolve_ema_decay, resolve_note_loss_options,
                               training_loss_components)
from tests import test_v142_pipeline as fixtures

SMALL = dict(architecture=V161_ARCHITECTURE, freq_bins=32, cnn2d_channels=[8, 8, 16, 8],
             feature_width=32, hidden_size=8, head_width=16, offset_refine_width=16,
             frame_refine_hidden=8, onset_refine_hidden=8, rnn_backend="native")


def small(**changes):
    return build_model({**SMALL, **changes})


class V161ModelTest(unittest.TestCase):
    def test_default_parameter_count_grid_and_shapes(self):
        model = build_model({"architecture": V161_ARCHITECTURE}).eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 14_029_630)
        self.assertEqual(model_hop_length(model), 160)
        self.assertEqual((model.config["long_fft"], model.config["release_frames"]), (8192, 6))
        self.assertEqual(tuple(model.long_scale.fb.shape), (4097, 256))
        with torch.no_grad():
            outputs = model(torch.randn(1, 96000))
        self.assertEqual(outputs["onset"].shape, (1, 601, N_NOTES))
        self.assertEqual(outputs["pedal"].shape, (1, 601, 1))

    def test_registration_and_v16_is_unchanged(self):
        self.assertEqual(checkpoint_format_version(V161_ARCHITECTURE), 46)
        self.assertEqual(ARCHITECTURES["16.1"], V161_ARCHITECTURE)
        self.assertIn(V161_ARCHITECTURE, REFINED_ARCHITECTURES)
        self.assertEqual(KEY_QUERY_ARCHITECTURES, (V16_ARCHITECTURE, V161_ARCHITECTURE))
        v16 = build_model({"architecture": V16_ARCHITECTURE})
        self.assertEqual(sum(p.numel() for p in v16.parameters()), 13_483_982)
        self.assertEqual((model_hop_length(v16), v16.config["long_fft"]), (320, 4096))
        defaults = v15_training_defaults("16.1")
        self.assertEqual((defaults["seconds"], defaults["batch_size"], defaults["accumulation_steps"]), (6.0, 12, 2))
        self.assertNotIn("orthogonal_regularization", defaults)
        self.assertEqual(resolve_orthogonal(argparse.Namespace(), {}, V161_ARCHITECTURE), {})

    def test_config_round_trip_and_hop_is_fixed(self):
        model = small()
        rebuilt = build_model(dict(model.config))
        rebuilt.load_state_dict(model.state_dict())
        with self.assertRaisesRegex(ValueError, "160-sample"):
            small(hop_length=320)
        with self.assertRaisesRegex(ValueError, "pedal dropout"):
            small(pedal_dropout=.2)

    def test_pedal_branch_dropout_only(self):
        model = build_model({"architecture": V161_ARCHITECTURE})
        pedal = [m.p for name in ("pedal_residual", "pedal_cnn")
                 for m in getattr(model, name).modules() if isinstance(m, torch.nn.Dropout)]
        onset = [m.p for m in model.onset_cnn.modules() if isinstance(m, torch.nn.Dropout)]
        self.assertTrue(pedal and all(p == .35 for p in pedal))
        self.assertEqual(model.pedal_temporal.dropout, .35)
        self.assertTrue(all(p == .2 for p in onset))
        self.assertEqual(model.onset_temporal.dropout, .2)

    def test_transient_input_and_zero_init_fusion(self):
        short = torch.rand(2, 32, 9)
        stacked = V161TransientStem.transient_input(short)
        self.assertEqual(tuple(stacked.shape), (2, 2, 32, 9))
        self.assertEqual(float(stacked[:, 1, :, 0].abs().max()), 0.)
        torch.testing.assert_close(stacked[:, 1, :, 3], short[..., 3] - short[..., 2])

        torch.manual_seed(0)
        model = small().eval()
        wave = torch.randn(1, 16000)
        with torch.no_grad():
            features = model.acoustic_features(wave)
            self.assertEqual(float(model.transient(features[2]).abs().max()), 0.)
            with_transient = model(wave)["onset"]
            original = type(model).task_context
            try:
                type(model).task_context = lambda self, path, feats: super(type(model), self).task_context(path, feats)
                without = model(wave)["onset"]
            finally:
                type(model).task_context = original
        torch.testing.assert_close(with_transient, without)

        model.train()
        output = model(torch.randn(2, 16000))
        output["onset"].sum().backward()
        gradient = model.transient.fusion[-1].weight.grad
        self.assertTrue(torch.isfinite(gradient).all() and gradient.abs().sum() > 0)

    def test_long_fft_handles_edges_and_short_audio(self):
        model = small().eval()
        with torch.no_grad():
            for samples in (4200, 16000):
                out = model(torch.randn(1, samples))["onset"]
                self.assertEqual(out.shape[1], samples // 160 + 1)
                self.assertTrue(torch.isfinite(out).all())

    def test_inference_chunk_and_inspector(self):
        model = small()
        self.assertEqual(inference_chunk_seconds(model), 6)
        from piano_ml.architecture_inspect import inspect_architecture
        result = inspect_architecture({"id": "default-v16.1", "version": "16.1", "kind": "defaults",
                                       "model_config": {"architecture": V161_ARCHITECTURE}})
        ids = [node["id"] for node in result["graph"]]
        for expected in ("encoder.key_output", "transient.blocks.1", "transient.fusion", "onset_transient_sum"):
            self.assertIn(expected, ids)
        self.assertEqual((result["version"], result["format_version"]), ("16.1", 46))


class V161TargetTest(unittest.TestCase):
    def test_eleven_frame_onset_triangles_at_10_ms(self):
        policy = default_event_policy(V161_ARCHITECTURE)
        self.assertEqual((policy["event_target_mode"], policy["event_target_half_width"]), ("triangular", .05))
        self.assertEqual(default_event_policy(V16_ARCHITECTURE)["event_target_half_width"], .04)
        note = {"pitch": 60, "start": .5, "end": .9, "velocity": 64}
        targets = build_note_event_targets(np.arange(101) * .01, [note], event_target_mode="triangular",
                                           event_target_half_width=.05)
        column = targets["onset"][:, 60 - 21]
        self.assertEqual(float(column[50]), 1.)
        self.assertTrue((column[45:56] >= 0).all() and (column[46:55] > 0).all())
        self.assertEqual(float(column[:45].sum() + column[56:].sum()), 0.)
        self.assertGreater(float(targets["velocity"][46, 60 - 21]), 0.)


class V161LossTest(unittest.TestCase):
    def outputs_and_targets(self, velocities=(.2, .9)):
        torch.manual_seed(1)
        shape = (1, 20, N_NOTES)
        targets = {key: torch.zeros(shape) for key in ("frame", "onset", "offset", "velocity")}
        targets["pedal"] = torch.zeros(1, 20, 1)
        for column, velocity in zip((10, 40), velocities):
            targets["onset"][0, 5:8, column] = torch.tensor([.5, 1., .5])
            targets["velocity"][0, 5:8, column] = velocity
        outputs = {key: torch.randn(shape, requires_grad=True) for key in ("frame", "onset", "offset", "velocity")}
        outputs["pedal"] = torch.randn(1, 20, 1, requires_grad=True)
        return outputs, targets

    def test_quiet_weights_gate_and_normalise(self):
        _, targets = self.outputs_and_targets()
        weights = quiet_onset_weights(targets, 1.0)
        positive = targets["onset"] > 0
        self.assertEqual(float(weights[~positive].unique()), 1.)
        self.assertAlmostEqual(float(weights[positive].mean()), 1., places=6)
        self.assertGreater(float(weights[0, 6, 10]), float(weights[0, 6, 40]))
        silent = {key: torch.zeros_like(value) for key, value in targets.items()}
        self.assertEqual(float(quiet_onset_weights(silent, 1.0).unique()), 1.)

    def test_onset_weight_and_defaults_unchanged(self):
        outputs, targets = self.outputs_and_targets()
        base = training_loss_components(outputs, targets, event_target_mode="triangular")
        weighted = training_loss_components(outputs, targets, event_target_mode="triangular", onset_loss_weight=2.5)
        self.assertAlmostEqual(float(weighted["onset"]), 2.5 * float(base["onset"]), places=5)
        explicit = training_loss_components(outputs, targets, event_target_mode="triangular",
                                            onset_loss_weight=1.0, quiet_onset_weight=0.0, velocity_loss="mse")
        for key in base:
            self.assertEqual(float(base[key]), float(explicit[key]))
        silent = {key: torch.zeros_like(value) for key, value in targets.items()}
        losses = training_loss_components(outputs, silent, event_target_mode="triangular",
                                          onset_loss_weight=2.5, quiet_onset_weight=1.0, velocity_loss="bce")
        self.assertTrue(all(math.isfinite(float(value)) for value in losses.values()))

    def test_velocity_bce_matches_hand_computation(self):
        outputs, targets = self.outputs_and_targets(velocities=(0., 1.))
        losses = training_loss_components(outputs, targets, event_target_mode="triangular", velocity_loss="bce")
        mask = targets["onset"]
        expected = (torch.nn.functional.binary_cross_entropy_with_logits(
            outputs["velocity"], targets["velocity"], reduction="none") * mask).sum() / mask.sum()
        self.assertAlmostEqual(float(losses["velocity"]), .5 * float(expected), places=5)
        losses["velocity"].backward()
        self.assertTrue(torch.isfinite(outputs["velocity"].grad).all())

    def test_option_resolution(self):
        none = argparse.Namespace()
        self.assertEqual(resolve_note_loss_options(none, {}, V161_ARCHITECTURE, False),
                         {"onset_loss_weight": 2.5, "quiet_onset_weight": 1.0, "velocity_loss": "bce"})
        self.assertEqual(resolve_note_loss_options(none, {}, V16_ARCHITECTURE, False), {})
        with self.assertRaisesRegex(ValueError, "specific to V16.1"):
            resolve_note_loss_options(argparse.Namespace(onset_loss_weight=2.), {}, V16_ARCHITECTURE, False)
        with self.assertRaisesRegex(ValueError, "between 2 and 3"):
            resolve_note_loss_options(argparse.Namespace(onset_loss_weight=4.), {}, V161_ARCHITECTURE, False)
        with self.assertRaisesRegex(ValueError, "on resume"):
            resolve_note_loss_options(argparse.Namespace(onset_loss_weight=2.), {"onset_loss_weight": 2.5},
                                      V161_ARCHITECTURE, True)
        self.assertEqual(resolve_ema_decay(none, {}, V161_ARCHITECTURE, False), .999)
        self.assertEqual(resolve_ema_decay(none, {}, V16_ARCHITECTURE, False), 0.)
        self.assertEqual(resolve_ema_decay(argparse.Namespace(ema_decay=0.), {}, V161_ARCHITECTURE, False), 0.)


class V161EMATest(unittest.TestCase):
    def test_warmup_parameters_only_and_buffers_copied(self):
        model = small()
        ema = ModelEMA(model, .999)
        self.assertAlmostEqual(ema.current_decay(), .1)
        self.assertNotIn("transient.freq_norm.num_batches_tracked", ema.shadow)
        self.assertTrue(all(value.dtype == torch.float32 for value in ema.shadow.values()))
        before = {name: value.clone() for name, value in ema.shadow.items()}
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.add_(1.)
            model.transient.freq_norm.num_batches_tracked.fill_(7)
            model.transient.freq_norm.running_mean.fill_(3.)
        ema.update(model)
        name = "transient.squeeze.weight"
        torch.testing.assert_close(ema.shadow[name], before[name] + .9)
        state = ema.model_state(model)
        self.assertEqual(int(state["transient.freq_norm.num_batches_tracked"]), 7)
        self.assertEqual(state["transient.freq_norm.num_batches_tracked"].dtype, torch.int64)
        self.assertEqual(float(state["transient.freq_norm.running_mean"].mean()), 3.)
        torch.testing.assert_close(state[name], ema.shadow[name])
        restored = ModelEMA(model, .999, state=ema.state_dict())
        self.assertEqual(restored.updates, 1)
        torch.testing.assert_close(restored.shadow[name], ema.shadow[name])


class V161TrainingTest(unittest.TestCase):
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

    def test_v161_starts_fresh_saves_ema_and_resumes(self):
        out = self.root / "v161.pt"
        saved = self.run_training(out, model_version="16.1")
        config, training = saved["model_config"], saved["training_config"]
        self.assertEqual((saved["epoch"], saved["format_version"], saved["model_version"]), (1, 46, "16.1"))
        self.assertEqual((config["hop_length"], config["long_fft"], config["release_frames"]), (160, 8192, 6))
        self.assertEqual(config["pedal_dropout"], .35)
        self.assertEqual(saved["event_policy"]["event_target_half_width"], .05)
        self.assertEqual((training["onset_loss_weight"], training["quiet_onset_weight"],
                          training["velocity_loss"], training["ema_decay"]), (2.5, 1.0, "bce", .999))
        self.assertEqual(training["hop_length"], 160)
        self.assertGreater(saved["ema"]["updates"], 0)
        primary = torch.load(out, weights_only=True)
        self.assertEqual(primary["weights"], "ema")
        for name, value in saved["ema"]["shadow"].items():
            torch.testing.assert_close(primary["model"][name].float(), value)
        self.assertEqual(model_hop_length(load_model(out, torch.device("cpu"))), 160)
        resumed = self.run_training(out, resume=str(out.with_suffix(".last.pt")), cnn2d_channels=None, lr_horizon=None)
        self.assertEqual((resumed["epoch"], resumed["model_version"]), (2, "16.1"))
        self.assertGreater(resumed["ema"]["updates"], saved["ema"]["updates"])

    def test_v161_options_are_version_specific(self):
        with self.assertRaisesRegex(ValueError, "specific to"):
            self.run_training(self.root / "v16.pt", model_version="16", pedal_dropout=.35)
        with self.assertRaisesRegex(ValueError, "version-isolated"):
            source = self.root / "v16-source.pt"
            self.run_training(source, model_version="16")
            self.run_training(self.root / "v161.pt", model_version="16.1", init_from=str(source))


class V161DecoderTest(unittest.TestCase):
    """10 ms grid with ±50 ms triangles and 60 ms release persistence."""
    COLUMN = 39

    def outputs(self, notes, frames=101):
        from piano_ml.midi import Note
        times = np.arange(frames, dtype=np.float64) * .01
        result = {head: np.zeros((frames, 88), np.float32) for head in ("frame", "velocity")}
        result["velocity"][:] = .7
        targets = build_note_event_targets(times, [Note(60, *note, 80) for note in notes],
                                           event_target_mode="triangular", event_target_half_width=.05)
        result.update(onset=targets["onset"], offset=targets["offset"])
        for start, end in notes:
            result["frame"][round(start * 100):round(end * 100) + 1, self.COLUMN] = .9
        return result

    def decode(self, output):
        from piano_ml.decode import decode_outputs
        return decode_outputs(output, 1., .5, decoder_profile="triangular_peaks_v1", hop_length=160,
                              release_frames=6, include_chords=False)["notes"]

    def test_onsets_recover_within_one_frame(self):
        for start in (.2, .203, .207):
            notes = self.decode(self.outputs([(start, .6)]))
            self.assertEqual(len(notes), 1)
            self.assertLessEqual(abs(notes[0]["start"] - start), .01)

    def test_fast_trill_sixty_ms_apart_stays_separate(self):
        trill = [(.20, .25), (.26, .31), (.32, .37), (.38, .43)]
        output = self.outputs(trill)
        output["frame"][20:44, self.COLUMN] = .9
        notes = self.decode(output)
        self.assertEqual(len(notes), 4)
        for note, (start, _) in zip(notes, trill):
            self.assertLessEqual(abs(note["start"] - start), .01)

    def test_release_persistence_is_sixty_ms(self):
        from piano_ml.decode import decode_outputs
        for dip_frames, expected in ((4, 1), (8, 2)):
            output = {head: np.zeros((101, 88), np.float32) for head in ("frame", "onset", "offset", "velocity")}
            output["velocity"][:] = .7
            output["frame"][20:80, self.COLUMN] = .9
            output["frame"][45:45 + dip_frames, self.COLUMN] = .1
            output["onset"][20, self.COLUMN] = 1.
            output["onset"][45 + dip_frames, self.COLUMN] = 1. if expected == 2 else 0.
            notes = decode_outputs(output, 1., .5, decoder_profile="triangular_peaks_v1", hop_length=160,
                                   release_frames=6, include_chords=False)["notes"]
            with self.subTest(dip_ms=10 * dip_frames):
                self.assertEqual(len(notes), expected)
                if expected == 1:
                    self.assertGreater(notes[0]["end"], .75)
                else:
                    self.assertLess(notes[0]["end"], .5)


class V161ColabTest(unittest.TestCase):
    def test_readme_publishes_v161_colab_cells(self):
        from pathlib import Path
        from piano_ml.colab_commands import colab_catalog
        root = Path(__file__).resolve().parents[1]
        catalog = colab_catalog(root.joinpath("README.md").read_text(encoding="utf-8"))
        versions = {item["version"]: item for item in catalog["versions"]}
        self.assertEqual(catalog["versions"][0]["version"], "V16.1")
        code = "\n".join(cell["code"] for cell in versions["V16.1"]["cells"])
        self.assertEqual(len(versions["V16.1"]["cells"]), 3)
        for expected in ("piano-code-v16.1.tar", "maestro-data-v16.tar", "--model-version 16.1",
                         "--long-fft 8192", "--batch-size 12 --accumulation-steps 2", "--ema-decay 0.999",
                         "piano-v16.1-colab.last.pt"):
            self.assertIn(expected, code)


if __name__ == "__main__":
    unittest.main()
