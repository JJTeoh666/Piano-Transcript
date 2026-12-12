"""V15 saved configuration, whole-recording inference, calibration and chunk timing."""
import io
import math
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np
import torch

from piano_ml.evaluation import evaluate
from piano_ml.inference import load_model, predict_probabilities
from piano_ml.model import V144_ARCHITECTURE, V146_ARCHITECTURE, V15_ARCHITECTURE, build_model
from piano_ml.policies import default_event_policy
from tests import test_v11_pipeline as fixture


class V15InferenceTest(unittest.TestCase):
    setUp = fixture.V11PipelineTest.setUp
    tearDown = fixture.V11PipelineTest.tearDown

    def test_actual_checkpoint_chunked_inference_and_calibrated_export(self):
        torch.set_num_threads(2)
        model = build_model(dict(architecture=V15_ARCHITECTURE, feature_width=16,
            freq_bins=32, cnn2d_channels=[8, 8, 16, 16], gru_layers=1, head_width=16,
            hidden_size=8, offset_refine_width=16, frame_refine_hidden=8))
        checkpoint = self.root / "v15.pt"
        saved = dict(model=model.state_dict(), model_config=model.config, format_version=42,
                     model_version="15", sample_rate=16000, hop_length=320,
                     event_policy=default_event_policy(V15_ARCHITECTURE))
        torch.save(saved, checkpoint)
        loaded = load_model(checkpoint, torch.device("cpu"))
        self.assertEqual(loaded.config, model.config)
        progress = []
        with patch("piano_ml.inference.CHUNK_SECONDS", .4):
            duration, heads = predict_probabilities(self.root / "validation.wav", loaded,
                torch.device("cpu"), context_seconds=.1, overlap_blend="weighted",
                progress=lambda step, total: progress.append((step, total)))
        self.assertGreater(len(progress), 1)
        self.assertEqual(set(heads), {"frame", "onset", "offset", "velocity", "pedal", "pedal_onset", "pedal_offset"})
        for head, values in heads.items():
            self.assertEqual(values.shape, (math.ceil(duration * 50), 1 if head.startswith("pedal") else 88))
            self.assertTrue(np.isfinite(values).all())
        calibrated = self.root / "calibrated.pt"
        args = Namespace(data=str(self.root), checkpoint=str(checkpoint), split="validation",
                         threshold=None, thresholds=None, frame_threshold=.55, selection_metric="auto",
                         full_recordings=True, min_note_seconds=None, seconds=1, max_files=1,
                         windows_per_file=1, batch_size=1, workers=0, device="cpu",
                         calibrate_output=str(calibrated), output=None)
        with redirect_stdout(io.StringIO()):
            report = evaluate(args)
        self.assertEqual((report["model_version"], report["selection_metric"], report["hop_length"]),
                         ("15", "note_f_avg", 320))
        self.assertEqual(torch.load(calibrated, weights_only=True)["format_version"], 42)
        self.assertEqual(load_model(calibrated, torch.device("cpu")).config, model.config)
        torch.save({**saved, "hop_length": 160}, checkpoint)
        with self.assertRaisesRegex(ValueError, "(?i)(hop|timing)"):
            load_model(checkpoint, torch.device("cpu"))

    def test_loads_v144_and_v146_checkpoints(self):
        torch.set_num_threads(2)
        wave = torch.randn(1, 3200) * .05
        for index, (arch, version, fmt) in enumerate(((V144_ARCHITECTURE, "14.4", 39),
                                                      (V146_ARCHITECTURE, "14.6", 41))):
            source = build_model(dict(architecture=arch, feature_width=16, cnn_hidden_width=32,
                gru_layers=1, head_width=16, hidden_size=8, offset_refine_width=16, frame_refine_hidden=8)).eval()
            path = self.root / f"legacy-{index}.pt"
            torch.save(dict(model=source.state_dict(), model_config=source.config,
                            format_version=fmt, model_version=version, sample_rate=16000,
                            hop_length=320, event_policy=default_event_policy(arch)), path)
            restored = load_model(path, torch.device("cpu"))
            self.assertEqual((restored.architecture, restored.model_version, restored.config),
                             (arch, version, source.config))
            with torch.no_grad():
                expected = source(wave)
                actual = restored(wave)
            for head in expected:
                torch.testing.assert_close(actual[head], expected[head])
