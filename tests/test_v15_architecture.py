"""V15 2D CNN pyramid metadata, saved geometry reflection and catalog discovery."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from piano_ml.architecture_catalog import ARCHITECTURES, ArchitectureCatalog
from piano_ml.architecture_inspect import inspect_architecture
from piano_ml.model import build_model
from piano_ml.policies import default_event_policy
from tests import test_v142_architecture as routing


class V15ArchitectureTest(unittest.TestCase):
    test_corrections_stay_above_decoding_without_dropping_connections = routing.V142ArchitectureTest.test_corrections_stay_above_decoding_without_dropping_connections

    @classmethod
    def setUpClass(cls):
        cls.detail = inspect_architecture({
            "kind": "defaults",
            "model_config": {"architecture": ARCHITECTURES["15"]},
        })

    def test_actual_module_shapes_and_acyclic_forward_routing(self):
        d = self.detail
        graph = {x["id"]: x for x in d["graph"]}
        layers = {x["id"]: x for x in d["layers"]}
        self.assertEqual(graph["fusion"]["parents"], ["short_logfreq", "long_logfreq"])
        self.assertEqual(graph["offset_refine_input"]["parents"], ["offset_cnn", "offset_frame_cue", "onset_cue", "pedal_cues"])
        self.assertEqual(graph["offset_refine_input"]["shape"], [1, 201, 467])
        self.assertEqual(graph["corrected_offset"]["parents"], ["offset_head", "offset_refine_head"])
        self.assertEqual(graph["frame_refine_input"]["parents"], ["raw_frame_probability", "onset_cue", "corrected_offset_cue", "pedal_cues"])
        self.assertEqual(graph["frame_refine_input"]["shape"], [1, 201, 267])
        self.assertEqual(graph["corrected_frame"]["parents"], ["frame_head", "frame_refine_head"])
        self.assertEqual(graph["decoding"]["parents"], ["corrected_frame", "velocity_head", "onset_head", "corrected_offset", "pedal_head", "pedal_onset_head", "pedal_offset_head", "threshold_module"])
        self.assertEqual(layers["offset_refine_cnn"]["input"], [[1, 467, 201]])
        self.assertEqual(layers["offset_refine_head"]["input"], [[1, 201, 128]])
        self.assertEqual(layers["frame_refine_temporal"]["input"], [[1, 201, 267]])
        self.assertEqual(layers["frame_refine_head"]["input"], [[1, 201, 256]])
        self.assertEqual(len([x for x in d["layers"] if x["type"] == "PortableGRU"]), 5)
        for cue in ("offset_frame_cue", "onset_cue", "pedal_cues", "corrected_offset_cue"):
            self.assertIn("detach", graph[cue]["operation"])
        self.assertIn("live", graph["raw_frame_probability"]["operation"])
        remaining = set(graph)
        while remaining:
            ready = {key for key in remaining if not set(graph[key]["parents"]) & remaining}
            self.assertTrue(ready)
            self.assertTrue(all(parent in graph for key in ready for parent in graph[key]["parents"]))
            remaining -= ready

    def test_catalog_discovery_defaults_and_numeric_order_without_model_work(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as root:
            catalog = ArchitectureCatalog(root)
            with patch("subprocess.run", side_effect=AssertionError("Discovery must not inspect models")):
                listing = catalog.snapshot({"runs": [], "benchmarks": []})
            self.assertEqual(listing["default_id"], "default-v15")
            versions = [r["version"] for r in listing["models"] if r["kind"] == "defaults"]
            self.assertLess(versions.index("14.6"), versions.index("15"))
            policy = catalog.entries["default-v15"]["training_config"]
            self.assertEqual((policy["batch_size"], policy["accumulation_steps"], policy["amp"]), (16, 1, "auto"))
            self.assertEqual(policy["orthogonal_regularization"]["weight"], .002)
            self.assertEqual(policy["orthogonal_regularization"]["layers"], "stage1_conv2_kernel3x3_per_task")
            self.assertEqual(policy["lr_schedule"], "cosine")
            self.assertEqual(policy["weight_decay_policy"], "decoupled_2d_only")
            self.assertEqual(policy["selection_metric"], "note_f_avg")

    def test_parameter_count_pyramid_shapes_and_training_policy(self):
        d = self.detail
        self.assertEqual((d["version"], d["format_version"]), ("15", 42))
        self.assertEqual(d["total_parameters"], 13_957_238)
        self.assertEqual(d["configured_trainable_parameters"], 13_957_235)
        self.assertEqual(d["threshold_policy"], "fixed")
        self.assertEqual(d["thresholds"], dict(frame=.5, onset=.5, offset=.5))
        self.assertEqual(d["selection_metric"], "note_f_avg")
        self.assertEqual(d["selection_betas"], [0, 1, 2, 3, 4])
        self.assertEqual(d["interval_ms"], 20)
        graph = {n["id"]: n for n in d["graph"]}
        self.assertEqual(graph["fusion"]["shape"], [1, 2, 256, 201])
        for path in ("frame", "pedal", "offset", "onset"):
            for idx, (ch, bands) in enumerate(((32, 128), (48, 64), (64, 32), (96, 16))):
                node = graph[f"{path}_residual.stages.{idx}"]
                self.assertEqual(node["shape"], [1, ch, bands, 201])
                self.assertIn(f"{ch} channels", node["label"])
                self.assertIn(f"{bands} bands", node["operation"])
            proj = graph[f"{path}_residual.projection"]
            self.assertEqual(proj["shape"], [1, 201, 512])
            self.assertIn("1536 → 512", proj["label"])
        self.assertEqual(sum(c["parameters"] for c in d["components"]), d["total_parameters"])
        self.assertEqual(sum(c["direct_parameters"] for c in d["layers"]), d["total_parameters"])

    def test_viewer_reflects_saved_custom_channels_frequency_progression_and_projection(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            ckpt = Path(directory) / "custom-v15.pt"
            model = build_model(dict(architecture=ARCHITECTURES["15"], freq_bins=64,
                cnn2d_channels=[8, 16, 24, 32], feature_width=32, hidden_size=8,
                gru_layers=1, head_width=16, offset_refine_width=16, frame_refine_hidden=8))
            torch.save(dict(model=model.state_dict(), model_config=model.config,
                            format_version=42, model_version="15", sample_rate=16000,
                            hop_length=320, event_policy=default_event_policy(ARCHITECTURES["15"]),
                            training_config={"amp": "bf16", "fixed_thresholds": [.5, .5, .5]}), ckpt)
            inspected = inspect_architecture({"kind": "checkpoint", "checkpoint": str(ckpt)})
        graph = {n["id"]: n for n in inspected["graph"]}
        self.assertEqual(graph["fusion"]["shape"], [1, 2, 64, 201])
        for idx, (ch, bands) in enumerate(((8, 32), (16, 16), (24, 8), (32, 4))):
            node = graph[f"frame_residual.stages.{idx}"]
            self.assertEqual(node["shape"], [1, ch, bands, 201])
            self.assertIn(f"{ch} channels", node["label"])
            self.assertIn(f"{bands} bands", node["operation"])
        proj = graph["frame_residual.projection"]
        self.assertEqual(proj["shape"], [1, 201, 32])
        self.assertIn("128 → 32", proj["label"])


if __name__ == "__main__":
    unittest.main()
