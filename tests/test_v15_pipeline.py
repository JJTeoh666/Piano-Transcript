"""V15 release defaults through fresh training with automatic model selection."""
import io
import os
from contextlib import redirect_stdout
from pathlib import Path
import unittest

import torch

from piano_ml.inference import load_model
from piano_ml.model import V15_ARCHITECTURE
from piano_ml.training import train
from tests import test_v142_pipeline as fixture


class V15DefaultPipelineTest(unittest.TestCase):
    setUp = fixture.V142PipelineTest.setUp
    tearDown = fixture.V142PipelineTest.tearDown

    def test_auto_output_names_and_checkpoint_identity(self):
        torch.set_num_threads(2)
        args = fixture.V142PipelineTest.options(self, None, architecture="auto",
            freq_bins=16, cnn2d_channels=[8, 8, 8, 8])
        args.output = None
        previous = Path.cwd()
        try:
            os.chdir(self.root)
            with redirect_stdout(io.StringIO()):
                train(args)
        finally:
            os.chdir(previous)
        prefix = self.root / "checkpoints" / "piano-v15"
        for suffix in (".pt", ".last.pt", ".best-note.pt", ".history.jsonl"):
            self.assertTrue(prefix.with_suffix(suffix).is_file(), suffix)
        saved = torch.load(prefix.with_suffix(".last.pt"), weights_only=True)
        self.assertEqual((saved["model_version"], saved["format_version"]), ("15", 42))
        self.assertEqual(saved["model_config"]["architecture"], V15_ARCHITECTURE)
        self.assertEqual(load_model(prefix.with_suffix(".pt"), torch.device("cpu")).model_version, "15")
