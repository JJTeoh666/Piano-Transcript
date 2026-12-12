"""Check V13.5 and all previously verified model, training, inference and app behavior."""

import json
import tempfile
import time
import unittest
from pathlib import Path

import torch


def main():
    torch.set_num_threads(2)
    baseline = json.loads(Path("diagnostics/quiet-normalization-checks.json").read_text())
    modules = ["tests.test_v135_model", "tests.test_v135_inference", "tests.test_v135_pipeline",
               *baseline["groups"]]
    loader = unittest.TestLoader()
    groups = {module: loader.loadTestsFromName(module) for module in modules}
    counts = {module: suite.countTestCases() for module, suite in groups.items()}
    started = time.perf_counter()
    previous_tempdir = tempfile.tempdir
    with tempfile.TemporaryDirectory(prefix="quiet-checks-", dir=Path("diagnostics").resolve()) as directory:
        try:
            tempfile.tempdir = directory
            result = unittest.TextTestRunner(verbosity=1).run(unittest.TestSuite(groups.values()))
        finally:
            tempfile.tempdir = previous_tempdir
    report = {"date": "2026-10-30", "run": result.testsRun,
              "failures": len(result.failures), "errors": len(result.errors), "skipped": len(result.skipped),
              "elapsed_seconds": round(time.perf_counter() - started, 3), "groups": counts}
    Path("diagnostics/v135-cpu-checks.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    main()
