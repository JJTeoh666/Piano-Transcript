"""Bounded CPU verification with all temporary files inside this workspace."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

def main():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    temporary_root = root / 'diagnostics' / 'temp-v1381'
    temporary_root.mkdir(exist_ok=True)
    tempfile.tempdir = str(temporary_root)
    modules = sys.argv[1:] or [
        'tests.test_v1381', 'tests.test_gradient_accumulation',
        'tests.test_fixed_threshold_training', 'tests.test_threshold_evaluation',
        'tests.test_incremental_comparison', 'tests.test_architecture_catalog',
        'tests.test_inference_overlap', 'tests.test_quiet_inference', 'tests.test_app_normalization',
    ]
    suite = unittest.defaultTestLoader.loadTestsFromNames(modules)
    log = io.StringIO()
    with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    (root / 'diagnostics' / 'v1381-checks.log').write_text(log.getvalue(), encoding='utf-8')
    report = dict(tests=result.testsRun, passed=result.wasSuccessful(),
                  failures=[{'test': str(t), 'traceback': value} for t,value in result.failures],
                  errors=[{'test': str(t), 'traceback': value} for t,value in result.errors],
                  skipped=[{'test': str(t), 'reason': value} for t,value in result.skipped],
                  gpu_check='Skipped: GPU was active at 16% utilization (565 MiB / 6141 MiB) before verification.',
                  long_training_started=False, full_benchmark_started=False)
    (root / 'diagnostics' / 'v1381-checks.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report, indent=2))
    sys.exit(0 if result.wasSuccessful() else 1)


if __name__ == '__main__':
    main()
