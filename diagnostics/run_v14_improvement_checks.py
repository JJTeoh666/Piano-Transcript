"""Bounded V14 release/sampling improvements and legacy regressions; temporary data stays in this workspace."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest


def main():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    temporary = root / 'diagnostics' / 'temp-v14-improvements'
    temporary.mkdir(exist_ok=True)
    tempfile.tempdir = str(temporary)
    modules = sys.argv[1:] or [
        'tests.test_release_hysteresis', 'tests.test_release_integration', 'tests.test_window_sampling',
        'tests.test_sampling_experiments', 'tests.test_duration_study',
        'tests.test_v141_model', 'tests.test_v141_pipeline', 'tests.test_v141_inference', 'tests.test_v141_app',
        'tests.test_v14_model', 'tests.test_v14_pipeline', 'tests.test_v14_inference', 'tests.test_v14_app',
        'tests.test_v1381', 'tests.test_v137_model', 'tests.test_v137_pipeline',
        'tests.test_gradient_accumulation', 'tests.test_fixed_threshold_training',
        'tests.test_threshold_evaluation', 'tests.test_loss_reporting',
        'tests.test_incremental_comparison', 'tests.test_training_improvements',
        'tests.test_architecture_catalog', 'tests.test_inference_overlap',
        'tests.test_quiet_inference', 'tests.test_app_normalization',
        'tests.test_v123_targets', 'tests.test_v123_decode',
        'tests.test_v11_sustain', 'tests.test_v11_playback', 'tests.test_web',
    ]
    suite = unittest.defaultTestLoader.loadTestsFromNames(modules)
    log = io.StringIO()
    started = time.perf_counter()
    with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    (root / 'diagnostics/v14-improvements-checks.log').write_text(log.getvalue(), encoding='utf-8')
    report = dict(date='2026-11-11', modules=modules, tests=result.testsRun,
        passed=result.wasSuccessful(), elapsed_seconds=round(time.perf_counter()-started, 3),
        failures=[{'test': str(test), 'traceback': trace} for test, trace in result.failures],
        errors=[{'test': str(test), 'traceback': trace} for test, trace in result.errors],
        skipped=[{'test': str(test), 'reason': reason} for test, reason in result.skipped],
        long_training_started=False, full_benchmark_started=False, dataset_changed=False)
    gpu = root / 'diagnostics/v14-sampling-preflight.json'
    if gpu.exists():
        report['gpu_check'] = json.loads(gpu.read_text(encoding='utf-8'))
    (root / 'diagnostics/v14-improvements-checks.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__ == '__main__':
    main()
