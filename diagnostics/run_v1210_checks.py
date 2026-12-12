"""V12.10 and focused training, timing, inference and UI regressions."""
import json
from pathlib import Path
import tempfile
import time
import unittest

def main():
    import torch
    torch.set_num_threads(2)
    names=['tests.test_v1210_model','tests.test_v1210_pipeline','tests.test_v1210_inference',
           'tests.test_architecture_catalog','tests.test_v122_model','tests.test_v122_pipeline',
           'tests.test_v137_model','tests.test_v137_pipeline','tests.test_v137_inference',
           'tests.test_v123_decode','tests.test_v128_decode','tests.test_fixed_threshold_training',
           'tests.test_threshold_evaluation','tests.test_inference_overlap','tests.test_quiet_normalization',
           'tests.test_quiet_inference','tests.test_app_normalization','tests.test_training_improvements','tests.test_web']
    groups={name:unittest.defaultTestLoader.loadTestsFromName(name) for name in names}
    counts={name:suite.countTestCases() for name,suite in groups.items()}
    started=time.perf_counter()
    previous=tempfile.tempdir
    with tempfile.TemporaryDirectory(prefix='v1210-checks-',dir=Path('diagnostics').resolve()) as folder:
        try:
            tempfile.tempdir=folder
            result=unittest.TextTestRunner(verbosity=1).run(unittest.TestSuite(groups.values()))
        finally:
            tempfile.tempdir=previous
    report=dict(date='2026-11-03',run=result.testsRun,failures=len(result.failures),errors=len(result.errors),
                skipped=len(result.skipped),elapsed_seconds=round(time.perf_counter()-started,3),groups=counts)
    Path('diagnostics/v1210-cpu-checks.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report),flush=True)
    raise SystemExit(0 if result.wasSuccessful() else 1)

if __name__=='__main__':main()
