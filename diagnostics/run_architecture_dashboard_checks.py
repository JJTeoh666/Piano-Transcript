"""Focused architecture, benchmark-data and dashboard regression checks."""
import json
from pathlib import Path
import time
import unittest

modules=['tests.test_architecture_catalog','tests.test_web','tests.test_training_improvements']
groups={name:unittest.defaultTestLoader.loadTestsFromName(name) for name in modules}
counts={name:suite.countTestCases() for name,suite in groups.items()}
started=time.perf_counter()
result=unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(groups.values()))
report={'date':'2026-11-03','run':result.testsRun,'failures':len(result.failures),
        'errors':len(result.errors),'skipped':len(result.skipped),
        'elapsed_seconds':round(time.perf_counter()-started,3),'groups':counts}
Path('diagnostics/architecture-dashboard-checks.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
print(json.dumps(report))
raise SystemExit(0 if result.wasSuccessful() else 1)
