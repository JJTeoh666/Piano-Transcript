"""Training dashboard data served by Piano Notes Studio (moved from the old web_app.py dashboard)."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "studio"))

from piano_studio.prefs import Prefs  # noqa: E402
from piano_studio.server import Studio, StudioServer  # noqa: E402


class StudioDashboardFixture:
    """A studio server over a temporary project folder (also used by tests.test_training_improvements)."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.project = Path(self.temp.name)
        (self.project / "checkpoints").mkdir()
        self.studio = Studio(prefs=Prefs(self.project / "prefs.json"), temp_root=self.project, project=self.project)
        self.server = StudioServer(self.studio)
        self.server.start()
        self.base = f"http://127.0.0.1:{self.server.port}"

    def tearDown(self):
        self.server.stop()
        self.studio.close()
        self.temp.cleanup()

    def request(self, path, body=None, method="GET", headers=None, raw=False, token=True):
        options = dict(headers or {})
        if token:
            options.setdefault("X-Studio-Token", self.studio.token)
        if isinstance(body, dict):
            body = json.dumps(body).encode()
            options["Content-Type"] = "application/json"
        with urlopen(Request(self.base + path, data=body, headers=options, method=method), timeout=30) as response:
            content = response.read()
            return (response.status, dict(response.headers), content) if raw else json.loads(content)


class DashboardTest(StudioDashboardFixture, unittest.TestCase):
    def test_bytedance_reference_matches_full_report_inputs(self):
        directory = self.project / "diagnostics" / "comparisons" / "all-models"
        directory.mkdir(parents=True)
        path = directory / "comparison.json"
        reference_path = directory / "bytedance-reference.json"
        inputs = {"validation_files": ["recording.wav"],
                  "validation_fingerprints": {"recording.wav": "frozen", "recording.mid": "frozen"}}
        report = dict(inputs, mode="full_recordings", runs=[])
        path.write_text(json.dumps(report), encoding="utf-8")
        reference = dict(inputs, name="ByteDance", metrics={"note_f1": .8})
        reference_path.write_text(json.dumps(reference), encoding="utf-8")
        self.assertEqual(self.request("/api/dash/training")["benchmarks"][0]["bytedance_reference"], reference)

        for changes in ({"mode": "smoke"}, {"validation_fingerprints": {"recording.wav": "different"}}):
            path.write_text(json.dumps(dict(report, **changes)), encoding="utf-8")
            self.assertNotIn("bytedance_reference", self.request("/api/dash/training")["benchmarks"][0])

        path.write_text(json.dumps(report), encoding="utf-8")
        reference_path.write_text("{", encoding="utf-8")
        snapshot = self.request("/api/dash/training")
        self.assertEqual(snapshot["warnings"], [])
        self.assertNotIn("bytedance_reference", snapshot["benchmarks"][0])

        # A sibling full-recording report inherits the all-models reference when fingerprints match.
        reference_path.write_text(json.dumps(reference), encoding="utf-8")
        sibling = self.project / "diagnostics" / "comparisons" / "v15.3-6s-crop-min20ms"
        sibling.mkdir(parents=True)
        (sibling / "comparison.json").write_text(json.dumps(report), encoding="utf-8")
        by_id = {b["report_id"]: b for b in self.request("/api/dash/training")["benchmarks"]}
        self.assertEqual(by_id["v15.3-6s-crop-min20ms"]["bytedance_reference"], reference)

    def test_training_etag_answers_not_modified(self):
        status, headers, _ = self.request("/api/dash/training", raw=True)
        self.assertEqual(status, 200)
        with self.assertRaises(HTTPError) as caught:
            self.request("/api/dash/training", headers={"If-None-Match": headers["ETag"]})
        self.assertEqual(caught.exception.code, 304)

    def test_colab_catalog_comes_from_the_project_readme(self):
        (self.project / "README.md").write_bytes((ROOT / "README.md").read_bytes())
        catalog = self.request("/api/dash/colab-commands")
        versions = {recipe["version"]: recipe for recipe in catalog["versions"]}
        self.assertLess(list(versions).index("V12.10"), list(versions).index("V12.9"))
        self.assertEqual(len(catalog["setup"]), 3)
        fresh = versions["V15.3"]["cells"][1]["code"]
        self.assertTrue(fresh.startswith("!python -u -m piano_ml train "))
        self.assertIn("--model-version 15.3", fresh)
        self.assertTrue(versions["V12.8"]["adapted"])

    def test_architecture_list_and_unknown_model(self):
        listing = self.request("/api/dash/architectures")
        self.assertIn("models", listing)
        with self.assertRaises(HTTPError) as caught:
            self.request("/api/dash/architectures/no-such-model")
        self.assertEqual(caught.exception.code, 404)
        with self.assertRaises(HTTPError) as caught:
            self.request("/api/dash/nothing-here")
        self.assertEqual(caught.exception.code, 404)

    def test_requests_need_the_token_a_local_host_and_a_local_origin(self):
        for headers, token in (({}, False), ({"Host": "example.com"}, True),
                               ({"Origin": "https://piano.example.test"}, True)):
            with self.subTest(headers=headers, token=token), self.assertRaises(HTTPError) as caught:
                self.request("/api/dash/training", headers=headers, token=token)
            self.assertEqual(caught.exception.code, 403)
        headers = self.request("/api/dash/training", raw=True)[1]
        self.assertNotIn("Access-Control-Allow-Origin", headers)
        self.assertEqual(self.request("/api/dash/training", headers={"Origin": "http://localhost:5173"}, raw=True)[0], 200)


if __name__ == "__main__":
    unittest.main()
