"""Piano Notes Studio (studio/): session logic, local server API, jobs and preferences."""

import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "studio"))

from piano_studio.jobs import EventBus, Jobs  # noqa: E402
from piano_studio.prefs import Prefs  # noqa: E402
from piano_studio.server import Studio, StudioServer  # noqa: E402
from piano_studio.session import Session, StudioError, list_models  # noqa: E402

RESULT = ROOT / "diagnostics" / "browser-pytorch-result.json"
AUDIO = ROOT / "diagnostics" / "browser-clip.wav"
DEMO_MODEL = ROOT / "checkpoints" / "piano-demo.pt"


def wait_for(predicate, timeout=60.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        value = predicate()
        if value:
            return value
        time.sleep(0.05)
    raise AssertionError("timed out")


@unittest.skipUnless(RESULT.is_file() and AUDIO.is_file(), "sample result missing")
class SessionTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.session = Session(Path(self.temp.name))
        self.session.open_result(RESULT)

    def tearDown(self):
        self.session.close()
        self.temp.cleanup()

    def test_open_result_sets_recording_and_kind(self):
        self.assertEqual(self.session.recording, AUDIO.resolve())
        self.assertIn("own", self.session.results)
        state = self.session.state()
        self.assertEqual(state["results"]["own"]["summary"]["notes"], 21)
        self.assertEqual(len(state["recording"]["envelope"]["times"]), len(state["recording"]["envelope"]["peaks"]))

    def test_settings_map_to_score_settings(self):
        self.session.suggestion("own")
        settings = self.session.settings("own", {"bpm": 90, "key": "G major", "time": "6/8", "offset": 0.25,
                                                 "grid": "16th", "split": 55, "refit": "iterative"})
        self.assertEqual((settings.bpm, settings.key_fifths, settings.mode), (90.0, 1, "major"))
        self.assertEqual(settings.time_signature, (6, 8))
        self.assertEqual((settings.grid, settings.hand_split, settings.beat_refit), ("16th", 55, "iterative"))
        self.assertTrue(settings.beat_times)  # follow_beats defaults on and uses the detected beats
        self.assertFalse(self.session.settings("own", {"follow_beats": False}).beat_times)
        self.assertEqual(settings.title, "browser-clip")

    def test_invalid_settings_raise_readable_error(self):
        with self.assertRaises(StudioError):
            self.session.settings("own", {"bpm": 5})
        with self.assertRaises(StudioError):
            self.session.settings("own", {"time": "5/4"})

    def test_tick_table_matches_score_time_map(self):
        suggestion = self.session.suggestion("own")
        values = {key: suggestion[key] for key in ("bpm", "offset", "key", "time")}
        payload = self.session.sheet_payload("own", values)
        score = self.session.score("own", values)
        self.assertIn("<score-partwise", payload["musicxml"])
        self.assertEqual(payload["first_tick"], payload["measures"][0][0])
        for (start, length), (following, _) in zip(payload["measures"], payload["measures"][1:]):
            self.assertEqual(start + length, following)  # contiguous: qstamp = (tick - first) / 24
        ticks, seconds = payload["tick_table"]["ticks"], payload["tick_table"]["seconds"]
        self.assertTrue(all(b > a for a, b in zip(seconds, seconds[1:])))
        for tick in (ticks[3], ticks[len(ticks) // 2], ticks[-5]):
            self.assertAlmostEqual(seconds[ticks.index(tick)], score.tick_seconds(tick), places=3)

    def test_score_is_cached_per_settings(self):
        self.session.suggestion("own")
        first = self.session.score("own", {"bpm": 100})
        self.assertIs(first, self.session.score("own", {"bpm": 100}))
        self.assertIsNot(first, self.session.score("own", {"bpm": 101}))

    def test_shift_downbeat_moves_one_beat(self):
        self.session.suggestion("own")
        offset = self.session.shift_downbeat("own", {"bpm": 120, "offset": 1.0, "follow_beats": False}, 1)
        self.assertAlmostEqual(offset, 1.5, places=3)

    def test_save_result_round_trips(self):
        from piano_ml.viewer import read_prediction

        path = Path(self.temp.name) / "saved.json"
        self.session.save_result("own", path)
        self.assertEqual(read_prediction(path)["notes"], read_prediction(RESULT)["notes"])

    def test_exports_write_files(self):
        self.session.suggestion("own")
        for fmt, suffix, magic in (("musicxml", ".musicxml", b"<?xml"), ("midi", ".mid", b"MThd"), ("pdf", ".pdf", b"%PDF")):
            path = self.session.export_score("own", {}, fmt, Path(self.temp.name) / f"score{suffix}")
            self.assertEqual(path.read_bytes()[:len(magic)], magic)

    def test_wav_check_rejects_other_files(self):
        with self.assertRaises(StudioError):
            self.session.set_recording(RESULT)


class ModelListTest(unittest.TestCase):
    def test_models_are_ranked_newest_first(self):
        models = list_models()
        if len(models) < 2:
            self.skipTest("no checkpoints")
        ranks = [model["rank"] for model in models]
        self.assertEqual(ranks, sorted(ranks))


class PrefsTest(unittest.TestCase):
    def test_merge_and_recent(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "prefs.json"
            prefs = Prefs(path)
            prefs.update({"view": {"zoom": 130}})
            prefs.add_recent("C:/a.wav", "audio")
            prefs.add_recent("C:/b.json", "result")
            prefs.add_recent("C:/a.wav", "audio")
            again = Prefs(path).get()
            self.assertEqual(again["view"]["zoom"], 130)
            self.assertTrue(again["view"]["pedal_marks"])  # defaults kept alongside saved values
            self.assertEqual([item["path"] for item in again["recent"]], ["C:/a.wav", "C:/b.json"])


class JobsTest(unittest.TestCase):
    def test_progress_cancel_and_one_job_per_group(self):
        bus = EventBus()
        events = bus.subscribe()
        jobs = Jobs(bus)
        started = threading.Event()

        def work(job, progress):
            started.set()
            for step in range(1000):
                progress(step, 1000)
                time.sleep(0.005)
            return {"finished": True}

        job = jobs.start("analysis", "transcribe", "Analyzing", work)
        started.wait(2)
        with self.assertRaises(RuntimeError):
            jobs.start("analysis", "bytedance", "Other", work)
        self.assertTrue(jobs.cancel(job.id))
        job.thread.join(5)
        seen = []
        while not events.empty():
            seen.append(events.get_nowait())
        self.assertEqual(seen[0]["state"], "started")
        self.assertIn("progress", {event["state"] for event in seen})
        self.assertEqual(seen[-1]["state"], "cancelled")
        self.assertIsNone(jobs.running("analysis"))

    def test_errors_are_reported(self):
        bus = EventBus()
        events = bus.subscribe()
        jobs = Jobs(bus)

        def work(job, progress):
            raise ValueError("bad input")

        job = jobs.start("x", "render", "Rendering", work)
        job.thread.join(5)
        last = [events.get_nowait() for _ in range(events.qsize())][-1]
        self.assertEqual((last["state"], last["error"]), ("error", "bad input"))


@unittest.skipUnless(RESULT.is_file() and AUDIO.is_file(), "sample result missing")
class ServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        os.environ["PIANO_STUDIO_HOME"] = cls.temp.name
        cls.studio = Studio(prefs=Prefs(Path(cls.temp.name) / "prefs.json"), temp_root=Path(cls.temp.name))
        cls.server = StudioServer(cls.studio)
        cls.server.start()
        cls.base = f"http://127.0.0.1:{cls.server.port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.stop()
        cls.studio.close()
        os.environ.pop("PIANO_STUDIO_HOME", None)
        cls.temp.cleanup()

    def call(self, name, body=None, token=None, headers=None):
        request = urllib.request.Request(
            f"{self.base}/api/{name}", data=json.dumps(body or {}).encode(), method="POST",
            headers={"X-Studio-Token": token if token is not None else self.studio.token,
                     "Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read() or b"{}")

    def test_token_and_host_are_required(self):
        self.assertEqual(self.call("state", token="wrong")[0], 403)
        self.assertEqual(self.call("state", headers={"Host": "evil.example:80"})[0], 403)
        status, state = self.call("state")
        self.assertEqual(status, 200)
        self.assertIn("models", state)

    def test_unknown_action_and_bad_values(self):
        self.assertEqual(self.call("does_not_exist")[0], 404)
        self.assertEqual(self.call("open_path", {"path": "Z:/missing.wav"})[0], 400)

    def test_open_build_and_media(self):
        status, opened = self.call("open_path", {"path": str(RESULT)})
        self.assertEqual(status, 200, opened)
        self.assertEqual(opened["opened"], "result")
        status, suggested = self.call("sheet_suggest", {"kind": "own"})
        self.assertEqual(status, 200, suggested)
        values = {key: suggested["suggestion"][key] for key in ("bpm", "offset", "key", "time")}
        status, built = self.call("sheet_build", {"kind": "own", "seq": 1, "settings": values})
        self.assertEqual(status, 200, built)
        self.assertIn("<score-partwise", built["sheet"]["musicxml"])

        request = urllib.request.Request(f"{self.base}/media/recording?t={self.studio.token}", headers={"Range": "bytes=0-11"})
        with urllib.request.urlopen(request) as response:
            self.assertEqual(response.status, 206)
            self.assertEqual(response.read(), AUDIO.read_bytes()[:12])
        with self.assertRaises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(f"{self.base}/media/recording")
        self.assertEqual(caught.exception.code, 403)
        with self.assertRaises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(f"{self.base}/media/..%2f..%2fREADME.md?t={self.studio.token}")
        self.assertEqual(caught.exception.code, 404)

    def test_only_the_newest_queued_build_runs(self):
        self.call("open_path", {"path": str(RESULT)})
        self.call("sheet_suggest", {"kind": "own"})
        results = {}
        lock = self.studio._build_lock["own"]
        lock.acquire()
        try:
            def build(seq, bpm):
                results[seq] = self.call("sheet_build", {"kind": "own", "seq": seq, "settings": {"bpm": bpm}})[1]

            first = threading.Thread(target=build, args=(1, 100))
            first.start()
            wait_for(lambda: self.studio._build_seq.get("own", 0) >= 1 and first.is_alive())
            arrivals = self.studio._build_seq["own"]
            second = threading.Thread(target=build, args=(2, 110))
            second.start()
            wait_for(lambda: self.studio._build_seq["own"] > arrivals)
        finally:
            lock.release()
        first.join(30)
        second.join(30)
        self.assertTrue(results[1].get("stale"))
        self.assertIn("sheet", results[2])

    def test_static_files_never_leave_the_web_folder(self):
        from piano_studio import WEB_DIST

        if not (WEB_DIST / "index.html").is_file():
            self.skipTest("web UI not built")
        with urllib.request.urlopen(f"{self.base}/../piano_studio/server.py") as response:
            self.assertIn(b"<div id=\"root\">", response.read())

    @unittest.skipUnless(DEMO_MODEL.is_file(), "demo checkpoint missing")
    def test_transcribe_job_reports_result(self):
        events = self.studio.bus.subscribe()
        try:
            self.call("open_path", {"path": str(AUDIO)})
            status, reply = self.call("transcribe", {"model": str(DEMO_MODEL), "device": "cpu", "overlap": 0})
            self.assertEqual(status, 200, reply)
            job_id = reply["job"]["id"]
            final = None
            end = time.monotonic() + 240
            while time.monotonic() < end and final is None:
                event = events.get(timeout=240)
                if event.get("type") == "job" and event["id"] == job_id and event["state"] in ("done", "error", "cancelled"):
                    final = event
            self.assertIsNotNone(final)
            self.assertEqual(final["state"], "done", final.get("error"))
            self.assertEqual(final["result"]["kind"], "own")
            self.assertEqual(len(final["result"]["result"]["notes"]["pitch"]), final["result"]["result"]["summary"]["notes"])
        finally:
            self.studio.bus.unsubscribe(events)


if __name__ == "__main__":
    unittest.main()
