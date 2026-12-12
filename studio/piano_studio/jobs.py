"""Background jobs with progress and cancel, reported to the front-end as events."""

from __future__ import annotations

import itertools
import queue
import threading
import time
import traceback
from typing import Callable


class EventBus:
    """Fan-out of JSON-able events to every connected front-end (Server-Sent Events)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subscribers: list[queue.Queue] = []

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=1000)
        with self._lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def emit(self, kind: str, **data) -> None:
        event = {"type": kind, **data}
        with self._lock:
            subscribers = list(self._subscribers)
        for q in subscribers:
            try:
                q.put_nowait(event)
            except queue.Full:  # a stalled client; drop rather than block a worker
                pass


class Cancelled(Exception):
    pass


class Job:
    def __init__(self, job_id: int, name: str, label: str) -> None:
        self.id = job_id
        self.name = name
        self.label = label
        self.cancel = threading.Event()
        self.thread: threading.Thread | None = None
        self.done = 0
        self.total = 0
        self.started = time.monotonic()

    def info(self) -> dict:
        return {"id": self.id, "name": self.name, "label": self.label, "done": self.done, "total": self.total}


class Jobs:
    """At most one job per group ("analysis" runs one model at a time); progress is throttled."""

    PROGRESS_INTERVAL = 0.08

    def __init__(self, bus: EventBus) -> None:
        self.bus = bus
        self._ids = itertools.count(1)
        self._lock = threading.Lock()
        self.active: dict[str, Job] = {}  # group -> job

    def running(self, group: str) -> Job | None:
        with self._lock:
            return self.active.get(group)

    def snapshot(self) -> list[dict]:
        with self._lock:
            return [job.info() for job in self.active.values()]

    def start(self, group: str, name: str, label: str, work: Callable[[Job, Callable[[int, int], None]], dict | None],
              *, replace: bool = False) -> Job:
        with self._lock:
            current = self.active.get(group)
            if current is not None:
                if not replace:
                    raise RuntimeError(f"{current.label} is still running. Wait for it or cancel it.")
                current.cancel.set()
            job = Job(next(self._ids), name, label)
            self.active[group] = job
        last = [0.0]

        def progress(done: int, total: int) -> None:
            if job.cancel.is_set():
                raise Cancelled()
            job.done, job.total = int(done), int(total)
            now = time.monotonic()
            if now - last[0] >= self.PROGRESS_INTERVAL or done >= total:
                last[0] = now
                self.bus.emit("job", state="progress", **job.info())

        def run() -> None:
            state, payload, error = "done", None, None
            try:
                payload = work(job, progress)
                if job.cancel.is_set():
                    state = "cancelled"
            except (Cancelled, InterruptedError):
                state = "cancelled"
            except Exception as exc:  # reported to the user; keep the app alive
                state, error = "error", str(exc) or exc.__class__.__name__
                traceback.print_exc()
            with self._lock:
                if self.active.get(group) is job:
                    del self.active[group]
            self.bus.emit("job", state=state, result=payload if state == "done" else None, error=error,
                          seconds=round(time.monotonic() - job.started, 2), **job.info())

        job.thread = threading.Thread(target=run, name=f"job-{name}", daemon=True)
        self.bus.emit("job", state="started", **job.info())
        job.thread.start()
        return job

    def cancel(self, job_id: int | None = None, group: str | None = None) -> bool:
        with self._lock:
            jobs = [job for key, job in self.active.items()
                    if (group is None or key == group) and (job_id is None or job.id == job_id)]
        for job in jobs:
            job.cancel.set()
        return bool(jobs)

    def cancel_all(self) -> None:
        self.cancel()
