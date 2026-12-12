"""Incremental, read-only history index. This module never imports PyTorch."""

import hashlib
import json
import math
import re
import threading
from datetime import datetime, timezone
from pathlib import Path

from .architecture_catalog import benchmark_entry_id


def version_key(value):
    match = re.fullmatch(r"(?:V|v)?(\d+(?:\.\d+)*)", str(value))
    return tuple(map(int, match[1].split("."))) if match else ()


def finite(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_safe(v) for v in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


def read_bytedance_reference(path, report):
    fingerprints = report.get('validation_fingerprints')
    if report.get('mode') != 'full_recordings' or not fingerprints:
        return None
    candidates = [path.with_name('bytedance-reference.json')]
    shared = path.parent.parent / 'all-models' / 'bytedance-reference.json'
    if shared != candidates[0]:
        candidates.append(shared)
    for candidate in candidates:
        try:
            reference = json_safe(json.loads(candidate.read_text(encoding='utf-8')))
        except (OSError, ValueError):
            continue
        if (isinstance(reference, dict) and isinstance(reference.get('metrics'), dict)
                and reference.get('validation_files') == report.get('validation_files')
                and reference.get('validation_fingerprints') == fingerprints):
            return reference
    return None


class HistoryFile:
    def __init__(self, path):
        self.path = path
        self.offset = 0
        self.pending = b""
        self.rows = []
        self.errors = 0
        self.signature = None
        self.segment = 1
        self.hours = 0
        self.steps = 0
        self.steps_known = True
        self.version = None
        self.last_seed = None
        self.anchor = b""
        self.hours_known = True

    def refresh(self):
        stat = self.path.stat()
        signature = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
        if signature == self.signature:
            return
        if self.signature and (signature[:2] != self.signature[:2] or stat.st_size < self.offset
                               or (stat.st_size <= self.offset and signature != self.signature)):
            self.__init__(self.path)
        with self.path.open("rb") as stream:
            if self.offset:
                stream.seek(max(0, self.offset - len(self.anchor)))
                if stream.read(len(self.anchor)) != self.anchor:
                    self.__init__(self.path)
            stream.seek(self.offset)
            data = self.pending + stream.read()
            self.offset = stream.tell()
            stream.seek(max(0, self.offset - 64))
            self.anchor = stream.read(64)
        lines = data.split(b"\n")
        self.pending = lines.pop()
        for line in lines:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                self.add(record)
            except (ValueError, TypeError, KeyError, AttributeError):
                self.errors += 1
        self.signature = signature

    def add(self, record):
        epoch = finite(record.get("epoch"))
        validation = record.get("validation")
        if epoch is None or not isinstance(validation, dict):
            raise ValueError("Expected a completed epoch and validation object")
        version = str(record.get("model_version", ""))
        if not version_key(version):
            match = re.search(r"piano-v(\d+(?:\.\d+)*)", self.path.name)
            version = match[1] if match else ""
        if not version_key(version):
            return
        self.version = version
        seed = record.get("seed")
        if self.rows and (epoch <= self.rows[-1]["epoch"] or seed != self.last_seed
                          or version != self.rows[-1]["version"]):
            self.segment += 1
            self.hours = self.steps = 0
            self.steps_known = True
            self.hours_known = True
        self.last_seed = seed
        elapsed = finite(record.get("epoch_seconds"))
        self.hours_known &= elapsed is not None
        self.hours += (elapsed or 0) / 3600
        step = finite(record.get("optimizer_steps"))
        self.steps_known &= step is not None
        self.steps += step or 0
        policy = record.get("event_policy", validation.get("event_policy", {})) or {}
        thresholds = record.get("fixed_thresholds")
        current = validation.get("thresholds", {})
        mode = "fixed" if thresholds is not None or record.get("calibration_search") == "fixed" else "learned/legacy"
        row = {"epoch": epoch, "version": version, "segment": self.segment, "seed": seed,
               "training_profile": record.get("training_profile", "legacy"),
               "initialization": json_safe(record.get("initialization") or (record.get("training_config") or {}).get("initialization")),
               "augmentation_policy": json_safe(record.get("augmentation_policy")),
               "gain_stats": json_safe(record.get("gain_stats")),
               "orthogonal_regularization": json_safe(record.get("orthogonal_regularization")),
               "train_orthogonal_loss": finite(record.get("train_orthogonal_loss")),
               "train_supervised_loss": finite(record.get("train_supervised_loss")),
               "train_loss_components": json_safe(record.get("train_loss_components")),
               "hours": self.hours if self.hours_known else None, "updates": self.steps if self.steps_known else None,
               "target_mode": policy.get("event_target_mode", "binary_two_frame"),
               "threshold_policy": mode, "thresholds": json_safe(current),
               "lr": finite(record.get("lr")), "train_frame_bce": finite(record.get("train_frame_bce"))}
        for key in ("frame_bce", "loss", "avgf_loss", "onset_f1", "note_f1", "precision", "recall"):
            row[key] = finite(validation.get(key))
        for section in ("timing", "pedal_metrics", "head_losses", "loss_components"):
            row[section] = json_safe(validation.get(section))
        self.rows.append(row)

    def snapshot(self):
        return {"id": hashlib.sha256(str(self.path).encode()).hexdigest()[:20],
                "name": self.path.name.removesuffix(".history.jsonl"), "version": self.version,
                "updated_at": datetime.fromtimestamp(self.path.stat().st_mtime, timezone.utc).isoformat(),
                "revision": str(self.signature), "errors": self.errors,
                "pending_bytes": len(self.pending), "initialization": self.rows[-1].get("initialization") if self.rows else None,
                "rows": list(self.rows)}


class TrainingLogIndex:
    def __init__(self, project):
        self.project = Path(project).resolve()
        self.files = {}
        self.lock = threading.RLock()

    def snapshot(self):
        with self.lock:
            runs, warnings = [], []
            paths = set((self.project / "checkpoints").rglob("*.history.jsonl"))
            for removed in self.files.keys() - paths:
                del self.files[removed]
            for path in sorted(paths):
                try:
                    reader = self.files.setdefault(path, HistoryFile(path))
                    reader.refresh()
                    if version_key(reader.version) >= (12, 2) and reader.rows:
                        run = reader.snapshot()
                        run['name'] = str(path.relative_to(self.project / 'checkpoints')).removesuffix('.history.jsonl').replace('\\', '/')
                        runs.append(run)
                except OSError as error:
                    warnings.append(f"{path.name}: {error.strerror or 'temporarily unavailable'}")
            runs.sort(key=lambda run: (version_key(run["version"]), run["name"]))
            # Only recognized reports inside the benchmark output tree are read.
            reports = []
            for path in sorted((self.project / "diagnostics" / "comparisons").glob("*/comparison.json")):
                try:
                    report = json_safe(json.loads(path.read_text(encoding="utf-8")))
                    if not isinstance(report, dict) or not isinstance(report.get('runs'), list):
                        raise ValueError('Invalid benchmark report')
                    if report.get('superseded_by'):
                        continue
                    report['report_id'] = path.parent.name
                    reference = read_bytedance_reference(path, report)
                    if reference is not None:
                        report['bytedance_reference'] = reference
                    for run in report.get('runs', []):
                        if not isinstance(run, dict):
                            raise ValueError('Invalid benchmark run')
                        run['architecture_id'] = benchmark_entry_id(report['report_id'], run)
                    reports.append(report)
                except (OSError, ValueError):
                    warnings.append(f"Benchmark {path.parent.name} is temporarily unavailable")
            return {"runs": runs, "benchmarks": reports, "warnings": warnings,
                    "checked_at": datetime.now(timezone.utc).isoformat(), "refresh_seconds": 5}
