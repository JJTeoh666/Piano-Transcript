"""Read-only training dashboard data (Training, Benchmarks, Models, Colab sections of the app).

Moved here from the old ``piano_ml/web.py`` dashboard server. Nothing here trains, runs models on
audio or writes files; model inspection runs on the CPU in a subprocess (``architecture_catalog``).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import PROJECT


class DashboardError(Exception):
    def __init__(self, status: int, message: str, retry_after: int | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after


class Dashboard:
    def __init__(self, project: Path = PROJECT) -> None:
        self.project = Path(project).resolve()
        self._training = None
        self._architectures = None

    @property
    def training_logs(self):
        if self._training is None:
            from piano_ml.training_logs import TrainingLogIndex

            self._training = TrainingLogIndex(self.project)
        return self._training

    @property
    def architectures(self):
        if self._architectures is None:
            from piano_ml.architecture_catalog import ArchitectureCatalog

            self._architectures = ArchitectureCatalog(self.project)
        return self._architectures

    def training(self, if_none_match: str | None = None) -> tuple[int, bytes, str]:
        """(status, body, etag). The ETag ignores ``checked_at`` so unchanged logs answer 304."""
        snapshot = self.training_logs.snapshot()
        checked = snapshot.pop("checked_at", None)
        encoded = json.dumps(snapshot, allow_nan=False, separators=(",", ":")).encode("utf-8")
        tag = '"' + hashlib.sha256(encoded).hexdigest() + '"'
        if if_none_match == tag:
            return 304, b"", tag
        snapshot["checked_at"] = checked
        return 200, json.dumps(snapshot, allow_nan=False, separators=(",", ":")).encode("utf-8"), tag

    def architecture_list(self) -> dict:
        return self.architectures.snapshot(self.training_logs.snapshot())

    def architecture(self, key: str) -> dict:
        import subprocess

        from piano_ml.architecture_catalog import InspectionBusy

        if not key or "/" in key:
            raise DashboardError(404, "Unknown architecture.")
        catalog = self.architectures
        catalog.snapshot(self.training_logs.snapshot())
        try:
            return catalog.detail(key)
        except KeyError:
            raise DashboardError(404, "Unknown architecture. Refresh the model list.") from None
        except InspectionBusy as error:
            raise DashboardError(409, str(error), retry_after=1) from None
        except subprocess.TimeoutExpired:
            raise DashboardError(504, "CPU inspection exceeded 90 seconds. Choose a smaller configuration or retry.") from None
        except ValueError as error:
            raise DashboardError(400, str(error)) from None

    def colab_commands(self) -> dict:
        from piano_ml.colab_commands import colab_catalog

        readme = self.project / "README.md"
        return colab_catalog(readme.read_text(encoding="utf-8"))
