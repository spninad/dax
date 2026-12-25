"""Local file-backed loggers (JSONL and CSV)."""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from dax.loggers.base import HistogramData, Logger


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


class JSONLLogger(Logger):
    """Appends scalar metrics, histograms, and hyperparameters as JSON lines."""

    def __init__(self, save_dir: str | Path, filename: str = "metrics.jsonl") -> None:
        self.save_dir = Path(save_dir).resolve()
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.save_dir / filename
        self.hparams_path = self.save_dir / "hparams.json"
        self._fh = self.path.open("a", encoding="utf-8")

    def log_metrics(self, metrics: Mapping[str, float], step: int) -> None:
        record = {"step": int(step), **{k: float(v) for k, v in metrics.items()}}
        self._fh.write(json.dumps(record, default=_json_default) + "\n")

    def log_hyperparams(self, params: Mapping[str, Any]) -> None:
        self.hparams_path.write_text(
            json.dumps(dict(params), indent=2, default=_json_default),
            encoding="utf-8",
        )

    def log_histogram(self, name: str, data: HistogramData | Any, step: int) -> None:
        if isinstance(data, HistogramData):
            payload = {
                "counts": np.asarray(data.counts).tolist(),
                "bin_edges": np.asarray(data.bin_edges).tolist(),
            }
        else:
            counts, edges = np.histogram(np.asarray(data))
            payload = {"counts": counts.tolist(), "bin_edges": edges.tolist()}
        record = {"step": int(step), "histogram": name, **payload}
        self._fh.write(json.dumps(record, default=_json_default) + "\n")

    def flush(self) -> None:
        if not self._fh.closed:
            self._fh.flush()

    def finalize(self, status: str = "success") -> None:
        del status
        if not self._fh.closed:
            self._fh.flush()
            self._fh.close()


class CSVLogger(Logger):
    """Writes scalar metrics to a CSV file, expanding columns dynamically as needed."""

    def __init__(self, save_dir: str | Path, filename: str = "metrics.csv") -> None:
        self.save_dir = Path(save_dir).resolve()
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.save_dir / filename
        self.hparams_path = self.save_dir / "hparams.json"
        self._fieldnames: list[str] = ["step"]
        self._rows: list[dict[str, Any]] = []
        self._dirty = False

    def log_metrics(self, metrics: Mapping[str, float], step: int) -> None:
        row: dict[str, Any] = {"step": int(step)}
        for k, v in metrics.items():
            if k not in self._fieldnames:
                self._fieldnames.append(k)
            row[k] = float(v)
        self._rows.append(row)
        self._dirty = True

    def log_hyperparams(self, params: Mapping[str, Any]) -> None:
        self.hparams_path.write_text(
            json.dumps(dict(params), indent=2, default=_json_default),
            encoding="utf-8",
        )

    def flush(self) -> None:
        if not self._dirty:
            return
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        with tmp.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=self._fieldnames)
            writer.writeheader()
            writer.writerows(self._rows)
        tmp.replace(self.path)
        self._dirty = False

    def finalize(self, status: str = "success") -> None:
        del status
        self.flush()
