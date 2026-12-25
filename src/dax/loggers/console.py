"""Console logger backend."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TextIO

from dax.loggers.base import Logger


class ConsoleLogger(Logger):
    """Prints compact scalar metrics to stdout or a provided text stream."""

    def __init__(self, *, stream: TextIO | None = None, prefix: str = "") -> None:
        self.stream = stream
        self.prefix = prefix

    def log_metrics(self, metrics: Mapping[str, float], step: int) -> None:
        if not metrics:
            return
        parts = [f"{k}={v:.4g}" for k, v in sorted(metrics.items())]
        head = f"{self.prefix}step={step}" if not self.prefix else f"[{self.prefix}] step={step}"
        print(f"{head} | {' '.join(parts)}", file=self.stream, flush=True)

    def log_hyperparams(self, params: Mapping[str, Any]) -> None:
        if not params:
            return
        head = f"[{self.prefix}] " if self.prefix else ""
        print(f"{head}hparams: {dict(params)}", file=self.stream, flush=True)
