"""No-op logger backend."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dax.loggers.base import Logger


class NoOpLogger(Logger):
    """Discards all logged metrics, histograms, media, and hyperparameters."""

    def log_metrics(self, metrics: Mapping[str, float], step: int) -> None:
        del metrics, step

    def log_hyperparams(self, params: Mapping[str, Any]) -> None:
        del params
