"""Provider-independent logging interfaces and rich media containers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class HistogramData:
    """Precomputed histogram (counts and bin edges) ready for host logging."""

    counts: np.ndarray
    bin_edges: np.ndarray


@dataclass(frozen=True)
class ImageData:
    """Image media payload for experiment tracking."""

    data: Any
    caption: str | None = None


@dataclass(frozen=True)
class VideoData:
    """Video media payload for experiment tracking."""

    data: Any
    fps: int = 4
    caption: str | None = None


@dataclass(frozen=True)
class TableData:
    """Tabular media payload for experiment tracking."""

    columns: Sequence[str]
    rows: Sequence[Sequence[Any]]


class Logger(ABC):
    """Base interface for Dax experiment tracking backends."""

    @abstractmethod
    def log_metrics(self, metrics: Mapping[str, float], step: int) -> None:
        """Log scalar metrics at ``step``."""

    @abstractmethod
    def log_hyperparams(self, params: Mapping[str, Any]) -> None:
        """Log resolved configuration / hyperparameters."""

    def log_histogram(self, name: str, data: HistogramData | Any, step: int) -> None:
        """Log a histogram distribution (optional)."""

    def log_media(self, name: str, media: ImageData | VideoData | TableData, step: int) -> None:
        """Log rich media (image, video, or table; optional)."""

    def log_artifact(
        self,
        path: str | Path,
        *,
        name: str | None = None,
        artifact_type: str = "model",
        aliases: Sequence[str] | None = None,
    ) -> None:
        """Upload or record a file/directory artifact (optional)."""

    def define_metric(
        self,
        name: str,
        *,
        step_metric: str | None = None,
        summary: str | None = None,
    ) -> None:
        """Declare metric step axis or summary behavior (optional)."""

    def flush(self) -> None:
        """Flush buffered logs."""

    def finalize(self, status: str = "success") -> None:
        """Finalize the logging session cleanly."""


class LoggerCollection(Logger):
    """Fan-out logger forwarding every call to multiple simultaneous backends."""

    def __init__(self, loggers: Sequence[Logger]) -> None:
        self.loggers = list(loggers)

    def log_metrics(self, metrics: Mapping[str, float], step: int) -> None:
        if not metrics:
            return
        for logger in self.loggers:
            logger.log_metrics(metrics, step)

    def log_hyperparams(self, params: Mapping[str, Any]) -> None:
        for logger in self.loggers:
            logger.log_hyperparams(params)

    def log_histogram(self, name: str, data: HistogramData | Any, step: int) -> None:
        for logger in self.loggers:
            logger.log_histogram(name, data, step)

    def log_media(self, name: str, media: ImageData | VideoData | TableData, step: int) -> None:
        for logger in self.loggers:
            logger.log_media(name, media, step)

    def log_artifact(
        self,
        path: str | Path,
        *,
        name: str | None = None,
        artifact_type: str = "model",
        aliases: Sequence[str] | None = None,
    ) -> None:
        for logger in self.loggers:
            logger.log_artifact(path, name=name, artifact_type=artifact_type, aliases=aliases)

    def define_metric(
        self,
        name: str,
        *,
        step_metric: str | None = None,
        summary: str | None = None,
    ) -> None:
        for logger in self.loggers:
            logger.define_metric(name, step_metric=step_metric, summary=summary)

    def flush(self) -> None:
        for logger in self.loggers:
            logger.flush()

    def finalize(self, status: str = "success") -> None:
        for logger in self.loggers:
            logger.finalize(status)


def coerce_logger(logger: Logger | Sequence[Logger] | bool | None) -> Logger:
    """Normalize a ``Trainer`` / ``Fabric`` logger argument into a single ``Logger``."""
    from dax.loggers.noop import NoOpLogger

    if logger is None or logger is False:
        return NoOpLogger()
    if logger is True:
        from dax.loggers.console import ConsoleLogger

        return ConsoleLogger()
    if isinstance(logger, Logger):
        return logger
    if isinstance(logger, Sequence):
        items = list(logger)
        if not items:
            return NoOpLogger()
        if len(items) == 1:
            return items[0]
        return LoggerCollection(items)
    raise TypeError(f"Invalid logger type: {type(logger).__name__}")
