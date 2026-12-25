"""Timer callback tracking stage durations and enforcing max_time."""

from __future__ import annotations

import datetime as dt
import time
from collections.abc import Mapping
from typing import Any

from dax.callbacks.base import Callback


def _parse_duration(duration: float | dt.timedelta | None) -> float | None:
    if duration is None:
        return None
    if isinstance(duration, dt.timedelta):
        return duration.total_seconds()
    return float(duration)


class Timer(Callback):
    """Tracks training/validation durations and optionally stops after ``duration`` seconds."""

    priority = 10

    def __init__(self, duration: float | dt.timedelta | None = None) -> None:
        self.max_duration_s = _parse_duration(duration)
        self._start_time: float | None = None
        self._offset_s: float = 0.0
        self._val_start: float | None = None
        self.total_val_time_s: float = 0.0

    def time_elapsed(self) -> float:
        if self._start_time is None:
            return self._offset_s
        return self._offset_s + (time.monotonic() - self._start_time)

    def time_remaining(self) -> float | None:
        if self.max_duration_s is None:
            return None
        return max(0.0, self.max_duration_s - self.time_elapsed())

    def on_train_start(self, runner: Any, module: Any) -> None:
        del runner, module
        self._start_time = time.monotonic()

    def on_train_batch_end(
        self, runner: Any, module: Any, outputs: Any, batch: Any, batch_idx: int
    ) -> None:
        del module, outputs, batch, batch_idx
        if self.max_duration_s is not None and self.time_elapsed() >= self.max_duration_s:
            runner.should_stop = True

    def on_validation_start(self, runner: Any, module: Any) -> None:
        del runner, module
        self._val_start = time.monotonic()

    def on_validation_end(self, runner: Any, module: Any) -> None:
        del runner, module
        if self._val_start is not None:
            self.total_val_time_s += time.monotonic() - self._val_start
            self._val_start = None

    def state_dict(self) -> dict[str, Any]:
        return {
            "elapsed_s": self.time_elapsed(),
            "total_val_time_s": self.total_val_time_s,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self._offset_s = float(state.get("elapsed_s", 0.0))
        self.total_val_time_s = float(state.get("total_val_time_s", 0.0))
        self._start_time = time.monotonic()
