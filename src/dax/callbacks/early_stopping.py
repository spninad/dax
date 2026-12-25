"""Stateful EarlyStopping callback with checkpoint persistence."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Literal

from dax.callbacks.base import Callback


class EarlyStopping(Callback):
    """Stops training when a monitored metric stops improving."""

    priority = 40

    def __init__(
        self,
        monitor: str,
        *,
        min_delta: float = 0.0,
        patience: int = 3,
        mode: Literal["min", "max"] = "min",
        strict: bool = False,
        check_finite: bool = True,
        stopping_threshold: float | None = None,
        divergence_threshold: float | None = None,
        check_on_train_epoch_end: bool = False,
    ) -> None:
        if mode not in ("min", "max"):
            raise ValueError(f"EarlyStopping mode must be 'min' or 'max', got {mode!r}")
        if patience < 0:
            raise ValueError(f"EarlyStopping patience must be >= 0, got {patience}")
        self.monitor = monitor
        self.min_delta = float(min_delta)
        self.patience = int(patience)
        self.mode = mode
        self.strict = bool(strict)
        self.check_finite = bool(check_finite)
        self.stopping_threshold = stopping_threshold
        self.divergence_threshold = divergence_threshold
        self.check_on_train_epoch_end = check_on_train_epoch_end

        self.wait_count: int = 0
        self.stopped_epoch: int = 0
        self.best_score: float = math.inf if mode == "min" else -math.inf
        self.should_stop: bool = False

    def _is_improvement(self, current: float) -> bool:
        if self.mode == "min":
            return current < (self.best_score - self.min_delta)
        return current > (self.best_score + self.min_delta)

    def _check(self, runner: Any) -> None:
        if getattr(runner, "_in_sanity_check", False):
            return
        metrics, metric_steps = runner.current_metrics_with_steps()
        step = int(runner.global_step)
        if self.monitor not in metrics:
            if self.strict:
                raise RuntimeError(
                    f"EarlyStopping monitored metric {self.monitor!r} not found. "
                    f"Available: {sorted(metrics)}"
                )
            return
        if self.monitor in metric_steps and metric_steps[self.monitor] != step:
            return
        current = float(metrics[self.monitor])
        if self.check_finite and not math.isfinite(current):
            self.should_stop = True
            self.stopped_epoch = int(runner.current_epoch)
            runner.should_stop = True
            return
        if self.divergence_threshold is not None:
            diverged = (
                current > self.divergence_threshold
                if self.mode == "min"
                else current < self.divergence_threshold
            )
            if diverged:
                self.should_stop = True
                self.stopped_epoch = int(runner.current_epoch)
                runner.should_stop = True
                return
        if self.stopping_threshold is not None:
            reached = (
                current <= self.stopping_threshold
                if self.mode == "min"
                else current >= self.stopping_threshold
            )
            if reached:
                self.best_score = current
                self.should_stop = True
                self.stopped_epoch = int(runner.current_epoch)
                runner.should_stop = True
                return

        if self._is_improvement(current):
            self.best_score = current
            self.wait_count = 0
        else:
            self.wait_count += 1
            if self.wait_count >= self.patience:
                self.should_stop = True
                self.stopped_epoch = int(runner.current_epoch)
                runner.should_stop = True

    def on_validation_end(self, runner: Any, module: Any) -> None:
        del module
        if not self.check_on_train_epoch_end:
            self._check(runner)

    def on_train_epoch_end(self, runner: Any, module: Any) -> None:
        del module
        if self.check_on_train_epoch_end:
            self._check(runner)

    def state_dict(self) -> dict[str, Any]:
        return {
            "wait_count": self.wait_count,
            "stopped_epoch": self.stopped_epoch,
            "best_score": self.best_score,
            "should_stop": self.should_stop,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.wait_count = int(state["wait_count"])
        self.stopped_epoch = int(state["stopped_epoch"])
        self.best_score = float(state["best_score"])
        self.should_stop = bool(state["should_stop"])
