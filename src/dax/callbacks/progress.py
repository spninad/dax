"""Lightweight progress bar callback with optional rich support."""

from __future__ import annotations

import contextlib
import sys
import time
from typing import Any

from dax.callbacks.base import Callback


class ProgressBar(Callback):
    """Displays training progress using stdlib output (or rich when enabled)."""

    priority = 100

    def __init__(self, *, refresh_rate: int = 10, use_rich: bool = False) -> None:
        self.refresh_rate = max(1, int(refresh_rate))
        self.use_rich = use_rich
        self._rich_progress: Any = None
        self._task_id: Any = None
        self._start_time: float = 0.0

    def on_train_start(self, runner: Any, module: Any) -> None:
        del module
        if not runner.fabric.is_global_zero:
            return
        self._start_time = time.monotonic()
        if self.use_rich:
            try:
                from rich.progress import Progress

                total = getattr(runner, "max_steps", None)
                self._rich_progress = Progress()
                self._rich_progress.start()
                self._task_id = self._rich_progress.add_task("Training", total=total)
            except Exception:
                self._rich_progress = None

    def on_train_batch_end(
        self, runner: Any, module: Any, outputs: Any, batch: Any, batch_idx: int
    ) -> None:
        del module, batch, batch_idx
        if not runner.fabric.is_global_zero:
            return
        step = int(runner.global_step)
        if self._rich_progress is not None and self._task_id is not None:
            self._rich_progress.update(self._task_id, completed=step)
            return
        if step % self.refresh_rate != 0:
            return
        elapsed = max(time.monotonic() - self._start_time, 1e-6)
        rate = step / elapsed
        loss_str = ""
        if isinstance(outputs, dict) and "loss" in outputs:
            with contextlib.suppress(Exception):
                loss_str = f" | loss={float(outputs['loss']):.4g}"
        max_steps = getattr(runner, "max_steps", None)
        step_str = f"{step}/{max_steps}" if max_steps is not None else str(step)
        sys.stderr.write(f"\rstep {step_str} ({rate:.1f} step/s){loss_str}")
        sys.stderr.flush()

    def on_train_end(self, runner: Any, module: Any) -> None:
        del module
        if not runner.fabric.is_global_zero:
            return
        if self._rich_progress is not None:
            self._rich_progress.stop()
            self._rich_progress = None
        else:
            sys.stderr.write("\n")
            sys.stderr.flush()
