"""ModelCheckpoint callback integrating CheckpointManager with Trainer lifecycle."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from dax.callbacks.base import Callback, Stage
from dax.checkpointing.manager import CheckpointManager
from dax.checkpointing.policies import (
    KeepEveryNStepsPolicy,
    KeepLastPolicy,
    KeepLatestPolicy,
    KeepPermanentStepsPolicy,
    RetentionPolicy,
    TopKPolicy,
)


class ModelCheckpoint(Callback):
    """Scheduled, multi-policy checkpointing callback built on ``CheckpointManager``.

    Tracks the step at which every metric was recorded so best-checkpoint
    selection never silently ranks checkpoints using stale metrics.
    """

    priority = 50

    def __init__(
        self,
        dirpath: str | Path | None = None,
        *,
        monitor: str | None = None,
        mode: Literal["min", "max"] = "min",
        save_top_k: int | None = None,
        save_last: bool = True,
        keep_latest_n: int | None = None,
        keep_every_n_steps: int | None = None,
        permanent_steps: Sequence[int] = (),
        every_n_steps: int | None = None,
        every_n_epochs: int | None = None,
        train_time_interval: float | None = None,
        save_on_validation: bool = True,
        save_on_train_end: bool = True,
        save_on_interrupt: bool = True,
        weights_only: bool = False,
        async_save: bool = True,
        name_template: str = "step_{step:08d}",
        policies: Sequence[RetentionPolicy] | None = None,
    ) -> None:
        self.dirpath = Path(dirpath) if dirpath is not None else None
        self.monitor = monitor
        self.mode = mode
        self.save_top_k = save_top_k
        self.save_last = save_last
        self.keep_latest_n = keep_latest_n
        self.keep_every_n_steps = keep_every_n_steps
        self.permanent_steps = tuple(permanent_steps)
        self.every_n_steps = every_n_steps
        self.every_n_epochs = every_n_epochs
        self.train_time_interval = train_time_interval
        self.save_on_validation = save_on_validation
        self.save_on_train_end = save_on_train_end
        self.save_on_interrupt = save_on_interrupt
        self.weights_only = weights_only
        self.async_save = async_save
        self.name_template = name_template
        self._explicit_policies = list(policies) if policies is not None else []
        self.manager: CheckpointManager | None = None
        self._last_save_time: float = time.monotonic()
        self._last_saved_step: int | None = None

    def _build_policies(self) -> list[RetentionPolicy]:
        policies = list(self._explicit_policies)
        if self.monitor is not None:
            k = 1 if self.save_top_k is None else int(self.save_top_k)
            if k > 0:
                policies.append(TopKPolicy(monitor=self.monitor, k=k, mode=self.mode))
        elif self.save_top_k is not None and self.save_top_k > 0:
            raise ValueError("save_top_k > 0 requires monitor to be specified.")
        if self.keep_latest_n is not None and self.keep_latest_n > 0:
            policies.append(KeepLatestPolicy(self.keep_latest_n))
        if self.save_last:
            policies.append(KeepLastPolicy(True))
        if self.keep_every_n_steps is not None and self.keep_every_n_steps > 0:
            policies.append(KeepEveryNStepsPolicy(self.keep_every_n_steps))
        if self.permanent_steps:
            policies.append(KeepPermanentStepsPolicy(self.permanent_steps))
        return policies

    @property
    def best_model_path(self) -> Path | None:
        if self.manager is None:
            return None
        try:
            return self.manager.best_checkpoint()
        except Exception:
            return None

    @property
    def last_model_path(self) -> Path | None:
        if self.manager is None:
            return None
        return self.manager.latest_checkpoint()

    def ensure_manager(self, runner: Any) -> CheckpointManager:
        if self.manager is None:
            directory = (
                self.dirpath
                if self.dirpath is not None
                else Path(getattr(runner, "default_root_dir", ".")) / "checkpoints"
            )
            self.manager = CheckpointManager(
                directory,
                policies=self._build_policies(),
                async_save=self.async_save,
                name_template=self.name_template,
            )
        return self.manager

    def setup(self, runner: Any, module: Any, stage: Stage) -> None:
        del module
        if stage == Stage.FIT:
            self.ensure_manager(runner)
            self._last_save_time = time.monotonic()

    def _save(self, runner: Any, *, force_sync: bool = False, tags: Sequence[str] = ()) -> None:
        if not runner.fabric.is_global_zero:
            return
        mgr = self.ensure_manager(runner)
        step = int(runner.global_step)
        metrics, metric_steps = runner.current_metrics_with_steps()
        extra_tags = list(tags)
        if self.keep_every_n_steps and step > 0 and step % self.keep_every_n_steps == 0:
            extra_tags.append("periodic")
        runner.save_checkpoint(
            mgr,
            step=step,
            metrics=metrics,
            metric_steps=metric_steps,
            weights_only=self.weights_only,
            tags=extra_tags,
            force_sync=force_sync,
        )
        self._last_save_time = time.monotonic()
        self._last_saved_step = step

    def on_train_batch_end(
        self, runner: Any, module: Any, outputs: Any, batch: Any, batch_idx: int
    ) -> None:
        del module, outputs, batch, batch_idx
        step = int(runner.global_step)
        if step <= 0 or step == self._last_saved_step:
            return
        should_save = False
        if (
            self.every_n_steps is not None
            and self.every_n_steps > 0
            and step % self.every_n_steps == 0
        ):
            should_save = True
        if (
            self.keep_every_n_steps is not None
            and self.keep_every_n_steps > 0
            and step % self.keep_every_n_steps == 0
        ):
            should_save = True
        if (
            self.train_time_interval is not None
            and (time.monotonic() - self._last_save_time) >= self.train_time_interval
        ):
            should_save = True
        if should_save:
            self._save(runner)

    def on_train_epoch_end(self, runner: Any, module: Any) -> None:
        del module
        if self.every_n_epochs is not None and self.every_n_epochs > 0:
            epoch_num = int(runner.current_epoch) + 1
            if (
                epoch_num % self.every_n_epochs == 0
                and int(runner.global_step) != self._last_saved_step
            ):
                self._save(runner)

    def on_validation_end(self, runner: Any, module: Any) -> None:
        del module
        if not self.save_on_validation or getattr(runner, "_in_sanity_check", False):
            return
        if self.monitor is not None and int(runner.global_step) > 0:
            metrics, metric_steps = runner.current_metrics_with_steps()
            if self.monitor in metrics and metric_steps.get(self.monitor) == int(
                runner.global_step
            ):
                self._save(runner)

    def on_train_end(self, runner: Any, module: Any) -> None:
        del module
        if (
            self.save_on_train_end
            and int(runner.global_step) > 0
            and int(runner.global_step) != self._last_saved_step
        ):
            self._save(runner, force_sync=True)
        if self.manager is not None:
            self.manager.wait_until_finished()

    def on_interrupt(self, runner: Any, module: Any) -> None:
        del module
        if self.save_on_interrupt and int(runner.global_step) > 0:
            self._save(runner, force_sync=True, tags=("interrupt",))

    def teardown(self, runner: Any, module: Any, stage: Stage) -> None:
        del runner, module, stage
        if self.manager is not None:
            self.manager.wait_until_finished()

    def state_dict(self) -> dict[str, Any]:
        return {
            "last_saved_step": self._last_saved_step,
            "manager": self.manager.state_dict() if self.manager is not None else None,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self._last_saved_step = state.get("last_saved_step")
        if state.get("manager") is not None and self.manager is not None:
            self.manager.load_state_dict(state["manager"])
