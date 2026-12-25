"""Extensible callback lifecycle and ordered dispatch."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import Enum
from typing import Any


class Stage(Enum):
    """Execution stage for callback setup/teardown."""

    FIT = "fit"
    VALIDATE = "validate"
    TEST = "test"
    PREDICT = "predict"


class Callback:
    """Base class for host-side Dax callbacks.

    Callbacks execute strictly on the host around compiled numerical steps so
    they never conflict with JAX tracing or JIT compilation. Subclasses with
    persistent state should override ``state_dict()`` and ``load_state_dict()``.
    """

    priority: int = 0

    @property
    def state_key(self) -> str:
        """Stable key used to persist this callback's state in checkpoints."""
        return type(self).__qualname__

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        del state

    def setup(self, runner: Any, module: Any, stage: Stage) -> None:
        pass

    def teardown(self, runner: Any, module: Any, stage: Stage) -> None:
        pass

    def on_fit_start(self, runner: Any, module: Any) -> None:
        pass

    def on_fit_end(self, runner: Any, module: Any) -> None:
        pass

    def on_train_start(self, runner: Any, module: Any) -> None:
        pass

    def on_train_end(self, runner: Any, module: Any) -> None:
        pass

    def on_train_epoch_start(self, runner: Any, module: Any) -> None:
        pass

    def on_train_epoch_end(self, runner: Any, module: Any) -> None:
        pass

    def on_train_batch_start(self, runner: Any, module: Any, batch: Any, batch_idx: int) -> None:
        pass

    def on_before_optimizer_step(
        self, runner: Any, module: Any, step: int, artifacts: Mapping[str, Any]
    ) -> None:
        pass

    def on_train_batch_end(
        self, runner: Any, module: Any, outputs: Any, batch: Any, batch_idx: int
    ) -> None:
        pass

    def on_validation_start(self, runner: Any, module: Any) -> None:
        pass

    def on_validation_end(self, runner: Any, module: Any) -> None:
        pass

    def on_validation_epoch_start(self, runner: Any, module: Any) -> None:
        pass

    def on_validation_epoch_end(self, runner: Any, module: Any) -> None:
        pass

    def on_validation_batch_start(
        self, runner: Any, module: Any, batch: Any, batch_idx: int, dataloader_idx: int = 0
    ) -> None:
        pass

    def on_validation_batch_end(
        self,
        runner: Any,
        module: Any,
        outputs: Any,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        pass

    def on_test_start(self, runner: Any, module: Any) -> None:
        pass

    def on_test_end(self, runner: Any, module: Any) -> None:
        pass

    def on_test_batch_end(
        self,
        runner: Any,
        module: Any,
        outputs: Any,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        pass

    def on_predict_start(self, runner: Any, module: Any) -> None:
        pass

    def on_predict_end(self, runner: Any, module: Any) -> None:
        pass

    def on_predict_batch_end(
        self,
        runner: Any,
        module: Any,
        outputs: Any,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        pass

    def on_save_checkpoint(self, runner: Any, module: Any, checkpoint: dict[str, Any]) -> None:
        pass

    def on_load_checkpoint(self, runner: Any, module: Any, checkpoint: Mapping[str, Any]) -> None:
        pass

    def on_exception(self, runner: Any, module: Any, exception: BaseException) -> None:
        pass

    def on_interrupt(self, runner: Any, module: Any) -> None:
        pass


class CallbackList:
    """Deterministic priority-ordered callback dispatcher."""

    def __init__(self, callbacks: Sequence[Callback] = ()) -> None:
        # Lower priority runs first; ties preserve registration order (Python sort is stable).
        self.callbacks: list[Callback] = sorted(callbacks, key=lambda c: c.priority)

    def __iter__(self):
        return iter(self.callbacks)

    def __len__(self) -> int:
        return len(self.callbacks)

    def add(self, callback: Callback) -> None:
        self.callbacks.append(callback)
        self.callbacks.sort(key=lambda c: c.priority)

    def fire(self, hook: str, *args: Any, **kwargs: Any) -> None:
        for cb in self.callbacks:
            fn = getattr(cb, hook, None)
            if fn is not None:
                fn(*args, **kwargs)

    def state_dict(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        counts: dict[str, int] = {}
        for cb in self.callbacks:
            sd = cb.state_dict()
            if not sd:
                continue
            base = cb.state_key
            idx = counts.get(base, 0)
            counts[base] = idx + 1
            key = base if idx == 0 else f"{base}#{idx}"
            out[key] = sd
        return out

    def load_state_dict(self, states: Mapping[str, Mapping[str, Any]]) -> None:
        counts: dict[str, int] = {}
        for cb in self.callbacks:
            base = cb.state_key
            idx = counts.get(base, 0)
            counts[base] = idx + 1
            key = base if idx == 0 else f"{base}#{idx}"
            if key in states:
                cb.load_state_dict(states[key])
