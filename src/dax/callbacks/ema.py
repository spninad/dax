"""Exponential Moving Average (EMA) callback integrated with TrainState."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dax.callbacks.base import Callback


class EMA(Callback):
    """Maintains an exponential moving average of model parameters on-device.

    EMA parameters are updated directly inside compiled steps, stored in
    ``TrainState.ema_params``, persisted in checkpoints, and optionally used
    during validation/test/predict when ``evaluate_with_ema=True``.
    """

    priority = 15

    def __init__(
        self,
        decay: float = 0.999,
        *,
        update_every_n_steps: int = 1,
        warmup_steps: int = 0,
        use_num_updates: bool = True,
        evaluate_with_ema: bool = True,
    ) -> None:
        if not (0.0 <= decay <= 1.0):
            raise ValueError(f"EMA decay must be in [0, 1], got {decay}")
        if update_every_n_steps < 1:
            raise ValueError("update_every_n_steps must be >= 1")
        self.decay = float(decay)
        self.update_every_n_steps = int(update_every_n_steps)
        self.warmup_steps = max(0, int(warmup_steps))
        self.use_num_updates = bool(use_num_updates)
        self.evaluate_with_ema = bool(evaluate_with_ema)

    def ema_config(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "update_every_n_steps": self.update_every_n_steps,
            "warmup_steps": self.warmup_steps,
            "use_num_updates": self.use_num_updates,
            "evaluate_with_ema": self.evaluate_with_ema,
        }

    def state_dict(self) -> dict[str, Any]:
        return self.ema_config()

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.decay = float(state.get("decay", self.decay))
        self.update_every_n_steps = int(
            state.get("update_every_n_steps", self.update_every_n_steps)
        )
        self.warmup_steps = int(state.get("warmup_steps", self.warmup_steps))
        self.use_num_updates = bool(state.get("use_num_updates", self.use_num_updates))
        self.evaluate_with_ema = bool(state.get("evaluate_with_ema", self.evaluate_with_ema))
