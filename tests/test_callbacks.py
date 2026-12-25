"""Tests for callbacks: ordering, EarlyStopping resume, EMA, LR monitor, Timer, custom."""

from __future__ import annotations

import os
import signal
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx

import dax


class _SimpleMod(dax.Module):
    def __init__(self, seed: int = 0) -> None:
        self.lin = nnx.Linear(4, 2, rngs=nnx.Rngs(params=seed))

    def training_step(self, batch: tuple[jax.Array, jax.Array], batch_idx: int) -> jax.Array:
        del batch_idx
        x, y = batch
        return jnp.mean((self.lin(x) - y) ** 2)

    def validation_step(
        self, batch: tuple[jax.Array, jax.Array], batch_idx: int
    ) -> dict[str, jax.Array]:
        return {"loss": self.training_step(batch, batch_idx)}

    def configure_optimizers(self) -> dax.OptimizerConfig:
        sched = optax.linear_schedule(1e-2, 1e-3, 10)
        tx = optax.inject_hyperparams(optax.adamw)(learning_rate=sched)
        return dax.OptimizerConfig(tx=tx, lr_schedule=sched)


def test_callback_priority_ordering_and_custom_state() -> None:
    events: list[str] = []

    class _CB(dax.Callback):
        def __init__(self, name: str, priority: int) -> None:
            self.name = name
            self.priority = priority
            self.count = 0

        def on_train_start(self, runner: Any, module: Any) -> None:
            events.append(self.name)
            self.count += 1

        def state_dict(self) -> dict[str, Any]:
            return {"count": self.count}

        def load_state_dict(self, state: Mapping[str, Any]) -> None:
            self.count = int(state["count"])

    cbs = dax.CallbackList([_CB("late", 50), _CB("early", -10), _CB("mid", 0)])
    cbs.fire("on_train_start", None, None)
    assert events == ["early", "mid", "late"]
    snap = cbs.state_dict()
    assert len(snap) == 3  # Distinct keys for multiple instances of same class!


def test_early_stopping_persistence_across_checkpoint(regression_data: Any, tmp_path: Path) -> None:
    train_batches, val_batches = regression_data
    ckpt_dir = tmp_path / "es_ckpts"

    es = dax.EarlyStopping(monitor="val/loss", patience=2, mode="min")
    es.best_score = 0.01
    es.wait_count = 1
    ckpt_cb = dax.ModelCheckpoint(
        dirpath=ckpt_dir, every_n_steps=2, save_last=True, async_save=False
    )

    mod = _SimpleMod(0)
    t1 = dax.Trainer(max_steps=2, callbacks=[es, ckpt_cb], logger=False)
    t1.fit(mod, train_batches[:2], val_batches[:1])
    # Checkpoint at step 2 captured wait_count=1 before epoch-end validation incremented it to 2.
    assert es.wait_count == 2

    # Restore into fresh EarlyStopping callback and confirm checkpointed state restored.
    es2 = dax.EarlyStopping(monitor="val/loss", patience=2, mode="min")
    mod2 = _SimpleMod(1)
    t2 = dax.Trainer(max_steps=2, callbacks=[es2], enable_checkpointing=False, logger=False)
    t2._prepare_module_and_state(mod2)
    t2._restore_checkpoint(ckpt_dir / "step_00000002")
    assert es2.best_score == pytest.approx(0.01)
    assert es2.wait_count == 1


def test_ema_lr_monitor_timer_and_interrupt(regression_data: Any, tmp_path: Path) -> None:
    train_batches, val_batches = regression_data
    captured: list[dict[str, float]] = []

    class _MemLogger(dax.Logger):
        def log_metrics(self, metrics: Mapping[str, float], step: int) -> None:
            del step
            captured.append(dict(metrics))

        def log_hyperparams(self, params: Mapping[str, Any]) -> None:
            del params

    ema = dax.EMA(decay=0.5, use_num_updates=False, evaluate_with_ema=True)
    lr_mon = dax.LearningRateMonitor(every_n_steps=1, logging_interval="step")
    timer = dax.Timer(duration=10.0)
    mod = _SimpleMod(0)
    ckpt_dir = tmp_path / "ema_ckpts"
    trainer = dax.Trainer(
        max_steps=6,
        callbacks=[
            ema,
            lr_mon,
            timer,
            dax.ModelCheckpoint(dirpath=ckpt_dir, every_n_steps=6, async_save=False),
        ],
        logger=_MemLogger(),
    )
    trainer.fit(mod, train_batches[:6], val_batches[:2])
    assert any("lr" in m for m in captured)
    assert timer.time_elapsed() > 0.0
    assert trainer._state is not None and trainer._state.ema_params is not None
    # EMA params differ from raw params after multiple steps with decay=0.5.
    raw_w = np.array(jax.tree.leaves(trainer._state.params)[0])
    ema_w = np.array(jax.tree.leaves(trainer._state.ema_params)[0])
    assert not np.allclose(raw_w, ema_w)

    # Graceful SIGINT triggers interrupt checkpoint save.
    int_dir = tmp_path / "int_ckpts"

    class _RaiseSigint(dax.Callback):
        def on_train_batch_end(
            self, runner: Any, module: Any, outputs: Any, batch: Any, batch_idx: int
        ) -> None:
            if int(runner.global_step) == 2:
                os.kill(os.getpid(), signal.SIGINT)

    t_int = dax.Trainer(
        max_steps=10,
        callbacks=[
            _RaiseSigint(),
            dax.ModelCheckpoint(
                dirpath=int_dir, save_on_interrupt=True, save_on_train_end=False, async_save=False
            ),
        ],
        logger=False,
    )
    t_int.fit(_SimpleMod(0), train_batches)
    assert t_int._interrupted
    assert t_int.global_step == 2
    assert (int_dir / "step_00000002" / ".dax_complete").exists()
    time.sleep(0.01)
