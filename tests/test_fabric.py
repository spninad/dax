"""Tests for low-level dax.Fabric custom training loops."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

import dax


def test_fabric_custom_loop_with_checkpoint_and_metrics(
    regression_data: Any, tmp_path: Path
) -> None:
    train_batches, val_batches = regression_data
    logger = dax.JSONLLogger(tmp_path / "logs")
    fabric = dax.Fabric(
        precision="32-true",
        seed=0,
        loggers=logger,
        checkpoint_dir=tmp_path / "ckpts",
        checkpoint_policies=[dax.TopKPolicy("val/loss", k=2, mode="min"), dax.KeepLastPolicy(True)],
        async_checkpoint=False,
    )

    model = nnx.Linear(4, 2, rngs=fabric.rngs(("params",)))
    model = fabric.setup_model(model)
    tx = optax.adamw(learning_rate=5e-2)

    def loss_fn(m: nnx.Module, batch: tuple[jax.Array, jax.Array]) -> jax.Array:
        x, y = batch
        return jnp.mean((m(x) - y) ** 2)

    params, other, opt_state, step_fn = fabric.make_train_step(model, tx, loss_fn)
    agg = dax.MetricAggregator()
    last_loss = None

    for step, batch in enumerate(fabric.setup_dataloader(train_batches), start=1):
        params, other, opt_state, loss = step_fn(params, other, opt_state, batch)
        last_loss = float(loss)
        agg.update("train", {"loss": last_loss})
        fabric.log("train/loss", last_loss, step=step)
        if step % 8 == 0:
            fabric.save_checkpoint(
                step,
                {"params": params, "other": other, "opt_state": opt_state},
                metrics={"val/loss": last_loss},
            )

    assert last_loss is not None
    assert last_loss < agg.compute("train")["train/loss"] or last_loss < 5.0

    # Restore best checkpoint cleanly into fresh abstract structure.
    restored = fabric.load_checkpoint(
        "best",
        abstract_arrays={"params": params, "other": other, "opt_state": opt_state},
    )
    assert restored.step in (8, 16)
    for a, b in zip(
        jax.tree.leaves(restored.arrays["params"]), jax.tree.leaves(params), strict=True
    ):
        assert a.shape == b.shape
    np.testing.assert_array_equal(
        np.asarray(jax.tree.leaves(restored.arrays["params"])[0]).shape,
        np.asarray(jax.tree.leaves(params)[0]).shape,
    )

    fabric.close()
    assert (tmp_path / "logs" / "metrics.jsonl").exists()
