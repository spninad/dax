"""Tests for mixed precision policies, floating-only casting, and dynamic LossScaler."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx

import dax


def test_parse_precision_and_cast_floating_only() -> None:
    p_fp32 = dax.parse_precision("32-true")
    p_bf16 = dax.parse_precision("bf16-mixed")
    p_fp16 = dax.parse_precision("fp16-mixed")
    assert p_fp32.param_dtype == jnp.float32
    assert p_bf16.param_dtype == jnp.float32 and p_bf16.compute_dtype == jnp.bfloat16
    assert p_fp16.use_loss_scaling is True

    tree = {
        "w": jnp.ones((2, 2), dtype=jnp.float32),
        "idx": jnp.array([0, 1], dtype=jnp.int32),
        "flag": jnp.array(True),
        "key": jax.random.key(0),
    }
    casted = dax.cast_floating_tree(tree, jnp.bfloat16)
    assert casted["w"].dtype == jnp.bfloat16
    assert casted["idx"].dtype == jnp.int32
    assert casted["flag"].dtype == jnp.bool_
    assert jax.dtypes.issubdtype(casted["key"].dtype, jax.dtypes.prng_key)


def test_loss_scaler_dynamic_overflow_and_recovery() -> None:
    scaler = dax.LossScaler(
        scale=1024.0,
        growth_factor=2.0,
        backoff_factor=0.5,
        growth_interval=3,
        min_scale=1.0,
        max_scale=4096.0,
    )
    loss = jnp.array(0.5, dtype=jnp.float32)
    assert float(scaler.scale_loss(loss)) == pytest.approx(512.0)

    grads = {"w": jnp.array([512.0, -1024.0], dtype=jnp.float32)}
    unscaled = scaler.unscale_grads(grads)
    np.testing.assert_allclose(unscaled["w"], np.array([0.5, -1.0], dtype=np.float32))

    # Overflow halves scale and resets good_steps counter.
    s_bad = scaler.adjust(jnp.array(False))
    assert float(s_bad.scale) == pytest.approx(512.0)
    assert int(s_bad.good_steps) == 0

    # Three consecutive finite steps grow scale back up by growth_factor.
    s = s_bad
    for _ in range(3):
        s = jax.jit(lambda sc: sc.adjust(jnp.array(True)))(s)
    assert float(s.scale) == pytest.approx(1024.0)
    assert int(s.good_steps) == 0


def test_mixed_precision_training_preserves_fp32_master_weights(regression_data: Any) -> None:
    train_batches, val_batches = regression_data

    class _MLP(dax.Module):
        def __init__(self) -> None:
            rngs = nnx.Rngs(params=0)
            self.l1 = nnx.Linear(4, 16, rngs=rngs)
            self.l2 = nnx.Linear(16, 2, rngs=rngs)

        def training_step(self, batch: tuple[jax.Array, jax.Array], batch_idx: int) -> jax.Array:
            del batch_idx
            x, y = batch
            h = jax.nn.relu(self.l1(x))
            return jnp.mean((self.l2(h) - y) ** 2)

        def validation_step(
            self, batch: tuple[jax.Array, jax.Array], batch_idx: int
        ) -> dict[str, jax.Array]:
            return {"loss": self.training_step(batch, batch_idx)}

        def configure_optimizers(self) -> optax.GradientTransformation:
            return optax.adamw(3e-2)

    for prec in ("bf16-true", "bf16-mixed", "fp16-true", "fp16-mixed"):
        mod = _MLP()
        trainer = dax.Trainer(
            max_epochs=6,
            precision=prec,
            enable_checkpointing=False,
            logger=False,
        )
        trainer.fit(mod, train_batches, val_batches)
        assert trainer._state is not None
        expected_param_dtype = (
            jnp.bfloat16
            if prec == "bf16-true"
            else (jnp.float16 if prec == "fp16-true" else jnp.float32)
        )
        for leaf in jax.tree.leaves(trainer._state.params):
            if isinstance(leaf, jax.Array) and jnp.issubdtype(leaf.dtype, jnp.floating):
                assert leaf.dtype == expected_param_dtype
        res = trainer.validate(mod, val_batches)
        assert np.isfinite(res["val/loss"])


def test_fp16_mixed_skips_overflow_step_and_backs_off_scale() -> None:
    class _OverflowOnce(dax.Module):
        def __init__(self) -> None:
            self.lin = nnx.Linear(4, 2, rngs=nnx.Rngs(params=0))

        def training_step(self, batch: tuple[jax.Array, jax.Array], batch_idx: int) -> jax.Array:
            x, y = batch
            loss = jnp.mean((self.lin(x) - y) ** 2)
            # Trigger artificial Inf gradient on batch_idx == 0.
            return jnp.where(batch_idx == 0, loss * jnp.inf, loss)

        def configure_optimizers(self) -> optax.GradientTransformation:
            return optax.adam(1e-2)

    mod = _OverflowOnce()
    w_init = np.array(mod.lin.kernel.get_value())
    x = np.ones((8, 4), dtype=np.float32)
    y = np.zeros((8, 2), dtype=np.float32)
    trainer = dax.Trainer(
        max_epochs=1,
        precision="fp16-mixed",
        nonfinite_handling="skip",
        enable_checkpointing=False,
        logger=False,
    )
    trainer.fit(mod, [(x, y)])
    assert trainer._state is not None
    # Scale halved from 2**15 = 32768 to 16384 and weights remain untouched.
    assert float(trainer._state.loss_scaler.scale) == pytest.approx(2.0**14)
    np.testing.assert_array_equal(np.array(mod.lin.kernel.get_value()), w_init)
