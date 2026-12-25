"""End-to-end tests for Engine and managed Trainer (P0 correctness suite)."""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx

import dax
from dax.exceptions import NonFiniteError


class _RegressionModule(dax.Module):
    def __init__(self, in_dim: int = 4, hidden: int = 16, out_dim: int = 2, *, seed: int = 0):
        rngs = nnx.Rngs(params=seed)
        self.l1 = nnx.Linear(in_dim, hidden, rngs=rngs)
        self.l2 = nnx.Linear(hidden, out_dim, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.l2(jax.nn.relu(self.l1(x)))

    def training_step(
        self, batch: tuple[jax.Array, jax.Array], batch_idx: int
    ) -> dict[str, jax.Array]:
        del batch_idx
        x, y = batch
        loss = jnp.mean((self(x) - y) ** 2)
        self.log("mse", loss)
        return {"loss": loss}

    def validation_step(
        self, batch: tuple[jax.Array, jax.Array], batch_idx: int, dataloader_idx: int = 0
    ) -> dict[str, jax.Array]:
        del batch_idx, dataloader_idx
        x, y = batch
        pred = self(x)
        return {
            "loss": jnp.mean((pred - y) ** 2),
            "mae": jnp.mean(jnp.abs(pred - y)),
        }

    def test_step(
        self, batch: tuple[jax.Array, jax.Array], batch_idx: int, dataloader_idx: int = 0
    ) -> dict[str, jax.Array]:
        return self.validation_step(batch, batch_idx, dataloader_idx)

    def predict_step(self, batch: Any, batch_idx: int, dataloader_idx: int = 0) -> jax.Array:
        del batch_idx, dataloader_idx
        x = batch[0] if isinstance(batch, tuple) else batch
        return self(x)

    def configure_optimizers(self) -> optax.GradientTransformation:
        return optax.adamw(learning_rate=5e-2)


def test_numerical_agreement_with_handwritten_jax(regression_data: Any) -> None:
    train_batches, _ = regression_data
    tx = optax.adamw(learning_rate=5e-2)

    # Reference handwritten JAX + Optax loop.
    ref_mod = _RegressionModule(seed=42)
    graphdef, ref_params, ref_other = nnx.split(ref_mod, nnx.Param, ...)
    ref_opt = tx.init(ref_params)

    @jax.jit
    def ref_step(
        p: Any, o: Any, s: Any, x: jax.Array, y: jax.Array
    ) -> tuple[Any, Any, Any, jax.Array]:
        def loss_fn(pp: Any) -> jax.Array:
            m = nnx.merge(graphdef, pp, o)
            return jnp.mean((m(x) - y) ** 2)

        loss, grads = jax.value_and_grad(loss_fn)(p)
        updates, new_s = tx.update(grads, s, p)
        new_p = optax.apply_updates(p, updates)
        return new_p, o, new_s, loss

    ref_losses = []
    for x, y in train_batches[:8]:
        ref_params, ref_other, ref_opt, loss = ref_step(
            ref_params, ref_other, ref_opt, jnp.asarray(x), jnp.asarray(y)
        )
        ref_losses.append(float(loss))

    # Dax Trainer run.
    dax_mod = _RegressionModule(seed=42)
    trainer = dax.Trainer(
        max_steps=8,
        enable_checkpointing=False,
        logger=dax.NoOpLogger(),
    )
    metrics = trainer.fit(dax_mod, train_batches[:8])
    assert metrics["train/loss"] == pytest.approx(float(np.mean(ref_losses)), abs=1e-6)
    _, dax_params, _ = nnx.split(dax_mod, nnx.Param, ...)
    for rp, dp in zip(jax.tree.leaves(ref_params), jax.tree.leaves(dax_params), strict=True):
        np.testing.assert_allclose(dp, rp, atol=1e-6, rtol=1e-5)


def test_regression_and_classification_convergence(
    regression_data: Any, classification_data: Any, tmp_path: Path
) -> None:
    train_reg, val_reg = regression_data
    mod = _RegressionModule(seed=0)
    trainer = dax.Trainer(
        max_epochs=15,
        default_root_dir=tmp_path / "reg",
        enable_checkpointing=False,
        logger=dax.NoOpLogger(),
    )
    before = trainer.validate(mod, val_reg)["val/loss"]
    trainer.fit(mod, train_reg, val_reg)
    after = trainer.validate(mod, val_reg)["val/loss"]
    assert after < before * 0.1

    class _Classifier(dax.Module):
        def __init__(self, *, seed: int = 0):
            rngs = nnx.Rngs(params=seed)
            self.l1 = nnx.Linear(2, 16, rngs=rngs)
            self.l2 = nnx.Linear(16, 3, rngs=rngs)

        def __call__(self, x: jax.Array) -> jax.Array:
            return self.l2(jax.nn.relu(self.l1(x)))

        def training_step(
            self, batch: tuple[jax.Array, jax.Array], batch_idx: int
        ) -> dict[str, jax.Array]:
            del batch_idx
            x, y = batch
            logits = self(x)
            loss = jnp.mean(optax.softmax_cross_entropy_with_integer_labels(logits, y))
            acc = jnp.mean(jnp.argmax(logits, axis=-1) == y)
            return {"loss": loss, "acc": acc}

        def validation_step(
            self, batch: tuple[jax.Array, jax.Array], batch_idx: int
        ) -> dict[str, jax.Array]:
            return self.training_step(batch, batch_idx)

        def configure_optimizers(self) -> optax.GradientTransformation:
            return optax.adam(5e-2)

    train_cls, val_cls = classification_data
    cls_mod = _Classifier(seed=0)
    cls_trainer = dax.Trainer(max_epochs=5, enable_checkpointing=False, logger=dax.NoOpLogger())
    cls_trainer.fit(cls_mod, train_cls, val_cls)
    res = cls_trainer.validate(cls_mod, val_cls)
    assert res["val/acc"] > 0.95


def test_gradient_accumulation_exact_equivalence() -> None:
    rng = np.random.default_rng(123)
    x_full = rng.normal(size=(32, 4)).astype(np.float32)
    y_full = rng.normal(size=(32, 2)).astype(np.float32)

    m_full = _RegressionModule(seed=5)
    t_full = dax.Trainer(
        max_steps=1, accumulate_grad_batches=1, enable_checkpointing=False, logger=False
    )
    t_full.fit(m_full, [(x_full, y_full)])

    micro_batches = [(x_full[i * 8 : (i + 1) * 8], y_full[i * 8 : (i + 1) * 8]) for i in range(4)]
    m_acc = _RegressionModule(seed=5)
    t_acc = dax.Trainer(
        max_steps=1, accumulate_grad_batches=4, enable_checkpointing=False, logger=False
    )
    t_acc.fit(m_acc, micro_batches)

    _, p_full, _ = nnx.split(m_full, nnx.Param, ...)
    _, p_acc, _ = nnx.split(m_acc, nnx.Param, ...)
    for a, b in zip(jax.tree.leaves(p_full), jax.tree.leaves(p_acc), strict=True):
        np.testing.assert_allclose(a, b, atol=1e-6, rtol=1e-5)


def test_mutable_state_batchnorm_and_dropout() -> None:
    class _BNDropMod(dax.Module):
        def __init__(self, *, seed: int = 0):
            rngs = nnx.Rngs(params=seed, dropout=seed + 1)
            self.linear = nnx.Linear(4, 8, rngs=rngs)
            self.bn = nnx.BatchNorm(8, rngs=rngs)
            self.drop = nnx.Dropout(0.5, rngs=rngs)
            self.head = nnx.Linear(8, 2, rngs=rngs)

        def __call__(self, x: jax.Array) -> jax.Array:
            h = self.linear(x)
            h = self.bn(h)
            h = jax.nn.relu(h)
            h = self.drop(h)
            return self.head(h)

        def training_step(self, batch: tuple[jax.Array, jax.Array], batch_idx: int) -> jax.Array:
            del batch_idx
            x, y = batch
            return jnp.mean((self(x) - y) ** 2)

        def validation_step(self, batch: tuple[jax.Array, jax.Array], batch_idx: int) -> jax.Array:
            return self.training_step(batch, batch_idx)

        def configure_optimizers(self) -> optax.GradientTransformation:
            return optax.sgd(1e-2)

    mod = _BNDropMod(seed=0)
    mean_before = np.array(mod.bn.mean.get_value())
    rng = np.random.default_rng(0)
    batches = [
        (rng.normal(loc=3.0, size=(8, 4)).astype(np.float32), np.zeros((8, 2), dtype=np.float32))
        for _ in range(5)
    ]
    trainer = dax.Trainer(max_epochs=1, enable_checkpointing=False, logger=False, seed=0)
    trainer.fit(mod, batches)
    mean_after = np.array(mod.bn.mean.get_value())
    assert not np.allclose(mean_before, mean_after)

    # Eval is deterministic (dropout off) and does not perturb BatchNorm stats.
    v1 = trainer.validate(mod, batches[:2])["val/loss"]
    v2 = trainer.validate(mod, batches[:2])["val/loss"]
    assert v1 == pytest.approx(v2, abs=1e-7)
    np.testing.assert_array_equal(np.array(mod.bn.mean.get_value()), mean_after)


def test_deterministic_resume_and_standalone_eval_predict(
    regression_data: Any, tmp_path: Path
) -> None:
    train_batches, val_batches = regression_data

    # Uninterrupted 12 steps.
    m_full = _RegressionModule(seed=11)
    t_full = dax.Trainer(max_steps=12, enable_checkpointing=False, logger=False, seed=9)
    t_full.fit(m_full, train_batches)

    # Run 6 steps, save checkpoint, then resume for steps 7..12.
    ckpt_dir = tmp_path / "resume_ckpts"
    m_part = _RegressionModule(seed=11)
    t_part = dax.Trainer(
        max_steps=6,
        callbacks=[
            dax.ModelCheckpoint(dirpath=ckpt_dir, every_n_steps=6, save_last=True, async_save=False)
        ],
        logger=False,
        seed=9,
    )
    t_part.fit(m_part, train_batches[:6])

    m_resumed = _RegressionModule(seed=999)  # Different init; must be overwritten by ckpt.
    t_resumed = dax.Trainer(
        max_steps=12,
        enable_checkpointing=False,
        logger=False,
        seed=999,
    )
    t_resumed.fit(m_resumed, train_batches[6:12], ckpt_path=ckpt_dir / "step_00000006")

    _, p_full, _ = nnx.split(m_full, nnx.Param, ...)
    _, p_res, _ = nnx.split(m_resumed, nnx.Param, ...)
    for a, b in zip(jax.tree.leaves(p_full), jax.tree.leaves(p_res), strict=True):
        np.testing.assert_allclose(a, b, atol=1e-6, rtol=1e-5)

    # Standalone validate / test / predict from checkpoint.
    m_eval = _RegressionModule(seed=1234)
    t_eval = dax.Trainer(enable_checkpointing=False, logger=False)
    v_res = t_eval.validate(
        m_eval, [val_batches[:2], val_batches[2:]], ckpt_path=ckpt_dir / "step_00000006"
    )
    assert "val/0/loss" in v_res and "val/1/loss" in v_res
    t_res = t_eval.test(m_eval, val_batches, ckpt_path=ckpt_dir / "step_00000006")
    assert "test/loss" in t_res
    preds = t_eval.predict(m_eval, val_batches[:2], ckpt_path=ckpt_dir / "step_00000006")
    assert len(preds) == 2
    assert preds[0].shape == (16, 2)


def test_nonfinite_handling_eager_scan_and_dev_modes(regression_data: Any) -> None:
    train_batches, val_batches = regression_data

    class _NaNMod(_RegressionModule):
        def training_step(self, batch: tuple[jax.Array, jax.Array], batch_idx: int) -> jax.Array:
            del batch_idx
            x, y = batch
            return jnp.mean((self(x) - y) ** 2) * jnp.nan

    # Raise mode raises NonFiniteError.
    with pytest.raises(NonFiniteError):
        dax.Trainer(
            max_steps=2,
            nonfinite_handling="raise",
            enable_checkpointing=False,
            logger=False,
        ).fit(_NaNMod(seed=0), train_batches)

    # Skip mode preserves finite weights unchanged.
    m_skip = _NaNMod(seed=0)
    _, p0, _ = nnx.split(m_skip, nnx.Param, ...)
    p0_np = [np.array(a) for a in jax.tree.leaves(p0)]
    dax.Trainer(
        max_epochs=1,
        nonfinite_handling="skip",
        enable_checkpointing=False,
        logger=False,
    ).fit(m_skip, train_batches[:2])
    _, p1, _ = nnx.split(m_skip, nnx.Param, ...)
    for before, after in zip(p0_np, jax.tree.leaves(p1), strict=True):
        np.testing.assert_array_equal(before, np.array(after))

    # lax.scan (steps_per_execution=4) matches single-step execution exactly.
    m_single = _RegressionModule(seed=3)
    dax.Trainer(max_steps=8, steps_per_execution=1, enable_checkpointing=False, logger=False).fit(
        m_single, train_batches
    )
    m_scan = _RegressionModule(seed=3)
    dax.Trainer(max_steps=8, steps_per_execution=4, enable_checkpointing=False, logger=False).fit(
        m_scan, train_batches
    )
    _, ps, _ = nnx.split(m_single, nnx.Param, ...)
    _, pk, _ = nnx.split(m_scan, nnx.Param, ...)
    for a, b in zip(jax.tree.leaves(ps), jax.tree.leaves(pk), strict=True):
        np.testing.assert_allclose(a, b, atol=1e-6, rtol=1e-5)

    # Infinite iterator + fast_dev_run + eager mode + overfit_batches + sanity val check.
    inf_iter = itertools.cycle(train_batches)
    m_inf = _RegressionModule(seed=0)
    dax.Trainer(
        max_steps=5,
        num_sanity_val_steps=1,
        enable_checkpointing=False,
        logger=False,
        jit=False,
    ).fit(m_inf, inf_iter, val_batches)

    m_dev = _RegressionModule(seed=0)
    dax.Trainer(fast_dev_run=2, enable_checkpointing=False, logger=False).fit(
        m_dev, train_batches, val_batches
    )

    m_overfit = _RegressionModule(seed=0)
    t_overfit = dax.Trainer(
        max_epochs=20, overfit_batches=1, enable_checkpointing=False, logger=False
    )
    res_over = t_overfit.fit(m_overfit, train_batches)
    assert res_over["train/loss"] < 0.05


def test_training_step_accepts_explicit_rngs_arg(regression_data: Any) -> None:
    train_batches, _ = regression_data

    class _ThreeArgMod(_RegressionModule):
        def training_step(
            self,
            batch: tuple[jax.Array, jax.Array],
            batch_idx: int,
            rngs: nnx.Rngs,
        ) -> jax.Array:
            del batch_idx
            x, y = batch
            noise = 0.01 * jax.random.normal(rngs["train"](), x.shape)
            return jnp.mean((self(x + noise) - y) ** 2)

    mod = _ThreeArgMod(seed=0)
    res = dax.Trainer(max_steps=4, enable_checkpointing=False, logger=False).fit(mod, train_batches)
    assert np.isfinite(res["train/loss"])
