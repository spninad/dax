"""Example 06: Checkpoint inspection, deterministic resumption, and standalone eval/predict."""

from __future__ import annotations

import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

import dax


class Regressor(dax.Module):
    def __init__(self, seed: int = 0) -> None:
        rngs = nnx.Rngs(params=seed)
        self.l1 = nnx.Linear(4, 16, rngs=rngs)
        self.l2 = nnx.Linear(16, 2, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.l2(jax.nn.relu(self.l1(x)))

    def training_step(self, batch: tuple[jax.Array, jax.Array], batch_idx: int) -> jax.Array:
        del batch_idx
        x, y = batch
        return jnp.mean((self(x) - y) ** 2)

    def validation_step(
        self, batch: tuple[jax.Array, jax.Array], batch_idx: int
    ) -> dict[str, jax.Array]:
        return {"loss": self.training_step(batch, batch_idx)}

    def test_step(self, batch: tuple[jax.Array, jax.Array], batch_idx: int) -> dict[str, jax.Array]:
        return self.validation_step(batch, batch_idx)

    def predict_step(self, batch: tuple[jax.Array, jax.Array], batch_idx: int) -> jax.Array:
        del batch_idx
        return self(batch[0])

    def configure_optimizers(self) -> optax.GradientTransformation:
        return optax.adamw(learning_rate=3e-2)


def main() -> None:
    rng = np.random.default_rng(7)
    w = rng.normal(size=(4, 2)).astype(np.float32)
    batches = [(x := rng.normal(size=(16, 4)).astype(np.float32), x @ w) for _ in range(12)]

    with tempfile.TemporaryDirectory() as td:
        ckpt_dir = Path(td) / "ckpts"
        t1 = dax.Trainer(
            max_steps=6,
            callbacks=[dax.ModelCheckpoint(dirpath=ckpt_dir, every_n_steps=6, async_save=False)],
            logger=False,
        )
        t1.fit(Regressor(seed=0), batches[:6])

        with dax.CheckpointManager(ckpt_dir) as mgr:
            info = mgr.inspect_checkpoint("latest")
            print(f"Saved checkpoint metadata: step={info['step']}, epoch={info['epoch']}")

        # Resume deterministically from step 6 to step 12.
        m_resumed = Regressor(seed=999)
        t2 = dax.Trainer(max_steps=12, enable_checkpointing=False, logger=False)
        t2.fit(m_resumed, batches[6:], ckpt_path=ckpt_dir / "step_00000006")

        # Standalone test and predict from checkpoint.
        t_eval = dax.Trainer(enable_checkpointing=False, logger=False)
        test_res = t_eval.test(
            Regressor(seed=123), batches[:2], ckpt_path=ckpt_dir / "step_00000006"
        )
        preds = t_eval.predict(
            Regressor(seed=123), batches[:2], ckpt_path=ckpt_dir / "step_00000006"
        )
        print(f"Standalone test/loss={test_res['test/loss']:.4f}, pred shape={preds[0].shape}")


if __name__ == "__main__":
    main()
