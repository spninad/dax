"""Example 08: Fiddle-configured experiment with overrides and serialized config logging."""

from __future__ import annotations

import tempfile
from pathlib import Path

import fiddle as fdl
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

import dax
from dax.integrations import log_fiddle_config


class MLPModule(dax.Module):
    def __init__(
        self, in_dim: int = 4, hidden: int = 16, out_dim: int = 2, lr: float = 0.02
    ) -> None:
        rngs = nnx.Rngs(params=0)
        self.l1 = nnx.Linear(in_dim, hidden, rngs=rngs)
        self.l2 = nnx.Linear(hidden, out_dim, rngs=rngs)
        self.lr = lr

    def training_step(self, batch: tuple[jax.Array, jax.Array], batch_idx: int) -> jax.Array:
        del batch_idx
        x, y = batch
        return jnp.mean((self.l2(jax.nn.relu(self.l1(x))) - y) ** 2)

    def configure_optimizers(self) -> optax.GradientTransformation:
        return optax.adamw(self.lr)


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        model_cfg = fdl.Config(MLPModule, in_dim=4, hidden=16, out_dim=2, lr=0.02)
        logger_cfg = fdl.Config(dax.JSONLLogger, save_dir=str(Path(td) / "logs"))
        trainer_cfg = fdl.Config(
            dax.Trainer, max_steps=10, enable_checkpointing=False, logger=logger_cfg
        )

        # Apply research overrides directly in Python.
        model_cfg.hidden = 32
        model_cfg.lr = 0.03

        model = fdl.build(model_cfg)
        trainer = fdl.build(trainer_cfg)
        logged_cfg = log_fiddle_config(trainer.logger, model_cfg)

        rng = np.random.default_rng(0)
        batches = [
            (
                rng.normal(size=(16, 4)).astype(np.float32),
                rng.normal(size=(16, 2)).astype(np.float32),
            )
            for _ in range(10)
        ]
        metrics = trainer.fit(model, batches)
        trainer.finalize()
        print(f"Fiddle run done | hidden={logged_cfg['hidden']} loss={metrics['train/loss']:.4f}")


if __name__ == "__main__":
    main()
