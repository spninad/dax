"""Example 07: Hydra-configured experiment with overrides and resolved config logging."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import hydra
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

import dax
from dax.integrations import log_hydra_config


class MLPModule(dax.Module):
    def __init__(
        self,
        in_dim: int = 4,
        hidden: int = 16,
        out_dim: int = 2,
        lr: float = 0.02,
        seed: int = 0,
    ) -> None:
        rngs = nnx.Rngs(params=seed)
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
    script_dir = Path(__file__).resolve().parent
    if str(script_dir) not in sys.path:
        sys.path.insert(0, str(script_dir))

    with tempfile.TemporaryDirectory() as td:
        with hydra.initialize_config_dir(config_dir=str(script_dir), version_base=None):
            cfg = hydra.compose(
                config_name="config",
                overrides=[f"log_dir={td}/logs", "model.hidden=32", "model.lr=0.03"],
            )
        model = hydra.utils.instantiate(cfg.model)
        trainer = hydra.utils.instantiate(cfg.trainer)
        resolved = log_hydra_config(trainer.logger, cfg)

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
        h_dim = resolved["model"]["hidden"]
        print(f"Hydra run done | hidden={h_dim} loss={metrics['train/loss']:.4f}")


if __name__ == "__main__":
    main()
