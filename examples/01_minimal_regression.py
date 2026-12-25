"""Example 01: Minimal managed regression training with dax.Module and dax.Trainer."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

import dax


class Regression(dax.Module):
    def __init__(self, in_dim: int = 4, hidden: int = 32, out_dim: int = 2, *, seed: int = 0):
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
        return {"loss": loss}

    def validation_step(
        self, batch: tuple[jax.Array, jax.Array], batch_idx: int
    ) -> dict[str, jax.Array]:
        del batch_idx
        x, y = batch
        pred = self(x)
        return {"loss": jnp.mean((pred - y) ** 2), "mae": jnp.mean(jnp.abs(pred - y))}

    def configure_optimizers(self) -> optax.GradientTransformation:
        return optax.adamw(learning_rate=2e-2)


def main() -> None:
    rng = np.random.default_rng(0)
    w_true = rng.normal(size=(4, 2)).astype(np.float32)
    train_data = [
        (x := rng.normal(size=(32, 4)).astype(np.float32), x @ w_true + 0.5) for _ in range(20)
    ]
    val_data = [
        (x := rng.normal(size=(32, 4)).astype(np.float32), x @ w_true + 0.5) for _ in range(4)
    ]

    model = Regression()
    trainer = dax.Trainer(
        max_epochs=10,
        enable_checkpointing=False,
        logger=dax.ConsoleLogger(),
        log_every_n_steps=100,
    )
    metrics = trainer.fit(model, train_data, val_data)
    print(f"Final val/loss={metrics['val/loss']:.6f}, val/mae={metrics['val/mae']:.6f}")


if __name__ == "__main__":
    main()
