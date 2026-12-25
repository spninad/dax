"""Example 10: 2D flow-matching generative model with EMA and iterative ODE sampling."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

import dax


class FlowNet(dax.Module):
    def __init__(self, hidden: int = 48) -> None:
        rngs = nnx.Rngs(params=0)
        self.l1 = nnx.Linear(3, hidden, rngs=rngs)
        self.l2 = nnx.Linear(hidden, hidden, rngs=rngs)
        self.l3 = nnx.Linear(hidden, 2, rngs=rngs)

    def velocity(self, x: jax.Array, t: jax.Array) -> jax.Array:
        h = jax.nn.silu(self.l1(jnp.concatenate([x, t], axis=-1)))
        h = jax.nn.silu(self.l2(h))
        return self.l3(h)

    def training_step(self, x1: jax.Array, batch_idx: int) -> jax.Array:
        del batch_idx
        k_t, k_x0 = jax.random.split(self.next_rng("train"))
        t = jax.random.uniform(k_t, (x1.shape[0], 1))
        x0 = jax.random.normal(k_x0, x1.shape)
        xt = (1.0 - t) * x0 + t * x1
        target_v = x1 - x0
        return jnp.mean((self.velocity(xt, t) - target_v) ** 2)

    def validation_step(self, x1: jax.Array, batch_idx: int) -> dict[str, jax.Array]:
        del batch_idx
        x = jax.random.normal(self.next_rng("val"), x1.shape)
        n_steps = 10
        dt = 1.0 / n_steps
        for i in range(n_steps):
            t = jnp.full((x.shape[0], 1), i * dt)
            x = x + dt * self.velocity(x, t)
        mean_err = jnp.linalg.norm(jnp.mean(x, axis=0) - jnp.mean(x1, axis=0))
        return {"mean_err": mean_err}

    def configure_optimizers(self) -> optax.GradientTransformation:
        return optax.adam(1.5e-2)


def main() -> None:
    rng = np.random.default_rng(0)
    target = np.array([2.5, -1.5], dtype=np.float32)
    batches = [(target + 0.2 * rng.normal(size=(32, 2))).astype(np.float32) for _ in range(25)]

    model = FlowNet()
    trainer = dax.Trainer(
        max_epochs=4,
        enable_checkpointing=False,
        callbacks=[dax.EMA(decay=0.95, evaluate_with_ema=True)],
        logger=False,
        seed=42,
    )
    before = trainer.validate(model, batches[:2])["val/mean_err"]
    trainer.fit(model, batches, batches[:2])
    after = trainer.validate(model, batches[:2])["val/mean_err"]
    print(f"Flow matching Euler ODE mean error: before={before:.3f} -> after={after:.3f}")


if __name__ == "__main__":
    main()
