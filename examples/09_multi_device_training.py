"""Example 09: Multi-device data-parallel and 2D sharded training on 4 simulated CPU devices."""

from __future__ import annotations

import os

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402
from flax import nnx  # noqa: E402
from jax.sharding import AxisType, Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

import dax  # noqa: E402


class ShardedMLP(dax.Module):
    def __init__(self) -> None:
        rngs = nnx.Rngs(params=0)
        self.l1 = nnx.Linear(
            4,
            16,
            kernel_init=nnx.with_partitioning(nnx.initializers.lecun_normal(), P(None, "model")),
            rngs=rngs,
        )
        self.l2 = nnx.Linear(
            16,
            2,
            kernel_init=nnx.with_partitioning(nnx.initializers.lecun_normal(), P("model", None)),
            rngs=rngs,
        )

    def training_step(self, batch: tuple[jax.Array, jax.Array], batch_idx: int) -> jax.Array:
        del batch_idx
        x, y = batch
        return jnp.mean((self.l2(jax.nn.relu(self.l1(x))) - y) ** 2)

    def configure_optimizers(self) -> optax.GradientTransformation:
        return optax.adamw(2e-2)


def main() -> None:
    print(f"Using {jax.device_count()} JAX devices: {jax.devices()}")
    rng = np.random.default_rng(0)
    batches = [
        (rng.normal(size=(16, 4)).astype(np.float32), rng.normal(size=(16, 2)).astype(np.float32))
        for _ in range(10)
    ]

    # 1. Data-parallel across all 4 devices.
    dp_trainer = dax.Trainer(
        max_steps=10,
        strategy=dax.DataParallelStrategy(),
        enable_checkpointing=False,
        logger=False,
    )
    mesh = Mesh(
        np.array(jax.devices()).reshape(2, 2),
        ("data", "model"),
        axis_types=(AxisType.Auto, AxisType.Auto),
    )
    with jax.set_mesh(mesh):
        s_mod = ShardedMLP()
    print(f"Sharded kernel spec: {s_mod.l1.kernel.get_value().sharding}")
    dp_trainer.fit(s_mod, batches)

    # 2. Explicit 2x2 data+model sharded training.
    with jax.set_mesh(mesh):
        s_mod2 = ShardedMLP()
    sharded_trainer = dax.Trainer(
        max_steps=10,
        strategy=dax.ShardedStrategy(mesh),
        enable_checkpointing=False,
        logger=False,
    )
    metrics = sharded_trainer.fit(s_mod2, batches)
    print(f"Sharded training complete | loss={metrics['train/loss']:.4f}")


if __name__ == "__main__":
    main()
