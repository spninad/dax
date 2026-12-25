"""Example 03: Custom training loop using dax.Fabric and standalone infrastructure."""

from __future__ import annotations

import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

import dax


def main() -> None:
    rng = np.random.default_rng(0)
    w_true = rng.normal(size=(4, 2)).astype(np.float32)
    batches = [(x := rng.normal(size=(16, 4)).astype(np.float32), x @ w_true) for _ in range(30)]

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        fabric = dax.Fabric(
            precision="32-true",
            seed=0,
            loggers=dax.JSONLLogger(root / "logs"),
            checkpoint_dir=root / "ckpts",
            checkpoint_policies=[
                dax.TopKPolicy("loss", k=2, mode="min"),
                dax.KeepLastPolicy(True),
            ],
            async_checkpoint=False,
        )
        model = fabric.setup_model(nnx.Linear(4, 2, rngs=fabric.rngs(("params",))))
        tx = optax.adamw(learning_rate=5e-2)
        monitor = dax.GradientMonitor(every_n_steps=10, histograms=True, histogram_every_n_steps=30)
        agg = dax.MetricAggregator()

        def loss_fn(m: nnx.Module, batch: tuple[jax.Array, jax.Array]) -> jax.Array:
            x, y = batch
            return jnp.mean((m(x) - y) ** 2)

        graphdef, params, other = nnx.split(model, nnx.Param, ...)
        opt_state = tx.init(params)

        @jax.jit
        def step_fn(p, o, s, batch):
            def _loss(pp):
                return loss_fn(nnx.merge(graphdef, pp, o), batch)

            loss, grads = jax.value_and_grad(_loss)(p)
            updates, ns = tx.update(grads, s, p)
            return optax.apply_updates(p, updates), o, ns, loss, grads, updates

        for step, batch in enumerate(fabric.setup_dataloader(batches), start=1):
            params, other, opt_state, loss, grads, updates = step_fn(
                params, other, opt_state, batch
            )
            agg.update("train", {"loss": loss})
            fabric.log("train/loss", loss, step=step)
            monitor.log_step(fabric.logger, step, grads, updates=updates, params=params)
            if step % 15 == 0:
                fabric.save_checkpoint(
                    step, {"params": params, "opt_state": opt_state}, metrics={"loss": float(loss)}
                )

        print(f"Fabric loop done | mean loss={agg.compute('train')['train/loss']:.4f}")
        fabric.close()


if __name__ == "__main__":
    main()
