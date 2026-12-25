"""Example 05: W&B logging (offline/disabled) with Gradient, Parameter, and LR monitors."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

import dax


class EncoderDecoder(dax.Module):
    def __init__(self) -> None:
        rngs = nnx.Rngs(params=0)
        self.encoder = nnx.Linear(4, 16, rngs=rngs)
        self.decoder = nnx.Linear(16, 2, rngs=rngs)

    def training_step(self, batch: tuple[jax.Array, jax.Array], batch_idx: int) -> jax.Array:
        del batch_idx
        x, y = batch
        return jnp.mean((self.decoder(jax.nn.relu(self.encoder(x))) - y) ** 2)

    def configure_optimizers(self) -> dax.OptimizerConfig:
        sched = optax.cosine_decay_schedule(init_value=2e-2, decay_steps=20)
        return dax.OptimizerConfig(
            tx=optax.inject_hyperparams(optax.adamw)(learning_rate=sched),
            lr_schedule=sched,
        )


def main() -> None:
    rng = np.random.default_rng(0)
    batches = [
        (rng.normal(size=(16, 4)).astype(np.float32), rng.normal(size=(16, 2)).astype(np.float32))
        for _ in range(20)
    ]

    with tempfile.TemporaryDirectory() as td:
        loggers: list[dax.Logger] = [dax.JSONLLogger(Path(td) / "jsonl")]
        if os.environ.get("DAX_EXAMPLE_NO_WANDB", "0") != "1":
            loggers.append(
                dax.WandbLogger(project="dax-example", mode="offline", save_dir=Path(td) / "wb")
            )
        trainer = dax.Trainer(
            max_steps=20,
            enable_checkpointing=False,
            logger=loggers,
            log_every_n_steps=10,
            callbacks=[
                dax.GradientMonitor(
                    every_n_steps=5,
                    global_norm=True,
                    layer_norms=True,
                    histograms=True,
                    histogram_every_n_steps=10,
                    include=("encoder.*", "decoder.*"),
                ),
                dax.ParameterMonitor(every_n_steps=10),
                dax.LearningRateMonitor(every_n_steps=5),
            ],
        )
        trainer.fit(EncoderDecoder(), batches)
        trainer.finalize()
        print(f"Monitoring logs saved to {td}")


if __name__ == "__main__":
    main()
