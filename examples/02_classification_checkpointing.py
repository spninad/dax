"""Example 02: Classification with validation, model summary, ModelCheckpoint, and EarlyStopping."""

from __future__ import annotations

import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

import dax


class Classifier(dax.Module):
    def __init__(self, *, seed: int = 0) -> None:
        rngs = nnx.Rngs(params=seed)
        self.l1 = nnx.Linear(2, 24, rngs=rngs)
        self.l2 = nnx.Linear(24, 3, rngs=rngs)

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
        return optax.adamw(learning_rate=3e-2)


def main() -> None:
    rng = np.random.default_rng(1)
    centers = np.array([[-2.0, 0.0], [2.0, 0.0], [0.0, 2.5]], dtype=np.float32)

    def _make_batches(n: int) -> list[tuple[np.ndarray, np.ndarray]]:
        out = []
        for _ in range(n):
            y = rng.integers(0, 3, size=(32,)).astype(np.int32)
            x = centers[y] + 0.35 * rng.normal(size=(32, 2)).astype(np.float32)
            out.append((x, y))
        return out

    with tempfile.TemporaryDirectory() as td:
        ckpt_dir = Path(td) / "ckpts"
        ckpt_cb = dax.ModelCheckpoint(
            dirpath=ckpt_dir,
            monitor="val/loss",
            mode="min",
            save_top_k=3,
            save_last=True,
            keep_latest_n=2,
            keep_every_n_steps=100,
            async_save=False,
        )
        trainer = dax.Trainer(
            max_epochs=8,
            enable_model_summary=True,
            callbacks=[ckpt_cb, dax.EarlyStopping(monitor="val/loss", patience=4)],
            logger=False,
        )
        metrics = trainer.fit(Classifier(), _make_batches(15), _make_batches(4))
        print(f"Best checkpoint: {ckpt_cb.best_model_path}")
        print(f"Final val/acc={metrics['val/acc']:.4f}")


if __name__ == "__main__":
    main()
