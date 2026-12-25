# Quickstart

This guide walks through installing Dax, training a Flax NNX model, adding validation and checkpointing, and running standalone evaluation.

## 1. Install

```bash
uv sync --all-extras --dev
```

For minimal core usage without optional integrations, `uv add dax` installs only `jax`, `flax`, `optax`, `orbax-checkpoint`, `numpy`, and `typing-extensions`.

## 2. Define a `dax.Module`

`dax.Module` subclasses `flax.nnx.Module`, so you do not need to call `super().__init__()`:

```python
import jax.numpy as jnp
import optax
from flax import nnx
import dax


class MLPRegressor(dax.Module):
    def __init__(self, in_dim: int = 4, hidden: int = 32, out_dim: int = 2, seed: int = 0):
        rngs = nnx.Rngs(params=seed)
        self.l1 = nnx.Linear(in_dim, hidden, rngs=rngs)
        self.l2 = nnx.Linear(hidden, out_dim, rngs=rngs)

    def __call__(self, x):
        return self.l2(jax.nn.relu(self.l1(x)))

    def training_step(self, batch, batch_idx):
        x, y = batch
        loss = jnp.mean((self(x) - y) ** 2)
        self.log("mse", loss)
        return {"loss": loss}

    def validation_step(self, batch, batch_idx):
        x, y = batch
        pred = self(x)
        return {"loss": jnp.mean((pred - y) ** 2), "mae": jnp.mean(jnp.abs(pred - y))}

    def configure_optimizers(self):
        return optax.adamw(learning_rate=1e-2)
```

## 3. Train with Validation, Checkpointing, and Early Stopping

```python
ckpt = dax.ModelCheckpoint(
    dirpath="runs/exp1/checkpoints",
    monitor="val/loss",
    mode="min",
    save_top_k=3,
    save_last=True,
    keep_latest_n=2,
    keep_every_n_steps=1000,
)

trainer = dax.Trainer(
    max_epochs=20,
    validate_every_n_steps=None,  # validate once per epoch
    logger=[dax.ConsoleLogger(), dax.JSONLLogger("runs/exp1/logs")],
    callbacks=[ckpt, dax.EarlyStopping(monitor="val/loss", patience=5)],
    enable_model_summary=True,
)
trainer.fit(MLPRegressor(), train_batches, val_batches)
trainer.finalize()
```

## 4. Resume or Evaluate from a Checkpoint

```python
# Resume full training state deterministically:
trainer.fit(MLPRegressor(), train_batches, val_batches, ckpt_path="last")

# Standalone evaluation or prediction from best checkpoint:
eval_metrics = trainer.test(MLPRegressor(), test_batches, ckpt_path="best")
predictions = trainer.predict(MLPRegressor(), test_batches, ckpt_path="best")
```

## 5. Run the Examples and Tests

```bash
uv run pytest -v
uv run python examples/01_minimal_regression.py
uv run python examples/02_classification_checkpointing.py
```
