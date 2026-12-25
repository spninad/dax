# Dax

A modular, JAX-native training framework combining the ergonomics of PyTorch Lightning and Lightning Fabric with Flax NNX, Optax, and Orbax.

Dax separates compiled numerical computation (`jax.jit`, `jax.lax.scan`, explicit PRNG state, and Flax NNX graph splitting) from host-side orchestration (logging, callbacks, checkpoint retention, and distributed setup) so researchers get clean ergonomics without fighting JAX transformations.

## Installation

Dax requires Python 3.12 or newer and keeps its core dependency set minimal (`jax`, `flax`, `optax`, `orbax-checkpoint`, `numpy`, `typing-extensions`):

```bash
uv add dax
```

Install optional integrations as needed:

```bash
uv add "dax[wandb,tensorboard,hydra,fiddle,grain,rich]"
# or everything:
uv add "dax[all]"
```

Note on version pins: `pyproject.toml` pins `jax>=0.11.1,<0.12` alongside `flax>=0.12` to maintain mutually compatible upstream releases (see [roadmap.md](docs/roadmap.md)).

## Quick Example: Managed Training

```python
import jax.numpy as jnp
import optax
from flax import nnx
import dax


class Regression(dax.Module):
    def __init__(self, model: nnx.Module):
        self.model = model

    def training_step(self, batch, batch_idx):
        x, y = batch
        loss = jnp.mean((self.model(x) - y) ** 2)
        return {"loss": loss}

    def validation_step(self, batch, batch_idx):
        x, y = batch
        pred = self.model(x)
        return {
            "loss": jnp.mean((pred - y) ** 2),
            "mae": jnp.mean(jnp.abs(pred - y)),
        }

    def configure_optimizers(self):
        return optax.adamw(learning_rate=3e-4)


trainer = dax.Trainer(
    max_steps=10_000,
    precision="bf16-mixed",
    validate_every_n_steps=500,
    logger=dax.JSONLLogger("logs/exp1"),
    callbacks=[
        dax.ModelCheckpoint(
            monitor="val/loss",
            mode="min",
            save_top_k=3,
            save_last=True,
            keep_latest_n=2,
            keep_every_n_steps=2000,
        ),
        dax.GradientMonitor(every_n_steps=100, histograms=True, histogram_every_n_steps=1000),
        dax.EarlyStopping(monitor="val/loss", patience=10),
    ],
)
trainer.fit(module, train_loader, val_loader)
```

## Three Levels of Control

1. **Managed training (`dax.Module` + `dax.Trainer`)**: Define `training_step`, `validation_step`, and `configure_optimizers`, then call `trainer.fit()`, `validate()`, `test()`, or `predict()`.
2. **Custom optimization (`automatic_optimization = False`)**: Override `optimization_step(batch, batch_idx, optimizers, step_ctx)` for multiple networks and optimizers, alternating or delayed updates, multiple critic steps per batch, target networks (`dax.polyak_update`), and persistent algorithm state (`dax.State`).
3. **Low-level infrastructure (`dax.Fabric` and Layer 0)**: Own the full training loop while reusing `CheckpointManager`, retention policies, `GradientMonitor`, `ParameterMonitor`, `RngManager`, `MetricAggregator`, `LossScaler`, `Strategy`, and logging backends independently.

## Key Features

- **JAX-native execution**: Single `nnx.split` outside the hot loop, pure-JAX `TrainState`, buffer donation where safe, deferred host-device synchronization, optional `jax.lax.scan` multi-step execution (`steps_per_execution > 1`), and eager mode (`jit=False`) for debugging.
- **Explicit reproducibility**: Named RNG streams (`RngManager`), per-step `fold_in` derivation, stage-isolated evaluation forks (eval never perturbs training RNG), and Orbax-safe PRNG key serialization.
- **First-class Orbax checkpointing**: Async writes, atomic completion markers (`.dax_complete`), composable union retention policies (top-K min/max, latest N, last, periodic, permanent), strict protection against stale metrics, metadata inspection, weights-only or full-state restore, and Grain-compatible iterator checkpointing.
- **On-device monitoring**: Pure-JAX global/layer/per-parameter gradient and parameter norms, pre- and post-clip norms, update norms, update-to-parameter ratios, mean/std/extrema, non-finite counts, and guarded on-device histograms. Separate lazily compiled step variants ensure non-monitored steps emit zero extra XLA operations.
- **Provider-independent logging**: `NoOpLogger`, `ConsoleLogger`, `JSONLLogger`, `CSVLogger`, `LoggerCollection`, optional `WandbLogger` (online, offline, disabled, custom `base_url`), and optional `TensorBoardLogger`.
- **Precision and scaling**: `32-true`, `64-true`, `bf16-true`, `bf16-mixed`, `fp16-true`, `fp16-mixed` (with pure-JAX dynamic `LossScaler` and FP32 optimizer state), plus `SingleDeviceStrategy`, `DataParallelStrategy`, and `ShardedStrategy` over arbitrary N-D JAX meshes.
- **Hydra and Fiddle interoperability**: Clean constructors and minimal optional helpers (`dax.integrations.hydra` and `dax.integrations.fiddle`).

## Documentation and Examples

- [Quickstart](docs/quickstart.md)
- [Architecture](docs/architecture.md)
- [Choosing an Abstraction Level](docs/abstraction_levels.md)
- [API Reference](docs/api_reference.md)
- [Extending Dax](docs/extending.md)
- [PyTorch Lightning & Fabric Comparison](docs/lightning_comparison.md)
- [Performance Benchmarks](benchmarks/results.md)
- [Implementation Roadmap](docs/roadmap.md)

Ten self-contained CPU-runnable examples live in [`examples/`](examples/). Run them with `uv run python examples/01_minimal_regression.py` (or test all ten via `uv run pytest tests/test_examples.py`).

## License

Apache-2.0. See [LICENSE](LICENSE).
