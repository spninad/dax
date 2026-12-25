# Dax Implementation Roadmap

Living status document updated as implementation completes.

## Phase 0: Foundations and Upstream Verification

- [x] Inspect workspace and toolchain (`uv`, Python 3.13, macOS ARM64).
- [x] Configure `pyproject.toml` (`requires-python = ">=3.12"`, `jax>=0.11.1,<0.12`, `flax>=0.12`, `optax>=0.2.4`, `orbax-checkpoint>=0.11`) and optional extras.
- [x] Sync environment with `uv sync --all-extras --dev` (`jax 0.11.2`, `flax 0.12.12`, `optax 0.2.9`, `orbax-checkpoint 0.12.13`, `grain 0.2.19`, `hydra-core 1.3.8`, `fiddle 0.3.1`, `wandb 0.32.0`, `tensorboardx 2.6.5`).
- [x] Run executable upstream prototypes (`tests/test_prototypes.py`, 5/5 passed).
- [x] Commit Phase 0 baseline (`5622c9e`).

## P0: Core Framework

- [x] `exceptions.py`, `rng.py`, `precision.py`, `distributed.py`, `data.py`, `metrics.py`, `summary.py`, `provenance.py`, `profiling.py`
- [x] `module.py` (`Module`, `State`, `OptimizerConfig`, `OptimizerHandle`, `StepContext`, `polyak_update`)
- [x] `loggers/` (`base.py`, `noop.py`, `console.py`, `local.py`)
- [x] `checkpointing/` (`policies.py`, `manager.py`)
- [x] `callbacks/` (`base.py`, `checkpoint.py`, `early_stopping.py`, `timer.py`, `progress.py`)
- [x] `engine.py`, `fabric.py`, `trainer.py`, `__init__.py`
- [x] Core tests (`test_rng.py`, `test_metrics.py`, `test_checkpointing.py`, `test_engine_and_trainer.py`, `test_fabric.py`)

## P1: Research Infrastructure

- [x] `monitoring.py` (on-device gradient, parameter, update, and activation statistics + histograms)
- [x] `callbacks/monitors.py` (`GradientMonitor`, `ParameterMonitor`, `LearningRateMonitor`) and `callbacks/ema.py` (`EMA`)
- [x] `loggers/wandb.py` and `loggers/tensorboard.py`
- [x] `integrations/hydra.py` and `integrations/fiddle.py`
- [x] Tests (`test_monitoring.py`, `test_loggers.py`, `test_custom_optimization.py`, `test_callbacks.py`, `test_integrations.py`)

## P2: Scaling, Benchmarks, Examples, Documentation, and CI

- [x] Precision & simulated multi-device tests (`test_precision.py`, `test_distributed.py`)
- [x] Benchmarks (`benchmarks/bench_training.py`, `benchmarks/results.md`)
- [x] Ten runnable CPU examples (`examples/`) and `tests/test_examples.py`
- [x] Final docs (`README.md`, `quickstart.md`, `abstraction_levels.md`, `api_reference.md`, `extending.md`, `lightning_comparison.md`)
- [x] GitHub Actions CI (`.github/workflows/ci.yml`)

## Key Decisions and Known Limitations

- **JAX/Flax pin**: `flax 0.12.12` imports `jax._src.tree_util._registry`, which was removed in `jax 0.12.x`; `pyproject.toml` pins `jax>=0.11.1,<0.12` and `requires-python = ">=3.12"`.
- **Untested hardware**: Only CPU (`arm64` Apple Silicon) and 4 simulated CPU devices (`--xla_force_host_platform_device_count=4`) were tested locally. Physical multi-GPU, TPU, and multi-host clusters were not tested.
- **W&B runtime test**: The execution sandbox blocks AF_UNIX sockets required by `wandb-core`, so CI tests exercise `WandbLogger` with mocks (offline and online network paths require an unrestricted host).
- **Non-checkpointable iterators**: Plain Python generators/iterators cannot be restored mid-epoch; exact resumption requires `CheckpointableIterator` (`get_state`/`set_state`, as provided by Grain).
- **TensorBoard image logging**: `tensorboardX.SummaryWriter.add_image` requires `Pillow`, which is not declared by `tensorboardX` or `dax[tensorboard]`.

## Recommended Next Steps

- Run `test_distributed.py` and `benchmarks/bench_training.py` on physical multi-GPU and TPU hosts (including multi-host `jax.distributed.initialize()`).
- Wire automatic `WandbLogger.log_artifact` uploads from `ModelCheckpoint(log_model=True)`.
- Add `nnx.capture`-native activation hooks to replace deprecated `Module.sow()` usage in examples/tests.
- Add optional learning-rate finder and JAX-native profiling callback wrappers.
- Test `jax>=0.12` once a compatible `flax` release lands upstream.
