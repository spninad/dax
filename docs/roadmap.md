# Dax Implementation Roadmap

Living status document updated across implementation phases.

## Phase 0: Foundations and Upstream Verification

- [x] Inspect workspace and toolchain (`uv`, Python 3.13, macOS ARM64).
- [x] Configure `pyproject.toml` with minimal core deps (`requires-python = ">=3.12"`, `jax>=0.11.1,<0.12`, `flax>=0.12`, `optax>=0.2.4`, `orbax-checkpoint>=0.11`) and optional integration extras.
- [x] Sync environment with `uv sync --all-extras --dev` (`jax 0.11.2`, `flax 0.12.12`, `optax 0.2.9`, `orbax-checkpoint 0.12.13`, `grain 0.2.19`, `hydra-core 1.3.8`, `fiddle 0.3.1`, `wandb 0.32.0`, `tensorboardx 2.6.5`).
- [x] Run executable upstream prototypes (`tests/test_prototypes.py`) verifying Flax NNX, JAX sharding, Orbax, Optax, monitoring, and optional integrations (5/5 passed).
- [x] Commit Phase 0 baseline.

## P0: Core Framework

- [ ] `exceptions.py`, `rng.py`, `precision.py`, `distributed.py`, `data.py`, `metrics.py`, `summary.py`, `provenance.py`, `profiling.py`
- [ ] `module.py` (`Module`, `State`, `OptimizerConfig`, `OptimizerHandle`, `StepContext`, `polyak_update`)
- [ ] `loggers/` (`base.py`, `noop.py`, `console.py`, `local.py`)
- [ ] `checkpointing/` (`policies.py`, `manager.py`)
- [ ] `callbacks/` (`base.py`, `checkpoint.py`, `early_stopping.py`, `timer.py`, `progress.py`)
- [ ] `engine.py`, `fabric.py`, `trainer.py`, `__init__.py`
- [ ] Core tests (`test_rng.py`, `test_metrics.py`, `test_checkpointing.py`, `test_engine_and_trainer.py`, `test_fabric.py`)

## P1: Research Infrastructure

- [ ] `monitoring.py` (on-device gradient, parameter, update, and activation statistics + histograms)
- [ ] `callbacks/monitors.py` (`GradientMonitor`, `ParameterMonitor`, `LearningRateMonitor`) and `callbacks/ema.py` (`EMA`)
- [ ] `loggers/wandb.py` and `loggers/tensorboard.py`
- [ ] `integrations/hydra.py` and `integrations/fiddle.py`
- [ ] Tests (`test_monitoring.py`, `test_loggers.py`, `test_custom_optimization.py`, `test_callbacks.py`, `test_integrations.py`)

## P2: Scaling, Benchmarks, Examples, Documentation, and CI

- [ ] Precision & simulated multi-device tests (`test_precision.py`, `test_distributed.py`)
- [ ] Benchmarks (`benchmarks/bench_training.py`, `benchmarks/results.md`)
- [ ] Ten runnable CPU examples (`examples/`) and `tests/test_examples.py`
- [ ] Final docs (`README.md`, `quickstart.md`, `abstraction_levels.md`, `api_reference.md`, `extending.md`, `lightning_comparison.md`)
- [ ] GitHub Actions CI (`.github/workflows/ci.yml`)

## Key Decisions and Constraints

- Target environment: macOS ARM64 CPU (10 cores, 24 GB RAM). Physical GPUs, TPUs, and multi-host clusters are not available locally; multi-device behavior will be verified using simulated CPU devices (`--xla_force_host_platform_device_count=4`).
- `LICENSE` notice: Apache-2.0.
