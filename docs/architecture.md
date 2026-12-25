# Dax Architecture

Dax is organized into three progressive layers built directly around JAX's functional execution model and Flax NNX graph splitting.

## Layer 0: Independent Infrastructure Components

Each component in Layer 0 works standalone without requiring `Fabric` or `Trainer`:

- `dax.rng`: Explicit named RNG streams (`RngManager`), per-step and per-device `fold_in` derivation, stage-isolated forks so evaluation never mutates training randomness, `nnx.Rngs` conversion, and PyTree PRNG key encoding/decoding (`key_data` / `wrap_key_data`) for Orbax serialization.
- `dax.precision`: `PrecisionPolicy` specifications (`32-true`, `64-true`, `bf16-true`, `bf16-mixed`, `fp16-true`, `fp16-mixed`), pure-JAX `LossScaler` PyTree for dynamic FP16 loss scaling without host sync, and floating-only PyTree casting.
- `dax.distributed`: `Strategy` abstraction over JAX `Mesh`, `NamedSharding`, and `PartitionSpec` (`SingleDeviceStrategy`, `DataParallelStrategy`, `ShardedStrategy`) using `AxisType.Auto` so standard NNX models run across multiple devices without requiring explicit sharding annotations on every op.
- `dax.data`: Iterable conversion (`to_jax_tree` for JAX/NumPy/duck-typed PyTorch tensors/nested PyTrees), batch-size inference, optional background-thread prefetching (`prefetch_to_device`), and `CheckpointableIterator` protocol compatible with Grain.
- `dax.metrics`: Pure-state weighted metrics (`MeanMetric`, `SumMetric`, `MinMetric`, `MaxMetric`, `LastMetric`, `AccuracyMetric`, `MetricCollection`) and `MetricAggregator` with namespaced reductions.
- `dax.checkpointing`: Orbax-backed `CheckpointManager` with composable union retention policies (`TopKPolicy`, `KeepLatestPolicy`, `KeepLastPolicy`, `KeepEveryNStepsPolicy`, `KeepPermanentStepsPolicy`), async saving, atomic completion markers (`.dax_complete`), strict freshness checks against stale metrics, metadata inspection, and PRNG key round-tripping.
- `dax.loggers`: Provider-independent `Logger` interface with `NoOpLogger`, `ConsoleLogger`, `JSONLLogger`, `CSVLogger`, `LoggerCollection`, and optional `WandbLogger` (including custom `base_url` and offline mode) and `TensorBoardLogger`.
- `dax.monitoring`: Pure-JAX on-device statistics (`compute_tree_stats`, `compute_update_ratio_stats`) computing global/layer/per-parameter norms, mean/std/extrema, non-finite counts, update-to-parameter ratios, and guarded on-device histograms without transferring full parameter or gradient trees to the host.
- `dax.summary`, `dax.provenance`, `dax.profiling`: NNX model summaries, experiment provenance capture, step/throughput timing (separating compilation from steady state), `SimpleProfiler`, and `JaxTraceProfiler`.

## Layer 1: Low-Level Orchestration (`dax.Fabric`)

`Fabric` composes Layer 0 components for researchers who own their training loop. It handles device/mesh setup, model and optimizer setup, precision policies, sharding, JIT compilation helpers, explicit RNG access, metric/media logging, checkpoint save/restore, callback dispatch, and cross-device reductions.

## Layer 2: Managed Training (`dax.Module` and `dax.Trainer`)

`Trainer` consumes `Fabric` and Layer 0 primitives directly:

- **Automatic optimization** (`automatic_optimization = True`): `engine.build_auto_train_step` splits the `dax.Module` once outside the hot loop via `nnx.split`, runs precision casting, `jax.value_and_grad(has_aux=True)`, optional gradient accumulation (exact sum/divide), clipping, non-finite handling, Optax updates, optional EMA updates, and optional `jax.lax.scan` multi-step execution (`steps_per_execution > 1`).
- **Custom optimization** (`automatic_optimization = False`): `engine.build_custom_train_step` passes JIT-compatible `OptimizerHandle` instances and a `StepContext` into `module.optimization_step`, supporting multiple models/optimizers, alternating/conditional updates, multiple steps per batch, target networks, and auxiliary state (`dax.State`).

## Separation of Compiled Code and Host Orchestration

- Compiled functions receive and return pure JAX PyTrees (`TrainState`), with buffer donation enabled under `jax.jit` when appropriate.
- `module.log()` / `module.log_dict()` record traced arrays into a per-invocation output dictionary returned as `aux` from `jax.jit` (no host callbacks or side effects inside compiled steps).
- Monitoring uses separate lazily compiled step variants (`core_step`, `monitored_step`, `monitored_hist_step`) so disabled or non-monitored steps incur zero extra XLA operations.
- Evaluation and prediction always run with an `eval` view and an isolated forked RNG stream, never mutating training `other_state` or training RNG counters.
