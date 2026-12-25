# API Reference

All public symbols are re-exported from the top-level `dax` package.

## Managed Training

- `dax.Module`: Subclass of `flax.nnx.Module`. Override `training_step(batch, batch_idx[, rngs])`, `validation_step(batch, batch_idx[, dataloader_idx])`, `test_step`, `predict_step`, `configure_optimizers()`, or set `automatic_optimization = False` and override `optimization_step(batch, batch_idx, optimizers, step_ctx)`. Includes trace-safe `self.log()`, `self.log_dict()`, `self.rngs`, and `self.next_rng(stream)`, plus optional hooks `transform_gradients`, `on_after_optimizer_step_jit`, `on_save_checkpoint`, and `on_load_checkpoint`.
- `dax.State(nnx.Variable)`: Non-differentiable persistent state carried through JIT and checkpoints.
- `dax.OptimizerConfig(tx, target=None, clip_norm=None, clip_value=None, lr_schedule=None)`: Binds an Optax transformation to optional parameter prefixes/predicate and clipping.
- `dax.OptimizerHandle`: Exposed in `optimization_step`; methods `.value_and_grad(loss_fn, has_aux=False)`, `.apply_gradients(grads, apply_update=True)`, `.step(loss_fn, has_aux=False, apply_update=True)`, `.current_lr(step=None)`.
- `dax.StepContext`: Frozen per-step context (`global_step`, `epoch`, `batch_idx`, `rngs`, `precision`, `is_accumulating`).
- `dax.polyak_update(target_module, source_module, tau)`: JIT-compatible in-place Polyak averaging.
- `dax.Trainer(...)`: Managed training loop with `.fit()`, `.validate()`, `.test()`, `.predict()`, and `.finalize()`. Key options include `max_epochs`, `max_steps`, `max_time`, `validate_every_n_steps`, `val_check_interval`, `check_val_every_n_epoch`, `accumulate_grad_batches`, `gradient_clip_val`, `gradient_clip_algorithm`, `nonfinite_handling`, `precision`, `strategy`, `devices`, `seed`, `log_every_n_steps`, `logger`, `callbacks`, `num_sanity_val_steps`, `fast_dev_run`, `limit_*_batches`, `overfit_batches`, `jit`, `donate`, `steps_per_execution`, `profiler`, `prefetch_size`, `record_provenance`.

## Low-Level Facade

- `dax.Fabric(strategy="auto", devices="auto", precision="32-true", seed=0, loggers=None, callbacks=(), checkpoint_dir=None, checkpoint_policies=None, async_checkpoint=True, jit=True)`: Methods `setup_model`, `setup_optimizer`, `setup`, `setup_dataloader`, `compile`, `value_and_grad`, `make_train_step`, `rngs`, `next_rng`, `log`, `log_dict`, `log_histogram`, `log_media`, `save_checkpoint`, `load_checkpoint`, `call`, `all_reduce`, `barrier`, `print`, `close`.

## Checkpointing

- `dax.CheckpointManager(directory, policies=None, async_save=True, name_template="step_{step:08d}", cleanup_incomplete=True)`: Methods `save`, `restore`, `wait_until_finished`, `list_checkpoints`, `latest_checkpoint`, `best_checkpoint`, `resolve_target`, `inspect_checkpoint`, `state_dict`, `load_state_dict`, `close`.
- `dax.RestoredCheckpoint`: Returned by `restore()` with `arrays`, `metadata`, `step`, `epoch`, `path`, `weights_only`, `missing_keys`, `unexpected_keys`.
- Retention policies (combined by set union): `TopKPolicy(monitor, k=1, mode="min", name=None)`, `KeepLatestPolicy(n=1)`, `KeepLastPolicy(enabled=True)`, `KeepEveryNStepsPolicy(every_n_steps)`, `KeepPermanentStepsPolicy(steps=())`, `compute_keep_set(records, policies)`.

## Callbacks

- `dax.Callback`, `dax.CallbackList`, `dax.Stage`
- `dax.ModelCheckpoint(...)`: Wraps `CheckpointManager` with step/epoch/time/validation/end/interrupt scheduling and union retention.
- `dax.EarlyStopping(monitor, min_delta=0.0, patience=3, mode="min", strict=False, check_finite=True, stopping_threshold=None, divergence_threshold=None, check_on_train_epoch_end=False)`
- `dax.GradientMonitor(...)`: On-device global/layer/param norms, pre/post clip norms, update norms, update-to-param ratios, non-finite counts, mean/std/extrema, and guarded histograms. Works in `Trainer` and standalone via `.log_step()`.
- `dax.ParameterMonitor(...)`: On-device parameter (and optional `nnx.Intermediate` activation) statistics and histograms.
- `dax.LearningRateMonitor(every_n_steps=1, logging_interval="step")`
- `dax.EMA(decay=0.999, update_every_n_steps=1, warmup_steps=0, use_num_updates=True, evaluate_with_ema=True)`
- `dax.Timer(duration=None)`
- `dax.ProgressBar(refresh_rate=10, use_rich=False)`

## Loggers

- `dax.Logger`, `dax.LoggerCollection`, `dax.HistogramData`, `dax.ImageData`, `dax.VideoData`, `dax.TableData`
- `dax.NoOpLogger`, `dax.ConsoleLogger`, `dax.JSONLLogger`, `dax.CSVLogger`
- `dax.WandbLogger(...)` (optional `dax[wandb]`, supports `base_url` and offline/disabled mode)
- `dax.TensorBoardLogger(log_dir, name=None, flush_secs=30)` (optional `dax[tensorboard]`)

## RNG, Precision, Distributed, Data, Metrics, Utilities

- RNG: `dax.RngManager`, `dax.encode_prng_keys`, `dax.decode_prng_keys`
- Precision: `dax.PrecisionPolicy`, `dax.parse_precision`, `dax.cast_floating_tree`, `dax.LossScaler`
- Distributed: `dax.Strategy`, `dax.SingleDeviceStrategy`, `dax.DataParallelStrategy`, `dax.ShardedStrategy`, `dax.resolve_strategy`
- Data: `dax.to_jax_tree`, `dax.infer_batch_size`, `dax.prefetch_to_device`, `dax.CheckpointableIterator`
- Metrics: `dax.Metric`, `dax.MeanMetric`, `dax.SumMetric`, `dax.MinMetric`, `dax.MaxMetric`, `dax.LastMetric`, `dax.AccuracyMetric`, `dax.MetricCollection`, `dax.MetricAggregator`
- Monitoring primitives: `dax.StatsConfig`, `dax.compute_tree_stats`, `dax.compute_update_ratio_stats`
- Diagnostics: `dax.model_summary`, `dax.ModelSummary`, `dax.capture_provenance`, `dax.StepTimer`, `dax.ThroughputTracker`, `dax.SimpleProfiler`, `dax.JaxTraceProfiler`
- Integrations: `dax.integrations.resolve_hydra_config`, `dax.integrations.log_hydra_config`, `dax.integrations.fiddle_config_to_dict`, `dax.integrations.log_fiddle_config`
- Exceptions: `dax.DaxError`, `dax.ConfigurationError`, `dax.CheckpointError`, `dax.NonFiniteError`
