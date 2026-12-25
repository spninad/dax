# Extending Dax

All extension points are small, typed classes with explicit contracts.

## Custom Callbacks

Subclass `dax.Callback`, override any lifecycle hook, and implement `state_dict()` / `load_state_dict()` if your callback holds state that should survive checkpoint restoration. Set `priority: int` (lower runs first; ties preserve registration order).

```python
import dax


class StepCounterCallback(dax.Callback):
    priority = 10

    def __init__(self) -> None:
        self.batches_seen = 0

    def on_train_batch_end(self, runner, module, outputs, batch, batch_idx) -> None:
        self.batches_seen += 1

    def state_dict(self) -> dict:
        return {"batches_seen": self.batches_seen}

    def load_state_dict(self, state) -> None:
        self.batches_seen = int(state["batches_seen"])
```

Host-side callbacks run strictly outside `jax.jit`. For numerical transformations inside compiled steps (such as gradient projection or Polyak averaging), override `Module.transform_gradients(grads, step_idx)` or `Module.on_after_optimizer_step_jit(step_idx)` instead.

## Custom Loggers

Subclass `dax.Logger` and implement `log_metrics(metrics, step)` and `log_hyperparams(params)`. Optionally override `log_histogram`, `log_media`, `log_artifact`, `define_metric`, `flush`, and `finalize`. Combine any backends simultaneously by passing a list `[custom_logger, dax.JSONLLogger(...)]`.

## Custom Retention Policies

Subclass `dax.RetentionPolicy` and implement `select_to_keep(records) -> set[str]`, returning the `record.path` values to retain. Pass it to `CheckpointManager(policies=[...])` or `ModelCheckpoint(policies=[...])`; Dax takes the set union across all policies so overlapping rules never delete a checkpoint needed by another rule.

## Custom Metrics

Subclass `dax.Metric` and implement `reset()`, `update(value, weight=1.0)`, `compute() -> float`, and `merge(other)`. Register custom metrics in `MetricAggregator.register(namespace, name, metric)`.

## Custom Sharding Strategies

Either pass any JAX `Mesh` directly to `Trainer(strategy=mesh)` or construct `dax.ShardedStrategy(mesh, data_axis="data", param_sharding_fn=...)` for custom parameter placement rules. For complete control over collectives or multi-host layouts, subclass `dax.Strategy`.
