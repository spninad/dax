# Choosing an Abstraction Level

Dax offers three progressive layers plus standalone Layer 0 utilities. Pick the highest layer that matches your algorithm without forcing workarounds.

## Layer 2a: Managed Training (`dax.Trainer`, `automatic_optimization = True`)

Use this for supervised learning, flow matching / diffusion, recurrent world models, physics-informed neural networks (PINNs), and any objective that computes a single loss and updates one optimizer per batch. You retain escape hatches inside JIT via `transform_gradients()`, `on_after_optimizer_step_jit()`, `self.next_rng()`, and `self.log()`.

## Layer 2b: Custom Optimization (`dax.Trainer`, `automatic_optimization = False`)

Use this when you want Dax's outer loop (logging, validation, checkpointing, early stopping, EMA, RNG isolation, distributed execution) while owning the inner optimization step. Typical workloads include actor-critic RL, GANs, alternating or delayed updates, multiple optimizer steps per batch, and target networks via `dax.polyak_update`.

## Layer 1: Low-Level Infrastructure (`dax.Fabric`)

Use `dax.Fabric` when the outer loop itself is unconventional (e.g., online RL environment interaction, population-based training, custom curriculum scheduling, active learning, or research prototypes where you prefer explicit step calls). You write the Python loop and call `fabric.setup_model`, `fabric.setup_dataloader`, `fabric.make_train_step`, `fabric.log`, and `fabric.save_checkpoint`.

## Layer 0: Standalone Components

Every subsystem can be imported directly with zero coupling to `Fabric` or `Trainer`:

- `dax.CheckpointManager` and retention policies (`TopKPolicy`, `KeepLatestPolicy`, `KeepLastPolicy`, `KeepEveryNStepsPolicy`, `KeepPermanentStepsPolicy`) inside any raw JAX/Orbax script.
- `dax.GradientMonitor.log_step()` and `dax.ParameterMonitor.log_params()` for on-device statistics and histograms in custom loops.
- `dax.RngManager`, `dax.encode_prng_keys`, and `dax.decode_prng_keys` for explicit reproducible RNG state.
- `dax.MetricAggregator` and `dax.metrics` classes for exact weighted reductions.
- `dax.LossScaler` and `dax.parse_precision` for custom mixed-precision loops.
- `dax.loggers` (`WandbLogger`, `TensorBoardLogger`, `JSONLLogger`, `CSVLogger`, `ConsoleLogger`).
