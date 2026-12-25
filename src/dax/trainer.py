"""Managed Lightning-style Trainer built on Fabric, Engine, and Layer 0 primitives."""

from __future__ import annotations

import datetime as dt
import math
import signal
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax.sharding import Mesh

from dax.callbacks.base import Callback, CallbackList, Stage
from dax.callbacks.checkpoint import ModelCheckpoint
from dax.callbacks.progress import ProgressBar
from dax.callbacks.timer import Timer
from dax.checkpointing.manager import CheckpointManager
from dax.data import CheckpointableIterator, infer_batch_size, prefetch_to_device, to_jax_tree
from dax.distributed import Strategy
from dax.engine import (
    TrainState,
    build_auto_train_step,
    build_custom_train_step,
    build_eval_step,
    build_scan_train_step,
    init_train_state,
)
from dax.exceptions import ConfigurationError, NonFiniteError
from dax.fabric import Fabric
from dax.loggers.base import Logger
from dax.metrics import MetricAggregator
from dax.module import (
    Module,
    OptimizerConfig,
    extract_lr_from_opt_state,
    normalize_optimizer_configs,
)
from dax.precision import PrecisionPolicy
from dax.profiling import SimpleProfiler, ThroughputTracker
from dax.provenance import capture_provenance
from dax.summary import model_summary


def _as_loader_list(
    dataloaders: Iterable[Any] | Sequence[Iterable[Any]] | None,
) -> list[Iterable[Any]]:
    if dataloaders is None:
        return []
    if isinstance(dataloaders, (list, tuple)) and dataloaders:
        first = dataloaders[0]
        if isinstance(first, (jax.Array, np.ndarray, Mapping)):
            return [dataloaders]
        if (
            isinstance(first, tuple)
            and first
            and isinstance(first[0], (jax.Array, np.ndarray, Mapping))
        ):
            return [dataloaders]
        if isinstance(first, Iterable) and not isinstance(first, (bytes, str)):
            return list(dataloaders)
    return [dataloaders]


def _resolve_limit(limit: int | float | None, total_len: int | None) -> int | None:
    if limit is None:
        return None
    if isinstance(limit, float) and 0.0 <= limit <= 1.0:
        if total_len is None:
            return None
        return max(1, int(math.ceil(limit * total_len)))
    return max(0, int(limit))


def _stack_batches(batches: Sequence[Any]) -> Any:
    return jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *batches)


def _scalar_dict(raw: Mapping[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in raw.items():
        if v is None:
            continue
        if isinstance(v, (jax.Array, np.ndarray)):
            arr = np.asarray(v)
            if arr.size == 1:
                out[k] = float(arr.item())
        elif isinstance(v, (int, float, np.number)):
            out[k] = float(v)
    return out


class Trainer:
    """High-level managed training loop wrapping ``dax.Fabric`` and ``dax.engine``."""

    def __init__(
        self,
        *,
        max_epochs: int | None = None,
        min_epochs: int = 0,
        max_steps: int | None = None,
        min_steps: int = 0,
        max_time: float | dt.timedelta | None = None,
        validate_every_n_steps: int | None = None,
        val_check_interval: int | float | None = None,
        check_val_every_n_epoch: int | None = 1,
        accumulate_grad_batches: int = 1,
        gradient_clip_val: float | None = None,
        gradient_clip_algorithm: str = "norm",
        nonfinite_handling: str = "skip",
        precision: str | PrecisionPolicy = "32-true",
        strategy: str | Strategy | Mesh = "auto",
        devices: str | int | Sequence[Any] = "auto",
        seed: int = 0,
        log_every_n_steps: int = 50,
        logger: Logger | Sequence[Logger] | bool | None = None,
        callbacks: Sequence[Callback] = (),
        default_root_dir: str | Path = ".",
        enable_checkpointing: bool = True,
        enable_progress_bar: bool = False,
        enable_model_summary: bool = False,
        num_sanity_val_steps: int = 0,
        fast_dev_run: bool | int = False,
        limit_train_batches: int | float | None = None,
        limit_val_batches: int | float | None = None,
        limit_test_batches: int | float | None = None,
        limit_predict_batches: int | float | None = None,
        overfit_batches: int | None = None,
        jit: bool = True,
        donate: bool = True,
        steps_per_execution: int = 1,
        profiler: SimpleProfiler | Any | None = None,
        prefetch_size: int = 0,
        record_provenance: bool = False,
        config: Mapping[str, Any] | None = None,
        dataset_info: Mapping[str, Any] | None = None,
        max_consecutive_nonfinite: int = 10,
    ) -> None:
        if max_epochs is None and max_steps is None and not fast_dev_run:
            max_epochs = 1
        if nonfinite_handling not in ("skip", "warn", "raise", "ignore"):
            raise ConfigurationError(
                f"Invalid nonfinite_handling {nonfinite_handling!r}. "
                "Expected 'skip', 'warn', 'raise', or 'ignore'."
            )
        if accumulate_grad_batches < 1:
            raise ConfigurationError("accumulate_grad_batches must be >= 1.")
        if steps_per_execution < 1:
            raise ConfigurationError("steps_per_execution must be >= 1.")

        self.max_epochs = max_epochs
        self.min_epochs = min_epochs
        self.max_steps = max_steps
        self.min_steps = min_steps
        self.max_time = max_time
        self.validate_every_n_steps = validate_every_n_steps
        self.val_check_interval = val_check_interval
        self.check_val_every_n_epoch = check_val_every_n_epoch
        self.accumulate_grad_batches = int(accumulate_grad_batches)
        self.gradient_clip_val = gradient_clip_val
        self.gradient_clip_algorithm = gradient_clip_algorithm
        self.nonfinite_handling = nonfinite_handling
        self.log_every_n_steps = max(1, int(log_every_n_steps))
        self.default_root_dir = Path(default_root_dir).resolve()
        self.enable_checkpointing = bool(enable_checkpointing)
        self.enable_progress_bar = bool(enable_progress_bar)
        self.enable_model_summary = bool(enable_model_summary)
        self.num_sanity_val_steps = max(0, int(num_sanity_val_steps))
        self.fast_dev_run = fast_dev_run
        self.limit_train_batches = limit_train_batches
        self.limit_val_batches = limit_val_batches
        self.limit_test_batches = limit_test_batches
        self.limit_predict_batches = limit_predict_batches
        self.overfit_batches = overfit_batches
        self.jit = bool(jit)
        self.donate = bool(donate)
        self.steps_per_execution = int(steps_per_execution)
        self.profiler = profiler
        self.prefetch_size = int(prefetch_size)
        self.record_provenance = bool(record_provenance)
        self.config = dict(config) if config is not None else None
        self.dataset_info = dict(dataset_info) if dataset_info is not None else None
        self.max_consecutive_nonfinite = int(max_consecutive_nonfinite)

        cb_list = list(callbacks)
        if enable_progress_bar and not any(isinstance(c, ProgressBar) for c in cb_list):
            cb_list.append(ProgressBar())
        if max_time is not None and not any(isinstance(c, Timer) for c in cb_list):
            cb_list.append(Timer(max_time))
        if enable_checkpointing and not any(isinstance(c, ModelCheckpoint) for c in cb_list):
            cb_list.append(ModelCheckpoint(dirpath=self.default_root_dir / "checkpoints"))

        self.fabric = Fabric(
            strategy=strategy,
            devices=devices,
            precision=precision,
            seed=seed,
            loggers=logger,
            callbacks=cb_list,
            jit=jit,
        )
        self.callbacks: CallbackList = self.fabric.callbacks
        self.logger: Logger = self.fabric.logger
        self.metrics = MetricAggregator()
        self.throughput = ThroughputTracker()

        self.global_step: int = 0
        self.current_epoch: int = 0
        self.should_stop: bool = False
        self._in_sanity_check: bool = False
        self._interrupted: bool = False
        self._current_metrics: dict[str, float] = {}
        self._metric_steps: dict[str, int] = {}
        self._pending_metrics: list[tuple[int, int, Mapping[str, Any]]] = []

        self._graphdef: Any = None
        self._state: TrainState | None = None
        self._module: Module | None = None
        self._opt_configs: dict[str, OptimizerConfig] = {}
        self._active_train_iter: Any = None
        self._ema_callback: Any = None
        self._provenance: dict[str, Any] | None = None

    @property
    def checkpoint_callbacks(self) -> list[ModelCheckpoint]:
        return [c for c in self.callbacks if isinstance(c, ModelCheckpoint)]

    @property
    def callback_metrics(self) -> dict[str, float]:
        return dict(self._current_metrics)

    def _flush_pending_metrics(self) -> None:
        if not self._pending_metrics:
            return
        for p_step, p_bs, raw_m in self._pending_metrics:
            sm = _scalar_dict(raw_m)
            if sm:
                self.metrics.update("train", sm, weight=float(p_bs))
                self._record_metrics({f"train/{k}": v for k, v in sm.items()}, p_step)
        self._pending_metrics.clear()

    def current_metrics_with_steps(self) -> tuple[dict[str, float], dict[str, int]]:
        self._flush_pending_metrics()
        return dict(self._current_metrics), dict(self._metric_steps)

    def _record_metrics(self, metrics: Mapping[str, float], step: int) -> None:
        for k, v in metrics.items():
            self._current_metrics[k] = float(v)
            self._metric_steps[k] = int(step)

    def _find_ema_config(self) -> dict[str, Any] | None:
        for cb in self.callbacks:
            if hasattr(cb, "ema_config") and callable(cb.ema_config):
                self._ema_callback = cb
                return cb.ema_config()
        self._ema_callback = None
        return None

    def _find_grad_monitor(self) -> Any:
        for cb in self.callbacks:
            if getattr(cb, "_is_dax_grad_monitor", False):
                return cb
        return None

    def _prepare_module_and_state(self, module: Module) -> None:
        self._module = module
        self._opt_configs = normalize_optimizer_configs(module.configure_optimizers())
        ema_cfg = self._find_ema_config()
        rng_keys = self.fabric.rng.as_jax_state()
        with self.fabric.strategy.mesh_context():
            self._graphdef, state = init_train_state(
                module,
                self._opt_configs,
                rng_keys,
                self.fabric.precision,
                accumulate_grad_batches=self.accumulate_grad_batches,
                enable_ema=ema_cfg is not None,
            )
            state = TrainState(
                params=self.fabric.strategy.shard_params(state.params),
                other_state=self.fabric.strategy.shard_params(state.other_state),
                opt_states=self.fabric.strategy.shard_params(state.opt_states),
                rng_keys=state.rng_keys,
                grad_accum=(
                    self.fabric.strategy.shard_params(state.grad_accum)
                    if state.grad_accum is not None
                    else None
                ),
                loss_scaler=state.loss_scaler,
                ema_params=(
                    self.fabric.strategy.shard_params(state.ema_params)
                    if state.ema_params is not None
                    else None
                ),
                step=state.step,
                micro_step=state.micro_step,
                nonfinite_consecutive=state.nonfinite_consecutive,
            )
        self._state = state

    def _sync_module_from_state(self, *, use_ema: bool = False) -> None:
        if self._module is None or self._state is None:
            return
        params = (
            self._state.ema_params
            if use_ema and self._state.ema_params is not None
            else self._state.params
        )
        nnx.update(self._module, params)
        nnx.update(self._module, self._state.other_state)

    def _resolve_ckpt_path(self, ckpt_path: str | Path) -> Path:
        s = str(ckpt_path)
        if s in ("last", "latest", "best") or s.startswith("best:"):
            for cb in self.checkpoint_callbacks:
                mgr = cb.ensure_manager(self)
                try:
                    return mgr.resolve_target(s)
                except Exception:
                    continue
            default_dir = self.default_root_dir / "checkpoints"
            if default_dir.exists():
                return CheckpointManager(default_dir).resolve_target(s)
            raise FileNotFoundError(f"Could not resolve checkpoint {ckpt_path!r}.")
        p = Path(s).resolve()
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint path does not exist: {p}")
        return p

    def _build_checkpoint_arrays(self, *, weights_only: bool) -> dict[str, Any]:
        assert self._state is not None
        if weights_only:
            return {"params": self._state.params}
        return {
            "params": self._state.params,
            "other_state": self._state.other_state,
            "opt_states": self._state.opt_states,
            "rng_keys": self._state.rng_keys,
            "grad_accum": self._state.grad_accum if self._state.grad_accum is not None else {},
            "loss_scaler_scale": self._state.loss_scaler.scale,
            "loss_scaler_good_steps": self._state.loss_scaler.good_steps,
            "ema_params": self._state.ema_params if self._state.ema_params is not None else {},
            "step": self._state.step,
            "micro_step": self._state.micro_step,
            "nonfinite_consecutive": self._state.nonfinite_consecutive,
        }

    def save_checkpoint(
        self,
        manager: CheckpointManager,
        *,
        step: int | None = None,
        metrics: Mapping[str, float] | None = None,
        metric_steps: Mapping[str, int] | None = None,
        weights_only: bool = False,
        tags: Sequence[str] = (),
        force_sync: bool = False,
    ) -> Path:
        assert self._module is not None and self._state is not None
        save_step = int(self.global_step if step is None else step)
        arrays = self._build_checkpoint_arrays(weights_only=weights_only)
        module_custom: dict[str, Any] = {}
        self._module.on_save_checkpoint(module_custom)
        meta: dict[str, Any] = {
            "loop": {
                "global_step": save_step,
                "current_epoch": int(self.current_epoch),
            },
            "rng_state": self.fabric.rng.state_dict(),
            "callbacks": self.callbacks.state_dict(),
            "module_state": module_custom,
            "provenance": self._provenance,
            "config": self.config,
        }
        self.callbacks.fire("on_save_checkpoint", self, self._module, meta)
        data_iter = (
            self._active_train_iter
            if isinstance(self._active_train_iter, CheckpointableIterator) and not weights_only
            else None
        )
        return manager.save(
            save_step,
            arrays,
            metadata=meta,
            metrics=metrics,
            metric_steps=metric_steps,
            epoch=self.current_epoch,
            tags=tags,
            weights_only=weights_only,
            data_iterator=data_iter,
            force_sync=force_sync,
        )

    def _restore_checkpoint(
        self,
        ckpt_path: str | Path,
        *,
        weights_only: bool = False,
        data_iterator: CheckpointableIterator | None = None,
    ) -> None:
        assert self._module is not None and self._state is not None
        resolved = self._resolve_ckpt_path(ckpt_path)
        mgr = CheckpointManager(resolved.parent)
        info = mgr.inspect_checkpoint(resolved)
        is_weights_only = weights_only or bool(info.get("weights_only", False))
        abstract = self._build_checkpoint_arrays(weights_only=is_weights_only)
        if is_weights_only:
            restored = mgr.restore(resolved, abstract_arrays=abstract, strict=False)
            self._state = TrainState(
                params=self.fabric.strategy.shard_params(restored.arrays["params"]),
                other_state=self._state.other_state,
                opt_states=self._state.opt_states,
                rng_keys=self._state.rng_keys,
                grad_accum=self._state.grad_accum,
                loss_scaler=self._state.loss_scaler,
                ema_params=self._state.ema_params,
                step=self._state.step,
                micro_step=self._state.micro_step,
                nonfinite_consecutive=self._state.nonfinite_consecutive,
            )
            self._sync_module_from_state()
            return

        restored = mgr.restore(resolved, abstract_arrays=abstract, data_iterator=data_iterator)
        arrs = restored.arrays
        new_scaler = self._state.loss_scaler
        if "loss_scaler_scale" in arrs:
            from dax.precision import LossScaler

            new_scaler = LossScaler(
                scale=arrs["loss_scaler_scale"],
                good_steps=arrs["loss_scaler_good_steps"],
                growth_factor=new_scaler.growth_factor,
                backoff_factor=new_scaler.backoff_factor,
                growth_interval=new_scaler.growth_interval,
            )
        grad_accum = (
            self.fabric.strategy.shard_params(arrs["grad_accum"])
            if self._state.grad_accum is not None and jax.tree_util.tree_leaves(arrs["grad_accum"])
            else self._state.grad_accum
        )
        ema_params = (
            self.fabric.strategy.shard_params(arrs["ema_params"])
            if self._state.ema_params is not None and jax.tree_util.tree_leaves(arrs["ema_params"])
            else self._state.ema_params
        )
        self._state = TrainState(
            params=self.fabric.strategy.shard_params(arrs["params"]),
            other_state=self.fabric.strategy.shard_params(arrs["other_state"]),
            opt_states=self.fabric.strategy.shard_params(arrs["opt_states"]),
            rng_keys=arrs["rng_keys"],
            grad_accum=grad_accum,
            loss_scaler=new_scaler,
            ema_params=ema_params,
            step=jnp.asarray(arrs["step"], dtype=jnp.int32),
            micro_step=jnp.asarray(arrs["micro_step"], dtype=jnp.int32),
            nonfinite_consecutive=jnp.asarray(arrs["nonfinite_consecutive"], dtype=jnp.int32),
        )
        loop_meta = restored.metadata.get("loop", {})
        self.global_step = int(loop_meta.get("global_step", restored.step))
        self.current_epoch = int(loop_meta.get("current_epoch", restored.epoch))
        if restored.metadata.get("rng_state") is not None:
            self.fabric.rng.load_state_dict(restored.metadata["rng_state"])
        if restored.metadata.get("callbacks") is not None:
            self.callbacks.load_state_dict(restored.metadata["callbacks"])
        if restored.metadata.get("module_state") is not None:
            self._module.on_load_checkpoint(restored.metadata["module_state"])
        self.callbacks.fire("on_load_checkpoint", self, self._module, restored.metadata)
        self._sync_module_from_state()

    def _eval_loop(
        self,
        module: Module,
        dataloaders: Iterable[Any] | Sequence[Iterable[Any]],
        *,
        stage: Stage,
        method_name: str,
        limit_batches: int | float | None,
        collect_predictions: bool = False,
    ) -> tuple[dict[str, float], list[Any]]:
        assert self._graphdef is not None and self._state is not None
        loaders = _as_loader_list(dataloaders)
        if not loaders:
            return {}, []

        use_ema = bool(
            self._ema_callback is not None
            and getattr(self._ema_callback, "evaluate_with_ema", False)
            and self._state.ema_params is not None
        )
        eval_params = self._state.ema_params if use_ema else self._state.params
        eval_rng = self.fabric.rng.fork_for_stage(
            "val" if stage == Stage.VALIDATE else stage.value, step=self.global_step
        )
        eval_rng_keys = eval_rng.as_jax_state()
        step_fn = build_eval_step(
            self._graphdef,
            method_name,
            self.fabric.precision,
            module_cls=type(module),
            jit=self.jit,
        )

        prefix_base = "val" if stage == Stage.VALIDATE else stage.value
        all_results: dict[str, float] = {}
        preds: list[Any] = []
        multi = len(loaders) > 1

        with self.fabric.strategy.mesh_context():
            for dl_idx, loader in enumerate(loaders):
                ns = f"{prefix_base}/{dl_idx}" if multi else prefix_base
                self.metrics.reset(ns)
                total_len = len(loader) if hasattr(loader, "__len__") else None
                cap = _resolve_limit(limit_batches, total_len)
                if self._in_sanity_check:
                    cap = self.num_sanity_val_steps
                for batch_idx, raw_batch in enumerate(loader):
                    if cap is not None and batch_idx >= cap:
                        break
                    batch = self.fabric.strategy.shard_batch(to_jax_tree(raw_batch))
                    bs = infer_batch_size(batch) or 1
                    out = step_fn(
                        eval_params,
                        self._state.other_state,
                        eval_rng_keys,
                        batch,
                        jnp.int32(batch_idx),
                        dl_idx,
                    )
                    if collect_predictions:
                        preds.append(out["predictions"])
                    step_metrics = _scalar_dict(out.get("metrics", {}))
                    if step_metrics:
                        self.metrics.update(ns, step_metrics, weight=float(bs))
                    hook_name = {
                        Stage.VALIDATE: "on_validation_batch_end",
                        Stage.TEST: "on_test_batch_end",
                        Stage.PREDICT: "on_predict_batch_end",
                    }[stage]
                    self.callbacks.fire(
                        hook_name, self, module, out, batch, batch_idx, dataloader_idx=dl_idx
                    )
                if not collect_predictions:
                    reduced = self.metrics.compute(ns, prefix=True)
                    all_results.update(reduced)
                    if multi and dl_idx == 0:
                        # Also publish plain prefix_base metrics for dataloader 0.
                        for k, v in reduced.items():
                            metric_name = k.split("/", 2)[-1]
                            all_results[f"{prefix_base}/{metric_name}"] = v

        if not collect_predictions and all_results:
            self._record_metrics(all_results, self.global_step)
            if not self._in_sanity_check and self.fabric.is_global_zero:
                self.logger.log_metrics(all_results, step=self.global_step)
        return all_results, preds

    def fit(
        self,
        module: Module,
        train_dataloaders: Iterable[Any],
        val_dataloaders: Iterable[Any] | Sequence[Iterable[Any]] | None = None,
        *,
        ckpt_path: str | Path | None = None,
    ) -> dict[str, float]:
        """Run managed training (and optional validation) for ``module``."""
        self.should_stop = False
        self._interrupted = False
        self._prepare_module_and_state(module)
        assert self._graphdef is not None and self._state is not None

        if self.record_provenance:
            self._provenance = capture_provenance(
                config=self.config,
                seed=self.fabric.seed,
                dataset_info=self.dataset_info,
            )
        if self.config is not None and self.fabric.is_global_zero:
            self.logger.log_hyperparams(self.config)

        if self.enable_model_summary and self.fabric.is_global_zero:
            print(model_summary(module).format())

        # Resolve fast_dev_run overrides.
        dev_steps = (
            int(self.fast_dev_run)
            if isinstance(self.fast_dev_run, int) and not isinstance(self.fast_dev_run, bool)
            else (1 if self.fast_dev_run else 0)
        )
        max_steps = dev_steps if dev_steps > 0 else self.max_steps
        max_epochs = 1 if dev_steps > 0 else self.max_epochs
        limit_train = dev_steps if dev_steps > 0 else self.limit_train_batches
        limit_val = dev_steps if dev_steps > 0 else self.limit_val_batches

        # Restore checkpoint (and optional iterator state) before training begins.
        train_iter_for_restore: Any = None
        if ckpt_path is not None:
            train_iter_candidate = iter(train_dataloaders)
            if isinstance(train_iter_candidate, CheckpointableIterator):
                train_iter_for_restore = train_iter_candidate
            self._restore_checkpoint(ckpt_path, data_iterator=train_iter_for_restore)

        # Install graceful SIGINT/SIGTERM handlers.
        prev_sigint = signal.getsignal(signal.SIGINT)
        prev_sigterm = signal.getsignal(signal.SIGTERM)

        def _handle_signal(signum: int, frame: Any) -> None:
            del signum, frame
            self._interrupted = True
            self.should_stop = True

        try:
            signal.signal(signal.SIGINT, _handle_signal)
            signal.signal(signal.SIGTERM, _handle_signal)
        except ValueError:
            pass  # Not on main thread.

        self.callbacks.fire("setup", self, module, Stage.FIT)
        self.callbacks.fire("on_fit_start", self, module)
        self.callbacks.fire("on_train_start", self, module)

        ema_cfg = self._find_ema_config()
        grad_monitor = self._find_grad_monitor()
        is_auto = bool(getattr(module, "automatic_optimization", True))

        if is_auto:
            opt_name, opt_cfg = next(iter(self._opt_configs.items()))
            core_step = build_auto_train_step(
                self._graphdef,
                opt_name,
                opt_cfg,
                self.fabric.precision,
                module_cls=type(module),
                accumulate_grad_batches=self.accumulate_grad_batches,
                gradient_clip_val=self.gradient_clip_val,
                gradient_clip_algorithm=self.gradient_clip_algorithm,
                nonfinite_handling=self.nonfinite_handling,
                ema_config=ema_cfg,
                jit=self.jit,
                donate=self.donate,
            )
            monitored_step: Any = None
            monitored_hist_step: Any = None
            scan_step: Any = None
            if self.steps_per_execution > 1 and self.accumulate_grad_batches == 1:
                scan_step = build_scan_train_step(core_step, jit=self.jit, donate=self.donate)
        else:
            core_step = build_custom_train_step(
                self._graphdef,
                self._opt_configs,
                self.fabric.precision,
                gradient_clip_val=self.gradient_clip_val,
                gradient_clip_algorithm=self.gradient_clip_algorithm,
                ema_config=ema_cfg,
                jit=self.jit,
                donate=self.donate,
            )
            monitored_step = None
            monitored_hist_step = None
            scan_step = None

        overfit_cache: list[Any] | None = None
        last_val_metrics: dict[str, float] = {}

        try:
            # Optional pre-training validation sanity check.
            if val_dataloaders is not None and self.num_sanity_val_steps > 0 and not dev_steps:
                self._in_sanity_check = True
                try:
                    self.callbacks.fire("on_validation_start", self, module)
                    self._eval_loop(
                        module,
                        val_dataloaders,
                        stage=Stage.VALIDATE,
                        method_name="validation_step",
                        limit_batches=self.num_sanity_val_steps,
                    )
                    self.callbacks.fire("on_validation_end", self, module)
                finally:
                    self._in_sanity_check = False

            with self.fabric.strategy.mesh_context():
                epoch = self.current_epoch
                while not self.should_stop:
                    if max_epochs is not None and epoch >= max_epochs:
                        break
                    if max_steps is not None and self.global_step >= max_steps:
                        break

                    self.current_epoch = epoch
                    self.metrics.reset("train")
                    self.callbacks.fire("on_train_epoch_start", self, module)

                    if train_iter_for_restore is not None:
                        raw_iter: Iterable[Any] = train_iter_for_restore
                        self._active_train_iter = train_iter_for_restore
                        train_iter_for_restore = None
                    elif self.overfit_batches is not None and self.overfit_batches > 0:
                        if overfit_cache is None:
                            overfit_cache = []
                            for b_i, b in enumerate(train_dataloaders):
                                if b_i >= self.overfit_batches:
                                    break
                                overfit_cache.append(b)
                        raw_iter = overfit_cache
                        self._active_train_iter = None
                    else:
                        if isinstance(train_dataloaders, Iterable):
                            it = iter(train_dataloaders)
                            self._active_train_iter = it
                            raw_iter = it
                        else:
                            raise ConfigurationError("train_dataloaders must be iterable.")

                    total_len = (
                        len(overfit_cache)
                        if overfit_cache is not None
                        else (
                            len(train_dataloaders)
                            if hasattr(train_dataloaders, "__len__")
                            else None
                        )
                    )
                    batch_cap = _resolve_limit(limit_train, total_len)

                    val_step_freq = self.validate_every_n_steps
                    if val_step_freq is None and isinstance(self.val_check_interval, int):
                        val_step_freq = self.val_check_interval
                    elif (
                        val_step_freq is None
                        and isinstance(self.val_check_interval, float)
                        and total_len is not None
                    ):
                        val_step_freq = max(1, int(self.val_check_interval * total_len))

                    def _place(raw_b: Any) -> Any:
                        return self.fabric.strategy.shard_batch(to_jax_tree(raw_b))

                    stream_iter = prefetch_to_device(
                        raw_iter, size=self.prefetch_size, place_fn=_place
                    )
                    data_start = time.perf_counter()

                    defer_sync = (
                        is_auto
                        and self.nonfinite_handling == "ignore"
                        and self.accumulate_grad_batches == 1
                        and not self.fabric.precision.use_loss_scaling
                    )

                    chunk: list[Any] = []
                    batch_idx = 0
                    for batch in stream_iter:
                        if self.should_stop:
                            break
                        if max_steps is not None and self.global_step >= max_steps:
                            break
                        if batch_cap is not None and batch_idx >= batch_cap:
                            break

                        data_dt = time.perf_counter() - data_start
                        bs = infer_batch_size(batch) or 1

                        # Optional multi-step jax.lax.scan execution.
                        if (
                            is_auto
                            and scan_step is not None
                            and grad_monitor is None
                            and self.steps_per_execution > 1
                        ):
                            chunk.append(batch)
                            batch_idx += 1
                            can_flush = len(chunk) == self.steps_per_execution
                            if max_steps is not None and self.global_step + len(chunk) == max_steps:
                                can_flush = True
                            if can_flush:
                                stacked = _stack_batches(chunk)
                                k = len(chunk)
                                t0 = time.perf_counter()
                                if k == self.steps_per_execution:
                                    self._state, chunk_out = scan_step(
                                        self._state, stacked, jnp.int32(batch_idx - k)
                                    )
                                    host_metrics = {
                                        mk: np.asarray(mv)
                                        for mk, mv in chunk_out["metrics"].items()
                                        if isinstance(mv, jax.Array) and mv.ndim == 1
                                    }
                                    for sub_i in range(k):
                                        self.global_step += 1
                                        sub_metrics = {
                                            mk: float(arr[sub_i])
                                            for mk, arr in host_metrics.items()
                                        }
                                        if sub_metrics:
                                            self.metrics.update(
                                                "train", sub_metrics, weight=float(bs)
                                            )
                                            self._record_metrics(
                                                {f"train/{mk}": v for mk, v in sub_metrics.items()},
                                                self.global_step,
                                            )
                                else:
                                    for sub_i, cb_item in enumerate(chunk):
                                        self._state, step_out = core_step(
                                            self._state, cb_item, jnp.int32(batch_idx - k + sub_i)
                                        )
                                        self.global_step = int(self._state.step)
                                        sub_metrics = _scalar_dict(step_out["metrics"])
                                        if sub_metrics:
                                            self.metrics.update(
                                                "train", sub_metrics, weight=float(bs)
                                            )
                                            self._record_metrics(
                                                {f"train/{mk}": v for mk, v in sub_metrics.items()},
                                                self.global_step,
                                            )
                                step_dt = time.perf_counter() - t0
                                self.throughput.record_step(
                                    step_duration_s=step_dt,
                                    data_duration_s=data_dt,
                                    batch_size=bs * k,
                                    num_steps=k,
                                    output_to_sync=self._state.step,
                                )
                                chunk.clear()
                                if (
                                    self.global_step % self.log_every_n_steps == 0
                                    and self.fabric.is_global_zero
                                ):
                                    to_log = self.metrics.last("train")
                                    to_log.update(self.throughput.metrics())
                                    self.logger.log_metrics(to_log, step=self.global_step)
                                if (
                                    val_dataloaders is not None
                                    and val_step_freq is not None
                                    and self.global_step > 0
                                    and self.global_step % val_step_freq == 0
                                ):
                                    self.callbacks.fire("on_validation_start", self, module)
                                    last_val_metrics, _ = self._eval_loop(
                                        module,
                                        val_dataloaders,
                                        stage=Stage.VALIDATE,
                                        method_name="validation_step",
                                        limit_batches=limit_val,
                                    )
                                    self.callbacks.fire("on_validation_end", self, module)
                            data_start = time.perf_counter()
                            continue

                        self.callbacks.fire("on_train_batch_start", self, module, batch, batch_idx)
                        t0 = time.perf_counter()

                        next_step_num = self.global_step + 1
                        want_monitor = (
                            is_auto
                            and grad_monitor is not None
                            and grad_monitor.should_run(next_step_num)
                        )
                        want_hist = bool(
                            want_monitor and grad_monitor.should_run_histograms(next_step_num)
                        )

                        if is_auto and want_monitor:
                            if want_hist:
                                if monitored_hist_step is None:
                                    monitored_hist_step = build_auto_train_step(
                                        self._graphdef,
                                        opt_name,
                                        opt_cfg,
                                        self.fabric.precision,
                                        module_cls=type(module),
                                        accumulate_grad_batches=self.accumulate_grad_batches,
                                        gradient_clip_val=self.gradient_clip_val,
                                        gradient_clip_algorithm=self.gradient_clip_algorithm,
                                        nonfinite_handling=self.nonfinite_handling,
                                        ema_config=ema_cfg,
                                        jit=self.jit,
                                        donate=self.donate,
                                        monitor_fn=grad_monitor.make_monitor_fn(
                                            include_histograms=True
                                        ),
                                    )
                                self._state, step_out = monitored_hist_step(
                                    self._state, batch, jnp.int32(batch_idx)
                                )
                            else:
                                if monitored_step is None:
                                    monitored_step = build_auto_train_step(
                                        self._graphdef,
                                        opt_name,
                                        opt_cfg,
                                        self.fabric.precision,
                                        module_cls=type(module),
                                        accumulate_grad_batches=self.accumulate_grad_batches,
                                        gradient_clip_val=self.gradient_clip_val,
                                        gradient_clip_algorithm=self.gradient_clip_algorithm,
                                        nonfinite_handling=self.nonfinite_handling,
                                        ema_config=ema_cfg,
                                        jit=self.jit,
                                        donate=self.donate,
                                        monitor_fn=grad_monitor.make_monitor_fn(
                                            include_histograms=False
                                        ),
                                    )
                                self._state, step_out = monitored_step(
                                    self._state, batch, jnp.int32(batch_idx)
                                )
                        elif is_auto:
                            self._state, step_out = core_step(
                                self._state, batch, jnp.int32(batch_idx)
                            )
                        elif grad_monitor is not None and grad_monitor.should_run(next_step_num):
                            c_hist = grad_monitor.should_run_histograms(next_step_num)
                            if c_hist:
                                if monitored_hist_step is None:
                                    monitored_hist_step = build_custom_train_step(
                                        self._graphdef,
                                        self._opt_configs,
                                        self.fabric.precision,
                                        gradient_clip_val=self.gradient_clip_val,
                                        gradient_clip_algorithm=self.gradient_clip_algorithm,
                                        ema_config=ema_cfg,
                                        jit=self.jit,
                                        donate=self.donate,
                                        monitor_fn=grad_monitor.make_monitor_fn(
                                            include_histograms=True
                                        ),
                                    )
                                self._state, step_out = monitored_hist_step(
                                    self._state, batch, jnp.int32(batch_idx), epoch
                                )
                            else:
                                if monitored_step is None:
                                    monitored_step = build_custom_train_step(
                                        self._graphdef,
                                        self._opt_configs,
                                        self.fabric.precision,
                                        gradient_clip_val=self.gradient_clip_val,
                                        gradient_clip_algorithm=self.gradient_clip_algorithm,
                                        ema_config=ema_cfg,
                                        jit=self.jit,
                                        donate=self.donate,
                                        monitor_fn=grad_monitor.make_monitor_fn(
                                            include_histograms=False
                                        ),
                                    )
                                self._state, step_out = monitored_step(
                                    self._state, batch, jnp.int32(batch_idx), epoch
                                )
                            want_monitor = True
                        else:
                            self._state, step_out = core_step(
                                self._state, batch, jnp.int32(batch_idx), epoch
                            )

                        step_dt = time.perf_counter() - t0
                        prev_step = self.global_step
                        if defer_sync and not want_monitor:
                            # Avoid host-device synchronization on non-logged steps.
                            self.global_step = prev_step + 1
                            did_update = True
                            is_finite = True
                            raw_step_metrics = step_out.get("metrics", {})
                            self._pending_metrics.append((self.global_step, bs, raw_step_metrics))
                            need_log = (
                                self.global_step % self.log_every_n_steps == 0
                                and self.fabric.is_global_zero
                            )
                            need_val = (
                                val_dataloaders is not None
                                and val_step_freq is not None
                                and self.global_step % val_step_freq == 0
                            )
                            if need_log or need_val:
                                self._flush_pending_metrics()
                            step_metrics = _scalar_dict(raw_step_metrics) if need_log else {}
                        else:
                            self._flush_pending_metrics()
                            did_update = (
                                bool(step_out["did_update"])
                                if self.nonfinite_handling != "ignore"
                                or self.accumulate_grad_batches > 1
                                or want_monitor
                                else True
                            )
                            is_finite = (
                                bool(step_out["is_finite"])
                                if self.nonfinite_handling in ("warn", "raise")
                                else True
                            )

                            if not is_finite:
                                msg = (
                                    f"Non-finite loss/gradients detected "
                                    f"at step {self.global_step + 1}."
                                )
                                if self.nonfinite_handling == "raise":
                                    raise NonFiniteError(
                                        msg, step=self.global_step + 1, loss=step_out.get("loss")
                                    )
                                if self.nonfinite_handling == "warn":
                                    print(f"[dax WARNING] {msg} Skipping update.")
                                if (
                                    int(self._state.nonfinite_consecutive)
                                    >= self.max_consecutive_nonfinite
                                ):
                                    raise NonFiniteError(
                                        "Exceeded max_consecutive_nonfinite="
                                        f"{self.max_consecutive_nonfinite}.",
                                        step=self.global_step + 1,
                                        loss=step_out.get("loss"),
                                    )

                            self.global_step = int(self._state.step)
                            step_metrics = _scalar_dict(step_out.get("metrics", {}))
                            if step_metrics:
                                self.metrics.update("train", step_metrics, weight=float(bs))
                                self._record_metrics(
                                    {f"train/{k}": v for k, v in step_metrics.items()},
                                    self.global_step,
                                )

                        self.throughput.record_step(
                            step_duration_s=step_dt,
                            data_duration_s=data_dt,
                            batch_size=bs,
                            output_to_sync=step_out["loss"],
                        )

                        if want_monitor and "monitor" in step_out and self.fabric.is_global_zero:
                            grad_monitor.emit(
                                self.logger, step_out["monitor"], step=self.global_step
                            )

                        if did_update and self.global_step > prev_step:
                            if (
                                self.global_step % self.log_every_n_steps == 0
                                and self.fabric.is_global_zero
                            ):
                                to_log = {f"train/{k}": v for k, v in step_metrics.items()}
                                to_log.update(self.throughput.metrics())
                                for oname, ostate in self._state.opt_states.items():
                                    lr = extract_lr_from_opt_state(ostate)
                                    if lr is not None:
                                        key = "lr" if oname == "default" else f"lr/{oname}"
                                        to_log[key] = float(lr)
                                self.logger.log_metrics(to_log, step=self.global_step)

                            # Keep ParameterMonitor / callbacks informed without copying weights.
                            self.callbacks.fire(
                                "on_train_batch_end", self, module, step_out, batch, batch_idx
                            )

                            if (
                                val_dataloaders is not None
                                and val_step_freq is not None
                                and self.global_step % val_step_freq == 0
                                and not self.should_stop
                            ):
                                self.callbacks.fire("on_validation_start", self, module)
                                last_val_metrics, _ = self._eval_loop(
                                    module,
                                    val_dataloaders,
                                    stage=Stage.VALIDATE,
                                    method_name="validation_step",
                                    limit_batches=limit_val,
                                )
                                self.callbacks.fire("on_validation_end", self, module)
                        else:
                            self.callbacks.fire(
                                "on_train_batch_end", self, module, step_out, batch, batch_idx
                            )

                        batch_idx += 1
                        data_start = time.perf_counter()

                    # Flush any remaining scanned chunk at end of epoch.
                    if chunk:
                        for sub_i, cb_item in enumerate(chunk):
                            if max_steps is not None and self.global_step >= max_steps:
                                break
                            self._state, step_out = core_step(
                                self._state, cb_item, jnp.int32(batch_idx - len(chunk) + sub_i)
                            )
                            self.global_step = int(self._state.step)
                            sub_metrics = _scalar_dict(step_out.get("metrics", {}))
                            if sub_metrics:
                                bs = infer_batch_size(cb_item) or 1
                                self.metrics.update("train", sub_metrics, weight=float(bs))
                                self._record_metrics(
                                    {f"train/{k}": v for k, v in sub_metrics.items()},
                                    self.global_step,
                                )
                        chunk.clear()

                    self._flush_pending_metrics()
                    train_epoch_metrics = self.metrics.compute("train", prefix=True)
                    if train_epoch_metrics:
                        self._record_metrics(train_epoch_metrics, self.global_step)
                        if self.fabric.is_global_zero:
                            self.logger.log_metrics(train_epoch_metrics, step=self.global_step)

                    self.callbacks.fire("on_train_epoch_end", self, module)

                    if (
                        val_dataloaders is not None
                        and self.check_val_every_n_epoch is not None
                        and val_step_freq is None
                        and (epoch + 1) % self.check_val_every_n_epoch == 0
                        and not self.should_stop
                    ):
                        self.callbacks.fire("on_validation_start", self, module)
                        last_val_metrics, _ = self._eval_loop(
                            module,
                            val_dataloaders,
                            stage=Stage.VALIDATE,
                            method_name="validation_step",
                            limit_batches=limit_val,
                        )
                        self.callbacks.fire("on_validation_end", self, module)

                    epoch += 1

            if self._interrupted:
                self.callbacks.fire("on_interrupt", self, module)
        except KeyboardInterrupt:
            self._interrupted = True
            self.callbacks.fire("on_interrupt", self, module)
        except BaseException as exc:
            self.callbacks.fire("on_exception", self, module, exc)
            self.logger.flush()
            self.logger.finalize(status="failed")
            raise
        finally:
            try:
                signal.signal(signal.SIGINT, prev_sigint)
                signal.signal(signal.SIGTERM, prev_sigterm)
            except (ValueError, TypeError):
                pass
            self._sync_module_from_state()
            self.callbacks.fire("on_train_end", self, module)
            self.callbacks.fire("on_fit_end", self, module)
            self.callbacks.fire("teardown", self, module, Stage.FIT)
            self.logger.flush()

        final_metrics = dict(self._current_metrics)
        final_metrics.update(last_val_metrics)
        return final_metrics

    def validate(
        self,
        module: Module,
        dataloaders: Iterable[Any] | Sequence[Iterable[Any]],
        *,
        ckpt_path: str | Path | None = None,
    ) -> dict[str, float]:
        """Run standalone validation (optionally restoring from a checkpoint)."""
        if self._state is None or self._module is not module:
            self._prepare_module_and_state(module)
        if ckpt_path is not None:
            self._restore_checkpoint(ckpt_path)
        self.callbacks.fire("setup", self, module, Stage.VALIDATE)
        self.callbacks.fire("on_validation_start", self, module)
        try:
            results, _ = self._eval_loop(
                module,
                dataloaders,
                stage=Stage.VALIDATE,
                method_name="validation_step",
                limit_batches=self.limit_val_batches,
            )
        finally:
            self.callbacks.fire("on_validation_end", self, module)
            self.callbacks.fire("teardown", self, module, Stage.VALIDATE)
            self.logger.flush()
        return results

    def test(
        self,
        module: Module,
        dataloaders: Iterable[Any] | Sequence[Iterable[Any]],
        *,
        ckpt_path: str | Path | None = None,
    ) -> dict[str, float]:
        """Run standalone testing (optionally restoring from a checkpoint)."""
        if self._state is None or self._module is not module:
            self._prepare_module_and_state(module)
        if ckpt_path is not None:
            self._restore_checkpoint(ckpt_path)
        self.callbacks.fire("setup", self, module, Stage.TEST)
        self.callbacks.fire("on_test_start", self, module)
        try:
            results, _ = self._eval_loop(
                module,
                dataloaders,
                stage=Stage.TEST,
                method_name="test_step",
                limit_batches=self.limit_test_batches,
            )
        finally:
            self.callbacks.fire("on_test_end", self, module)
            self.callbacks.fire("teardown", self, module, Stage.TEST)
            self.logger.flush()
        return results

    def predict(
        self,
        module: Module,
        dataloaders: Iterable[Any] | Sequence[Iterable[Any]],
        *,
        ckpt_path: str | Path | None = None,
    ) -> list[Any]:
        """Run standalone prediction (optionally restoring from a checkpoint)."""
        if self._state is None or self._module is not module:
            self._prepare_module_and_state(module)
        if ckpt_path is not None:
            self._restore_checkpoint(ckpt_path)
        self.callbacks.fire("setup", self, module, Stage.PREDICT)
        self.callbacks.fire("on_predict_start", self, module)
        try:
            _, preds = self._eval_loop(
                module,
                dataloaders,
                stage=Stage.PREDICT,
                method_name="predict_step",
                limit_batches=self.limit_predict_batches,
                collect_predictions=True,
            )
        finally:
            self.callbacks.fire("on_predict_end", self, module)
            self.callbacks.fire("teardown", self, module, Stage.PREDICT)
        return preds

    def finalize(self, status: str = "success") -> None:
        """Wait for pending checkpoints and finalize loggers."""
        for cb in self.checkpoint_callbacks:
            if cb.manager is not None:
                cb.manager.wait_until_finished()
        self.logger.flush()
        self.logger.finalize(status=status)
