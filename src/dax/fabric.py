"""Fabric-style low-level infrastructure facade composing Dax's Layer 0 components."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import optax
from flax import nnx
from jax.sharding import Mesh

from dax.callbacks.base import Callback, CallbackList
from dax.checkpointing.manager import CheckpointManager, RestoredCheckpoint
from dax.checkpointing.policies import RetentionPolicy
from dax.data import CheckpointableIterator, prefetch_to_device, to_jax_tree
from dax.distributed import Strategy, resolve_strategy
from dax.loggers.base import HistogramData, ImageData, Logger, TableData, VideoData, coerce_logger
from dax.precision import LossScaler, PrecisionPolicy, cast_floating_tree, parse_precision
from dax.rng import RngManager


class Fabric:
    """Composable low-level training infrastructure for custom JAX training loops.

    Users retain complete ownership of the training loop while reusing Dax's
    device strategy, precision policy, RNG management, logging, callback dispatch,
    and Orbax checkpointing.
    """

    def __init__(
        self,
        *,
        strategy: str | Strategy | Mesh = "auto",
        devices: str | int | Sequence[Any] = "auto",
        precision: str | PrecisionPolicy = "32-true",
        seed: int = 0,
        loggers: Logger | Sequence[Logger] | bool | None = None,
        callbacks: Sequence[Callback] = (),
        checkpoint_dir: str | Path | None = None,
        checkpoint_policies: Sequence[RetentionPolicy] | None = None,
        async_checkpoint: bool = True,
        jit: bool = True,
    ) -> None:
        self.strategy: Strategy = resolve_strategy(strategy, devices=devices)
        self.precision: PrecisionPolicy = parse_precision(precision)
        self.seed = int(seed)
        self.rng = RngManager(self.seed)
        self.logger: Logger = coerce_logger(loggers)
        self.callbacks = CallbackList(callbacks)
        self.jit_enabled = bool(jit)
        self.loss_scaler = LossScaler.from_policy(self.precision)
        self.checkpoint_manager: CheckpointManager | None = (
            CheckpointManager(
                checkpoint_dir,
                policies=checkpoint_policies,
                async_save=async_checkpoint,
            )
            if checkpoint_dir is not None
            else None
        )

    @property
    def is_global_zero(self) -> bool:
        return self.strategy.is_global_zero

    @property
    def devices(self) -> tuple[Any, ...]:
        return self.strategy.devices

    @property
    def mesh(self) -> Mesh:
        return self.strategy.mesh

    def next_rng(self, stream: str = "train") -> jax.Array:
        return self.rng.next_key(stream)

    def rngs(self, streams: Sequence[str] | None = None, *, step: int | None = None) -> nnx.Rngs:
        return self.rng.to_nnx_rngs(streams, step=step)

    def setup_model(
        self,
        model: nnx.Module,
        *,
        partition_specs: Any = None,
    ) -> nnx.Module:
        """Place model parameters on the strategy mesh with configured parameter dtype."""
        graphdef, params, other = nnx.split(model, nnx.Param, ...)
        if self.precision.param_dtype != jnp.float32:
            params = cast_floating_tree(params, self.precision.param_dtype)
        with self.strategy.mesh_context():
            params = self.strategy.shard_params(params, partition_specs=partition_specs)
            other = self.strategy.shard_params(other)
        return nnx.merge(graphdef, params, other)

    def setup_optimizer(
        self,
        model: nnx.Module,
        tx: optax.GradientTransformation,
        *,
        wrt: Any = nnx.Param,
    ) -> tuple[optax.GradientTransformation, Any]:
        """Initialize an Optax optimizer state on the strategy mesh."""
        params = nnx.state(model, wrt)
        with self.strategy.mesh_context():
            opt_state = tx.init(params)
            opt_state = self.strategy.shard_params(opt_state)
        return tx, opt_state

    def setup(
        self,
        model: nnx.Module,
        tx: optax.GradientTransformation | None = None,
        *,
        partition_specs: Any = None,
    ) -> nnx.Module | tuple[nnx.Module, optax.GradientTransformation, Any]:
        """Prepare model (and optionally an Optax optimizer) for execution."""
        model = self.setup_model(model, partition_specs=partition_specs)
        if tx is None:
            return model
        tx, opt_state = self.setup_optimizer(model, tx)
        return model, tx, opt_state

    def setup_dataloader(
        self,
        iterable: Iterable[Any],
        *,
        prefetch_size: int = 0,
    ) -> Iterator[Any]:
        """Convert batches to JAX arrays and shard them across the strategy mesh."""

        def _place(batch: Any) -> Any:
            jax_batch = to_jax_tree(batch)
            return self.strategy.shard_batch(jax_batch)

        return prefetch_to_device(iterable, size=prefetch_size, place_fn=_place)

    def compile(self, fn: Callable[..., Any], **jit_kwargs: Any) -> Callable[..., Any]:
        """JIT-compile ``fn`` when ``self.jit_enabled`` is True, else return eager ``fn``."""
        if not self.jit_enabled:
            return fn
        return jax.jit(fn, **jit_kwargs)

    def value_and_grad(
        self,
        loss_fn: Callable[..., Any],
        *,
        has_aux: bool = False,
    ) -> Callable[..., Any]:
        """Precision-aware ``jax.value_and_grad`` wrapper."""

        def _wrapped(params: Any, *args: Any, **kwargs: Any) -> Any:
            def _inner(p: Any) -> Any:
                fwd_p = (
                    cast_floating_tree(p, self.precision.compute_dtype)
                    if self.precision.compute_dtype != self.precision.param_dtype
                    else p
                )
                out = loss_fn(fwd_p, *args, **kwargs)
                if has_aux:
                    loss, aux = out
                    scaled = (
                        self.loss_scaler.scale_loss(loss.astype(jnp.float32))
                        if self.precision.use_loss_scaling
                        else loss
                    )
                    return scaled, (loss, aux)
                scaled = (
                    self.loss_scaler.scale_loss(out.astype(jnp.float32))
                    if self.precision.use_loss_scaling
                    else out
                )
                return scaled, out

            (_, aux_pack), grads = jax.value_and_grad(_inner, has_aux=True)(params)
            if self.precision.use_loss_scaling:
                grads = self.loss_scaler.unscale_grads(grads)
            if has_aux:
                loss, aux = aux_pack
                return (loss, aux), grads
            return aux_pack, grads

        return _wrapped

    def make_train_step(
        self,
        model: nnx.Module,
        tx: optax.GradientTransformation,
        loss_fn: Callable[[nnx.Module, Any], Any],
        *,
        has_aux: bool = False,
    ) -> tuple[Any, Any, Any, Callable[[Any, Any, Any, Any], tuple[Any, Any, Any, Any]]]:
        """Build a reusable pure-JAX train step from an NNX model, Optax tx, and loss_fn."""
        graphdef, params, other = nnx.split(model, nnx.Param, ...)
        opt_state = tx.init(params)

        def _step(p: Any, o: Any, s: Any, batch: Any) -> tuple[Any, Any, Any, Any]:
            fwd_p = (
                cast_floating_tree(p, self.precision.compute_dtype)
                if self.precision.compute_dtype != self.precision.param_dtype
                else p
            )
            m = nnx.merge(graphdef, fwd_p, o)
            m.train()

            def _loss(mod: nnx.Module) -> Any:
                out = loss_fn(mod, batch)
                if has_aux:
                    loss, aux = out
                else:
                    loss, aux = out, None
                return loss.astype(jnp.float32), (loss, aux)

            (_, (loss, aux)), grads = nnx.value_and_grad(_loss, has_aux=True)(m)
            _, _, new_o = nnx.split(m, nnx.Param, ...)
            grads = jax.tree_util.tree_map(
                lambda g, pp: g.astype(pp.dtype) if isinstance(g, jax.Array) else g, grads, p
            )
            updates, new_s = tx.update(grads, s, p)
            new_p = optax.apply_updates(p, updates)
            result = (loss, aux) if has_aux else loss
            return new_p, new_o, new_s, result

        step_fn = jax.jit(_step, donate_argnums=(0, 1, 2)) if self.jit_enabled else _step
        return params, other, opt_state, step_fn

    def log(self, name: str, value: float | jax.Array, *, step: int) -> None:
        if self.is_global_zero:
            self.logger.log_metrics({name: float(value)}, step=step)

    def log_dict(self, metrics: Mapping[str, Any], *, step: int) -> None:
        if not self.is_global_zero:
            return
        clean = {k: float(v) for k, v in metrics.items() if v is not None}
        if clean:
            self.logger.log_metrics(clean, step=step)

    def log_histogram(self, name: str, data: HistogramData | Any, *, step: int) -> None:
        if self.is_global_zero:
            self.logger.log_histogram(name, data, step=step)

    def log_media(self, name: str, media: ImageData | VideoData | TableData, *, step: int) -> None:
        if self.is_global_zero:
            self.logger.log_media(name, media, step=step)

    def save_checkpoint(
        self,
        step: int,
        arrays: Any,
        *,
        manager: CheckpointManager | None = None,
        metadata: Mapping[str, Any] | None = None,
        metrics: Mapping[str, float] | None = None,
        metric_steps: Mapping[str, int] | None = None,
        epoch: int = 0,
        weights_only: bool = False,
        tags: Sequence[str] = (),
        data_iterator: CheckpointableIterator | None = None,
        force_sync: bool = False,
    ) -> Path:
        """Save a checkpoint through ``manager`` or ``self.checkpoint_manager``."""
        mgr = manager if manager is not None else self.checkpoint_manager
        if mgr is None:
            raise ValueError(
                "No CheckpointManager configured on Fabric; pass checkpoint_dir or manager."
            )
        meta = dict(metadata) if metadata is not None else {}
        meta.setdefault("rng_state", self.rng.state_dict())
        return mgr.save(
            step,
            arrays,
            metadata=meta,
            metrics=metrics,
            metric_steps=metric_steps,
            epoch=epoch,
            weights_only=weights_only,
            tags=tags,
            data_iterator=data_iterator,
            force_sync=force_sync,
        )

    def load_checkpoint(
        self,
        target: str | Path | int = "latest",
        *,
        manager: CheckpointManager | None = None,
        abstract_arrays: Any = None,
        sharding_tree: Any = None,
        strict: bool = True,
        allow_missing: bool = False,
        allow_unexpected: bool = False,
        data_iterator: CheckpointableIterator | None = None,
    ) -> RestoredCheckpoint:
        mgr = manager if manager is not None else self.checkpoint_manager
        if mgr is None:
            raise ValueError(
                "No CheckpointManager configured on Fabric; pass checkpoint_dir or manager."
            )
        restored = mgr.restore(
            target,
            abstract_arrays=abstract_arrays,
            sharding_tree=sharding_tree,
            strict=strict,
            allow_missing=allow_missing,
            allow_unexpected=allow_unexpected,
            data_iterator=data_iterator,
        )
        rng_state = restored.metadata.get("rng_state")
        if rng_state is not None:
            self.rng.load_state_dict(rng_state)
        return restored

    def call(self, hook: str, *args: Any, **kwargs: Any) -> None:
        self.callbacks.fire(hook, *args, **kwargs)

    def all_reduce(self, tree: Any, *, op: str = "mean") -> Any:
        return self.strategy.all_reduce(tree, op=op)

    def barrier(self, name: str = "dax_barrier") -> None:
        self.strategy.barrier(name)

    def print(self, *args: Any, **kwargs: Any) -> None:
        if self.is_global_zero:
            print(*args, **kwargs)

    def close(self) -> None:
        if self.checkpoint_manager is not None:
            self.checkpoint_manager.close()
        self.logger.flush()
        self.logger.finalize()
