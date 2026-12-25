"""Dax Module, State, OptimizerConfig, OptimizerHandle, and polyak_update."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import optax
from flax import nnx

from dax.exceptions import ConfigurationError
from dax.precision import LossScaler, PrecisionPolicy, cast_floating_tree, tree_all_finite


class State(nnx.Variable):
    """Non-differentiable persistent algorithm state carried through JIT and checkpoints."""


@dataclass
class OptimizerConfig:
    """Configuration binding an Optax transformation to optional parameter targets & clipping."""

    tx: optax.GradientTransformation
    target: str | Sequence[str] | Callable[[tuple[Any, ...], Any], bool] | None = None
    clip_norm: float | None = None
    clip_value: float | None = None
    lr_schedule: Callable[[int], Any] | None = None

    def build_tx(self) -> optax.GradientTransformation:
        """Build the full Optax chain including configured clipping."""
        transforms: list[optax.GradientTransformation] = []
        if self.clip_value is not None:
            transforms.append(optax.clip(float(self.clip_value)))
        if self.clip_norm is not None:
            transforms.append(optax.clip_by_global_norm(float(self.clip_norm)))
        transforms.append(self.tx)
        return transforms[0] if len(transforms) == 1 else optax.chain(*transforms)


@dataclass(frozen=True)
class StepContext:
    """Read-only per-step metadata passed to ``Module.optimization_step``."""

    global_step: jax.Array | int
    epoch: int
    batch_idx: jax.Array | int
    rngs: nnx.Rngs
    precision: PrecisionPolicy
    is_accumulating: bool = False


def extract_lr_from_opt_state(opt_state: Any) -> jax.Array | None:
    """Recursively locate ``learning_rate`` inside Optax ``InjectHyperparams`` states."""
    hyperparams = getattr(opt_state, "hyperparams", None)
    if isinstance(hyperparams, Mapping) and "learning_rate" in hyperparams:
        return jnp.asarray(hyperparams["learning_rate"])
    if isinstance(opt_state, (tuple, list)):
        for item in opt_state:
            found = extract_lr_from_opt_state(item)
            if found is not None:
                return found
    return None


def _matches_target(
    path: tuple[Any, ...],
    target: str | Sequence[str] | Callable[[tuple[Any, ...], Any], bool] | None,
    leaf: Any = None,
) -> bool:
    if target is None:
        return True
    if callable(target):
        return bool(target(path, leaf))
    dot_path = ".".join(str(p) for p in path)
    prefixes = (target,) if isinstance(target, str) else tuple(target)
    return any(dot_path == p or dot_path.startswith(f"{p}.") for p in prefixes)


def split_target_params(
    params: Any,
    target: str | Sequence[str] | Callable[[tuple[Any, ...], Any], bool] | None,
) -> tuple[Any, Any, Any]:
    """Partition ``params`` PyTree into ``(trainable, frozen, mask)`` using ``target``."""
    if target is None:
        return params, None, jax.tree_util.tree_map(lambda _: True, params)

    flat_with_path, treedef = jax.tree_util.tree_flatten_with_path(params)
    train_leaves: list[Any] = []
    frozen_leaves: list[Any] = []
    mask_leaves: list[bool] = []
    for path_keys, leaf in flat_with_path:
        raw_path = tuple(getattr(k, "key", getattr(k, "name", str(k))) for k in path_keys)
        hit = _matches_target(raw_path, target, leaf)
        mask_leaves.append(hit)
        train_leaves.append(leaf if hit else None)
        frozen_leaves.append(None if hit else leaf)
    return (
        jax.tree_util.tree_unflatten(treedef, train_leaves),
        jax.tree_util.tree_unflatten(treedef, frozen_leaves),
        jax.tree_util.tree_unflatten(treedef, mask_leaves),
    )


def merge_target_params(trainable: Any, frozen: Any, mask: Any) -> Any:
    """Recombine trainable and frozen parameter leaves from ``split_target_params``."""
    if frozen is None:
        return trainable

    def _pick(t: Any, f: Any, m: bool) -> Any:
        return t if m else f

    return jax.tree_util.tree_map(_pick, trainable, frozen, mask, is_leaf=lambda x: x is None)


def _tree_norm(tree: Any) -> jax.Array:
    leaves = [x for x in jax.tree_util.tree_leaves(tree) if isinstance(x, jax.Array)]
    if not leaves:
        return jnp.float32(0.0)
    sq = sum(jnp.sum(jnp.square(x.astype(jnp.float32))) for x in leaves)
    return jnp.sqrt(sq)


def clip_grads_tree(
    grads: Any,
    *,
    clip_norm: float | None = None,
    clip_value: float | None = None,
) -> Any:
    """Apply value and/or global-norm gradient clipping."""
    out = grads
    if clip_value is not None:
        lim = jnp.float32(clip_value)
        out = jax.tree_util.tree_map(
            lambda g: (
                jnp.clip(g, -lim.astype(g.dtype), lim.astype(g.dtype))
                if isinstance(g, jax.Array)
                else g
            ),
            out,
        )
    if clip_norm is not None:
        norm = _tree_norm(out)
        scale = jnp.minimum(jnp.float32(1.0), jnp.float32(clip_norm) / (norm + jnp.float32(1e-12)))
        out = jax.tree_util.tree_map(
            lambda g: (g * scale.astype(g.dtype)) if isinstance(g, jax.Array) else g,
            out,
        )
    return out


@dataclass
class _CapturedOptArtifacts:
    grads: Any = None
    clipped_grads: Any = None
    updates: Any = None


class OptimizerHandle:
    """JIT-compatible optimizer handle exposed inside ``Module.optimization_step``."""

    def __init__(
        self,
        name: str,
        module_getter: Callable[[], nnx.Module],
        module_setter: Callable[[Any], None],
        tx: optax.GradientTransformation,
        opt_state: Any,
        *,
        target: str | Sequence[str] | Callable[[tuple[Any, ...], Any], bool] | None = None,
        clip_norm: float | None = None,
        clip_value: float | None = None,
        lr_schedule: Callable[[int], Any] | None = None,
        precision: PrecisionPolicy | None = None,
        loss_scaler: LossScaler | None = None,
    ) -> None:
        self.name = name
        self._get_module = module_getter
        self._set_module_params = module_setter
        self.tx = tx
        self.opt_state = opt_state
        self.target = target
        self.clip_norm = clip_norm
        self.clip_value = clip_value
        self.lr_schedule = lr_schedule
        self.precision = precision
        self.loss_scaler = loss_scaler
        self.artifacts = _CapturedOptArtifacts()
        self.step_count = 0

    def _active_params(self) -> tuple[Any, Any, Any]:
        mod = self._get_module()
        params = nnx.state(mod, nnx.Param)
        return split_target_params(params, self.target)

    def value_and_grad(
        self,
        loss_fn: Callable[..., Any],
        *,
        has_aux: bool = False,
    ) -> tuple[Any, Any] | tuple[tuple[Any, Any], Any]:
        """Compute loss and gradients w.r.t. this optimizer's target params.

        Preserves mutable non-parameter state updates made inside ``loss_fn``.
        """
        mod = self._get_module()
        active_rngs = mod.__dict__.get("_dax_active_rngs")
        # Clear active_rngs before split/grad to avoid NNX aliasing across argnums.
        mod._dax_set_rngs(None)
        graphdef, params, other_state = nnx.split(mod, nnx.Param, ...)
        fwd_params = (
            cast_floating_tree(params, self.precision.compute_dtype)
            if self.precision is not None
            and self.precision.compute_dtype != self.precision.param_dtype
            else params
        )
        grad_mod = nnx.merge(graphdef, fwd_params, other_state)

        def _inner(m: nnx.Module, rngs_in: Any) -> tuple[jax.Array, tuple[Any, Any]]:
            if rngs_in is not None:
                m._dax_set_rngs(rngs_in)
            res = loss_fn(m)
            if has_aux:
                loss, aux = res
            else:
                loss, aux = res, None
            m._dax_set_rngs(None)
            loss_for_grad = loss.astype(jnp.float32)
            if (
                self.loss_scaler is not None
                and self.precision is not None
                and self.precision.use_loss_scaling
            ):
                loss_for_grad = self.loss_scaler.scale_loss(loss_for_grad)
            return loss_for_grad, (loss, aux)

        try:
            (_, (raw_loss, aux)), full_grads = nnx.value_and_grad(_inner, argnums=0, has_aux=True)(
                grad_mod, active_rngs
            )
        finally:
            mod._dax_set_rngs(active_rngs)
        _, _, new_other = nnx.split(grad_mod, nnx.Param, ...)
        grads, _, _ = split_target_params(full_grads, self.target)
        if (
            self.loss_scaler is not None
            and self.precision is not None
            and self.precision.use_loss_scaling
        ):
            grads = self.loss_scaler.unscale_grads(grads)

        # Write back mutable non-parameter state updates.
        nnx.update(mod, new_other)
        self.artifacts.grads = grads
        if has_aux:
            return (raw_loss, aux), grads
        return raw_loss, grads

    def apply_gradients(self, grads: Any, *, apply_update: bool | jax.Array = True) -> Any:
        """Apply gradients to target parameters; supports traced boolean ``apply_update``."""
        mod = self._get_module()
        params = nnx.state(mod, nnx.Param)
        trainable, frozen, mask = split_target_params(params, self.target)
        # Filter None leaves for Optax.
        t_leaves, t_def = jax.tree_util.tree_flatten(trainable)
        g_leaves = jax.tree_util.tree_leaves(grads)
        opt_params = t_leaves
        opt_grads = [
            g.astype(p.dtype) if isinstance(g, jax.Array) and isinstance(p, jax.Array) else g
            for p, g in zip(t_leaves, g_leaves, strict=True)
        ]
        clipped_leaves = clip_grads_tree(
            opt_grads, clip_norm=self.clip_norm, clip_value=self.clip_value
        )
        self.artifacts.grads = jax.tree_util.tree_unflatten(t_def, opt_grads)
        self.artifacts.clipped_grads = jax.tree_util.tree_unflatten(t_def, clipped_leaves)

        def _do_update(
            state_and_params: tuple[Any, list[Any]],
        ) -> tuple[Any, list[Any], list[Any]]:
            ostate, prms = state_and_params
            updates, new_ostate = self.tx.update(clipped_leaves, ostate, prms)
            new_prms = optax.apply_updates(prms, updates)
            return new_ostate, new_prms, updates

        def _skip_update(
            state_and_params: tuple[Any, list[Any]],
        ) -> tuple[Any, list[Any], list[Any]]:
            ostate, prms = state_and_params
            zeros = jax.tree_util.tree_map(
                lambda p: jnp.zeros_like(p) if isinstance(p, jax.Array) else p, prms
            )
            return ostate, prms, zeros

        if isinstance(apply_update, bool):
            new_ostate, new_prms, updates = (
                _do_update((self.opt_state, opt_params))
                if apply_update
                else _skip_update((self.opt_state, opt_params))
            )
        else:
            cond = jnp.asarray(apply_update, dtype=jnp.bool_)
            if (
                self.loss_scaler is not None
                and self.precision is not None
                and self.precision.use_loss_scaling
            ):
                cond = cond & tree_all_finite(clipped_leaves)
            new_ostate, new_prms, updates = jax.lax.cond(
                cond, _do_update, _skip_update, (self.opt_state, opt_params)
            )

        self.opt_state = new_ostate
        self.artifacts.updates = jax.tree_util.tree_unflatten(t_def, updates)
        new_trainable = jax.tree_util.tree_unflatten(t_def, new_prms)
        merged = merge_target_params(new_trainable, frozen, mask)
        self._set_module_params(merged)
        self.step_count += 1
        return self.artifacts.updates

    def step(
        self,
        loss_fn: Callable[..., Any],
        *,
        has_aux: bool = False,
        apply_update: bool | jax.Array = True,
    ) -> Any:
        """Convenience wrapper combining ``value_and_grad`` and ``apply_gradients``."""
        res = self.value_and_grad(loss_fn, has_aux=has_aux)
        if has_aux:
            (loss, aux), grads = res
            self.apply_gradients(grads, apply_update=apply_update)
            return loss, aux
        loss, grads = res
        self.apply_gradients(grads, apply_update=apply_update)
        return loss

    def current_lr(self, step: int | jax.Array | None = None) -> jax.Array | None:
        lr = extract_lr_from_opt_state(self.opt_state)
        if lr is not None:
            return lr
        if self.lr_schedule is not None and step is not None:
            return jnp.asarray(self.lr_schedule(step))
        return None


@dataclass
class _LoggedEntry:
    value: Any
    on_step: bool | None
    on_epoch: bool | None
    prog_bar: bool


class Module(nnx.Module):
    """Base class for managed Dax models/experiments, built directly on ``flax.nnx.Module``.

    Users may subclass without calling ``super().__init__()`` just like ``nnx.Module``.
    Engine hooks inject per-invocation RNGs and pure trace-time log buffers safely.
    """

    automatic_optimization: bool = True

    def _dax_get_log_buffer(self) -> dict[str, _LoggedEntry]:
        buf = self.__dict__.get("_dax_log_buffer")
        if buf is None:
            buf = {}
            object.__setattr__(self, "_dax_log_buffer", buf)
        return buf

    def _dax_set_rngs(self, rngs: nnx.Rngs | None) -> None:
        object.__setattr__(self, "_dax_active_rngs", rngs)

    def _dax_clear_context(self) -> dict[str, _LoggedEntry]:
        buf = self.__dict__.pop("_dax_log_buffer", {})
        object.__setattr__(self, "_dax_active_rngs", None)
        return buf

    @property
    def rngs(self) -> nnx.Rngs:
        active = self.__dict__.get("_dax_active_rngs")
        if active is None:
            raise ConfigurationError(
                "Module.rngs is only available inside a Dax-managed step or after injection."
            )
        return active

    def next_rng(self, stream: str = "train") -> jax.Array:
        """Draw a fresh PRNG key from the named stream injected for this step."""
        return self.rngs[stream]()

    def log(
        self,
        name: str,
        value: Any,
        *,
        on_step: bool | None = None,
        on_epoch: bool | None = None,
        prog_bar: bool = False,
    ) -> None:
        """Record a scalar metric to be returned cleanly out of ``jax.jit``."""
        buf = self._dax_get_log_buffer()
        buf[name] = _LoggedEntry(value=value, on_step=on_step, on_epoch=on_epoch, prog_bar=prog_bar)

    def log_dict(
        self,
        metrics: Mapping[str, Any],
        *,
        on_step: bool | None = None,
        on_epoch: bool | None = None,
        prog_bar: bool = False,
    ) -> None:
        for k, v in metrics.items():
            self.log(k, v, on_step=on_step, on_epoch=on_epoch, prog_bar=prog_bar)

    def configure_optimizers(
        self,
    ) -> (
        optax.GradientTransformation
        | OptimizerConfig
        | Mapping[str, optax.GradientTransformation | OptimizerConfig]
    ):
        raise NotImplementedError("Subclasses must implement configure_optimizers().")

    def training_step(self, batch: Any, batch_idx: int) -> Any:
        raise NotImplementedError(
            "Subclasses with automatic_optimization=True must implement training_step()."
        )

    def optimization_step(
        self,
        batch: Any,
        batch_idx: int,
        optimizers: Mapping[str, OptimizerHandle],
        step_ctx: StepContext,
    ) -> Any:
        raise NotImplementedError(
            "Subclasses with automatic_optimization=False must implement optimization_step()."
        )

    def validation_step(self, batch: Any, batch_idx: int, dataloader_idx: int = 0) -> Any:
        raise NotImplementedError("Subclasses must implement validation_step() to validate.")

    def test_step(self, batch: Any, batch_idx: int, dataloader_idx: int = 0) -> Any:
        raise NotImplementedError("Subclasses must implement test_step() to test.")

    def predict_step(self, batch: Any, batch_idx: int, dataloader_idx: int = 0) -> Any:
        return self(batch)

    def transform_gradients(self, grads: Any, step_idx: jax.Array | int) -> Any:
        """Optional in-JIT gradient transformation hook before clipping/update."""
        del step_idx
        return grads

    def on_after_optimizer_step_jit(self, step_idx: jax.Array | int) -> None:
        """Optional in-JIT hook run immediately after optimizer update (e.g., Polyak update)."""
        del step_idx

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Optional hook to attach custom JSON-serializable state to checkpoints."""
        del checkpoint

    def on_load_checkpoint(self, checkpoint: Mapping[str, Any]) -> None:
        """Optional hook to restore custom state saved in ``on_save_checkpoint``."""
        del checkpoint


def polyak_update(
    target_module: nnx.Module, source_module: nnx.Module, tau: float | jax.Array
) -> None:
    """In-place JIT-compatible Polyak averaging of ``nnx.Param`` leaves.

    Updates ``target = tau * source + (1 - tau) * target``.
    """
    t_params = nnx.state(target_module, nnx.Param)
    s_params = nnx.state(source_module, nnx.Param)
    tau_arr = jnp.asarray(tau, dtype=jnp.float32)

    def _blend(t: Any, s: Any) -> Any:
        if (
            isinstance(t, jax.Array)
            and isinstance(s, jax.Array)
            and jnp.issubdtype(t.dtype, jnp.floating)
        ):
            w = tau_arr.astype(t.dtype)
            return w * s.astype(t.dtype) + (jnp.asarray(1.0, t.dtype) - w) * t
        return t

    nnx.update(target_module, jax.tree_util.tree_map(_blend, t_params, s_params))


def normalize_optimizer_configs(raw: Any) -> dict[str, OptimizerConfig]:
    """Normalize return value of ``configure_optimizers`` into ``dict[str, OptimizerConfig]``."""
    if isinstance(raw, OptimizerConfig):
        return {"default": raw}
    if isinstance(raw, optax.GradientTransformation):
        return {"default": OptimizerConfig(tx=raw)}
    if isinstance(raw, Mapping):
        out: dict[str, OptimizerConfig] = {}
        for name, item in raw.items():
            if isinstance(item, OptimizerConfig):
                out[str(name)] = item
            elif isinstance(item, optax.GradientTransformation):
                out[str(name)] = OptimizerConfig(tx=item)
            else:
                raise ConfigurationError(
                    f"Optimizer entry {name!r} must be GradientTransformation or OptimizerConfig, "
                    f"got {type(item).__name__}."
                )
        if not out:
            raise ConfigurationError("configure_optimizers() returned an empty mapping.")
        return out
    raise ConfigurationError(
        "configure_optimizers() must return an optax.GradientTransformation, "
        f"OptimizerConfig, or mapping of them; got {type(raw).__name__}."
    )
