"""Pure-JAX functional execution engine for Dax (JIT, scan, custom optimization, eval)."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import optax
from flax import nnx

from dax.exceptions import ConfigurationError
from dax.module import (
    Module,
    OptimizerConfig,
    OptimizerHandle,
    StepContext,
    clip_grads_tree,
    merge_target_params,
    split_target_params,
)
from dax.precision import LossScaler, PrecisionPolicy, cast_floating_tree, tree_all_finite


def _accepts_extra_arg(fn: Callable[..., Any], n_positional: int) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    count = 0
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            return True
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            count += 1
    return count >= n_positional


@jax.tree_util.register_pytree_node_class
@dataclass
class TrainState:
    """Pure-JAX training state container carried across compiled steps and checkpoints."""

    params: Any
    other_state: Any
    opt_states: dict[str, Any]
    rng_keys: dict[str, jax.Array]
    grad_accum: Any
    loss_scaler: LossScaler
    ema_params: Any
    step: jax.Array
    micro_step: jax.Array
    nonfinite_consecutive: jax.Array

    def tree_flatten(self) -> tuple[tuple[Any, ...], None]:
        return (
            self.params,
            self.other_state,
            self.opt_states,
            self.rng_keys,
            self.grad_accum,
            self.loss_scaler,
            self.ema_params,
            self.step,
            self.micro_step,
            self.nonfinite_consecutive,
        ), None

    @classmethod
    def tree_unflatten(cls, aux: None, children: tuple[Any, ...]) -> TrainState:
        del aux
        return cls(*children)


def _extract_loss_and_metrics(result: Any) -> tuple[jax.Array, dict[str, Any]]:
    if isinstance(result, Mapping):
        if "loss" not in result:
            raise ConfigurationError(
                f"training_step() returned a dict without a 'loss' key. Keys: {sorted(result)}"
            )
        loss = jnp.asarray(result["loss"])
        metrics = {k: v for k, v in result.items() if k != "loss"}
        metrics["loss"] = loss
        return loss, metrics
    loss = jnp.asarray(result)
    return loss, {"loss": loss}


def _collect_logged_values(module: Module) -> dict[str, Any]:
    raw = module._dax_clear_context()
    return {k: entry.value for k, entry in raw.items()}


def _derive_step_rngs(rng_keys: Mapping[str, jax.Array], counter: jax.Array) -> nnx.Rngs:
    derived = {name: jax.random.fold_in(key, counter) for name, key in rng_keys.items()}
    return nnx.Rngs(**derived)


def _update_ema(
    ema_params: Any,
    params: Any,
    decay: float,
    step: jax.Array,
    *,
    warmup_steps: int = 0,
    use_num_updates: bool = True,
    update_every_n_steps: int = 1,
) -> Any:
    if ema_params is None:
        return None
    d = jnp.float32(decay)
    if use_num_updates:
        effective_step = jnp.maximum(step - jnp.int32(warmup_steps), jnp.int32(0)).astype(
            jnp.float32
        )
        d = jnp.minimum(
            d, (jnp.float32(1.0) + effective_step) / (jnp.float32(10.0) + effective_step)
        )
    if warmup_steps > 0:
        d = jnp.where(step < jnp.int32(warmup_steps), jnp.float32(0.0), d)

    def _do_ema(pair: tuple[Any, Any]) -> Any:
        ema_p, cur_p = pair

        def _blend(e: Any, p: Any) -> Any:
            if (
                isinstance(e, jax.Array)
                and isinstance(p, jax.Array)
                and jnp.issubdtype(e.dtype, jnp.floating)
            ):
                wd = d.astype(e.dtype)
                return wd * e + (jnp.asarray(1.0, e.dtype) - wd) * p.astype(e.dtype)
            return p

        return jax.tree_util.tree_map(_blend, ema_p, cur_p)

    def _keep(pair: tuple[Any, Any]) -> Any:
        return pair[0]

    if update_every_n_steps > 1:
        cond = (step % jnp.int32(update_every_n_steps)) == jnp.int32(0)
        return jax.lax.cond(cond, _do_ema, _keep, (ema_params, params))
    return _do_ema((ema_params, params))


def _zeros_like_tree(tree: Any) -> Any:
    return jax.tree_util.tree_map(
        lambda x: jnp.zeros_like(x) if isinstance(x, jax.Array) else x, tree
    )


def _add_trees(a: Any, b: Any) -> Any:
    return jax.tree_util.tree_map(
        lambda x, y: (x + y) if isinstance(x, jax.Array) and isinstance(y, jax.Array) else x, a, b
    )


def _scale_tree(tree: Any, factor: jax.Array) -> Any:
    return jax.tree_util.tree_map(
        lambda x: (x * factor.astype(x.dtype)) if isinstance(x, jax.Array) else x, tree
    )


def init_train_state(
    module: Module,
    optimizer_configs: Mapping[str, OptimizerConfig],
    rng_keys: Mapping[str, jax.Array],
    precision: PrecisionPolicy,
    *,
    accumulate_grad_batches: int = 1,
    enable_ema: bool = False,
) -> tuple[Any, TrainState]:
    """Split ``module`` into static ``graphdef`` and pure-JAX ``TrainState``."""
    graphdef, params, other_state = nnx.split(module, nnx.Param, ...)
    if precision.param_dtype != jnp.float32 or any(
        isinstance(x, jax.Array)
        and jnp.issubdtype(x.dtype, jnp.floating)
        and x.dtype != jnp.float32
        for x in jax.tree_util.tree_leaves(params)
    ):
        params = cast_floating_tree(params, precision.param_dtype)

    opt_states: dict[str, Any] = {}
    for name, cfg in optimizer_configs.items():
        tx = cfg.build_tx()
        trainable, _, _ = split_target_params(params, cfg.target)
        t_leaves = jax.tree_util.tree_leaves(trainable)
        if precision.optimizer_dtype != precision.param_dtype:
            t_leaves = cast_floating_tree(t_leaves, precision.optimizer_dtype)
        opt_states[name] = tx.init(t_leaves)

    grad_accum = _zeros_like_tree(params) if accumulate_grad_batches > 1 else None
    ema_params = (
        jax.tree_util.tree_map(lambda x: x.copy() if isinstance(x, jax.Array) else x, params)
        if enable_ema
        else None
    )

    state = TrainState(
        params=params,
        other_state=other_state,
        opt_states=opt_states,
        rng_keys={k: jnp.array(v, copy=True) for k, v in rng_keys.items()},
        grad_accum=grad_accum,
        loss_scaler=LossScaler.from_policy(precision),
        ema_params=ema_params,
        step=jnp.int32(0),
        micro_step=jnp.int32(0),
        nonfinite_consecutive=jnp.int32(0),
    )
    return graphdef, state


def build_auto_train_step(
    graphdef: Any,
    opt_name: str,
    opt_cfg: OptimizerConfig,
    precision: PrecisionPolicy,
    *,
    module_cls: type[Any] | None = None,
    accumulate_grad_batches: int = 1,
    gradient_clip_val: float | None = None,
    gradient_clip_algorithm: str = "norm",
    nonfinite_handling: str = "skip",
    ema_config: Mapping[str, Any] | None = None,
    jit: bool = True,
    donate: bool = True,
    monitor_fn: Callable[[Any, Any, Any, Any], dict[str, Any]] | None = None,
) -> Callable[[TrainState, Any, jax.Array], tuple[TrainState, dict[str, Any]]]:
    """Build a compiled (or eager) training step for ``automatic_optimization=True``."""
    tx = opt_cfg.tx
    clip_norm = opt_cfg.clip_norm
    clip_value = opt_cfg.clip_value
    if gradient_clip_val is not None:
        if gradient_clip_algorithm == "norm":
            clip_norm = float(gradient_clip_val)
        elif gradient_clip_algorithm == "value":
            clip_value = float(gradient_clip_val)
        else:
            raise ConfigurationError(
                f"Unknown gradient_clip_algorithm {gradient_clip_algorithm!r}. "
                "Expected 'norm' or 'value'."
            )

    accum = max(1, int(accumulate_grad_batches))
    check_finite = nonfinite_handling != "ignore" or precision.use_loss_scaling
    use_ema = ema_config is not None

    # Inspect training_step signature once outside trace.
    step_takes_rngs = (
        _accepts_extra_arg(module_cls.training_step, 4) if module_cls is not None else False
    )

    def _step_fn(
        state: TrainState, batch: Any, batch_idx: jax.Array
    ) -> tuple[TrainState, dict[str, Any]]:
        step_rngs = _derive_step_rngs(state.rng_keys, state.micro_step)
        compute_batch = (
            cast_floating_tree(batch, precision.compute_dtype)
            if precision.compute_dtype != precision.param_dtype
            else batch
        )

        trainable, frozen, mask = split_target_params(state.params, opt_cfg.target)
        t_leaves, t_def = jax.tree_util.tree_flatten(trainable)

        fwd_params = (
            cast_floating_tree(state.params, precision.compute_dtype)
            if precision.compute_dtype != precision.param_dtype
            else state.params
        )
        grad_mod = nnx.merge(graphdef, fwd_params, state.other_state)
        grad_mod.train()

        def _loss_fn(
            m: Module, rngs_in: nnx.Rngs
        ) -> tuple[jax.Array, tuple[jax.Array, dict[str, Any], dict[str, Any]]]:
            m._dax_set_rngs(rngs_in)
            raw_res = (
                m.training_step(compute_batch, batch_idx, rngs_in)
                if step_takes_rngs
                else m.training_step(compute_batch, batch_idx)
            )
            loss, metrics = _extract_loss_and_metrics(raw_res)
            logged = _collect_logged_values(m)
            loss_for_grad = loss.astype(jnp.float32)
            if precision.use_loss_scaling:
                loss_for_grad = state.loss_scaler.scale_loss(loss_for_grad)
            return loss_for_grad, (loss, metrics, logged)

        (_, (raw_loss, metrics, logged)), full_nnx_grads = nnx.value_and_grad(
            _loss_fn, argnums=0, has_aux=True
        )(grad_mod, step_rngs)
        # Drop any nnx.Intermediate values sown during forward so graphdef stays stable.
        if nnx.state(grad_mod, nnx.Intermediate):
            nnx.pop(grad_mod, nnx.Intermediate)
        _, _, new_other = nnx.split(grad_mod, nnx.Param, ...)
        t_raw_grads, _, _ = split_target_params(full_nnx_grads, opt_cfg.target)
        flat_grads = jax.tree_util.tree_leaves(t_raw_grads)

        if precision.use_loss_scaling:
            flat_grads = state.loss_scaler.unscale_grads(flat_grads)
        # Cast gradients to optimizer/param dtype for numerical stability.
        flat_grads = [
            g.astype(p.dtype) if isinstance(g, jax.Array) and isinstance(p, jax.Array) else g
            for p, g in zip(t_leaves, flat_grads, strict=True)
        ]

        grads_full = merge_target_params(
            jax.tree_util.tree_unflatten(t_def, flat_grads),
            _zeros_like_tree(frozen) if frozen is not None else None,
            mask,
        )
        # Optional in-JIT gradient transformation hook.
        hook_mod = nnx.merge(graphdef, state.params, new_other)
        grads_full = hook_mod.transform_gradients(grads_full, state.step)
        t_grads, _, _ = split_target_params(grads_full, opt_cfg.target)
        flat_grads = jax.tree_util.tree_leaves(t_grads)

        # Gradient accumulation handling.
        if accum > 1:
            accum_tree = merge_target_params(
                jax.tree_util.tree_unflatten(t_def, flat_grads),
                _zeros_like_tree(frozen) if frozen is not None else None,
                mask,
            )
            new_accum = _add_trees(state.grad_accum, accum_tree)
            is_update_step = ((state.micro_step + jnp.int32(1)) % jnp.int32(accum)) == jnp.int32(0)
            avg_accum = _scale_tree(new_accum, jnp.float32(1.0 / accum))
            eff_trainable, _, _ = split_target_params(avg_accum, opt_cfg.target)
            eff_flat_grads = jax.tree_util.tree_leaves(eff_trainable)
            next_accum = jax.lax.cond(
                is_update_step,
                lambda a: _zeros_like_tree(a),
                lambda a: a,
                new_accum,
            )
        else:
            is_update_step = jnp.array(True)
            eff_flat_grads = flat_grads
            next_accum = state.grad_accum

        raw_grads_tree = jax.tree_util.tree_unflatten(t_def, eff_flat_grads)
        clipped_flat_grads = clip_grads_tree(
            eff_flat_grads, clip_norm=clip_norm, clip_value=clip_value
        )
        clipped_grads_tree = jax.tree_util.tree_unflatten(t_def, clipped_flat_grads)

        if check_finite:
            grads_finite = tree_all_finite(clipped_flat_grads) & jnp.isfinite(raw_loss)
        else:
            grads_finite = jnp.array(True)

        should_apply = is_update_step & grads_finite

        def _apply(
            carry: tuple[Any, list[Any], Any],
        ) -> tuple[Any, list[Any], Any, list[Any]]:
            ostate, prms, other = carry
            use_opt_cast = precision.optimizer_dtype != precision.param_dtype
            opt_prms = cast_floating_tree(prms, precision.optimizer_dtype) if use_opt_cast else prms
            opt_grads = (
                cast_floating_tree(clipped_flat_grads, precision.optimizer_dtype)
                if use_opt_cast
                else clipped_flat_grads
            )
            updates, new_ostate = tx.update(opt_grads, ostate, opt_prms)
            new_opt_prms = optax.apply_updates(opt_prms, updates)
            new_prms = (
                [
                    np_.astype(p.dtype)
                    if isinstance(np_, jax.Array) and isinstance(p, jax.Array)
                    else np_
                    for p, np_ in zip(prms, new_opt_prms, strict=True)
                ]
                if use_opt_cast
                else new_opt_prms
            )
            full_new = merge_target_params(
                jax.tree_util.tree_unflatten(t_def, new_prms), frozen, mask
            )
            post_mod = nnx.merge(graphdef, full_new, other)
            post_mod.on_after_optimizer_step_jit(state.step)
            _, post_params, post_other = nnx.split(post_mod, nnx.Param, ...)
            post_t, _, _ = split_target_params(post_params, opt_cfg.target)
            out_updates = (
                [
                    u.astype(p.dtype)
                    if isinstance(u, jax.Array) and isinstance(p, jax.Array)
                    else u
                    for p, u in zip(prms, updates, strict=True)
                ]
                if use_opt_cast
                else updates
            )
            return new_ostate, jax.tree_util.tree_leaves(post_t), post_other, out_updates

        def _skip(
            carry: tuple[Any, list[Any], Any],
        ) -> tuple[Any, list[Any], Any, list[Any]]:
            ostate, prms, other = carry
            return ostate, prms, other, _zeros_like_tree(prms)

        new_opt_state, new_t_leaves, final_other, updates_flat = jax.lax.cond(
            should_apply,
            _apply,
            _skip,
            (state.opt_states[opt_name], t_leaves, new_other),
        )

        new_params = merge_target_params(
            jax.tree_util.tree_unflatten(t_def, new_t_leaves), frozen, mask
        )
        new_opt_states = dict(state.opt_states)
        new_opt_states[opt_name] = new_opt_state

        new_scaler = (
            jax.lax.cond(
                is_update_step,
                lambda s: s.adjust(grads_finite),
                lambda s: s,
                state.loss_scaler,
            )
            if precision.use_loss_scaling
            else state.loss_scaler
        )

        new_step = state.step + should_apply.astype(jnp.int32)
        new_micro = state.micro_step + jnp.int32(1)
        new_nf = jax.lax.cond(
            is_update_step,
            lambda c: jnp.where(grads_finite, jnp.int32(0), c + jnp.int32(1)),
            lambda c: c,
            state.nonfinite_consecutive,
        )

        if use_ema and ema_config is not None:
            new_ema = jax.lax.cond(
                should_apply,
                lambda ep: _update_ema(
                    ep,
                    new_params,
                    ema_config["decay"],
                    new_step,
                    warmup_steps=ema_config.get("warmup_steps", 0),
                    use_num_updates=ema_config.get("use_num_updates", True),
                    update_every_n_steps=ema_config.get("update_every_n_steps", 1),
                ),
                lambda ep: ep,
                state.ema_params,
            )
        else:
            new_ema = state.ema_params

        next_state = TrainState(
            params=new_params,
            other_state=final_other,
            opt_states=new_opt_states,
            rng_keys=state.rng_keys,
            grad_accum=next_accum,
            loss_scaler=new_scaler,
            ema_params=new_ema,
            step=new_step,
            micro_step=new_micro,
            nonfinite_consecutive=new_nf,
        )

        merged_metrics: dict[str, Any] = {}
        merged_metrics.update(metrics)
        merged_metrics.update(logged)

        out: dict[str, Any] = {
            "loss": raw_loss,
            "metrics": merged_metrics,
            "did_update": should_apply,
            "is_finite": grads_finite,
        }
        if monitor_fn is not None:
            updates_tree = jax.tree_util.tree_unflatten(t_def, updates_flat)
            out["monitor"] = monitor_fn(raw_grads_tree, clipped_grads_tree, updates_tree, trainable)
        return next_state, out

    if not jit:
        return _step_fn
    donate_argnums = (0,) if donate else ()
    return jax.jit(_step_fn, donate_argnums=donate_argnums)


def build_scan_train_step(
    single_step_fn: Callable[[TrainState, Any, jax.Array], tuple[TrainState, dict[str, Any]]],
    *,
    jit: bool = True,
    donate: bool = True,
) -> Callable[[TrainState, Any, jax.Array], tuple[TrainState, dict[str, Any]]]:
    """Wrap a single auto train step in ``jax.lax.scan`` over a stacked chunk of batches."""

    def _scan_fn(
        state: TrainState, batch_chunk: Any, start_idx: jax.Array
    ) -> tuple[TrainState, dict[str, Any]]:
        def _body(
            carry: TrainState, xs: tuple[Any, jax.Array]
        ) -> tuple[TrainState, dict[str, Any]]:
            b, offset = xs
            return single_step_fn(carry, b, start_idx + offset)

        first_leaf = jax.tree_util.tree_leaves(batch_chunk)[0]
        k = first_leaf.shape[0]
        offsets = jnp.arange(k, dtype=jnp.int32)
        return jax.lax.scan(_body, state, (batch_chunk, offsets))

    if not jit:
        return _scan_fn
    donate_argnums = (0,) if donate else ()
    return jax.jit(_scan_fn, donate_argnums=donate_argnums)


def build_custom_train_step(
    graphdef: Any,
    opt_configs: Mapping[str, OptimizerConfig],
    precision: PrecisionPolicy,
    *,
    gradient_clip_val: float | None = None,
    gradient_clip_algorithm: str = "norm",
    ema_config: Mapping[str, Any] | None = None,
    jit: bool = True,
    donate: bool = True,
    monitor_fn: Callable[[Any, Any, Any, Any], dict[str, Any]] | None = None,
) -> Callable[[TrainState, Any, jax.Array, int], tuple[TrainState, dict[str, Any]]]:
    """Build a compiled (or eager) step for ``automatic_optimization=False``."""
    tx_map = {name: cfg.tx for name, cfg in opt_configs.items()}

    def _step_fn(
        state: TrainState, batch: Any, batch_idx: jax.Array, epoch: int = 0
    ) -> tuple[TrainState, dict[str, Any]]:
        step_rngs = _derive_step_rngs(state.rng_keys, state.micro_step)
        compute_batch = (
            cast_floating_tree(batch, precision.compute_dtype)
            if precision.compute_dtype != precision.param_dtype
            else batch
        )
        mod = nnx.merge(graphdef, state.params, state.other_state)
        mod.train()
        mod._dax_set_rngs(step_rngs)

        def _get_mod() -> nnx.Module:
            return mod

        def _set_params(new_p: Any) -> None:
            nnx.update(mod, new_p)

        handles: dict[str, OptimizerHandle] = {}
        for name, cfg in opt_configs.items():
            c_norm = cfg.clip_norm
            c_val = cfg.clip_value
            if gradient_clip_val is not None:
                if gradient_clip_algorithm == "norm" and c_norm is None:
                    c_norm = float(gradient_clip_val)
                elif gradient_clip_algorithm == "value" and c_val is None:
                    c_val = float(gradient_clip_val)
            handles[name] = OptimizerHandle(
                name=name,
                module_getter=_get_mod,
                module_setter=_set_params,
                tx=tx_map[name],
                opt_state=state.opt_states[name],
                target=cfg.target,
                clip_norm=c_norm,
                clip_value=c_val,
                lr_schedule=cfg.lr_schedule,
                precision=precision,
                loss_scaler=state.loss_scaler,
            )

        ctx = StepContext(
            global_step=state.step,
            epoch=epoch,
            batch_idx=batch_idx,
            rngs=step_rngs,
            precision=precision,
        )
        raw_res = mod.optimization_step(compute_batch, batch_idx, handles, ctx)
        logged = _collect_logged_values(mod)
        if nnx.state(mod, nnx.Intermediate):
            nnx.pop(mod, nnx.Intermediate)
        _, new_params, new_other = nnx.split(mod, nnx.Param, ...)
        new_opt_states = {name: h.opt_state for name, h in handles.items()}

        metrics: dict[str, Any] = {}
        loss_val = jnp.float32(jnp.nan)
        if isinstance(raw_res, Mapping):
            metrics.update(raw_res)
            if "loss" in raw_res:
                loss_val = jnp.asarray(raw_res["loss"])
        elif raw_res is not None:
            loss_val = jnp.asarray(raw_res)
            metrics["loss"] = loss_val
        metrics.update(logged)

        new_step = state.step + jnp.int32(1)
        new_micro = state.micro_step + jnp.int32(1)
        new_ema = (
            _update_ema(
                state.ema_params,
                new_params,
                ema_config["decay"],
                new_step,
                warmup_steps=ema_config.get("warmup_steps", 0),
                use_num_updates=ema_config.get("use_num_updates", True),
                update_every_n_steps=ema_config.get("update_every_n_steps", 1),
            )
            if ema_config is not None
            else state.ema_params
        )

        next_state = TrainState(
            params=new_params,
            other_state=new_other,
            opt_states=new_opt_states,
            rng_keys=state.rng_keys,
            grad_accum=state.grad_accum,
            loss_scaler=state.loss_scaler,
            ema_params=new_ema,
            step=new_step,
            micro_step=new_micro,
            nonfinite_consecutive=state.nonfinite_consecutive,
        )
        out_payload: dict[str, Any] = {
            "loss": loss_val,
            "metrics": metrics,
            "did_update": jnp.array(True),
            "is_finite": jnp.array(True),
        }
        if monitor_fn is not None:
            raw_grads_all = {
                name: h.artifacts.grads
                for name, h in handles.items()
                if h.artifacts.grads is not None
            }
            clipped_all = {
                name: (
                    h.artifacts.clipped_grads
                    if h.artifacts.clipped_grads is not None
                    else h.artifacts.grads
                )
                for name, h in handles.items()
                if h.artifacts.grads is not None
            }
            updates_all = {
                name: h.artifacts.updates
                for name, h in handles.items()
                if h.artifacts.updates is not None
            }
            if raw_grads_all:
                out_payload["monitor"] = monitor_fn(
                    raw_grads_all, clipped_all, updates_all, new_params
                )
        return next_state, out_payload

    if not jit:
        return _step_fn
    # Custom steps often hold cloned target networks sharing initial buffers.
    return jax.jit(_step_fn, static_argnums=(3,))


def build_eval_step(
    graphdef: Any,
    method_name: str,
    precision: PrecisionPolicy,
    *,
    module_cls: type[Any] | None = None,
    jit: bool = True,
) -> Callable[[Any, Any, dict[str, jax.Array], Any, jax.Array, int], dict[str, Any]]:
    """Build a pure evaluation/prediction step that never mutates training state."""
    takes_dl_idx = (
        _accepts_extra_arg(getattr(module_cls, method_name), 4)
        if module_cls is not None and hasattr(module_cls, method_name)
        else False
    )

    def _eval_fn(
        params: Any,
        other_state: Any,
        eval_rng_keys: dict[str, jax.Array],
        batch: Any,
        batch_idx: jax.Array,
        dataloader_idx: int = 0,
    ) -> dict[str, Any]:
        eval_rngs = _derive_step_rngs(eval_rng_keys, batch_idx)
        fwd_params = (
            cast_floating_tree(params, precision.compute_dtype)
            if precision.compute_dtype != precision.param_dtype
            else params
        )
        compute_batch = (
            cast_floating_tree(batch, precision.compute_dtype)
            if precision.compute_dtype != precision.param_dtype
            else batch
        )
        mod = nnx.merge(graphdef, fwd_params, other_state)
        mod.eval()
        mod._dax_set_rngs(eval_rngs)
        fn = getattr(mod, method_name)
        out = (
            fn(compute_batch, batch_idx, dataloader_idx)
            if takes_dl_idx
            else fn(compute_batch, batch_idx)
        )
        logged = _collect_logged_values(mod)
        if method_name == "predict_step":
            return {"predictions": out, "metrics": logged}
        metrics: dict[str, Any] = {}
        if isinstance(out, Mapping):
            metrics.update(out)
        elif out is not None:
            metrics["loss"] = jnp.asarray(out)
        metrics.update(logged)
        return {"metrics": metrics}

    if not jit:
        return _eval_fn
    return jax.jit(_eval_fn, static_argnums=(5,))
