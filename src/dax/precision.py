"""Precision policies, floating-only casting, and pure-JAX dynamic loss scaling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

from dax.exceptions import ConfigurationError


@dataclass(frozen=True)
class PrecisionPolicy:
    """Numerical precision policy controlling parameter, compute, and optimizer dtypes."""

    name: str
    param_dtype: jnp.dtype
    compute_dtype: jnp.dtype
    output_dtype: jnp.dtype
    optimizer_dtype: jnp.dtype
    use_loss_scaling: bool = False
    init_loss_scale: float = 2.0**15
    growth_factor: float = 2.0
    backoff_factor: float = 0.5
    growth_interval: int = 2000


_POLICIES: dict[str, PrecisionPolicy] = {
    "32-true": PrecisionPolicy(
        name="32-true",
        param_dtype=jnp.float32,
        compute_dtype=jnp.float32,
        output_dtype=jnp.float32,
        optimizer_dtype=jnp.float32,
    ),
    "64-true": PrecisionPolicy(
        name="64-true",
        param_dtype=jnp.float64,
        compute_dtype=jnp.float64,
        output_dtype=jnp.float64,
        optimizer_dtype=jnp.float64,
    ),
    "bf16-true": PrecisionPolicy(
        name="bf16-true",
        param_dtype=jnp.bfloat16,
        compute_dtype=jnp.bfloat16,
        output_dtype=jnp.bfloat16,
        optimizer_dtype=jnp.float32,
    ),
    "bf16-mixed": PrecisionPolicy(
        name="bf16-mixed",
        param_dtype=jnp.float32,
        compute_dtype=jnp.bfloat16,
        output_dtype=jnp.float32,
        optimizer_dtype=jnp.float32,
    ),
    "fp16-true": PrecisionPolicy(
        name="fp16-true",
        param_dtype=jnp.float16,
        compute_dtype=jnp.float16,
        output_dtype=jnp.float16,
        optimizer_dtype=jnp.float32,
    ),
    "fp16-mixed": PrecisionPolicy(
        name="fp16-mixed",
        param_dtype=jnp.float32,
        compute_dtype=jnp.float16,
        output_dtype=jnp.float32,
        optimizer_dtype=jnp.float32,
        use_loss_scaling=True,
    ),
}

_ALIASES: dict[str, str] = {
    "32": "32-true",
    "fp32": "32-true",
    "float32": "32-true",
    "64": "64-true",
    "fp64": "64-true",
    "float64": "64-true",
    "bf16": "bf16-true",
    "bfloat16": "bf16-true",
    "fp16": "fp16-true",
    "16": "fp16-true",
    "16-true": "fp16-true",
    "16-mixed": "fp16-mixed",
    "float16": "fp16-true",
}


def parse_precision(spec: str | PrecisionPolicy) -> PrecisionPolicy:
    """Resolve a string precision name or pass through a ``PrecisionPolicy``."""
    if isinstance(spec, PrecisionPolicy):
        return spec
    if not isinstance(spec, str):
        raise ConfigurationError(f"Invalid precision specification type: {type(spec).__name__}")
    key = spec.strip().lower()
    key = _ALIASES.get(key, key)
    if key not in _POLICIES:
        valid = ", ".join(sorted(_POLICIES))
        raise ConfigurationError(f"Unknown precision {spec!r}. Supported: {valid}")
    return _POLICIES[key]


def cast_floating_tree(tree: Any, dtype: Any) -> Any:
    """Cast only floating-point JAX array leaves to ``dtype``.

    Integers, booleans, PRNG keys, and non-array leaves are preserved unchanged.
    """
    target = jnp.dtype(dtype)

    def _cast(leaf: Any) -> Any:
        if isinstance(leaf, jax.Array) and jnp.issubdtype(leaf.dtype, jnp.floating):
            return leaf.astype(target) if leaf.dtype != target else leaf
        return leaf

    return jax.tree_util.tree_map(_cast, tree)


@jax.tree_util.register_pytree_node_class
class LossScaler:
    """Pure-JAX dynamic loss scaler for FP16 mixed-precision training.

    All operations are JIT-compatible and require zero host synchronization.
    """

    def __init__(
        self,
        scale: float | jax.Array = 2.0**15,
        good_steps: int | jax.Array = 0,
        *,
        growth_factor: float = 2.0,
        backoff_factor: float = 0.5,
        growth_interval: int = 2000,
        min_scale: float = 1.0,
        max_scale: float = 2.0**24,
    ) -> None:
        self.scale = jnp.asarray(scale, dtype=jnp.float32)
        self.good_steps = jnp.asarray(good_steps, dtype=jnp.int32)
        self.growth_factor = float(growth_factor)
        self.backoff_factor = float(backoff_factor)
        self.growth_interval = int(growth_interval)
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)

    @classmethod
    def from_policy(cls, policy: PrecisionPolicy) -> LossScaler:
        if not policy.use_loss_scaling:
            return cls(scale=1.0, growth_interval=policy.growth_interval)
        return cls(
            scale=policy.init_loss_scale,
            growth_factor=policy.growth_factor,
            backoff_factor=policy.backoff_factor,
            growth_interval=policy.growth_interval,
        )

    def scale_loss(self, loss: jax.Array) -> jax.Array:
        return loss * self.scale.astype(loss.dtype)

    def unscale_grads(self, grads: Any) -> Any:
        inv_scale = jnp.float32(1.0) / jnp.maximum(self.scale, jnp.float32(1e-12))

        def _unscale(g: Any) -> Any:
            if isinstance(g, jax.Array) and jnp.issubdtype(g.dtype, jnp.floating):
                return g * inv_scale.astype(g.dtype)
            return g

        return jax.tree_util.tree_map(_unscale, grads)

    def adjust(self, grads_finite: jax.Array) -> LossScaler:
        """Return an updated ``LossScaler`` given a boolean scalar ``grads_finite``."""
        finite = jnp.asarray(grads_finite, dtype=jnp.bool_)
        next_good = self.good_steps + jnp.int32(1)
        should_grow = finite & (next_good >= jnp.int32(self.growth_interval))
        grown_scale = jnp.minimum(self.scale * self.growth_factor, jnp.float32(self.max_scale))
        backed_off = jnp.maximum(self.scale * self.backoff_factor, jnp.float32(self.min_scale))

        new_scale = jnp.where(finite, jnp.where(should_grow, grown_scale, self.scale), backed_off)
        new_good = jnp.where(
            finite,
            jnp.where(should_grow, jnp.int32(0), next_good),
            jnp.int32(0),
        )
        return LossScaler(
            scale=new_scale,
            good_steps=new_good,
            growth_factor=self.growth_factor,
            backoff_factor=self.backoff_factor,
            growth_interval=self.growth_interval,
            min_scale=self.min_scale,
            max_scale=self.max_scale,
        )

    def tree_flatten(self) -> tuple[tuple[jax.Array, jax.Array], tuple[Any, ...]]:
        aux = (
            self.growth_factor,
            self.backoff_factor,
            self.growth_interval,
            self.min_scale,
            self.max_scale,
        )
        return (self.scale, self.good_steps), aux

    @classmethod
    def tree_unflatten(
        cls, aux: tuple[Any, ...], children: tuple[jax.Array, jax.Array]
    ) -> LossScaler:
        scale, good_steps = children
        growth_factor, backoff_factor, growth_interval, min_scale, max_scale = aux
        return cls(
            scale=scale,
            good_steps=good_steps,
            growth_factor=growth_factor,
            backoff_factor=backoff_factor,
            growth_interval=growth_interval,
            min_scale=min_scale,
            max_scale=max_scale,
        )


def tree_all_finite(tree: Any) -> jax.Array:
    """Return a scalar JAX boolean indicating whether all numeric leaves are finite."""
    leaves = jax.tree_util.tree_leaves(tree)
    if not leaves:
        return jnp.array(True)
    checks: list[jax.Array] = []
    for leaf in leaves:
        if isinstance(leaf, jax.Array) and (
            jnp.issubdtype(leaf.dtype, jnp.floating)
            or jnp.issubdtype(leaf.dtype, jnp.complexfloating)
        ):
            checks.append(jnp.all(jnp.isfinite(leaf)))
    if not checks:
        return jnp.array(True)
    return jnp.all(jnp.stack(checks))
