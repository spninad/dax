"""Explicit, reproducible, checkpointable RNG management for JAX and Flax NNX."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from dax.exceptions import ConfigurationError

DEFAULT_STREAMS: tuple[str, ...] = ("params", "dropout", "train", "val", "test", "predict")


@dataclass(frozen=True)
class KeySpec:
    """Serialization metadata for a typed JAX PRNG key array."""

    impl: str


def _is_prng_key(x: Any) -> bool:
    return isinstance(x, jax.Array) and jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key)


def _impl_name(key: jax.Array) -> str:
    impl = jax.random.key_impl(key)
    if isinstance(impl, str):
        return impl
    return str(getattr(impl, "name", impl))


def encode_prng_keys(tree: Any) -> tuple[Any, dict[str, KeySpec]]:
    """Replace typed JAX PRNG key leaves in a PyTree with uint32 key data.

    Returns ``(encoded_tree, key_specs)`` where ``key_specs`` maps flattened
    path indices (as string keys) to their original PRNG implementation names.
    Orbax can serialize the resulting plain integer arrays reliably.
    """
    leaves, treedef = jax.tree_util.tree_flatten(tree)
    new_leaves: list[Any] = []
    specs: dict[str, KeySpec] = {}
    for i, leaf in enumerate(leaves):
        if _is_prng_key(leaf):
            specs[str(i)] = KeySpec(impl=_impl_name(leaf))
            new_leaves.append(jax.random.key_data(leaf))
        else:
            new_leaves.append(leaf)
    return jax.tree_util.tree_unflatten(treedef, new_leaves), specs


def decode_prng_keys(tree: Any, specs: Mapping[str, KeySpec | Mapping[str, Any]]) -> Any:
    """Restore typed JAX PRNG key leaves previously encoded by ``encode_prng_keys``."""
    if not specs:
        return tree
    leaves, treedef = jax.tree_util.tree_flatten(tree)
    new_leaves: list[Any] = []
    for i, leaf in enumerate(leaves):
        spec = specs.get(str(i))
        if spec is not None:
            impl = spec.impl if isinstance(spec, KeySpec) else spec["impl"]
            arr = jnp.asarray(leaf, dtype=jnp.uint32)
            new_leaves.append(jax.random.wrap_key_data(arr, impl=impl))
        else:
            new_leaves.append(leaf)
    return jax.tree_util.tree_unflatten(treedef, new_leaves)


def serialize_key_specs(specs: Mapping[str, KeySpec]) -> dict[str, dict[str, str]]:
    """Convert ``KeySpec`` mapping into JSON-serializable dicts."""
    return {k: {"impl": v.impl} for k, v in specs.items()}


def _make_stream_key(root_key: jax.Array, name: str) -> jax.Array:
    # Deterministic hash independent of Python's PYTHONHASHSEED.
    h = 0
    for ch in name:
        h = (h * 131 + ord(ch)) & 0x7FFFFFFF
    return jax.random.fold_in(root_key, h)


class RngManager:
    """Centralized manager for explicit named JAX RNG streams.

    Each stream stores its own base key and monotonic integer counter. Drawing a
    key for evaluation via ``fork_for_stage`` derives an independent child
    manager without mutating training counters.
    """

    def __init__(
        self,
        seed: int | jax.Array = 0,
        streams: Sequence[str] = DEFAULT_STREAMS,
    ) -> None:
        if isinstance(seed, jax.Array):
            if not _is_prng_key(seed):
                raise ConfigurationError(
                    f"Expected PRNG key array for seed, got dtype {seed.dtype}"
                )
            self.root_key = seed
            self.seed: int | None = None
        else:
            self.seed = int(seed)
            self.root_key = jax.random.key(self.seed)
        self._keys: dict[str, jax.Array] = {}
        self._counts: dict[str, int] = {}
        for name in streams:
            self._ensure_stream(name)

    def _ensure_stream(self, name: str) -> None:
        if name not in self._keys:
            self._keys[name] = _make_stream_key(self.root_key, name)
            self._counts[name] = 0

    @property
    def stream_names(self) -> tuple[str, ...]:
        return tuple(self._keys.keys())

    def count(self, stream: str) -> int:
        """Return how many keys have been drawn from ``stream``."""
        self._ensure_stream(stream)
        return self._counts[stream]

    def key(
        self,
        stream: str,
        *,
        step: int | None = None,
        device_id: int | None = None,
    ) -> jax.Array:
        """Derive a deterministic key without advancing stream counters."""
        self._ensure_stream(stream)
        k = self._keys[stream]
        if step is not None:
            k = jax.random.fold_in(k, int(step))
        if device_id is not None:
            k = jax.random.fold_in(k, int(device_id))
        return k

    def next_key(self, stream: str = "train") -> jax.Array:
        """Advance ``stream`` and return a fresh PRNG key."""
        self._ensure_stream(stream)
        idx = self._counts[stream]
        self._counts[stream] = idx + 1
        return jax.random.fold_in(self._keys[stream], idx)

    def fork_for_stage(self, stage: str, step: int = 0) -> RngManager:
        """Create an isolated child manager for ``stage`` (e.g., val/test/predict).

        Calling ``next_key`` on the returned manager never alters ``self``.
        """
        self._ensure_stream(stage)
        stage_key = jax.random.fold_in(self._keys[stage], int(step))
        child = RngManager(stage_key, streams=(stage, "dropout", "eval"))
        child.seed = self.seed
        return child

    def to_nnx_rngs(
        self,
        streams: Sequence[str] | None = None,
        *,
        step: int | None = None,
        advance: bool = True,
    ) -> nnx.Rngs:
        """Build an ``nnx.Rngs`` container from this manager's streams."""
        names = tuple(streams) if streams is not None else tuple(self._keys.keys())
        mapping: dict[str, jax.Array] = {}
        for name in names:
            if advance and step is None:
                mapping[name] = self.next_key(name)
            else:
                mapping[name] = self.key(name, step=step)
        return nnx.Rngs(**mapping)

    def state_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of RNG state."""
        return {
            "seed": self.seed,
            "root_key_data": np.asarray(
                jax.random.key_data(self.root_key), dtype=np.uint32
            ).tolist(),
            "root_key_impl": _impl_name(self.root_key),
            "keys": {
                name: {
                    "data": np.asarray(jax.random.key_data(k), dtype=np.uint32).tolist(),
                    "impl": _impl_name(k),
                }
                for name, k in self._keys.items()
            },
            "counts": dict(self._counts),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore RNG state from ``state_dict()``."""
        self.seed = state.get("seed")
        self.root_key = jax.random.wrap_key_data(
            jnp.asarray(state["root_key_data"], dtype=jnp.uint32),
            impl=state["root_key_impl"],
        )
        self._keys = {
            name: jax.random.wrap_key_data(
                jnp.asarray(payload["data"], dtype=jnp.uint32),
                impl=payload["impl"],
            )
            for name, payload in state["keys"].items()
        }
        self._counts = {name: int(c) for name, c in state["counts"].items()}

    def as_jax_state(self, streams: Sequence[str] | None = None) -> dict[str, jax.Array]:
        """Export current stream base keys as a JAX PyTree for JIT steps."""
        names = tuple(streams) if streams is not None else tuple(self._keys.keys())
        return {name: self.key(name) for name in names}
