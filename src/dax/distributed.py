"""Unified device mesh, sharding, data-parallel, and multi-host execution strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax.experimental import multihost_utils
from jax.sharding import AxisType, Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from dax.exceptions import ConfigurationError


def _make_mesh(
    devices: Sequence[Any], axis_shapes: tuple[int, ...], axis_names: tuple[str, ...]
) -> Mesh:
    dev_arr = np.asarray(list(devices), dtype=object).reshape(axis_shapes)
    return Mesh(dev_arr, axis_names=axis_names, axis_types=(AxisType.Auto,) * len(axis_names))


def _set_mesh_context(mesh: Mesh) -> AbstractContextManager[Any]:
    if hasattr(jax, "set_mesh"):
        return jax.set_mesh(mesh)
    return nullcontext()


def _data_pspec(leaf: Any, data_axis: str, num_data_devices: int) -> P:
    if isinstance(leaf, jax.Array) and leaf.ndim >= 1 and leaf.shape[0] % num_data_devices == 0:
        return P(data_axis, *([None] * (leaf.ndim - 1)))
    if isinstance(leaf, np.ndarray) and leaf.ndim >= 1 and leaf.shape[0] % num_data_devices == 0:
        return P(data_axis, *([None] * (leaf.ndim - 1)))
    return P()


class Strategy(ABC):
    """Execution strategy encapsulating JAX mesh, shardings, and collectives."""

    @property
    @abstractmethod
    def mesh(self) -> Mesh: ...

    @property
    def devices(self) -> tuple[Any, ...]:
        return tuple(self.mesh.devices.flat)

    @property
    def num_devices(self) -> int:
        return len(self.devices)

    @property
    def process_index(self) -> int:
        return int(jax.process_index())

    @property
    def process_count(self) -> int:
        return int(jax.process_count())

    @property
    def is_global_zero(self) -> bool:
        return self.process_index == 0

    def mesh_context(self) -> AbstractContextManager[Any]:
        return _set_mesh_context(self.mesh)

    @property
    def replicated_sharding(self) -> NamedSharding:
        return NamedSharding(self.mesh, P())

    @property
    @abstractmethod
    def data_sharding(self) -> NamedSharding: ...

    @abstractmethod
    def shard_batch(self, batch: Any) -> Any: ...

    @abstractmethod
    def shard_params(
        self,
        params: Any,
        partition_specs: Any = None,
    ) -> Any: ...

    def all_reduce(self, tree: Any, *, op: str = "mean") -> Any:
        """Reduce a PyTree of local values across hosts (no-op on single host)."""
        if self.process_count <= 1:
            return tree
        if op == "mean":
            return jax.tree_util.tree_map(
                lambda x: jnp.mean(multihost_utils.process_allgather(x, tiled=False), axis=0), tree
            )
        if op == "sum":
            return jax.tree_util.tree_map(
                lambda x: jnp.sum(multihost_utils.process_allgather(x, tiled=False), axis=0), tree
            )
        raise ConfigurationError(f"Unsupported all_reduce op {op!r}. Expected 'mean' or 'sum'.")

    def barrier(self, name: str = "dax_barrier") -> None:
        if self.process_count > 1:
            multihost_utils.sync_global_devices(name)


class SingleDeviceStrategy(Strategy):
    """Places computation and state on a single JAX device."""

    def __init__(self, device: Any = None) -> None:
        target = jax.local_devices()[0] if device is None else device
        self._mesh = _make_mesh((target,), (1,), ("data",))

    @property
    def mesh(self) -> Mesh:
        return self._mesh

    @property
    def data_sharding(self) -> NamedSharding:
        return NamedSharding(self._mesh, P())

    def shard_batch(self, batch: Any) -> Any:
        shd = self.replicated_sharding
        return jax.tree_util.tree_map(
            lambda x: (
                x
                if isinstance(x, jax.Array) and x.sharding == shd
                else (jax.device_put(x, shd) if isinstance(x, (jax.Array, np.ndarray)) else x)
            ),
            batch,
        )

    def shard_params(self, params: Any, partition_specs: Any = None) -> Any:
        del partition_specs
        shd = self.replicated_sharding
        return jax.tree_util.tree_map(
            lambda x: (
                x
                if isinstance(x, jax.Array) and x.sharding == shd
                else (jax.device_put(x, shd) if isinstance(x, (jax.Array, np.ndarray)) else x)
            ),
            params,
        )


class DataParallelStrategy(Strategy):
    """1D data-parallel execution: replicates params, shards batch axis 0."""

    def __init__(
        self,
        devices: Sequence[Any] | None = None,
        axis_name: str = "data",
    ) -> None:
        chosen = list(jax.devices()) if devices is None else list(devices)
        if not chosen:
            raise ConfigurationError("DataParallelStrategy requires at least one device.")
        self.axis_name = axis_name
        self._mesh = _make_mesh(chosen, (len(chosen),), (axis_name,))

    @property
    def mesh(self) -> Mesh:
        return self._mesh

    @property
    def data_sharding(self) -> NamedSharding:
        return NamedSharding(self._mesh, P(self.axis_name))

    def shard_batch(self, batch: Any) -> Any:
        n_dev = self._mesh.shape[self.axis_name]

        def _place(leaf: Any) -> Any:
            if not isinstance(leaf, (jax.Array, np.ndarray)):
                return leaf
            if leaf.ndim == 0:
                shd = self.replicated_sharding
                return jax.device_put(leaf, shd)
            if self.process_count > 1:
                if leaf.shape[0] % jax.local_device_count() != 0:
                    raise ConfigurationError(
                        f"Local batch dim {leaf.shape[0]} is not divisible by "
                        f"local_device_count={jax.local_device_count()}."
                    )
                shd = NamedSharding(self._mesh, P(self.axis_name, *([None] * (leaf.ndim - 1))))
                return jax.make_array_from_process_local_data(shd, leaf)
            if leaf.shape[0] % n_dev != 0:
                raise ConfigurationError(
                    f"Batch dimension {leaf.shape[0]} is not divisible by "
                    f"num_devices={n_dev} on axis {self.axis_name!r}."
                )
            shd = NamedSharding(self._mesh, P(self.axis_name, *([None] * (leaf.ndim - 1))))
            return jax.device_put(leaf, shd)

        return jax.tree_util.tree_map(_place, batch)

    def shard_params(self, params: Any, partition_specs: Any = None) -> Any:
        del partition_specs
        shd = self.replicated_sharding
        return jax.tree_util.tree_map(
            lambda x: jax.device_put(x, shd) if isinstance(x, (jax.Array, np.ndarray)) else x,
            params,
        )


class ShardedStrategy(Strategy):
    """General N-D mesh strategy supporting NNX partitioning specs and custom rules."""

    def __init__(
        self,
        mesh: Mesh,
        *,
        data_axis: str = "data",
        param_sharding_fn: Callable[[Any, Mesh], Any] | None = None,
    ) -> None:
        self._mesh = mesh
        self.data_axis = data_axis
        self.param_sharding_fn = param_sharding_fn

    @property
    def mesh(self) -> Mesh:
        return self._mesh

    @property
    def data_sharding(self) -> NamedSharding:
        if self.data_axis in self._mesh.axis_names:
            return NamedSharding(self._mesh, P(self.data_axis))
        return self.replicated_sharding

    def shard_batch(self, batch: Any) -> Any:
        if self.data_axis not in self._mesh.axis_names:
            shd = self.replicated_sharding
            return jax.tree_util.tree_map(
                lambda x: jax.device_put(x, shd) if isinstance(x, (jax.Array, np.ndarray)) else x,
                batch,
            )
        n_data = self._mesh.shape[self.data_axis]

        def _place(leaf: Any) -> Any:
            if not isinstance(leaf, (jax.Array, np.ndarray)):
                return leaf
            if leaf.ndim == 0:
                return jax.device_put(leaf, self.replicated_sharding)
            if self.process_count > 1:
                shd = NamedSharding(self._mesh, P(self.data_axis, *([None] * (leaf.ndim - 1))))
                return jax.make_array_from_process_local_data(shd, leaf)
            pspec = _data_pspec(leaf, self.data_axis, n_data)
            if pspec == P() and leaf.shape[0] % n_data != 0:
                raise ConfigurationError(
                    f"Batch dimension {leaf.shape[0]} is not divisible by "
                    f"mesh axis {self.data_axis!r} size {n_data}."
                )
            return jax.device_put(leaf, NamedSharding(self._mesh, pspec))

        return jax.tree_util.tree_map(_place, batch)

    def _resolve_param_sharding_tree(self, params: Any, partition_specs: Any) -> Any:
        if partition_specs is not None:
            if isinstance(partition_specs, Mapping) and not isinstance(params, nnx.State):
                return jax.tree_util.tree_map(
                    lambda s: s if isinstance(s, NamedSharding) else NamedSharding(self._mesh, s),
                    partition_specs,
                )
            return jax.tree_util.tree_map(
                lambda s: (
                    s
                    if isinstance(s, NamedSharding)
                    else NamedSharding(self._mesh, s if isinstance(s, P) else P())
                ),
                partition_specs,
            )
        if self.param_sharding_fn is not None:
            return self.param_sharding_fn(params, self._mesh)
        try:
            shd_tree = nnx.get_named_sharding(params, self._mesh)
            return jax.tree_util.tree_map(
                lambda s: s if isinstance(s, NamedSharding) else self.replicated_sharding,
                shd_tree,
            )
        except Exception:
            return jax.tree_util.tree_map(lambda _: self.replicated_sharding, params)

    def shard_params(self, params: Any, partition_specs: Any = None) -> Any:
        shd_tree = self._resolve_param_sharding_tree(params, partition_specs)

        def _put(leaf: Any, shd: Any) -> Any:
            if isinstance(leaf, (jax.Array, np.ndarray)):
                return jax.device_put(
                    leaf, shd if isinstance(shd, NamedSharding) else self.replicated_sharding
                )
            return leaf

        return jax.tree_util.tree_map(_put, params, shd_tree)


def _select_devices(devices: str | int | Sequence[Any]) -> list[Any]:
    all_devs = list(jax.devices())
    if devices == "auto" or devices is None:
        return all_devs
    if isinstance(devices, int):
        if devices <= 0 or devices > len(all_devs):
            raise ConfigurationError(
                f"Requested devices={devices}, but only {len(all_devs)} devices are available."
            )
        return all_devs[:devices]
    chosen = list(devices)
    if not chosen:
        raise ConfigurationError("Device list cannot be empty.")
    return chosen


def resolve_strategy(
    strategy: str | Strategy | Mesh = "auto",
    devices: str | int | Sequence[Any] = "auto",
) -> Strategy:
    """Resolve a strategy specification string, ``Mesh``, or ``Strategy`` instance."""
    if isinstance(strategy, Strategy):
        return strategy
    if isinstance(strategy, Mesh):
        return ShardedStrategy(strategy)
    if not isinstance(strategy, str):
        raise ConfigurationError(f"Unsupported strategy type: {type(strategy).__name__}")
    key = strategy.strip().lower()
    chosen = _select_devices(devices)
    if key == "auto":
        return DataParallelStrategy(chosen) if len(chosen) > 1 else SingleDeviceStrategy(chosen[0])
    if key == "single":
        return SingleDeviceStrategy(chosen[0])
    if key in ("dp", "data_parallel", "data-parallel"):
        return DataParallelStrategy(chosen)
    raise ConfigurationError(
        f"Unknown strategy {strategy!r}. Expected 'auto', 'single', 'dp', Strategy, or Mesh."
    )
