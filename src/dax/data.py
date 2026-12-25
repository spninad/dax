"""Data conversion, batch-size inference, prefetching, and iterator protocols."""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable, Iterable, Iterator
from typing import Any, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np


@runtime_checkable
class CheckpointableIterator(Protocol):
    """Protocol implemented by stateful iterators (e.g. Google Grain)."""

    def get_state(self) -> Any: ...

    def set_state(self, state: Any) -> None: ...


def _convert_leaf(x: Any) -> Any:
    if isinstance(x, jax.Array):
        return x
    if isinstance(x, np.ndarray):
        return jnp.asarray(x)
    # Duck-typed PyTorch tensor support without importing torch.
    if hasattr(x, "detach") and hasattr(x, "cpu") and hasattr(x, "numpy"):
        return jnp.asarray(x.detach().cpu().numpy())
    if isinstance(x, (int, float, bool, np.number, np.bool_)):
        return jnp.asarray(x)
    return x


def to_jax_tree(batch: Any) -> Any:
    """Recursively convert NumPy arrays and duck-typed PyTorch tensors to JAX arrays."""
    return jax.tree_util.tree_map(_convert_leaf, batch)


def infer_batch_size(batch: Any) -> int | None:
    """Infer batch size from the leading dimension of the first non-scalar array leaf."""
    for leaf in jax.tree_util.tree_leaves(batch):
        if isinstance(leaf, (jax.Array, np.ndarray)) and leaf.ndim >= 1:
            return int(leaf.shape[0])
        if hasattr(leaf, "shape") and len(leaf.shape) >= 1:
            return int(leaf.shape[0])
    return None


def prefetch_to_device[T](
    iterable: Iterable[T],
    size: int = 2,
    place_fn: Callable[[Any], Any] | None = None,
) -> Iterator[Any]:
    """Prefetch batches on a background thread and optionally place them on device.

    Exceptions raised by the source iterator or ``place_fn`` are propagated to
    the consumer thread. When ``size <= 0``, items are yielded directly.
    """
    if size <= 0:
        for item in iterable:
            yield place_fn(item) if place_fn is not None else item
        return

    sentinel = object()
    buf: queue.Queue[Any] = queue.Queue(maxsize=size)
    stop_event = threading.Event()
    error_holder: list[BaseException] = []

    def _producer() -> None:
        try:
            for item in iterable:
                if stop_event.is_set():
                    break
                placed = place_fn(item) if place_fn is not None else item
                while not stop_event.is_set():
                    try:
                        buf.put(placed, timeout=0.05)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            error_holder.append(exc)
        finally:
            while True:
                try:
                    buf.put(sentinel, timeout=0.05)
                    break
                except queue.Full:
                    if stop_event.is_set():
                        break

    thread = threading.Thread(target=_producer, daemon=True, name="dax-prefetch")
    thread.start()
    try:
        while True:
            item = buf.get()
            if item is sentinel:
                if error_holder:
                    raise error_holder[0]
                break
            yield item
    finally:
        stop_event.set()
        while not buf.empty():
            try:
                buf.get_nowait()
            except queue.Empty:
                break
        thread.join(timeout=1.0)
