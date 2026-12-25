"""Stateful, weighted metrics and namespaced metric aggregation."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np


def _to_float(value: Any) -> float:
    if isinstance(value, (jax.Array, np.ndarray)):
        return float(np.asarray(value).item())
    return float(value)


class Metric(ABC):
    """Base class for stateful metrics supporting weighted updates and merging."""

    @abstractmethod
    def reset(self) -> None:
        """Clear accumulated state."""

    @abstractmethod
    def update(self, value: Any, weight: float = 1.0) -> None:
        """Accumulate a new observation."""

    @abstractmethod
    def compute(self) -> float:
        """Return the current reduced scalar value."""

    @abstractmethod
    def merge(self, other: Metric) -> None:
        """Merge another metric instance of the same type into ``self``."""

    def state_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable state snapshot."""
        return {}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore state from ``state_dict()``."""


class MeanMetric(Metric):
    """Exact weighted arithmetic mean."""

    def __init__(self) -> None:
        self.total = 0.0
        self.weight = 0.0

    def reset(self) -> None:
        self.total = 0.0
        self.weight = 0.0

    def update(self, value: Any, weight: float = 1.0) -> None:
        v = _to_float(value)
        w = float(weight)
        self.total += v * w
        self.weight += w

    def compute(self) -> float:
        return self.total / self.weight if self.weight > 0.0 else float("nan")

    def merge(self, other: Metric) -> None:
        if not isinstance(other, MeanMetric):
            raise TypeError(f"Cannot merge {type(other).__name__} into MeanMetric")
        self.total += other.total
        self.weight += other.weight

    def state_dict(self) -> dict[str, Any]:
        return {"total": self.total, "weight": self.weight}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.total = float(state["total"])
        self.weight = float(state["weight"])


class SumMetric(Metric):
    """Exact sum of weighted observations."""

    def __init__(self) -> None:
        self.total = 0.0

    def reset(self) -> None:
        self.total = 0.0

    def update(self, value: Any, weight: float = 1.0) -> None:
        self.total += _to_float(value) * float(weight)

    def compute(self) -> float:
        return self.total

    def merge(self, other: Metric) -> None:
        if not isinstance(other, SumMetric):
            raise TypeError(f"Cannot merge {type(other).__name__} into SumMetric")
        self.total += other.total

    def state_dict(self) -> dict[str, Any]:
        return {"total": self.total}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.total = float(state["total"])


class MinMetric(Metric):
    """Running minimum."""

    def __init__(self) -> None:
        self.value = math.inf

    def reset(self) -> None:
        self.value = math.inf

    def update(self, value: Any, weight: float = 1.0) -> None:
        del weight
        v = _to_float(value)
        if v < self.value:
            self.value = v

    def compute(self) -> float:
        return self.value if self.value != math.inf else float("nan")

    def merge(self, other: Metric) -> None:
        if not isinstance(other, MinMetric):
            raise TypeError(f"Cannot merge {type(other).__name__} into MinMetric")
        if other.value < self.value:
            self.value = other.value

    def state_dict(self) -> dict[str, Any]:
        return {"value": self.value}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.value = float(state["value"])


class MaxMetric(Metric):
    """Running maximum."""

    def __init__(self) -> None:
        self.value = -math.inf

    def reset(self) -> None:
        self.value = -math.inf

    def update(self, value: Any, weight: float = 1.0) -> None:
        del weight
        v = _to_float(value)
        if v > self.value:
            self.value = v

    def compute(self) -> float:
        return self.value if self.value != -math.inf else float("nan")

    def merge(self, other: Metric) -> None:
        if not isinstance(other, MaxMetric):
            raise TypeError(f"Cannot merge {type(other).__name__} into MaxMetric")
        if other.value > self.value:
            self.value = other.value

    def state_dict(self) -> dict[str, Any]:
        return {"value": self.value}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.value = float(state["value"])


class LastMetric(Metric):
    """Retains the most recently observed scalar value."""

    def __init__(self) -> None:
        self.value: float = float("nan")

    def reset(self) -> None:
        self.value = float("nan")

    def update(self, value: Any, weight: float = 1.0) -> None:
        del weight
        self.value = _to_float(value)

    def compute(self) -> float:
        return self.value

    def merge(self, other: Metric) -> None:
        if not isinstance(other, LastMetric):
            raise TypeError(f"Cannot merge {type(other).__name__} into LastMetric")
        self.value = other.value

    def state_dict(self) -> dict[str, Any]:
        return {"value": self.value}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.value = float(state["value"])


class AccuracyMetric(Metric):
    """Classification accuracy over logits/probabilities and integer labels."""

    def __init__(self) -> None:
        self.correct = 0.0
        self.total = 0.0

    def reset(self) -> None:
        self.correct = 0.0
        self.total = 0.0

    def update(self, preds: Any, targets: Any = None, weight: float = 1.0) -> None:  # type: ignore[override]
        if targets is None:
            # Allow update(scalar_acc, weight=batch_size) if used generically.
            self.correct += _to_float(preds) * float(weight)
            self.total += float(weight)
            return
        p = np.asarray(preds)
        t = np.asarray(targets)
        if p.ndim >= 2 and p.shape[-1] > 1:
            pred_cls = np.argmax(p, axis=-1)
        else:
            pred_cls = (p > 0.5).astype(t.dtype)
        self.correct += float(np.sum(pred_cls == t))
        self.total += float(t.size)

    def compute(self) -> float:
        return self.correct / self.total if self.total > 0.0 else float("nan")

    def merge(self, other: Metric) -> None:
        if not isinstance(other, AccuracyMetric):
            raise TypeError(f"Cannot merge {type(other).__name__} into AccuracyMetric")
        self.correct += other.correct
        self.total += other.total

    def state_dict(self) -> dict[str, Any]:
        return {"correct": self.correct, "total": self.total}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.correct = float(state["correct"])
        self.total = float(state["total"])


class MetricCollection:
    """Group of named ``Metric`` instances supporting collective reset and compute."""

    def __init__(self, metrics: Mapping[str, Metric]) -> None:
        self.metrics = dict(metrics)

    def reset(self) -> None:
        for m in self.metrics.values():
            m.reset()

    def update(self, values: Mapping[str, Any], weight: float = 1.0) -> None:
        for name, val in values.items():
            if name in self.metrics:
                self.metrics[name].update(val, weight=weight)

    def compute(self) -> dict[str, float]:
        return {name: m.compute() for name, m in self.metrics.items()}

    def items(self) -> Sequence[tuple[str, Metric]]:
        return tuple(self.metrics.items())


_REDUCTION_FACTORY: dict[str, type[Metric]] = {
    "mean": MeanMetric,
    "sum": SumMetric,
    "min": MinMetric,
    "max": MaxMetric,
    "last": LastMetric,
}


@dataclass
class MetricAggregator:
    """Namespaced aggregator supporting weighted epoch reductions and step metrics."""

    _metrics: dict[str, dict[str, Metric]] = field(default_factory=dict)
    _last_step: dict[str, dict[str, float]] = field(default_factory=dict)

    def _get_or_create(self, namespace: str, name: str, reduction: str = "mean") -> Metric:
        ns = self._metrics.setdefault(namespace, {})
        if name not in ns:
            factory = _REDUCTION_FACTORY.get(reduction)
            if factory is None:
                valid = ", ".join(sorted(_REDUCTION_FACTORY))
                raise ValueError(f"Unknown reduction {reduction!r}. Valid: {valid}")
            ns[name] = factory()
        return ns[name]

    def register(self, namespace: str, name: str, metric: Metric) -> None:
        self._metrics.setdefault(namespace, {})[name] = metric

    def update(
        self,
        namespace: str,
        values: Mapping[str, Any],
        *,
        weight: float = 1.0,
        reductions: Mapping[str, str] | None = None,
    ) -> None:
        ns_last = self._last_step.setdefault(namespace, {})
        for key, raw_val in values.items():
            if raw_val is None:
                continue
            if isinstance(raw_val, (jax.Array, np.ndarray)):
                arr = np.asarray(raw_val)
                if arr.size != 1:
                    continue
                val = float(arr.item())
            elif isinstance(raw_val, (int, float, np.number)):
                val = float(raw_val)
            else:
                continue
            reduction = reductions.get(key, "mean") if reductions else "mean"
            self._get_or_create(namespace, key, reduction).update(val, weight=weight)
            ns_last[key] = val

    def last(self, namespace: str) -> dict[str, float]:
        """Return latest step values prefixed with ``namespace/``."""
        return {f"{namespace}/{k}": v for k, v in self._last_step.get(namespace, {}).items()}

    def compute(self, namespace: str, *, prefix: bool = True) -> dict[str, float]:
        """Compute reduced metrics for ``namespace``."""
        ns = self._metrics.get(namespace, {})
        if prefix:
            return {f"{namespace}/{k}": m.compute() for k, m in ns.items()}
        return {k: m.compute() for k, m in ns.items()}

    def reset(self, namespace: str | None = None) -> None:
        if namespace is None:
            self._metrics.clear()
            self._last_step.clear()
            return
        self._metrics.pop(namespace, None)
        self._last_step.pop(namespace, None)


def jax_mean_reduce(values: jax.Array, weights: jax.Array | None = None) -> jax.Array:
    """Compute a weighted mean inside JAX/JIT."""
    if weights is None:
        return jnp.mean(values)
    total_w = jnp.sum(weights)
    return jnp.where(total_w > 0, jnp.sum(values * weights) / total_w, jnp.nan)
