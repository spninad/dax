"""Composable checkpoint retention policies with union semantics."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass
class CheckpointRecord:
    """Metadata record for a single completed checkpoint."""

    step: int
    epoch: int
    path: str
    timestamp: float
    metrics: dict[str, float] = field(default_factory=dict)
    metric_steps: dict[str, int] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    weights_only: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": int(self.step),
            "epoch": int(self.epoch),
            "path": str(self.path),
            "timestamp": float(self.timestamp),
            "metrics": {k: float(v) for k, v in self.metrics.items()},
            "metric_steps": {k: int(v) for k, v in self.metric_steps.items()},
            "tags": list(self.tags),
            "weights_only": bool(self.weights_only),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CheckpointRecord:
        return cls(
            step=int(data["step"]),
            epoch=int(data.get("epoch", 0)),
            path=str(data["path"]),
            timestamp=float(data.get("timestamp", 0.0)),
            metrics={k: float(v) for k, v in data.get("metrics", {}).items()},
            metric_steps={k: int(v) for k, v in data.get("metric_steps", {}).items()},
            tags=list(data.get("tags", [])),
            weights_only=bool(data.get("weights_only", False)),
        )


class RetentionPolicy(ABC):
    """Policy deciding which checkpoint paths must be retained.

    Multiple policies are combined via set union so one policy can never delete
    a checkpoint still required by another policy.
    """

    @abstractmethod
    def select_to_keep(self, records: Sequence[CheckpointRecord]) -> set[str]:
        """Return the set of ``record.path`` values to keep."""


class TopKPolicy(RetentionPolicy):
    """Keep the top ``k`` checkpoints ranked by a monitored metric.

    Records lacking a finite, fresh value for ``monitor`` (where
    ``metric_steps[monitor] == record.step`` if recorded) are ignored so stale
    metrics can never silently win best-checkpoint selection. Ties break by
    highest ``step``.
    """

    def __init__(
        self,
        monitor: str,
        k: int = 1,
        mode: Literal["min", "max"] = "min",
        *,
        name: str | None = None,
    ) -> None:
        if k < 0:
            raise ValueError(f"TopKPolicy k must be >= 0, got {k}")
        if mode not in ("min", "max"):
            raise ValueError(f"TopKPolicy mode must be 'min' or 'max', got {mode!r}")
        self.monitor = monitor
        self.k = int(k)
        self.mode = mode
        self.name = name or f"top_{k}_{mode}_{monitor.replace('/', '_')}"

    def _eligible(self, records: Sequence[CheckpointRecord]) -> list[CheckpointRecord]:
        eligible: list[CheckpointRecord] = []
        for rec in records:
            if self.monitor not in rec.metrics:
                continue
            val = rec.metrics[self.monitor]
            if not math.isfinite(val):
                continue
            # Reject stale metrics if metric_steps explicitly identifies another step.
            if self.monitor in rec.metric_steps and rec.metric_steps[self.monitor] != rec.step:
                continue
            eligible.append(rec)
        return eligible

    def ranked(self, records: Sequence[CheckpointRecord]) -> list[CheckpointRecord]:
        eligible = self._eligible(records)
        if self.mode == "min":
            return sorted(eligible, key=lambda r: (r.metrics[self.monitor], -r.step))
        return sorted(eligible, key=lambda r: (-r.metrics[self.monitor], -r.step))

    def best(self, records: Sequence[CheckpointRecord]) -> CheckpointRecord | None:
        ranked = self.ranked(records)
        return ranked[0] if ranked else None

    def select_to_keep(self, records: Sequence[CheckpointRecord]) -> set[str]:
        if self.k == 0:
            return set()
        return {r.path for r in self.ranked(records)[: self.k]}


class KeepLatestPolicy(RetentionPolicy):
    """Keep the ``n`` most recent checkpoints by step (breaking ties by timestamp)."""

    def __init__(self, n: int = 1) -> None:
        if n < 0:
            raise ValueError(f"KeepLatestPolicy n must be >= 0, got {n}")
        self.n = int(n)

    def select_to_keep(self, records: Sequence[CheckpointRecord]) -> set[str]:
        if self.n == 0:
            return set()
        ordered = sorted(records, key=lambda r: (r.step, r.timestamp), reverse=True)
        return {r.path for r in ordered[: self.n]}


class KeepLastPolicy(RetentionPolicy):
    """Keep the single latest checkpoint independently of best-checkpoint rules."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = bool(enabled)

    def select_to_keep(self, records: Sequence[CheckpointRecord]) -> set[str]:
        if not self.enabled or not records:
            return set()
        latest = max(records, key=lambda r: (r.step, r.timestamp))
        return {latest.path}


class KeepEveryNStepsPolicy(RetentionPolicy):
    """Permanently keep checkpoints saved at multiples of ``every_n_steps``."""

    def __init__(self, every_n_steps: int) -> None:
        if every_n_steps <= 0:
            raise ValueError(
                f"KeepEveryNStepsPolicy every_n_steps must be > 0, got {every_n_steps}"
            )
        self.every_n_steps = int(every_n_steps)

    def select_to_keep(self, records: Sequence[CheckpointRecord]) -> set[str]:
        return {r.path for r in records if r.step > 0 and r.step % self.every_n_steps == 0}


class KeepPermanentStepsPolicy(RetentionPolicy):
    """Permanently keep checkpoints at explicit step numbers or tagged ``'permanent'``."""

    def __init__(self, steps: Sequence[int] = ()) -> None:
        self.steps = {int(s) for s in steps}

    def select_to_keep(self, records: Sequence[CheckpointRecord]) -> set[str]:
        return {r.path for r in records if r.step in self.steps or "permanent" in r.tags}


def compute_keep_set(
    records: Sequence[CheckpointRecord],
    policies: Sequence[RetentionPolicy],
) -> set[str]:
    """Return the union of paths kept by all ``policies``.

    If ``policies`` is empty, keep all checkpoints.
    """
    if not policies:
        return {r.path for r in records}
    keep: set[str] = set()
    for policy in policies:
        keep.update(policy.select_to_keep(records))
    return keep
