"""Model parameter summaries for Flax NNX modules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
from flax import nnx


@dataclass(frozen=True)
class LayerSummary:
    """Summary entry for a module subtree."""

    name: str
    type_name: str
    trainable_params: int
    non_trainable_params: int
    num_bytes: int


@dataclass(frozen=True)
class ModelSummary:
    """Structured parameter count and memory summary for an NNX module."""

    layers: tuple[LayerSummary, ...]
    trainable_params: int
    non_trainable_params: int
    total_bytes: int

    @property
    def total_params(self) -> int:
        return self.trainable_params + self.non_trainable_params

    def format(self) -> str:
        lines = [
            f"{'Name':<32} {'Type':<24} {'Trainable':>12} {'Non-Train':>12} {'MB':>10}",
            "-" * 94,
        ]
        for layer in self.layers:
            mb = layer.num_bytes / (1024.0 * 1024.0)
            lines.append(
                f"{layer.name:<32} {layer.type_name:<24} "
                f"{layer.trainable_params:>12,} {layer.non_trainable_params:>12,} {mb:>10.3f}"
            )
        lines.append("-" * 94)
        total_mb = self.total_bytes / (1024.0 * 1024.0)
        lines.append(
            f"{'Total':<32} {'':<24} "
            f"{self.trainable_params:>12,} {self.non_trainable_params:>12,} {total_mb:>10.3f}"
        )
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.format()


def _count_state(module: nnx.Module) -> tuple[int, int, int]:
    params_state = nnx.state(module, nnx.Param)
    other_state = nnx.state(module, nnx.Not(nnx.Param))

    def _stats(tree: Any) -> tuple[int, int]:
        count = 0
        nbytes = 0
        for leaf in jax.tree_util.tree_leaves(tree):
            if hasattr(leaf, "size") and hasattr(leaf, "dtype"):
                c = int(leaf.size)
                count += c
                try:
                    nbytes += int(leaf.nbytes)
                except Exception:
                    nbytes += c * int(leaf.dtype.itemsize)
        return count, nbytes

    t_count, t_bytes = _stats(params_state)
    nt_count, nt_bytes = _stats(other_state)
    return t_count, nt_count, t_bytes + nt_bytes


def model_summary(module: nnx.Module, *, max_depth: int = 2) -> ModelSummary:
    """Inspect a Flax NNX module and return parameter counts and memory estimates."""
    layers: list[LayerSummary] = []

    def _walk(node: nnx.Module, prefix: str, depth: int) -> None:
        if depth > max_depth:
            return
        if depth > 0:
            t_count, nt_count, nbytes = _count_state(node)
            layers.append(
                LayerSummary(
                    name=prefix,
                    type_name=type(node).__name__,
                    trainable_params=t_count,
                    non_trainable_params=nt_count,
                    num_bytes=nbytes,
                )
            )
        if depth == max_depth:
            return
        for attr_name, value in vars(node).items():
            if attr_name.startswith("_"):
                continue
            child_name = f"{prefix}.{attr_name}" if prefix else attr_name
            if isinstance(value, nnx.Module):
                _walk(value, child_name, depth + 1)
            elif isinstance(value, (list, tuple)):
                for idx, item in enumerate(value):
                    if isinstance(item, nnx.Module):
                        _walk(item, f"{child_name}[{idx}]", depth + 1)
            elif isinstance(value, dict):
                for k, item in value.items():
                    if isinstance(item, nnx.Module):
                        _walk(item, f"{child_name}[{k}]", depth + 1)

    _walk(module, "", 0)
    t_total, nt_total, total_bytes = _count_state(module)
    if not layers:
        layers.append(
            LayerSummary(
                name="(root)",
                type_name=type(module).__name__,
                trainable_params=t_total,
                non_trainable_params=nt_total,
                num_bytes=total_bytes,
            )
        )
    return ModelSummary(
        layers=tuple(layers),
        trainable_params=t_total,
        non_trainable_params=nt_total,
        total_bytes=total_bytes,
    )
