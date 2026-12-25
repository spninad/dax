"""JAX-native on-device gradient, parameter, update, and activation monitoring."""

from __future__ import annotations

import fnmatch
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np

from dax.loggers.base import HistogramData, Logger


@dataclass(frozen=True)
class StatsConfig:
    """Configuration controlling which on-device statistics to compute."""

    global_norm: bool = True
    layer_norms: bool = True
    histograms: bool = False
    histogram_bins: int = 64
    mean_std: bool = False
    extrema: bool = False
    nonfinite: bool = True
    update_norms: bool = True
    update_to_param_ratio: bool = True
    pre_and_post_clip: bool = True
    include: tuple[str, ...] | None = None
    exclude: tuple[str, ...] | None = None
    granularity: Literal["layer", "param"] = "layer"
    eps: float = 1e-12


def _path_to_str(path_keys: tuple[Any, ...]) -> str:
    parts: list[str] = []
    for k in path_keys:
        raw = getattr(k, "key", getattr(k, "name", getattr(k, "idx", str(k))))
        parts.append(str(raw))
    return ".".join(parts)


def _group_name(path: str, granularity: str) -> str:
    if granularity == "param" or "." not in path:
        return path
    return path.rsplit(".", 1)[0]


def _matches_filters(
    path: str,
    include: Sequence[str] | None,
    exclude: Sequence[str] | None,
) -> bool:
    if include is not None and not any(fnmatch.fnmatch(path, pat) for pat in include):
        return False
    return not (exclude is not None and any(fnmatch.fnmatch(path, pat) for pat in exclude))


def _safe_histogram(x: jax.Array, bins: int) -> tuple[jax.Array, jax.Array]:
    """JIT-safe histogram handling constant and non-finite arrays without NaNs."""
    flat = jnp.ravel(x.astype(jnp.float32))
    finite_mask = jnp.isfinite(flat)
    clean = jnp.where(finite_mask, flat, jnp.float32(0.0))
    lo = jnp.min(clean)
    hi = jnp.max(clean)
    same = hi <= lo
    hi_safe = jnp.where(same, lo + jnp.float32(1.0), hi)
    counts, edges = jnp.histogram(clean, bins=bins, range=(lo, hi_safe))
    return counts, edges


def compute_tree_stats(
    tree: Any,
    config: StatsConfig,
    *,
    prefix: str = "grad",
    include_histograms: bool = False,
) -> dict[str, Any]:
    """Compute scalar statistics and optional histograms on-device for a JAX PyTree.

    Only tiny scalar summaries and ``(counts, bin_edges)`` pairs are returned; full
    parameter/gradient tensors are never transferred to the host.
    """
    flat_with_path, _ = jax.tree_util.tree_flatten_with_path(tree)
    selected: list[tuple[str, jax.Array]] = []
    for path_keys, leaf in flat_with_path:
        if not isinstance(leaf, jax.Array) or not (
            jnp.issubdtype(leaf.dtype, jnp.floating)
            or jnp.issubdtype(leaf.dtype, jnp.complexfloating)
        ):
            continue
        p = _path_to_str(path_keys)
        if _matches_filters(p, config.include, config.exclude):
            selected.append((p, leaf))

    scalars: dict[str, jax.Array] = {}
    histograms: dict[str, tuple[jax.Array, jax.Array]] = {}
    if not selected:
        if config.global_norm:
            scalars[f"{prefix}/global_norm"] = jnp.float32(0.0)
        return {"scalars": scalars, "histograms": histograms}

    total_sq = jnp.float32(0.0)
    total_nonfinite = jnp.int32(0)
    group_sq: dict[str, jax.Array] = {}
    group_arrays: dict[str, list[jax.Array]] = {}

    for p, leaf in selected:
        arr32 = leaf.astype(jnp.float32)
        sq = jnp.sum(jnp.square(arr32))
        total_sq = total_sq + sq

        if config.nonfinite:
            nf = jnp.sum(~jnp.isfinite(arr32)).astype(jnp.int32)
            total_nonfinite = total_nonfinite + nf

        gname = _group_name(p, config.granularity)
        if config.layer_norms:
            group_sq[gname] = group_sq.get(gname, jnp.float32(0.0)) + sq
        if config.mean_std or config.extrema or include_histograms:
            group_arrays.setdefault(gname, []).append(jnp.ravel(arr32))

    if config.global_norm:
        scalars[f"{prefix}/global_norm"] = jnp.sqrt(total_sq)
    if config.nonfinite:
        scalars[f"{prefix}/nonfinite_count"] = total_nonfinite.astype(jnp.float32)
    if config.layer_norms:
        for gname, sq in group_sq.items():
            scalars[f"{prefix}_norm/{gname}"] = jnp.sqrt(sq)
    if config.mean_std or config.extrema or include_histograms:
        for gname, chunks in group_arrays.items():
            cat = chunks[0] if len(chunks) == 1 else jnp.concatenate(chunks, axis=0)
            if config.mean_std:
                scalars[f"{prefix}_mean/{gname}"] = jnp.mean(cat)
                scalars[f"{prefix}_std/{gname}"] = jnp.std(cat)
            if config.extrema:
                scalars[f"{prefix}_min/{gname}"] = jnp.min(cat)
                scalars[f"{prefix}_max/{gname}"] = jnp.max(cat)
            if include_histograms:
                histograms[f"{prefix}_hist/{gname}"] = _safe_histogram(cat, config.histogram_bins)

    return {"scalars": scalars, "histograms": histograms}


def compute_update_ratio_stats(
    updates: Any,
    params: Any,
    config: StatsConfig,
) -> dict[str, jax.Array]:
    """Compute optimizer update L2 norms and ``||update|| / (||param|| + eps)`` ratios."""
    u_flat, _ = jax.tree_util.tree_flatten_with_path(updates)
    p_flat, _ = jax.tree_util.tree_flatten_with_path(params)
    u_group_sq: dict[str, jax.Array] = {}
    p_group_sq: dict[str, jax.Array] = {}
    total_u_sq = jnp.float32(0.0)
    total_p_sq = jnp.float32(0.0)

    for (uk, u_leaf), (_, p_leaf) in zip(u_flat, p_flat, strict=True):
        if not isinstance(u_leaf, jax.Array) or not isinstance(p_leaf, jax.Array):
            continue
        if not jnp.issubdtype(u_leaf.dtype, jnp.floating):
            continue
        p = _path_to_str(uk)
        if not _matches_filters(p, config.include, config.exclude):
            continue
        usq = jnp.sum(jnp.square(u_leaf.astype(jnp.float32)))
        psq = jnp.sum(jnp.square(p_leaf.astype(jnp.float32)))
        total_u_sq = total_u_sq + usq
        total_p_sq = total_p_sq + psq
        gname = _group_name(p, config.granularity)
        u_group_sq[gname] = u_group_sq.get(gname, jnp.float32(0.0)) + usq
        p_group_sq[gname] = p_group_sq.get(gname, jnp.float32(0.0)) + psq

    scalars: dict[str, jax.Array] = {}
    eps = jnp.float32(config.eps)
    if config.update_norms:
        scalars["update/global_norm"] = jnp.sqrt(total_u_sq)
        for gname, sq in u_group_sq.items():
            scalars[f"update_norm/{gname}"] = jnp.sqrt(sq)
    if config.update_to_param_ratio:
        scalars["update_ratio/global"] = jnp.sqrt(total_u_sq) / (jnp.sqrt(total_p_sq) + eps)
        for gname, usq in u_group_sq.items():
            psq = p_group_sq[gname]
            scalars[f"update_ratio/{gname}"] = jnp.sqrt(usq) / (jnp.sqrt(psq) + eps)
    return scalars


def emit_stats(logger: Logger, stats_bundle: Mapping[str, Any], *, step: int) -> None:
    """Convert compact on-device stats bundle to host scalars/histograms and log them."""
    raw_scalars = stats_bundle.get("scalars", {})
    if raw_scalars:
        host_scalars = {k: float(np.asarray(v).item()) for k, v in raw_scalars.items()}
        logger.log_metrics(host_scalars, step=step)
    raw_hists = stats_bundle.get("histograms", {})
    for name, (counts, edges) in raw_hists.items():
        logger.log_histogram(
            name,
            HistogramData(counts=np.asarray(counts), bin_edges=np.asarray(edges)),
            step=step,
        )
