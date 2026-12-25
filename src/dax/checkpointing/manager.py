"""Orbax-backed CheckpointManager with async writes, atomic markers, and union retention."""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jax
import numpy as np
import orbax.checkpoint as ocp

from dax.checkpointing.policies import (
    CheckpointRecord,
    RetentionPolicy,
    TopKPolicy,
    compute_keep_set,
)
from dax.data import CheckpointableIterator
from dax.exceptions import CheckpointError
from dax.rng import decode_prng_keys, encode_prng_keys, serialize_key_specs

DAX_FORMAT_VERSION = 1
_COMPLETE_MARKER = ".dax_complete"
_META_FILE = "dax_meta.json"
_INDEX_FILE = "checkpoints_index.json"
_EMPTY_SENTINEL_KEY = "__dax_empty__"


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, jax.Array):
        return np.asarray(obj).tolist()
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(dict(payload), indent=2, default=_json_default), encoding="utf-8")
    os.replace(tmp, path)


@dataclass
class RestoredCheckpoint:
    """Loaded checkpoint payload and metadata returned by ``CheckpointManager.restore``."""

    arrays: Any
    metadata: dict[str, Any]
    step: int
    epoch: int
    path: Path
    weights_only: bool
    missing_keys: list[str] = field(default_factory=list)
    unexpected_keys: list[str] = field(default_factory=list)


def _flatten_dict_paths(tree: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(tree, Mapping):
        out: dict[str, Any] = {}
        for k, v in tree.items():
            sub = f"{prefix}.{k}" if prefix else str(k)
            out.update(_flatten_dict_paths(v, sub))
        return out
    return {prefix: tree}


def _reconcile_dict_trees(
    restored: Any,
    target: Any,
    *,
    strict: bool,
    allow_missing: bool,
    allow_unexpected: bool,
    remap_fn: Callable[[str, Any], Any] | None = None,
) -> tuple[Any, list[str], list[str]]:
    if not isinstance(restored, Mapping) or not isinstance(target, Mapping):
        return restored, [], []
    r_flat = _flatten_dict_paths(restored)
    t_flat = _flatten_dict_paths(target)
    missing = sorted(set(t_flat) - set(r_flat))
    unexpected = sorted(set(r_flat) - set(t_flat))
    if strict:
        if missing and not allow_missing:
            raise CheckpointError(f"Missing checkpoint keys: {missing}")
        if unexpected and not allow_unexpected:
            raise CheckpointError(f"Unexpected checkpoint keys: {unexpected}")

    def _merge(r_node: Any, t_node: Any, prefix: str) -> Any:
        if isinstance(t_node, Mapping) and isinstance(r_node, Mapping):
            out: dict[str, Any] = {}
            for k, tv in t_node.items():
                path = f"{prefix}.{k}" if prefix else str(k)
                if k in r_node:
                    out[k] = _merge(r_node[k], tv, path)
                elif allow_missing or not strict:
                    out[k] = tv
            if allow_unexpected or not strict:
                for k, rv in r_node.items():
                    if k not in out:
                        out[k] = rv
            return out
        return remap_fn(prefix, r_node) if remap_fn is not None else r_node

    return _merge(restored, target, ""), missing, unexpected


class CheckpointManager:
    """Standalone Orbax-backed checkpoint manager.

    Features:
    - Asynchronous or synchronous Orbax writes.
    - Composable union retention policies (top-K min/max, latest N, last, periodic, permanent).
    - Atomic completion marker (``.dax_complete``) so interrupted writes are ignored and cleaned.
    - Automatic encoding/decoding of typed JAX PRNG keys.
    - Strict rejection of stale metrics when ranking checkpoints.
    - Metadata inspection without loading array payloads.
    - Checkpointable data iterator state persistence (e.g., Grain).
    """

    def __init__(
        self,
        directory: str | Path,
        *,
        policies: Sequence[RetentionPolicy] | None = None,
        async_save: bool = True,
        name_template: str = "step_{step:08d}",
        cleanup_incomplete: bool = True,
    ) -> None:
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.policies: list[RetentionPolicy] = list(policies) if policies is not None else []
        self.async_save = bool(async_save)
        self.name_template = name_template
        self._lock = threading.Lock()
        self._inflight: list[tuple[ocp.AsyncCheckpointer, Path, dict[str, Any]]] = []
        self._records: list[CheckpointRecord] = []

        self._load_or_scan_index(cleanup_incomplete=cleanup_incomplete)

    @property
    def index_path(self) -> Path:
        return self.directory / _INDEX_FILE

    def _load_or_scan_index(self, *, cleanup_incomplete: bool) -> None:
        known: dict[str, CheckpointRecord] = {}
        if self.index_path.exists():
            try:
                raw = json.loads(self.index_path.read_text(encoding="utf-8"))
                for item in raw.get("records", []):
                    rec = CheckpointRecord.from_dict(item)
                    p = Path(rec.path)
                    if (p / _COMPLETE_MARKER).exists():
                        known[str(p.resolve())] = rec
            except Exception:
                known = {}

        # Discover completed checkpoints on disk and clean incomplete directories.
        for child in sorted(self.directory.iterdir()):
            if not child.is_dir():
                continue
            marker = child / _COMPLETE_MARKER
            meta_path = child / _META_FILE
            if marker.exists() and meta_path.exists():
                key = str(child.resolve())
                if key not in known:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    known[key] = CheckpointRecord(
                        step=int(meta["step"]),
                        epoch=int(meta.get("epoch", 0)),
                        path=key,
                        timestamp=float(meta.get("timestamp", child.stat().st_mtime)),
                        metrics={k: float(v) for k, v in meta.get("metrics", {}).items()},
                        metric_steps={k: int(v) for k, v in meta.get("metric_steps", {}).items()},
                        tags=list(meta.get("tags", [])),
                        weights_only=bool(meta.get("weights_only", False)),
                    )
            elif (
                cleanup_incomplete
                and ((child / "arrays").exists() or child.name.startswith("step_"))
                and not marker.exists()
            ):
                shutil.rmtree(child, ignore_errors=True)

        self._records = sorted(known.values(), key=lambda r: (r.step, r.timestamp))
        if self._records or self.index_path.exists():
            self._persist_index()

    def _persist_index(self) -> None:
        _atomic_write_json(
            self.index_path,
            {
                "dax_format_version": DAX_FORMAT_VERSION,
                "records": [r.to_dict() for r in self._records],
            },
        )

    def _wrap_empty_if_needed(self, arrays: Any) -> tuple[Any, bool]:
        leaves = jax.tree_util.tree_leaves(arrays)
        if not leaves:
            return {_EMPTY_SENTINEL_KEY: jax.numpy.zeros((), dtype=jax.numpy.int32)}, True
        return arrays, False

    def _finalize_save(self, ckpt_dir: Path, meta: dict[str, Any]) -> None:
        _atomic_write_json(ckpt_dir / _META_FILE, meta)
        (ckpt_dir / _COMPLETE_MARKER).write_text("ok\n", encoding="utf-8")

        rec = CheckpointRecord(
            step=int(meta["step"]),
            epoch=int(meta.get("epoch", 0)),
            path=str(ckpt_dir.resolve()),
            timestamp=float(meta["timestamp"]),
            metrics={k: float(v) for k, v in meta.get("metrics", {}).items()},
            metric_steps={k: int(v) for k, v in meta.get("metric_steps", {}).items()},
            tags=list(meta.get("tags", [])),
            weights_only=bool(meta.get("weights_only", False)),
        )
        with self._lock:
            self._records = [r for r in self._records if r.path != rec.path]
            self._records.append(rec)
            self._records.sort(key=lambda r: (r.step, r.timestamp))
            self._prune_locked()
            self._persist_index()

    def _prune_locked(self) -> None:
        if not self.policies:
            return
        keep_paths = compute_keep_set(self._records, self.policies)
        inflight_paths = {str(p.resolve()) for _, p, _ in self._inflight}
        remaining: list[CheckpointRecord] = []
        for rec in self._records:
            resolved = str(Path(rec.path).resolve())
            if resolved in keep_paths or resolved in inflight_paths:
                remaining.append(rec)
            else:
                shutil.rmtree(Path(resolved), ignore_errors=True)
        self._records = remaining

    def _drain_completed(self, *, wait_all: bool) -> None:
        with self._lock:
            pending = list(self._inflight)
            self._inflight.clear()

        still_running: list[tuple[ocp.AsyncCheckpointer, Path, dict[str, Any]]] = []
        for ckptr, ckpt_dir, meta in pending:
            if wait_all:
                ckptr.wait_until_finished()
                ckptr.close()
                self._finalize_save(ckpt_dir, meta)
            else:
                # Poll without blocking via internal future state if available.
                future = getattr(ckptr, "_last_future", None)
                if future is None or future.done():
                    ckptr.wait_until_finished()
                    ckptr.close()
                    self._finalize_save(ckpt_dir, meta)
                else:
                    still_running.append((ckptr, ckpt_dir, meta))
        if still_running:
            with self._lock:
                self._inflight.extend(still_running)

    def wait_until_finished(self) -> None:
        """Block until all pending asynchronous checkpoint saves finish."""
        self._drain_completed(wait_all=True)

    def save(
        self,
        step: int,
        arrays: Any,
        *,
        metadata: Mapping[str, Any] | None = None,
        metrics: Mapping[str, float] | None = None,
        metric_steps: Mapping[str, int] | None = None,
        epoch: int = 0,
        tags: Sequence[str] = (),
        weights_only: bool = False,
        data_iterator: CheckpointableIterator | None = None,
        name: str | None = None,
        force_sync: bool = False,
    ) -> Path:
        """Save a checkpoint under ``self.directory`` and apply retention policies."""
        self._drain_completed(wait_all=False)
        dir_name = (
            name
            if name is not None
            else self.name_template.format(step=int(step), epoch=int(epoch))
        )
        ckpt_dir = (self.directory / dir_name).resolve()
        if ckpt_dir.exists():
            # Ensure previous save into same directory is completed before overwriting.
            self.wait_until_finished()
            shutil.rmtree(ckpt_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        arrays_dir = ckpt_dir / "arrays"

        encoded_arrays, key_specs = encode_prng_keys(arrays)
        payload_arrays, is_empty = self._wrap_empty_if_needed(encoded_arrays)

        clean_metrics: dict[str, float] = {}
        clean_metric_steps: dict[str, int] = {}
        if metrics:
            for k, v in metrics.items():
                if v is None:
                    continue
                fv = float(v)
                clean_metrics[k] = fv
                clean_metric_steps[k] = (
                    int(metric_steps[k]) if metric_steps and k in metric_steps else int(step)
                )

        iter_state = None
        if data_iterator is not None:
            if not isinstance(data_iterator, CheckpointableIterator):
                raise CheckpointError("data_iterator does not implement get_state()/set_state().")
            iter_state = data_iterator.get_state()

        meta: dict[str, Any] = {
            "dax_format_version": DAX_FORMAT_VERSION,
            "step": int(step),
            "epoch": int(epoch),
            "timestamp": time.time(),
            "metrics": clean_metrics,
            "metric_steps": clean_metric_steps,
            "tags": list(tags),
            "weights_only": bool(weights_only),
            "key_specs": serialize_key_specs(key_specs),
            "empty_arrays": is_empty,
            "metadata": dict(metadata) if metadata is not None else {},
            "data_iterator_state": iter_state,
        }

        use_async = self.async_save and not force_sync
        if use_async:
            # Wait for any prior async write on the same step/path or keep bounded queue.
            ckptr = ocp.AsyncCheckpointer(ocp.StandardCheckpointHandler())
            ckptr.save(arrays_dir, args=ocp.args.StandardSave(payload_arrays))
            with self._lock:
                self._inflight.append((ckptr, ckpt_dir, meta))
        else:
            ckptr_sync = ocp.StandardCheckpointer()
            try:
                ckptr_sync.save(arrays_dir, payload_arrays)
                ckptr_sync.wait_until_finished()
            finally:
                ckptr_sync.close()
            self._finalize_save(ckpt_dir, meta)

        return ckpt_dir

    def list_checkpoints(self) -> list[CheckpointRecord]:
        """Return all completed checkpoints sorted by ``(step, timestamp)``."""
        self.wait_until_finished()
        return list(self._records)

    def latest_checkpoint(self) -> Path | None:
        """Return path to the most recent completed checkpoint, or ``None``."""
        records = self.list_checkpoints()
        if not records:
            return None
        latest = max(records, key=lambda r: (r.step, r.timestamp))
        return Path(latest.path)

    def best_checkpoint(self, policy_name: str | None = None) -> Path | None:
        """Return path to the best completed checkpoint for a ``TopKPolicy``."""
        records = self.list_checkpoints()
        topk_policies = [p for p in self.policies if isinstance(p, TopKPolicy)]
        if policy_name is not None:
            matches = [
                p for p in topk_policies if p.name == policy_name or p.monitor == policy_name
            ]
            if not matches:
                raise CheckpointError(f"No TopKPolicy named {policy_name!r} configured.")
            policy = matches[0]
        elif topk_policies:
            policy = topk_policies[0]
        else:
            raise CheckpointError("No TopKPolicy configured on this CheckpointManager.")
        best = policy.best(records)
        return Path(best.path) if best is not None else None

    def resolve_target(self, target: str | Path | int = "latest") -> Path:
        """Resolve ``'latest'``, ``'last'``, ``'best'``, ``'best:<name>'``, step int, or path."""
        if isinstance(target, int):
            for rec in self.list_checkpoints():
                if rec.step == target:
                    return Path(rec.path)
            raise CheckpointError(f"No checkpoint found for step {target} in {self.directory}.")
        if isinstance(target, Path):
            p = target.resolve()
            if not p.exists():
                raise CheckpointError(f"Checkpoint path does not exist: {p}")
            return p
        s = str(target)
        if s in ("latest", "last"):
            p = self.latest_checkpoint()
            if p is None:
                raise CheckpointError(f"No completed checkpoints found in {self.directory}.")
            return p
        if s == "best":
            p = self.best_checkpoint()
            if p is None:
                raise CheckpointError(f"No ranked best checkpoint found in {self.directory}.")
            return p
        if s.startswith("best:"):
            p = self.best_checkpoint(s.split(":", 1)[1])
            if p is None:
                raise CheckpointError(f"No best checkpoint found for policy {s!r}.")
            return p
        p = Path(s).resolve()
        if not p.exists():
            raise CheckpointError(f"Checkpoint path does not exist: {p}")
        return p

    def inspect_checkpoint(self, target: str | Path | int = "latest") -> dict[str, Any]:
        """Load checkpoint JSON metadata without loading array weights."""
        ckpt_dir = self.resolve_target(target)
        meta_path = ckpt_dir / _META_FILE
        if not (ckpt_dir / _COMPLETE_MARKER).exists() or not meta_path.exists():
            raise CheckpointError(f"Checkpoint is incomplete or missing metadata: {ckpt_dir}")
        return json.loads(meta_path.read_text(encoding="utf-8"))

    def restore(
        self,
        target: str | Path | int = "latest",
        *,
        abstract_arrays: Any = None,
        sharding_tree: Any = None,
        strict: bool = True,
        allow_missing: bool = False,
        allow_unexpected: bool = False,
        remap_fn: Callable[[str, Any], Any] | None = None,
        data_iterator: CheckpointableIterator | None = None,
    ) -> RestoredCheckpoint:
        """Restore arrays, metadata, PRNG keys, and optional data iterator state."""
        ckpt_dir = self.resolve_target(target)
        meta = self.inspect_checkpoint(ckpt_dir)
        arrays_dir = ckpt_dir / "arrays"

        if meta.get("empty_arrays"):
            restored_arrays: Any = {}
            missing: list[str] = []
            unexpected: list[str] = []
        else:
            restore_target = None
            if abstract_arrays is not None:
                enc_abs, _ = encode_prng_keys(abstract_arrays)

                def _to_sds(leaf: Any, shd: Any = None) -> Any:
                    if isinstance(leaf, jax.ShapeDtypeStruct):
                        return (
                            jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=shd)
                            if shd is not None
                            else leaf
                        )
                    if hasattr(leaf, "shape") and hasattr(leaf, "dtype"):
                        return (
                            jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=shd)
                            if shd is not None
                            else jax.ShapeDtypeStruct(leaf.shape, leaf.dtype)
                        )
                    return leaf

                if sharding_tree is not None:
                    restore_target = jax.tree_util.tree_map(_to_sds, enc_abs, sharding_tree)
                else:
                    restore_target = jax.tree_util.tree_map(_to_sds, enc_abs)

            ckptr = ocp.StandardCheckpointer()
            try:
                raw_restored = ckptr.restore(arrays_dir, target=restore_target)
            except Exception as exc:
                # Fall back to unconstrained restore if structure differs and caller allows it.
                if abstract_arrays is not None and (
                    not strict or allow_missing or allow_unexpected
                ):
                    raw_restored = ckptr.restore(arrays_dir, target=None)
                else:
                    raise CheckpointError(
                        f"Failed to restore checkpoint from {ckpt_dir}: {exc}"
                    ) from exc
            finally:
                ckptr.close()

            missing = []
            unexpected = []
            if (
                abstract_arrays is not None
                and isinstance(raw_restored, Mapping)
                and isinstance(abstract_arrays, Mapping)
            ):
                raw_restored, missing, unexpected = _reconcile_dict_trees(
                    raw_restored,
                    abstract_arrays,
                    strict=strict,
                    allow_missing=allow_missing,
                    allow_unexpected=allow_unexpected,
                    remap_fn=remap_fn,
                )
            elif remap_fn is not None:
                raw_restored = remap_fn("", raw_restored)

            restored_arrays = decode_prng_keys(raw_restored, meta.get("key_specs", {}))

        if data_iterator is not None and meta.get("data_iterator_state") is not None:
            if not isinstance(data_iterator, CheckpointableIterator):
                raise CheckpointError("data_iterator does not implement get_state()/set_state().")
            data_iterator.set_state(meta["data_iterator_state"])

        return RestoredCheckpoint(
            arrays=restored_arrays,
            metadata=meta.get("metadata", {}),
            step=int(meta["step"]),
            epoch=int(meta.get("epoch", 0)),
            path=ckpt_dir,
            weights_only=bool(meta.get("weights_only", False)),
            missing_keys=missing,
            unexpected_keys=unexpected,
        )

    def state_dict(self) -> dict[str, Any]:
        """Serialize checkpoint index metadata."""
        self.wait_until_finished()
        return {"records": [r.to_dict() for r in self._records]}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Merge persisted checkpoint records that still exist on disk."""
        existing = {str(Path(r.path).resolve()): r for r in self._records}
        for raw in state.get("records", []):
            rec = CheckpointRecord.from_dict(raw)
            resolved = str(Path(rec.path).resolve())
            if (Path(resolved) / _COMPLETE_MARKER).exists():
                existing[resolved] = rec
        self._records = sorted(existing.values(), key=lambda r: (r.step, r.timestamp))
        self._persist_index()

    def close(self) -> None:
        """Wait for all pending writes and release checkpointer resources."""
        self.wait_until_finished()

    def __enter__(self) -> CheckpointManager:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
