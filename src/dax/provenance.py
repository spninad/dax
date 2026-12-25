"""Experiment provenance recording (git, packages, hardware, JAX config, seeds)."""

from __future__ import annotations

import datetime as dt
import importlib.metadata
import platform
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import jax


def _git_info(cwd: str | Path | None = None) -> dict[str, Any]:
    root = str(cwd) if cwd is not None else None
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL, text=True
        ).strip()
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=root, stderr=subprocess.DEVNULL, text=True
        ).strip()
        return {"revision": sha, "branch": branch, "dirty": bool(status)}
    except Exception:
        return {"revision": None, "branch": None, "dirty": None}


def _package_versions(names: tuple[str, ...]) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def capture_provenance(
    *,
    config: Mapping[str, Any] | None = None,
    seed: int | None = None,
    dataset_info: Mapping[str, Any] | None = None,
    cwd: str | Path | None = None,
) -> dict[str, Any]:
    """Capture a JSON-serializable snapshot of experiment provenance."""
    devices = jax.devices()
    return {
        "timestamp_utc": dt.datetime.now(dt.UTC).isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "git": _git_info(cwd=cwd),
        "packages": _package_versions(
            (
                "dax",
                "jax",
                "jaxlib",
                "flax",
                "optax",
                "orbax-checkpoint",
                "numpy",
                "wandb",
                "hydra-core",
                "fiddle",
                "grain",
            )
        ),
        "jax": {
            "backend": jax.default_backend(),
            "device_count": jax.device_count(),
            "local_device_count": jax.local_device_count(),
            "process_count": jax.process_count(),
            "process_index": jax.process_index(),
            "devices": [str(d) for d in devices],
            "x64_enabled": bool(jax.config.jax_enable_x64),
        },
        "seed": seed,
        "config": dict(config) if config is not None else None,
        "dataset": dict(dataset_info) if dataset_info is not None else None,
    }
