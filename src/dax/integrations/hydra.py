"""Optional Hydra configuration interoperability helpers."""

from __future__ import annotations

from typing import Any

from dax.loggers.base import Logger


def resolve_hydra_config(cfg: Any) -> dict[str, Any]:
    """Convert an OmegaConf/Hydra config into a plain resolved Python dictionary."""
    try:
        from omegaconf import OmegaConf
    except ImportError as exc:
        raise ImportError(
            "Hydra helpers require optional 'hydra' dependencies. "
            "Install with: uv add 'dax[hydra]'."
        ) from exc
    resolved = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(resolved, dict):
        return {"config": resolved}
    return resolved


def log_hydra_config(logger: Logger, cfg: Any) -> dict[str, Any]:
    """Resolve a Hydra/OmegaConf config and log it to ``logger``."""
    resolved = resolve_hydra_config(cfg)
    logger.log_hyperparams(resolved)
    return resolved
