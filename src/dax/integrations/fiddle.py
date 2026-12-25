"""Optional Fiddle configuration interoperability helpers."""

from __future__ import annotations

from typing import Any

from dax.loggers.base import Logger


def _serialize_buildable(obj: Any) -> Any:
    try:
        import fiddle as fdl
    except ImportError as exc:
        raise ImportError(
            "Fiddle helpers require optional 'fiddle' dependency. "
            "Install with: uv add 'dax[fiddle]'."
        ) from exc
    if isinstance(obj, fdl.Buildable):
        fn_or_cls = fdl.get_callable(obj)
        qualname = (
            f"{fn_or_cls.__module__}.{getattr(fn_or_cls, '__qualname__', fn_or_cls.__name__)}"
        )
        args = {k: _serialize_buildable(v) for k, v in fdl.ordered_arguments(obj).items()}
        return {"_callable": qualname, **args}
    if isinstance(obj, dict):
        return {str(k): _serialize_buildable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_serialize_buildable(v) for v in obj]
    if isinstance(obj, (int, float, str, bool)) or obj is None:
        return obj
    return repr(obj)


def fiddle_config_to_dict(cfg: Any) -> dict[str, Any]:
    """Convert a Fiddle ``Buildable`` into a JSON-serializable dictionary."""
    data = _serialize_buildable(cfg)
    if not isinstance(data, dict):
        return {"config": data}
    return data


def log_fiddle_config(logger: Logger, cfg: Any) -> dict[str, Any]:
    """Serialize a Fiddle config and log it to ``logger``."""
    data = fiddle_config_to_dict(cfg)
    logger.log_hyperparams(data)
    return data
