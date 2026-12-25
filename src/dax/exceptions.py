"""Dax exception hierarchy."""

from __future__ import annotations

from typing import Any


class DaxError(Exception):
    """Base exception for all Dax errors."""


class ConfigurationError(DaxError):
    """Raised when configuration arguments are invalid or incompatible."""


class CheckpointError(DaxError):
    """Raised when saving, discovering, or restoring a checkpoint fails."""


class NonFiniteError(DaxError):
    """Raised when non-finite loss or gradient values are detected."""

    def __init__(
        self,
        message: str,
        *,
        step: int | None = None,
        loss: Any = None,
        offending_params: list[str] | None = None,
    ) -> None:
        super().__init__(message)
        self.step = step
        self.loss = loss
        self.offending_params = offending_params or []
