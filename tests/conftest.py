"""Shared test fixtures and synthetic datasets for Dax tests."""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def regression_data() -> tuple[
    list[tuple[np.ndarray, np.ndarray]], list[tuple[np.ndarray, np.ndarray]]
]:
    rng = np.random.default_rng(0)
    w_true = rng.normal(size=(4, 2)).astype(np.float32)
    b_true = np.array([0.5, -0.5], dtype=np.float32)

    def _make_batches(n_batches: int, bs: int) -> list[tuple[np.ndarray, np.ndarray]]:
        batches = []
        for _ in range(n_batches):
            x = rng.normal(size=(bs, 4)).astype(np.float32)
            y = x @ w_true + b_true
            batches.append((x, y))
        return batches

    return _make_batches(16, 16), _make_batches(4, 16)


@pytest.fixture
def classification_data() -> tuple[
    list[tuple[np.ndarray, np.ndarray]], list[tuple[np.ndarray, np.ndarray]]
]:
    rng = np.random.default_rng(1)
    centers = np.array([[-2.0, 0.0], [2.0, 0.0], [0.0, 2.5]], dtype=np.float32)

    def _make_batches(n_batches: int, bs: int) -> list[tuple[np.ndarray, np.ndarray]]:
        batches = []
        for _ in range(n_batches):
            labels = rng.integers(0, 3, size=(bs,))
            x = centers[labels] + 0.3 * rng.normal(size=(bs, 2)).astype(np.float32)
            batches.append((x, labels.astype(np.int32)))
        return batches

    return _make_batches(15, 24), _make_batches(4, 24)
