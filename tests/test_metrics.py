"""Tests for dax.metrics."""

from __future__ import annotations

import numpy as np
import pytest

from dax.metrics import (
    AccuracyMetric,
    LastMetric,
    MaxMetric,
    MeanMetric,
    MetricAggregator,
    MetricCollection,
    MinMetric,
    SumMetric,
)


def test_weighted_mean_and_basic_metrics() -> None:
    mean = MeanMetric()
    # Uneven batches: size 10 with mean 1.0, size 2 with mean 7.0 -> exact mean 2.0.
    mean.update(1.0, weight=10.0)
    mean.update(7.0, weight=2.0)
    assert mean.compute() == pytest.approx(2.0)

    other = MeanMetric()
    other.update(5.0, weight=4.0)
    mean.merge(other)
    assert mean.compute() == pytest.approx((24.0 + 20.0) / 16.0)

    s = SumMetric()
    s.update(3.0, weight=2.0)
    s.update(4.0, weight=1.0)
    assert s.compute() == pytest.approx(10.0)

    mn = MinMetric()
    mx = MaxMetric()
    last = LastMetric()
    for v in (3.0, -1.5, 4.0, 2.0):
        mn.update(v)
        mx.update(v)
        last.update(v)
    assert mn.compute() == pytest.approx(-1.5)
    assert mx.compute() == pytest.approx(4.0)
    assert last.compute() == pytest.approx(2.0)


def test_accuracy_collection_and_aggregator() -> None:
    acc = AccuracyMetric()
    logits = np.array([[5.0, 0.0], [0.0, 5.0], [1.0, 2.0]])
    targets = np.array([0, 1, 0])
    acc.update(logits, targets)
    assert acc.compute() == pytest.approx(2.0 / 3.0)

    coll = MetricCollection({"loss": MeanMetric(), "max_loss": MaxMetric()})
    coll.update({"loss": 2.0, "max_loss": 2.0}, weight=2.0)
    coll.update({"loss": 5.0, "max_loss": 5.0}, weight=1.0)
    res = coll.compute()
    assert res["loss"] == pytest.approx(3.0)
    assert res["max_loss"] == pytest.approx(5.0)

    agg = MetricAggregator()
    agg.update("val/0", {"loss": 1.0}, weight=10.0)
    agg.update("val/0", {"loss": 4.0}, weight=2.0)
    agg.update("val/1", {"loss": 10.0}, weight=5.0)
    assert agg.compute("val/0")["val/0/loss"] == pytest.approx(1.5)
    assert agg.compute("val/1")["val/1/loss"] == pytest.approx(10.0)
