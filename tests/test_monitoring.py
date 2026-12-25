"""Tests for on-device gradient, parameter, update, and activation monitoring."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx

import dax


class _CaptureLogger(dax.Logger):
    def __init__(self) -> None:
        self.metrics: list[tuple[int, dict[str, float]]] = []
        self.histograms: list[tuple[int, str, dax.HistogramData]] = []

    def log_metrics(self, metrics: Mapping[str, float], step: int) -> None:
        self.metrics.append((step, dict(metrics)))

    def log_hyperparams(self, params: Mapping[str, Any]) -> None:
        del params

    def log_histogram(self, name: str, data: dax.HistogramData | Any, step: int) -> None:
        self.histograms.append((step, name, data))


def test_tree_stats_and_histogram_match_numpy() -> None:
    tree = {
        "encoder": {
            "kernel": jnp.array([[3.0, 4.0], [0.0, 0.0]], dtype=jnp.float32),
            "bias": jnp.array([0.0, 0.0], dtype=jnp.float32),
        },
        "decoder": {
            "kernel": jnp.array([[1.0, jnp.nan]], dtype=jnp.float32),
        },
    }
    cfg = dax.StatsConfig(
        global_norm=True,
        layer_norms=True,
        histograms=True,
        histogram_bins=8,
        mean_std=True,
        extrema=True,
        nonfinite=True,
        include=("encoder.*",),
    )
    bundle = dax.compute_tree_stats(tree, cfg, prefix="grad", include_histograms=True)
    scalars = {k: float(v) for k, v in bundle["scalars"].items()}
    assert scalars["grad/global_norm"] == pytest.approx(5.0)
    assert scalars["grad_norm/encoder"] == pytest.approx(5.0)
    assert "grad_norm/decoder" not in scalars
    assert scalars["grad/nonfinite_count"] == pytest.approx(0.0)
    assert scalars["grad_max/encoder"] == pytest.approx(4.0)
    assert scalars["grad_min/encoder"] == pytest.approx(0.0)

    enc_arr = np.array([3.0, 4.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    ref_counts, _ = np.histogram(enc_arr, bins=8, range=(0.0, 4.0))
    got_counts, got_edges = bundle["histograms"]["grad_hist/encoder"]
    np.testing.assert_array_equal(np.asarray(got_counts), ref_counts)
    assert got_edges.shape == (9,)

    # Constant tensor histogram must never NaN or crash.
    const_bundle = dax.compute_tree_stats(
        {"layer": {"w": jnp.ones((10,), dtype=jnp.float32)}},
        dax.StatsConfig(histograms=True, histogram_bins=4),
        include_histograms=True,
    )
    c, _ = const_bundle["histograms"]["grad_hist/layer"]
    assert int(jnp.sum(c)) == 10


def test_update_ratios_and_monitors_in_trainer_and_standalone(regression_data: Any) -> None:
    train_batches, _ = regression_data

    params = {"layer": {"w": jnp.array([3.0, 4.0], dtype=jnp.float32)}}
    updates = {"layer": {"w": jnp.array([0.3, 0.4], dtype=jnp.float32)}}
    ratios = dax.compute_update_ratio_stats(updates, params, dax.StatsConfig())
    assert float(ratios["update/global_norm"]) == pytest.approx(0.5)
    assert float(ratios["update_ratio/global"]) == pytest.approx(0.1)

    class _TwoLayerMod(dax.Module):
        def __init__(self) -> None:
            rngs = nnx.Rngs(params=0)
            self.encoder = nnx.Linear(4, 8, rngs=rngs)
            self.decoder = nnx.Linear(8, 2, rngs=rngs)

        def __call__(self, x: jax.Array) -> jax.Array:
            h = jax.nn.relu(self.encoder(x))
            self.sow(nnx.Intermediate, "enc_out", h)
            return self.decoder(h)

        def training_step(self, batch: tuple[jax.Array, jax.Array], batch_idx: int) -> jax.Array:
            del batch_idx
            x, y = batch
            return jnp.mean((self(x) - y) ** 2)

        def configure_optimizers(self) -> optax.GradientTransformation:
            return optax.adamw(1e-2)

    cap = _CaptureLogger()
    gm = dax.GradientMonitor(
        every_n_steps=2,
        global_norm=True,
        layer_norms=True,
        histograms=True,
        histogram_every_n_steps=4,
        histogram_bins=12,
        include=("encoder.*", "decoder.*"),
    )
    pm = dax.ParameterMonitor(
        every_n_steps=4,
        layer_norms=True,
        histograms=True,
        histogram_every_n_steps=4,
        histogram_bins=12,
        log_activations=True,
    )
    mod = _TwoLayerMod()
    trainer = dax.Trainer(
        max_steps=6,
        gradient_clip_val=0.5,
        enable_checkpointing=False,
        logger=cap,
        callbacks=[gm, pm],
    )
    trainer.fit(mod, train_batches)

    logged_keys = {k for _, m in cap.metrics for k in m}
    assert "grad/global_norm" in logged_keys
    assert "grad_clipped/global_norm" in logged_keys
    assert "update/global_norm" in logged_keys
    assert "update_ratio/global" in logged_keys
    assert "param/global_norm" in logged_keys
    assert any(name.startswith("grad_hist/") for _, name, _ in cap.histograms)
    assert any(name.startswith("param_hist/") for _, name, _ in cap.histograms)

    # Standalone GradientMonitor in custom loop.
    cap2 = _CaptureLogger()
    out = gm.log_step(
        cap2, 4, {"encoder": {"w": jnp.ones((4,))}}, params={"encoder": {"w": jnp.full((4,), 2.0)}}
    )
    assert out is not None
    assert len(cap2.histograms) == 1
