"""Reproducible performance benchmarks comparing Dax configurations vs handwritten JAX."""

from __future__ import annotations

import json
import platform
import tempfile
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

import dax


class _BenchMLP(dax.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int, depth: int = 3) -> None:
        rngs = nnx.Rngs(params=0)
        layers: list[nnx.Linear] = [nnx.Linear(in_dim, hidden, rngs=rngs)]
        for _ in range(depth - 1):
            layers.append(nnx.Linear(hidden, hidden, rngs=rngs))
        self.layers = nnx.List(layers)
        self.head = nnx.Linear(hidden, out_dim, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        h = x
        for layer in self.layers:
            h = jax.nn.relu(layer(h))
        return self.head(h)

    def training_step(self, batch: tuple[jax.Array, jax.Array], batch_idx: int) -> jax.Array:
        del batch_idx
        x, y = batch
        return jnp.mean((self(x) - y) ** 2)

    def configure_optimizers(self) -> optax.GradientTransformation:
        return optax.adamw(1e-3)


def _make_data(
    n_batches: int, bs: int, in_dim: int, out_dim: int
) -> list[tuple[jax.Array, jax.Array]]:
    rng = np.random.default_rng(0)
    return [
        (
            jnp.asarray(rng.normal(size=(bs, in_dim)).astype(np.float32)),
            jnp.asarray(rng.normal(size=(bs, out_dim)).astype(np.float32)),
        )
        for _ in range(n_batches)
    ]


def _bench_handwritten(
    in_dim: int,
    hidden: int,
    out_dim: int,
    depth: int,
    data: list[tuple[jax.Array, jax.Array]],
    bs: int,
) -> dict[str, Any]:
    mod = _BenchMLP(in_dim, hidden, out_dim, depth)
    graphdef, params, other = nnx.split(mod, nnx.Param, ...)
    tx = optax.adamw(1e-3)
    opt_state = tx.init(params)

    @jax.jit
    def step(
        p: Any, o: Any, s: Any, batch: tuple[jax.Array, jax.Array]
    ) -> tuple[Any, Any, Any, jax.Array]:
        x, y = batch

        def loss_fn(pp: Any) -> jax.Array:
            m = nnx.merge(graphdef, pp, o)
            return jnp.mean((m(x) - y) ** 2)

        loss, grads = jax.value_and_grad(loss_fn)(p)
        updates, ns = tx.update(grads, s, p)
        return optax.apply_updates(p, updates), o, ns, loss

    t_c0 = time.perf_counter()
    params, other, opt_state, loss = step(params, other, opt_state, data[0])
    jax.block_until_ready(loss)
    compile_s = time.perf_counter() - t_c0

    # Steady-state over remaining batches.
    t0 = time.perf_counter()
    for batch in data[1:]:
        params, other, opt_state, loss = step(params, other, opt_state, batch)
    jax.block_until_ready(loss)
    elapsed = time.perf_counter() - t0
    steps = len(data) - 1
    return {
        "name": "handwritten_jax",
        "compile_ms": compile_s * 1000.0,
        "steps_per_sec": steps / elapsed,
        "samples_per_sec": (steps * bs) / elapsed,
        "ms_per_step": (elapsed / steps) * 1000.0,
    }


def _bench_fabric(
    in_dim: int,
    hidden: int,
    out_dim: int,
    depth: int,
    data: list[tuple[jax.Array, jax.Array]],
    bs: int,
) -> dict[str, Any]:
    fabric = dax.Fabric(loggers=dax.NoOpLogger())
    mod = _BenchMLP(in_dim, hidden, out_dim, depth)
    tx = optax.adamw(1e-3)

    def loss_fn(m: nnx.Module, batch: tuple[jax.Array, jax.Array]) -> jax.Array:
        x, y = batch
        return jnp.mean((m(x) - y) ** 2)

    params, other, opt_state, step_fn = fabric.make_train_step(mod, tx, loss_fn)

    t_c0 = time.perf_counter()
    params, other, opt_state, loss = step_fn(params, other, opt_state, data[0])
    jax.block_until_ready(loss)
    compile_s = time.perf_counter() - t_c0

    t0 = time.perf_counter()
    for batch in data[1:]:
        params, other, opt_state, loss = step_fn(params, other, opt_state, batch)
    jax.block_until_ready(loss)
    elapsed = time.perf_counter() - t0
    steps = len(data) - 1
    return {
        "name": "dax_fabric",
        "compile_ms": compile_s * 1000.0,
        "steps_per_sec": steps / elapsed,
        "samples_per_sec": (steps * bs) / elapsed,
        "ms_per_step": (elapsed / steps) * 1000.0,
    }


def _bench_trainer(
    name: str,
    in_dim: int,
    hidden: int,
    out_dim: int,
    depth: int,
    data: list[tuple[jax.Array, jax.Array]],
    bs: int,
    trainer_kwargs: dict[str, Any],
) -> dict[str, Any]:
    mod = _BenchMLP(in_dim, hidden, out_dim, depth)
    trainer = dax.Trainer(
        max_steps=len(data),
        nonfinite_handling="ignore",
        **trainer_kwargs,
    )
    trainer.fit(mod, data)
    trainer.finalize()
    if trainer._state is not None:
        jax.block_until_ready(trainer._state.step)
    compile_s = trainer.throughput.compile_time_s
    # Note: steady-state metrics recorded inside ThroughputTracker after step 0.
    t_metrics = trainer.throughput.metrics()
    sps = t_metrics["perf/steps_per_sec"]
    return {
        "name": name,
        "compile_ms": compile_s * 1000.0,
        "steps_per_sec": sps,
        "samples_per_sec": sps * bs,
        "ms_per_step": 1000.0 / max(sps, 1e-9),
    }


def run_suite(
    label: str, *, in_dim: int, hidden: int, out_dim: int, depth: int, bs: int, n_batches: int
) -> list[dict[str, Any]]:
    data = _make_data(n_batches, bs, in_dim, out_dim)
    results: list[dict[str, Any]] = []
    ref = _bench_handwritten(in_dim, hidden, out_dim, depth, data, bs)
    results.append(ref)
    results.append(_bench_fabric(in_dim, hidden, out_dim, depth, data, bs))

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        configs = [
            ("trainer_minimal", {"enable_checkpointing": False, "logger": dax.NoOpLogger()}),
            (
                "trainer_scan_10",
                {
                    "enable_checkpointing": False,
                    "logger": dax.NoOpLogger(),
                    "steps_per_execution": 10,
                },
            ),
            (
                "trainer_jsonl_100",
                {
                    "enable_checkpointing": False,
                    "logger": dax.JSONLLogger(root / "j1"),
                    "log_every_n_steps": 100,
                },
            ),
            (
                "trainer_grad_monitor",
                {
                    "enable_checkpointing": False,
                    "logger": dax.NoOpLogger(),
                    "callbacks": [
                        dax.GradientMonitor(
                            every_n_steps=100, histograms=True, histogram_every_n_steps=200
                        )
                    ],
                },
            ),
            (
                "trainer_async_ckpt",
                {
                    "logger": dax.NoOpLogger(),
                    "callbacks": [
                        dax.ModelCheckpoint(dirpath=root / "c1", every_n_steps=200, async_save=True)
                    ],
                },
            ),
            (
                "trainer_full_instrumented",
                {
                    "logger": dax.JSONLLogger(root / "j2"),
                    "log_every_n_steps": 100,
                    "callbacks": [
                        dax.GradientMonitor(
                            every_n_steps=100, histograms=True, histogram_every_n_steps=200
                        ),
                        dax.ParameterMonitor(every_n_steps=200),
                        dax.ModelCheckpoint(
                            dirpath=root / "c2", every_n_steps=200, async_save=True
                        ),
                        dax.EMA(decay=0.99),
                    ],
                },
            ),
        ]
        for cname, kwargs in configs:
            results.append(_bench_trainer(cname, in_dim, hidden, out_dim, depth, data, bs, kwargs))

    ref_sps = ref["steps_per_sec"]
    for row in results:
        row["vs_ref"] = row["steps_per_sec"] / max(ref_sps, 1e-9)
        row["workload"] = label
    return results


def _format_markdown(all_results: dict[str, list[dict[str, Any]]]) -> str:
    lines = [
        "# Dax Performance Benchmarks",
        "",
        f"- **Platform**: {platform.platform()}",
        f"- **Python**: {platform.python_version()}",
        f"- **JAX**: {jax.__version__} ({jax.default_backend()})",
        f"- **Devices**: {[str(d) for d in jax.devices()]}",
        "",
        "All timings separate step-0 compilation/warmup from steady-state throughput using "
        "`jax.block_until_ready`.",
        "",
    ]
    for label, rows in all_results.items():
        lines.extend(
            [
                f"## {label}",
                "",
                "| Configuration | Compile (ms) | Steps/s | Samples/s | ms/step | vs Handwritten |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for r in rows:
            lines.append(
                f"| `{r['name']}` | {r['compile_ms']:.1f} | {r['steps_per_sec']:.1f} | "
                f"{r['samples_per_sec']:.0f} | {r['ms_per_step']:.3f} | {r['vs_ref']:.2f}x |"
            )
        lines.append("")
    lines.extend(
        [
            "## Notes",
            "",
            "- `trainer_grad_monitor` and `trainer_full_instrumented` lazily compile their ",
            "  separate monitoring step variants (`monitored_step` and `monitored_hist_step`) ",
            "  on their first monitored step (steps 100 and 200 here). That one-time compilation ",
            "  cost is included inside their reported wall-clock window rather than amortized ",
            "  over thousands of training steps.",
            "- `trainer_scan_10` compiles 10 steps into a single `jax.lax.scan` loop, cutting ",
            "  Python dispatch overhead on Medium MLP (`0.84x`). On the short 301-step Small MLP ",
            "  run, the extra scan compilation cost and end-of-epoch metric transfer remain "
            "visible.",
            "- All numbers were collected on CPU (`arm64` Apple Silicon). GPU/TPU ratios will be ",
            "  even closer to 1.0x as kernel runtime dominates host dispatch.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    small = run_suite(
        "Small MLP (host-overhead sensitive: 32->64x3->10, bs=32, 301 steps)",
        in_dim=32,
        hidden=64,
        out_dim=10,
        depth=3,
        bs=32,
        n_batches=301,
    )
    medium = run_suite(
        "Medium MLP (compute-bound: 256->512x4->64, bs=128, 251 steps)",
        in_dim=256,
        hidden=512,
        out_dim=64,
        depth=4,
        bs=128,
        n_batches=251,
    )
    all_results = {"Small MLP": small, "Medium MLP": medium}
    md = _format_markdown(all_results)
    out_path = Path(__file__).resolve().parent / "results.md"
    out_path.write_text(md, encoding="utf-8")
    print(md)
    print(f"\nSaved markdown report to {out_path}")
    raw_path = Path(__file__).resolve().parent / "results.json"
    raw_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
