"""Timing, throughput tracking, profiling, and device memory helpers."""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jax
import numpy as np


def get_device_memory_stats() -> dict[str, dict[str, int]]:
    """Return device memory statistics where supported by the JAX backend."""
    stats: dict[str, dict[str, int]] = {}
    for device in jax.local_devices():
        try:
            mem = device.memory_stats()
            if mem is not None:
                stats[str(device)] = {k: int(v) for k, v in mem.items() if isinstance(v, int)}
        except Exception:
            continue
    return stats


@dataclass
class ThroughputTracker:
    """Tracks compilation overhead, data-loading time, and steady-state throughput."""

    sync_interval: int = 0
    compile_time_s: float = 0.0
    _total_steps: int = 0
    _total_samples: int = 0
    _total_tokens: int = 0
    _step_time_s: float = 0.0
    _data_time_s: float = 0.0
    _first_step_done: bool = False
    _window_start: float = field(default_factory=time.perf_counter)
    _window_steps: int = 0
    _window_samples: int = 0
    _window_tokens: int = 0

    def reset_window(self) -> None:
        self._window_start = time.perf_counter()
        self._window_steps = 0
        self._window_samples = 0
        self._window_tokens = 0

    def record_step(
        self,
        *,
        step_duration_s: float,
        data_duration_s: float = 0.0,
        batch_size: int | None = None,
        tokens: int | None = None,
        num_steps: int = 1,
        output_to_sync: Any = None,
    ) -> None:
        if not self._first_step_done:
            self.compile_time_s += step_duration_s
            self._first_step_done = True
            self.reset_window()
            return
        self._total_steps += num_steps
        self._window_steps += num_steps
        self._step_time_s += step_duration_s
        self._data_time_s += data_duration_s
        if batch_size is not None:
            self._total_samples += batch_size
            self._window_samples += batch_size
        if tokens is not None:
            self._total_tokens += tokens
            self._window_tokens += tokens
        if self.sync_interval > 0 and self._total_steps % self.sync_interval == 0:
            jax.block_until_ready(output_to_sync)

    def metrics(self) -> dict[str, float]:
        elapsed = max(time.perf_counter() - self._window_start, 1e-9)
        out: dict[str, float] = {
            "perf/compile_time_s": self.compile_time_s,
            "perf/steps_per_sec": self._window_steps / elapsed,
        }
        if self._window_samples > 0:
            out["perf/samples_per_sec"] = self._window_samples / elapsed
        if self._window_tokens > 0:
            out["perf/tokens_per_sec"] = self._window_tokens / elapsed
        if self._total_steps > 0:
            out["perf/avg_step_ms"] = (self._step_time_s / self._total_steps) * 1000.0
            out["perf/avg_data_ms"] = (self._data_time_s / self._total_steps) * 1000.0
        return out


class StepTimer:
    """Lightweight context manager for timing host or synchronized JAX blocks."""

    def __init__(self, *, sync: bool = False) -> None:
        self.sync = sync
        self.elapsed_s: float = 0.0
        self._start: float = 0.0

    def __enter__(self) -> StepTimer:
        self._start = time.perf_counter()
        return self

    def __exit__(self, *args: object) -> None:
        if self.sync:
            jax.effects_barrier()
        self.elapsed_s = time.perf_counter() - self._start


class SimpleProfiler:
    """Records section wall-clock durations and summarizes count/mean/p50/p95/max."""

    def __init__(self) -> None:
        self._samples: dict[str, list[float]] = defaultdict(list)

    @contextmanager
    def profile(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            self._samples[name].append(time.perf_counter() - start)

    def summary(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for name, values in self._samples.items():
            arr = np.asarray(values, dtype=np.float64)
            out[name] = {
                "count": float(arr.size),
                "total_s": float(np.sum(arr)),
                "mean_ms": float(np.mean(arr) * 1000.0),
                "p50_ms": float(np.percentile(arr, 50) * 1000.0),
                "p95_ms": float(np.percentile(arr, 95) * 1000.0),
                "max_ms": float(np.max(arr) * 1000.0),
            }
        return out

    def format_summary(self) -> str:
        stats = self.summary()
        if not stats:
            return "SimpleProfiler: no actions recorded."
        lines = [
            f"{'Action':<32} {'Count':>7} {'Total(s)':>10} {'Mean(ms)':>10} "
            f"{'p50(ms)':>10} {'p95(ms)':>10} {'Max(ms)':>10}",
            "-" * 95,
        ]
        for name, s in sorted(stats.items(), key=lambda kv: kv[1]["total_s"], reverse=True):
            lines.append(
                f"{name:<32} {int(s['count']):>7} {s['total_s']:>10.4f} {s['mean_ms']:>10.3f} "
                f"{s['p50_ms']:>10.3f} {s['p95_ms']:>10.3f} {s['max_ms']:>10.3f}"
            )
        return "\n".join(lines)


class JaxTraceProfiler:
    """Thin context-manager wrapper around ``jax.profiler.trace``."""

    def __init__(self, log_dir: str | Path, *, create_perfetto_link: bool = False) -> None:
        self.log_dir = str(Path(log_dir).resolve())
        self.create_perfetto_link = create_perfetto_link
        self._ctx: Any = None

    def start(self) -> None:
        jax.profiler.start_trace(self.log_dir, create_perfetto_link=self.create_perfetto_link)

    def stop(self) -> None:
        jax.profiler.stop_trace()

    @contextmanager
    def profile(self, name: str) -> Iterator[None]:
        with jax.profiler.TraceAnnotation(name):
            yield

    def __enter__(self) -> JaxTraceProfiler:
        self.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.stop()
