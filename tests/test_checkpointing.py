"""Tests for standalone Orbax CheckpointManager and retention policies."""

from __future__ import annotations

import shutil
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dax.checkpointing import (
    CheckpointManager,
    KeepEveryNStepsPolicy,
    KeepLastPolicy,
    KeepLatestPolicy,
    KeepPermanentStepsPolicy,
    TopKPolicy,
)
from dax.exceptions import CheckpointError


class _DummyStatefulIter:
    def __init__(self, items: list[int]) -> None:
        self.items = items
        self.idx = 0

    def __iter__(self):
        return self

    def __next__(self) -> int:
        if self.idx >= len(self.items):
            raise StopIteration
        val = self.items[self.idx]
        self.idx += 1
        return val

    def get_state(self) -> dict[str, int]:
        return {"idx": self.idx}

    def set_state(self, state: dict[str, int]) -> None:
        self.idx = int(state["idx"])


def test_overlapping_retention_policies_union(tmp_path: Path) -> None:
    policies = [
        TopKPolicy("val/loss", k=2, mode="min"),
        KeepLatestPolicy(n=2),
        KeepLastPolicy(True),
        KeepEveryNStepsPolicy(1000),
        KeepPermanentStepsPolicy([200]),
    ]
    ckpt_dir = tmp_path / "ckpts"
    with CheckpointManager(ckpt_dir, policies=policies, async_save=False) as mgr:
        # Save steps with known metrics so best are steps 300 and 500.
        data = [
            (100, 1.0),
            (200, 0.9),  # permanent explicit step
            (300, 0.1),  # top-1 best
            (400, 0.8),
            (500, 0.2),  # top-2 best
            (1000, 0.7),  # periodic every 1000
            (1100, 0.6),  # latest-2
            (1200, 0.5),  # latest-1 / last
        ]
        for step, loss in data:
            mgr.save(
                step,
                {"w": jnp.array([float(step)], dtype=jnp.float32)},
                metrics={"val/loss": loss},
            )
        kept_steps = {r.step for r in mgr.list_checkpoints()}
        assert kept_steps == {200, 300, 500, 1000, 1100, 1200}
        assert mgr.best_checkpoint().name == "step_00000300"
        assert mgr.latest_checkpoint().name == "step_00001200"


def test_topk_max_and_stale_metric_rejection(tmp_path: Path) -> None:
    policies = [TopKPolicy("val/acc", k=2, mode="max"), KeepLastPolicy(True)]
    with CheckpointManager(tmp_path / "ckpts_max", policies=policies, async_save=False) as mgr:
        mgr.save(10, {"w": jnp.array(1.0)}, metrics={"val/acc": 0.5}, metric_steps={"val/acc": 10})
        # Stale metric from step 10 reported at step 20 must NOT win best selection!
        mgr.save(20, {"w": jnp.array(2.0)}, metrics={"val/acc": 0.99}, metric_steps={"val/acc": 10})
        mgr.save(30, {"w": jnp.array(3.0)}, metrics={"val/acc": 0.8}, metric_steps={"val/acc": 30})
        assert mgr.best_checkpoint().name == "step_00000030"
        assert mgr.latest_checkpoint().name == "step_00000030"


def test_async_save_prng_iterator_and_incomplete_recovery(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "async_ckpts"
    it = _DummyStatefulIter(list(range(20)))
    _ = next(it)
    _ = next(it)
    key = jax.random.key(77)

    with CheckpointManager(ckpt_dir, async_save=True) as mgr:
        mgr.save(
            5,
            {"w": jnp.arange(4, dtype=jnp.float32), "rng": key},
            metadata={"note": "hello"},
            data_iterator=it,
        )
        mgr.wait_until_finished()
        meta = mgr.inspect_checkpoint(5)
        assert meta["metadata"]["note"] == "hello"

    # Simulate an interrupted/corrupted checkpoint directory without completion marker.
    broken = ckpt_dir / "step_00000099"
    (broken / "arrays").mkdir(parents=True)
    (broken / "arrays" / "partial").write_text("corrupt", encoding="utf-8")

    # Re-opening discovers only completed checkpoint 5 and removes incomplete dir.
    with CheckpointManager(ckpt_dir, cleanup_incomplete=True) as mgr2:
        assert [r.step for r in mgr2.list_checkpoints()] == [5]
        assert not broken.exists()

        it2 = _DummyStatefulIter(list(range(20)))
        restored = mgr2.restore(
            "latest",
            abstract_arrays={"w": jnp.zeros(4, dtype=jnp.float32), "rng": jax.random.key(0)},
            data_iterator=it2,
        )
        np.testing.assert_array_equal(restored.arrays["w"], np.arange(4, dtype=np.float32))
        np.testing.assert_array_equal(
            jax.random.uniform(restored.arrays["rng"], (3,)),
            jax.random.uniform(key, (3,)),
        )
        assert next(it2) == 2

    # Non-strict restore with missing & unexpected keys.
    with CheckpointManager(ckpt_dir) as mgr3:
        restored_partial = mgr3.restore(
            5,
            abstract_arrays={"w": jnp.zeros(4, dtype=jnp.float32), "extra": jnp.zeros(2)},
            strict=False,
        )
        assert "extra" in restored_partial.missing_keys
        assert "rng" in restored_partial.unexpected_keys
        with pytest.raises(CheckpointError):
            mgr3.restore(
                5,
                abstract_arrays={"w": jnp.zeros(4, dtype=jnp.float32), "extra": jnp.zeros(2)},
                strict=True,
            )
    shutil.rmtree(ckpt_dir)
