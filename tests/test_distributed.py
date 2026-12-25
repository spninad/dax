"""Multi-device distributed tests using 4 simulated CPU devices via subprocess."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path


def _run_4dev(code: str, tmp_path: Path | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"
    env["JAX_PLATFORMS"] = "cpu"
    if tmp_path is not None:
        env["DAX_TEST_DIR"] = str(tmp_path)
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_data_parallel_and_sharded_4_cpu_devices(tmp_path: Path) -> None:
    script = """
    import os
    from pathlib import Path
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax
    from flax import nnx
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P
    import dax

    assert jax.device_count() == 4, f"Expected 4 devices, got {jax.device_count()}"

    # 1. DataParallelStrategy numerical agreement vs single-device execution.
    rng = np.random.default_rng(0)
    batches = [
        (rng.normal(size=(8, 4)).astype(np.float32), rng.normal(size=(8, 2)).astype(np.float32))
        for _ in range(4)
    ]

    class _Reg(dax.Module):
        def __init__(self):
            rngs = nnx.Rngs(params=0)
            self.l1 = nnx.Linear(4, 8, rngs=rngs)
            self.l2 = nnx.Linear(8, 2, rngs=rngs)

        def training_step(self, batch, batch_idx):
            x, y = batch
            return jnp.mean((self.l2(jax.nn.relu(self.l1(x))) - y) ** 2)

        def configure_optimizers(self):
            return optax.adamw(2e-2)

    m_single = _Reg()
    dax.Trainer(
        max_steps=4, strategy="single", enable_checkpointing=False, logger=False
    ).fit(m_single, batches)

    m_dp = _Reg()
    dp_strategy = dax.DataParallelStrategy()
    # Verify batch sharding places axis 0 across 'data'.
    sharded_b = dp_strategy.shard_batch(batches[0])
    assert sharded_b[0].sharding.spec == P("data", None)

    dax.Trainer(
        max_steps=4, strategy=dp_strategy, enable_checkpointing=False, logger=False
    ).fit(m_dp, batches)

    _, p_s, _ = nnx.split(m_single, nnx.Param, ...)
    _, p_d, _ = nnx.split(m_dp, nnx.Param, ...)
    for a, b in zip(jax.tree.leaves(p_s), jax.tree.leaves(p_d), strict=True):
        np.testing.assert_allclose(a, b, atol=1e-5, rtol=1e-4)

    # 2. ShardedStrategy on 2x2 mesh ('data', 'model') with nnx.with_partitioning.
    mesh = Mesh(
        np.array(jax.devices()).reshape(2, 2),
        ("data", "model"),
        axis_types=(AxisType.Auto, AxisType.Auto),
    )

    class _ShardedMLP(dax.Module):
        def __init__(self):
            rngs = nnx.Rngs(params=0)
            init = nnx.initializers.lecun_normal()
            self.l1 = nnx.Linear(
                4,
                8,
                kernel_init=nnx.with_partitioning(init, P(None, "model")),
                rngs=rngs,
            )
            self.l2 = nnx.Linear(
                8,
                2,
                kernel_init=nnx.with_partitioning(init, P("model", None)),
                rngs=rngs,
            )

        def training_step(self, batch, batch_idx):
            x, y = batch
            return jnp.mean((self.l2(jax.nn.relu(self.l1(x))) - y) ** 2)

        def configure_optimizers(self):
            return optax.adam(1e-2)

    with jax.set_mesh(mesh):
        sm = _ShardedMLP()
    assert sm.l1.kernel.get_value().sharding.spec == P(None, "model")
    assert sm.l2.kernel.get_value().sharding.spec == P("model", None)

    ckpt_dir = Path(os.environ["DAX_TEST_DIR"]) / "sharded_ckpts"
    t_sharded = dax.Trainer(
        max_steps=4,
        strategy=dax.ShardedStrategy(mesh),
        callbacks=[dax.ModelCheckpoint(dirpath=ckpt_dir, every_n_steps=4, async_save=False)],
        logger=False,
    )
    t_sharded.fit(sm, batches)
    assert sm.l1.kernel.get_value().sharding.spec == P(None, "model")

    # 3. Distributed Orbax restore back onto 4-device mesh AND resharded to 1-device mesh!
    with dax.CheckpointManager(ckpt_dir) as mgr:
        full_abs = t_sharded._build_checkpoint_arrays(weights_only=False)
        shd_4d = jax.tree_util.tree_map(
            lambda x: x.sharding if isinstance(x, jax.Array) else None, full_abs
        )
        restored_4d = mgr.restore(4, abstract_arrays=full_abs, sharding_tree=shd_4d)
        k_4d = restored_4d.arrays["params"]["l1"]["kernel"]
        arr_4d = k_4d.get_value() if hasattr(k_4d, "get_value") else k_4d["value"]
        assert arr_4d.sharding.spec == P(None, "model"), f"Got {arr_4d.sharding}"

        single_mesh = Mesh(np.array(jax.devices()[:1]), ("data",), axis_types=(AxisType.Auto,))
        rep_shd = NamedSharding(single_mesh, P())
        shd_1d = jax.tree_util.tree_map(
            lambda x: rep_shd if isinstance(x, jax.Array) else None, full_abs
        )
        restored_1d = mgr.restore(4, abstract_arrays=full_abs, sharding_tree=shd_1d)
        k_1d = restored_1d.arrays["params"]["l1"]["kernel"]
        arr_1d = k_1d.get_value() if hasattr(k_1d, "get_value") else k_1d["value"]
        np.testing.assert_allclose(
            np.asarray(arr_1d),
            np.asarray(sm.l1.kernel.get_value()),
            atol=1e-6,
        )
    print("DISTRIBUTED_OK")
    """
    proc = _run_4dev(script, tmp_path=tmp_path)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "DISTRIBUTED_OK" in proc.stdout
