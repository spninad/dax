"""Executable prototypes verifying installed upstream library APIs and behaviors."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import fiddle as fdl
import hydra
import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp
import pytest
import tensorboardX
import wandb
from flax import nnx
from jax.sharding import AxisType, Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
from omegaconf import OmegaConf


class _CustomVar(nnx.Variable):
    pass


class _ProtoNet(nnx.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int, *, rngs: nnx.Rngs):
        self.linear1 = nnx.Linear(in_dim, hidden, rngs=rngs)
        self.bn = nnx.BatchNorm(hidden, rngs=rngs)
        self.drop = nnx.Dropout(0.5, rngs=rngs)
        self.linear2 = nnx.Linear(hidden, out_dim, rngs=rngs)
        self.counter = _CustomVar(jnp.array(0, dtype=jnp.int32))

    def __call__(self, x: jax.Array, *, train: bool = True) -> jax.Array:
        h = self.linear1(x)
        h = self.bn(h, use_running_average=not train)
        self.sow(nnx.Intermediate, "hidden", h)
        h = jax.nn.relu(h)
        h = self.drop(h, deterministic=not train)
        if train:
            self.counter.set_value(self.counter.get_value() + 1)
        return self.linear2(h)


def test_nnx_split_merge_eval_and_sow() -> None:
    rngs = nnx.Rngs(params=0, dropout=1)
    model = _ProtoNet(4, 8, 2, rngs=rngs)
    graphdef, params, other_state = nnx.split(model, nnx.Param, ...)
    assert len(jax.tree.leaves(params)) > 0

    def train_fn(p: Any, s: Any, x: jax.Array) -> tuple[jax.Array, Any]:
        m = nnx.merge(graphdef, p, s)
        m.train()
        y = m(x, train=True)
        intermediates = nnx.pop(m, nnx.Intermediate)
        assert "hidden" in intermediates
        _, _, s_out = nnx.split(m, nnx.Param, ...)
        return y, s_out

    def eval_fn(p: Any, s: Any, x: jax.Array) -> jax.Array:
        m = nnx.merge(graphdef, p, s)
        m.eval()
        return m(x, train=False)

    x = jnp.ones((3, 4))
    y_train, new_other = jax.jit(train_fn)(params, other_state, x)
    assert y_train.shape == (3, 2)

    # Eval does not mutate training state passed in.
    def _snap(a: Any) -> Any:
        if isinstance(a, jax.Array) and jax.dtypes.issubdtype(a.dtype, jax.dtypes.prng_key):
            return np.asarray(jax.random.key_data(a))
        return np.array(a) if hasattr(a, "shape") else a

    other_before = jax.tree.map(_snap, new_other)
    y_eval_1 = jax.jit(eval_fn)(params, new_other, x)
    y_eval_2 = jax.jit(eval_fn)(params, new_other, x)
    np.testing.assert_allclose(y_eval_1, y_eval_2)
    other_after = jax.tree.map(_snap, new_other)
    for b, a in zip(jax.tree.leaves(other_before), jax.tree.leaves(other_after), strict=True):
        if isinstance(b, np.ndarray) and b.dtype != np.object_:
            np.testing.assert_array_equal(b, a)

    # Partitioning metadata round-trips through get_partition_spec / get_named_sharding.
    class _PartModel(nnx.Module):
        def __init__(self, *, rngs: nnx.Rngs):
            self.w = nnx.Param(
                nnx.with_partitioning(nnx.initializers.lecun_normal(), P(None, "data"))(
                    rngs.params(), (4, 8)
                )
            )

    mesh = Mesh(np.array(jax.devices()[:1]), ("data",), axis_types=(AxisType.Auto,))
    with jax.set_mesh(mesh):
        pm = _PartModel(rngs=nnx.Rngs(0))
        pspecs = nnx.get_partition_spec(nnx.state(pm))
        shardings = nnx.get_named_sharding(nnx.state(pm), mesh)
    assert jax.tree.leaves(pspecs)[0] == P(None, "data")
    assert isinstance(jax.tree.leaves(shardings)[0], NamedSharding)


def test_jax_mesh_auto_sharding() -> None:
    devices = np.array(jax.devices()[:1])
    mesh = Mesh(devices, ("data",), axis_types=(AxisType.Auto,))
    data_shd = NamedSharding(mesh, P("data"))
    rep_shd = NamedSharding(mesh, P())
    x = jax.device_put(jnp.arange(8, dtype=jnp.float32), data_shd)
    w = jax.device_put(jnp.array(2.0, dtype=jnp.float32), rep_shd)

    @jax.jit
    def f(a: jax.Array, s: jax.Array) -> jax.Array:
        return a * s

    out = f(x, w)
    np.testing.assert_allclose(out, np.arange(8, dtype=np.float32) * 2.0)


def test_orbax_async_save_restore_and_prng_roundtrip(tmp_path: Path) -> None:
    key = jax.random.key(42)
    key_data = jax.random.key_data(key)
    key_impl = jax.random.key_impl(key)
    tree = {
        "w": jnp.ones((4, 2), dtype=jnp.float32),
        "rng": key_data,
        "empty": {},
    }
    ckpt_dir = (tmp_path / "orbax_ckpt").resolve()
    checkpointer = ocp.AsyncCheckpointer(ocp.StandardCheckpointHandler())
    checkpointer.save(ckpt_dir, args=ocp.args.StandardSave(tree))
    checkpointer.wait_until_finished()
    checkpointer.close()

    abstract = jax.tree.map(
        lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype),
        tree,
    )
    restore_ckpt = ocp.StandardCheckpointer()
    restored = restore_ckpt.restore(ckpt_dir, target=abstract)
    restore_ckpt.close()

    np.testing.assert_array_equal(restored["w"], tree["w"])
    restored_key = jax.random.wrap_key_data(restored["rng"], impl=key_impl)
    np.testing.assert_array_equal(
        jax.random.uniform(restored_key, (3,)), jax.random.uniform(key, (3,))
    )


def test_optax_helpers() -> None:
    sched = optax.linear_schedule(1e-2, 1e-3, 10)
    tx = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.inject_hyperparams(optax.adamw)(learning_rate=sched),
    )
    params = {"w": jnp.array([1.0, 2.0])}
    state = tx.init(params)
    grads = {"w": jnp.array([10.0, 0.0])}
    updates, state = tx.update(grads, state, params)
    assert float(optax.tree.norm(grads)) == pytest.approx(10.0)
    assert hasattr(state[1], "hyperparams")
    assert float(state[1].hyperparams["learning_rate"]) == pytest.approx(1e-2)
    new_params = optax.apply_updates(params, updates)
    assert new_params["w"].shape == (2,)


def test_histogram_wandb_tensorboard_hydra_fiddle_grain(tmp_path: Path) -> None:
    # Guarded jnp.histogram inside JIT for both normal and constant arrays.
    @jax.jit
    def safe_hist(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        lo = jnp.min(x)
        hi = jnp.max(x)
        same = hi <= lo
        hi_safe = jnp.where(same, lo + 1.0, hi)
        return jnp.histogram(x, bins=8, range=(lo, hi_safe))

    counts, edges = safe_hist(jnp.ones((16,), dtype=jnp.float32))
    assert counts.shape == (8,)
    assert edges.shape == (9,)
    assert int(jnp.sum(counts)) == 16

    # W&B Histogram accepts precomputed np_histogram.
    hist = wandb.Histogram(np_histogram=(np.asarray(counts), np.asarray(edges)))
    assert hist.histogram is not None

    # TensorBoardX SummaryWriter writes events cleanly.
    writer = tensorboardX.SummaryWriter(logdir=str(tmp_path / "tb"))
    writer.add_scalar("loss", 1.0, 0)
    writer.flush()
    writer.close()

    # Hydra instantiate.
    cfg = OmegaConf.create({"_target_": "builtins.dict", "a": 1, "b": 2})
    assert hydra.utils.instantiate(cfg) == {"a": 1, "b": 2}

    # Fiddle Config / build.
    fcfg = fdl.Config(dict, a=3, b=4)
    assert fdl.build(fcfg) == {"a": 3, "b": 4}

    # Grain iterator state round-trip (if installed).
    grain = pytest.importorskip("grain")
    ds = grain.MapDataset.source(list(range(10))).batch(2)
    it = iter(ds)
    first = next(it)
    st = it.get_state()
    second = next(it)
    it.set_state(st)
    second_again = next(it)
    np.testing.assert_array_equal(second, second_again)
    assert len(first) == 2
