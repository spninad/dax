"""Tests for dax.rng (RngManager, isolation, NNX bridge, PRNG encoding)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from dax.rng import RngManager, decode_prng_keys, encode_prng_keys


def test_rng_determinism_and_folding() -> None:
    r1 = RngManager(123)
    r2 = RngManager(123)
    assert np.array_equal(
        jax.random.normal(r1.next_key("train"), (5,)), jax.random.normal(r2.next_key("train"), (5,))
    )
    assert r1.count("train") == 1

    # Folding by step and device yields distinct reproducible keys.
    k_a = r1.key("train", step=3, device_id=0)
    k_b = r1.key("train", step=3, device_id=1)
    k_c = r2.key("train", step=3, device_id=0)
    assert np.array_equal(jax.random.key_data(k_a), jax.random.key_data(k_c))
    assert not np.array_equal(jax.random.key_data(k_a), jax.random.key_data(k_b))


def test_rng_stage_isolation_and_nnx_bridge() -> None:
    mgr = RngManager(7)
    before = mgr.count("train")
    eval_mgr = mgr.fork_for_stage("val", step=10)
    _ = eval_mgr.next_key("val")
    _ = eval_mgr.next_key("dropout")
    _ = eval_mgr.to_nnx_rngs()
    assert mgr.count("train") == before
    assert mgr.count("val") == 0

    nnx_rngs = mgr.to_nnx_rngs(streams=("params", "dropout"))
    k1 = nnx_rngs.params()
    assert k1.shape == ()


def test_rng_state_dict_and_pytree_encoding() -> None:
    mgr = RngManager(99)
    _ = mgr.next_key("train")
    _ = mgr.next_key("train")
    snap = mgr.state_dict()
    expected = jax.random.uniform(mgr.next_key("train"), (4,))

    restored = RngManager(0)
    restored.load_state_dict(snap)
    actual = jax.random.uniform(restored.next_key("train"), (4,))
    np.testing.assert_array_equal(actual, expected)

    tree = {"k": jax.random.key(5), "w": jnp.arange(3, dtype=jnp.float32)}
    enc, specs = encode_prng_keys(tree)
    assert enc["k"].dtype == jnp.uint32
    dec = decode_prng_keys(enc, specs)
    np.testing.assert_array_equal(
        jax.random.normal(dec["k"], (3,)), jax.random.normal(tree["k"], (3,))
    )
    np.testing.assert_array_equal(dec["w"], tree["w"])
