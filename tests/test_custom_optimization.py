"""Section 12 architectural stress tests: custom optimization & diverse research workloads."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

import dax


def test_stress_flow_matching_generative_model() -> None:
    """1. Flow-matching model with stochastic objective and iterative ODE sampling."""

    class _FlowNet(dax.Module):
        def __init__(self) -> None:
            rngs = nnx.Rngs(params=0)
            self.l1 = nnx.Linear(3, 32, rngs=rngs)
            self.l2 = nnx.Linear(32, 2, rngs=rngs)

        def velocity(self, x: jax.Array, t: jax.Array) -> jax.Array:
            inp = jnp.concatenate([x, t], axis=-1)
            return self.l2(jax.nn.silu(self.l1(inp)))

        def training_step(self, x1: jax.Array, batch_idx: int) -> jax.Array:
            del batch_idx
            k_t, k_x0 = jax.random.split(self.next_rng("train"))
            t = jax.random.uniform(k_t, (x1.shape[0], 1))
            x0 = jax.random.normal(k_x0, x1.shape)
            xt = (1.0 - t) * x0 + t * x1
            target_v = x1 - x0
            pred_v = self.velocity(xt, t)
            return jnp.mean((pred_v - target_v) ** 2)

        def validation_step(self, x1: jax.Array, batch_idx: int) -> dict[str, jax.Array]:
            del batch_idx
            x = jax.random.normal(self.next_rng("val"), x1.shape)
            n_steps = 8
            dt = 1.0 / n_steps
            for i in range(n_steps):
                t = jnp.full((x.shape[0], 1), i * dt)
                x = x + dt * self.velocity(x, t)
            dist = jnp.mean(jnp.linalg.norm(jnp.mean(x, axis=0) - jnp.mean(x1, axis=0)))
            return {"loss": dist}

        def configure_optimizers(self) -> optax.GradientTransformation:
            return optax.adam(2e-2)

    rng = np.random.default_rng(0)
    target_mean = np.array([2.0, -2.0], dtype=np.float32)
    batches = [(target_mean + 0.2 * rng.normal(size=(32, 2))).astype(np.float32) for _ in range(20)]

    mod = _FlowNet()
    trainer = dax.Trainer(max_epochs=3, enable_checkpointing=False, logger=False, seed=42)
    before = trainer.validate(mod, batches[:2])["val/loss"]
    trainer.fit(mod, batches, batches[:2])
    after = trainer.validate(mod, batches[:2])["val/loss"]
    assert after < before


def test_stress_recurrent_world_model_rollout() -> None:
    """2. Recurrent latent world model with jax.lax.scan rollout training & eval."""

    class _WorldModel(dax.Module):
        def __init__(self) -> None:
            rngs = nnx.Rngs(params=0)
            self.step_net = nnx.Linear(4, 2, rngs=rngs)

        def _rollout(self, z0: jax.Array, actions: jax.Array) -> jax.Array:
            def _body(z: jax.Array, a: jax.Array) -> tuple[jax.Array, jax.Array]:
                nz = z + self.step_net(jnp.concatenate([z, a], axis=-1))
                return nz, nz

            _, traj = jax.lax.scan(_body, z0, jnp.swapaxes(actions, 0, 1))
            return jnp.swapaxes(traj, 0, 1)

        def training_step(self, batch: tuple[jax.Array, jax.Array], batch_idx: int) -> jax.Array:
            del batch_idx
            obs, actions = batch
            pred_next = self._rollout(obs[:, 0], actions)
            return jnp.mean((pred_next - obs[:, 1:]) ** 2)

        def validation_step(
            self, batch: tuple[jax.Array, jax.Array], batch_idx: int
        ) -> dict[str, jax.Array]:
            del batch_idx
            obs, actions = batch
            pred = self._rollout(obs[:, 0], actions)
            return {"rollout_mse": jnp.mean((pred - obs[:, 1:]) ** 2)}

        def configure_optimizers(self) -> optax.GradientTransformation:
            return optax.adam(5e-2)

    rng = np.random.default_rng(1)
    batches = []
    for _ in range(12):
        z0 = rng.normal(size=(16, 2)).astype(np.float32)
        actions = rng.normal(size=(16, 5, 2)).astype(np.float32)
        obs = [z0]
        z = z0
        for t in range(5):
            z = z + 0.5 * actions[:, t]
            obs.append(z)
        batches.append((np.stack(obs, axis=1), actions))

    mod = _WorldModel()
    trainer = dax.Trainer(max_epochs=20, enable_checkpointing=False, logger=False)
    trainer.fit(mod, batches, batches[:2])
    val = trainer.validate(mod, batches[:2])
    assert val["val/rollout_mse"] < 0.05


def test_stress_actor_critic_multiple_optimizers_and_target_net() -> None:
    """3. Actor-Critic with separate networks, 2 optimizers, delayed actor & Polyak target."""

    class _ActorCritic(dax.Module):
        automatic_optimization = False

        def __init__(self) -> None:
            rngs = nnx.Rngs(params=0)
            self.actor = nnx.Linear(3, 2, rngs=rngs)
            self.critic = nnx.Linear(5, 1, rngs=rngs)
            self.target_critic = nnx.clone(self.critic)
            self.updates_seen = dax.State(jnp.int32(0))

        def configure_optimizers(self) -> dict[str, dax.OptimizerConfig]:
            return {
                "actor": dax.OptimizerConfig(tx=optax.adam(1e-2), target="actor"),
                "critic": dax.OptimizerConfig(tx=optax.adam(2e-2), target="critic"),
            }

        def optimization_step(
            self,
            batch: dict[str, jax.Array],
            batch_idx: int,
            optimizers: Mapping[str, dax.OptimizerHandle],
            step_ctx: dax.StepContext,
        ) -> dict[str, jax.Array]:
            del batch_idx
            s = batch["state"]
            a = batch["action"]
            r = batch["reward"]
            s_next = batch["next_state"]

            # Multiple critic updates per batch.
            c_loss = jnp.float32(0.0)
            for _ in range(2):

                def _critic_loss(m: _ActorCritic) -> jax.Array:
                    next_a = jnp.tanh(m.actor(s_next))
                    target_q = jax.lax.stop_gradient(
                        r + 0.9 * m.target_critic(jnp.concatenate([s_next, next_a], axis=-1))
                    )
                    q = m.critic(jnp.concatenate([s, a], axis=-1))
                    return jnp.mean((q - target_q) ** 2)

                c_loss = optimizers["critic"].step(_critic_loss)

            # Delayed/alternating actor update via traced boolean.
            do_actor = (step_ctx.global_step % 2) == 0

            def _actor_loss(m: _ActorCritic) -> jax.Array:
                pred_a = jnp.tanh(m.actor(s))
                q = m.critic(jnp.concatenate([s, pred_a], axis=-1))
                return -jnp.mean(q)

            a_loss = optimizers["actor"].step(_actor_loss, apply_update=do_actor)
            dax.polyak_update(self.target_critic, self.critic, tau=0.05)
            self.updates_seen.set_value(self.updates_seen.get_value() + jnp.int32(1))
            return {"loss": c_loss, "actor_loss": a_loss}

    rng = np.random.default_rng(2)
    batches = [
        {
            "state": rng.normal(size=(16, 3)).astype(np.float32),
            "action": rng.normal(size=(16, 2)).astype(np.float32),
            "reward": rng.normal(size=(16, 1)).astype(np.float32),
            "next_state": rng.normal(size=(16, 3)).astype(np.float32),
        }
        for _ in range(6)
    ]

    mod = _ActorCritic()
    critic_init = np.array(mod.critic.kernel.get_value())
    target_init = np.array(mod.target_critic.kernel.get_value())
    actor_init = np.array(mod.actor.kernel.get_value())

    trainer = dax.Trainer(max_steps=6, enable_checkpointing=False, logger=False)
    trainer.fit(mod, batches)

    assert int(mod.updates_seen.get_value()) == 6
    assert not np.allclose(critic_init, np.array(mod.critic.kernel.get_value()))
    assert not np.allclose(target_init, np.array(mod.target_critic.kernel.get_value()))
    assert not np.allclose(actor_init, np.array(mod.actor.kernel.get_value()))


def test_stress_auxiliary_loss_and_custom_grad_transform(regression_data: Any) -> None:
    """4. Auxiliary losses + custom gradient transformation masking bias gradients."""
    train_batches, _ = regression_data

    class _MaskedGradMod(dax.Module):
        def __init__(self) -> None:
            self.lin = nnx.Linear(4, 2, rngs=nnx.Rngs(params=0))

        def training_step(
            self, batch: tuple[jax.Array, jax.Array], batch_idx: int
        ) -> dict[str, jax.Array]:
            del batch_idx
            x, y = batch
            pred = self.lin(x)
            mse = jnp.mean((pred - y) ** 2)
            l2 = 0.01 * jnp.sum(self.lin.kernel.get_value() ** 2)
            self.log("aux/l2", l2)
            return {"loss": mse + l2, "mse": mse}

        def transform_gradients(self, grads: Any, step_idx: jax.Array | int) -> Any:
            del step_idx
            # Zero out bias gradient explicitly.
            return jax.tree_util.tree_map_with_path(
                lambda path, g: (
                    jnp.zeros_like(g) if any(getattr(k, "key", "") == "bias" for k in path) else g
                ),
                grads,
            )

        def configure_optimizers(self) -> optax.GradientTransformation:
            return optax.sgd(1e-2)

    mod = _MaskedGradMod()
    b0 = np.array(mod.lin.bias.get_value())
    w0 = np.array(mod.lin.kernel.get_value())
    dax.Trainer(max_steps=4, enable_checkpointing=False, logger=False).fit(mod, train_batches)
    np.testing.assert_array_equal(np.array(mod.lin.bias.get_value()), b0)
    assert not np.allclose(np.array(mod.lin.kernel.get_value()), w0)


def test_stress_scientific_ml_pinn_nonstandard_batch() -> None:
    """5. 1D Poisson PINN (-u'' = pi^2 sin(pi x), u(0)=u(1)=0) with nested dict batch."""

    class _PINN(dax.Module):
        def __init__(self) -> None:
            rngs = nnx.Rngs(params=0)
            self.l1 = nnx.Linear(1, 24, rngs=rngs)
            self.l2 = nnx.Linear(24, 24, rngs=rngs)
            self.l3 = nnx.Linear(24, 1, rngs=rngs)

        def u_scalar(self, x: jax.Array) -> jax.Array:
            h = jnp.tanh(self.l1(jnp.expand_dims(x, 0)))
            h = jnp.tanh(self.l2(h))
            return jnp.squeeze(self.l3(h))

        def training_step(
            self, batch: dict[str, dict[str, jax.Array]], batch_idx: int
        ) -> dict[str, jax.Array]:
            del batch_idx
            x_int = batch["interior"]["x"]
            x_bc = batch["boundary"]["x"]
            u_bc = batch["boundary"]["u"]

            u_xx = jax.vmap(jax.grad(jax.grad(self.u_scalar)))(x_int)
            rhs = (jnp.pi**2) * jnp.sin(jnp.pi * x_int)
            pde_res = jnp.mean(((-u_xx) - rhs) ** 2)
            pred_bc = jax.vmap(self.u_scalar)(x_bc)
            bc_loss = jnp.mean((pred_bc - u_bc) ** 2)
            return {"loss": pde_res + 10.0 * bc_loss, "pde_res": pde_res, "bc_loss": bc_loss}

        def validation_step(
            self, batch: dict[str, jax.Array], batch_idx: int
        ) -> dict[str, jax.Array]:
            del batch_idx
            pred = jax.vmap(self.u_scalar)(batch["x"])
            return {"l2_err": jnp.mean((pred - batch["exact"]) ** 2)}

        def configure_optimizers(self) -> optax.GradientTransformation:
            return optax.adam(2e-2)

    xs = np.linspace(0.0, 1.0, 64, dtype=np.float32)
    train_batches = [
        {
            "interior": {"x": xs[1:-1]},
            "boundary": {
                "x": np.array([0.0, 1.0], dtype=np.float32),
                "u": np.array([0.0, 0.0], dtype=np.float32),
            },
        }
    ] * 80
    val_batches = [{"x": xs, "exact": np.sin(np.pi * xs).astype(np.float32)}]

    mod = _PINN()
    trainer = dax.Trainer(max_epochs=1, enable_checkpointing=False, logger=False)
    before = trainer.validate(mod, val_batches)["val/l2_err"]
    trainer.fit(mod, train_batches, val_batches)
    after = trainer.validate(mod, val_batches)["val/l2_err"]
    assert after < before * 0.1
