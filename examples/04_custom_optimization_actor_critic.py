"""Example 04: Actor-Critic custom optimization with multiple optimizers and target network."""

from __future__ import annotations

from collections.abc import Mapping

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

import dax


class ActorCritic(dax.Module):
    automatic_optimization = False

    def __init__(self, state_dim: int = 4, action_dim: int = 2) -> None:
        rngs = nnx.Rngs(params=0)
        self.actor = nnx.Linear(state_dim, action_dim, rngs=rngs)
        self.critic = nnx.Linear(state_dim + action_dim, 1, rngs=rngs)
        self.target_critic = nnx.clone(self.critic)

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
        s, a, r, s_next = batch["state"], batch["action"], batch["reward"], batch["next_state"]

        def critic_loss(m: ActorCritic) -> jax.Array:
            next_a = jnp.tanh(m.actor(s_next))
            target_q = jax.lax.stop_gradient(
                r + 0.95 * m.target_critic(jnp.concatenate([s_next, next_a], axis=-1))
            )
            q = m.critic(jnp.concatenate([s, a], axis=-1))
            return jnp.mean((q - target_q) ** 2)

        c_loss = optimizers["critic"].step(critic_loss)

        def actor_loss(m: ActorCritic) -> jax.Array:
            pred_a = jnp.tanh(m.actor(s))
            return -jnp.mean(m.critic(jnp.concatenate([s, pred_a], axis=-1)))

        a_loss = optimizers["actor"].step(actor_loss, apply_update=(step_ctx.global_step % 2) == 0)
        dax.polyak_update(self.target_critic, self.critic, tau=0.05)
        return {"loss": c_loss, "actor_loss": a_loss}


def main() -> None:
    rng = np.random.default_rng(0)
    batches = [
        {
            "state": rng.normal(size=(32, 4)).astype(np.float32),
            "action": rng.normal(size=(32, 2)).astype(np.float32),
            "reward": rng.normal(size=(32, 1)).astype(np.float32),
            "next_state": rng.normal(size=(32, 4)).astype(np.float32),
        }
        for _ in range(20)
    ]
    trainer = dax.Trainer(max_steps=20, enable_checkpointing=False, logger=False)
    metrics = trainer.fit(ActorCritic(), batches)
    print(f"Actor-Critic finished | critic_loss={metrics['train/loss']:.4f}")


if __name__ == "__main__":
    main()
