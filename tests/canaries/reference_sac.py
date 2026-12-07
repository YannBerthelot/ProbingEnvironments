"""A small SAC written from the paper, as the canaries' test fixture.

Source: Haarnoja et al. 2018b, "Soft Actor-Critic Algorithms and
Applications", Algorithm 1 and eq. 5, 6, 7, 18, with a reward scale s on the
target (y = s r + ...), each row's own bootstrap discount for n-step rows, and
plain gradient steps. ``fault`` plants one bug, named in ``FAULTS``.
"""

import jax
import jax.numpy as jnp
import numpy as np

try:  # jax >= 0.8 has it at the top level
    from jax import enable_x64
except ImportError:  # the declared floor, jax 0.7
    from jax.experimental import enable_x64

from probing_environments.canaries import Gradient, Run, Step, Variants

OBS, DIMS, HIDDEN, CRITICS, ROWS = 3, 2, 16, 2, 256
GAMMA, SCALE, TAU, LR = 0.9, 2.0, 0.05, 1e-2

# Each planted bug, and the mechanism of the specification it breaks.
FAULTS = {
    "bootstraps_through_termination": "the target masks V(s') on terminated rows",
    "truncation_ends_the_return": "a truncated row still bootstraps",
    "discounts_twice": "V(s') is discounted by gamma, once",
    "reward_unscaled": "the target reads s r",
    "ignores_row_discount": "an n-step row discounts by its own gamma^n",
    "no_entropy_in_target": "the target subtracts alpha log pi",
    "entropy_added_to_target": "the target subtracts alpha log pi",
    "log_prob_without_tanh": "log pi carries the tanh correction",
    "log_prob_not_summed": "log pi sums over the action dimensions",
    "max_of_critics": "the target takes the minimum of the critics",
    "mean_of_critics": "the target takes the minimum of the critics",
    "actor_reads_old_critics": "the actor loss reads the stepped critics",
    "actor_never_steps": "the actor steps on every update",
    "temperature_sign": "alpha rises when the entropy is below its target",
    "fixed_alpha_still_steps": "a fixed temperature never moves",
    "targets_copied": "the targets follow Polyak averaging at rate tau",
    "rows_broadcast": "each row's target reads its own row only",
    "critic_reads_raw_obs": "every network reads normalised observations",
}


def _flat(tree) -> np.ndarray:
    return np.concatenate([np.ravel(np.asarray(x)) for x in jax.tree.leaves(tree)])


def _init(key):
    k = jax.random.split(key, 5)

    def normal(key, *shape):
        return jax.random.normal(key, shape) / jnp.sqrt(shape[-2])

    critic = {
        "w1": normal(k[0], CRITICS, OBS + DIMS, HIDDEN),
        "b1": jnp.zeros((CRITICS, HIDDEN)),
        "w2": normal(k[1], CRITICS, HIDDEN, 1)[..., 0],
        "b2": jnp.zeros(CRITICS),
    }
    actor = {
        "w1": normal(k[2], OBS, HIDDEN),
        "b1": jnp.zeros(HIDDEN),
        "w_mean": normal(k[3], HIDDEN, DIMS),
        "b_mean": jnp.zeros(DIMS),
        "w_std": normal(k[4], HIDDEN, DIMS),
        "b_std": jnp.zeros(DIMS),
    }
    return {
        "critic": critic,
        "target": critic,
        "actor": actor,
        "log_alpha": jnp.zeros(()),
        "norm": (jnp.zeros(()), jnp.ones(())),
    }


class ReferenceSAC:
    """The ``UpdateAdaptor`` of the reference agent."""

    gamma, reward_scale, tau = GAMMA, SCALE, TAU
    dims, rows, target_entropy = DIMS, ROWS, -float(DIMS)
    min_log_std = -np.inf
    variants = Variants(
        critic_step_scale=lambda f: {"critic_lr_scale": f},
        fixed_alpha={"fixed_alpha": True},
        n_step=lambda n: {"n_step": n},
        normalise={"normalise": True},
    )

    def __init__(self, fault=None):
        assert fault is None or fault in FAULTS, fault
        self.fault = fault

    # -- the networks -------------------------------------------------------
    def _normalised(self, state, obs, config):
        mean, scale = state["norm"]
        return (obs - mean) / scale if config.get("normalise") else obs

    def _q(self, params, state, obs, action, config):
        raw = self.fault == "critic_reads_raw_obs"
        x = obs if raw else self._normalised(state, obs, config)
        x = jnp.concatenate([x, action], axis=-1)
        hidden = jax.nn.relu(
            jnp.einsum("bi,nih->nbh", x, params["w1"]) + params["b1"][:, None]
        )
        return jnp.einsum("nbh,nh->nb", hidden, params["w2"]) + params["b2"][:, None]

    def _pi(self, actor, state, obs, key, config):
        hidden = jax.nn.relu(
            self._normalised(state, obs, config) @ actor["w1"] + actor["b1"]
        )
        mean = hidden @ actor["w_mean"] + actor["b_mean"]
        log_std = hidden @ actor["w_std"] + actor["b_std"]
        noise = jax.random.normal(key, mean.shape)
        u = mean + jnp.exp(log_std) * noise
        log_prob = -0.5 * noise**2 - log_std - 0.5 * jnp.log(2 * jnp.pi)
        if self.fault != "log_prob_without_tanh":
            # log(1 - tanh(u)^2), in its stable form
            log_prob -= 2 * (jnp.log(2.0) - u - jax.nn.softplus(-2 * u))
        if self.fault == "log_prob_not_summed":
            return jnp.tanh(u), log_prob.mean(-1)
        return jnp.tanh(u), log_prob.sum(-1)

    # -- one update: Algorithm 1 --------------------------------------------
    def _target(self, state, batch, key, config):
        fault = self.fault
        alpha = jnp.exp(state["log_alpha"])
        action, log_prob = self._pi(
            state["actor"], state, batch["next_obs"], key, config
        )
        q = self._q(state["target"], state, batch["next_obs"], action, config)
        pool = {"max_of_critics": jnp.max, "mean_of_critics": jnp.mean}.get(
            fault, jnp.min
        )
        soft = -alpha * log_prob
        if fault == "no_entropy_in_target":
            soft = 0.0
        if fault == "entropy_added_to_target":
            soft = -soft
        value = pool(q, axis=0) + soft
        discount = batch["discount"]
        if fault == "ignores_row_discount":
            discount = GAMMA
        if fault == "discounts_twice":
            discount = discount * GAMMA
        ended = batch["terminated"]
        if fault == "bootstraps_through_termination":
            ended = 0.0
        if fault == "truncation_ends_the_return":
            ended = jnp.maximum(ended, batch["truncated"])
        boot = (1 - ended) * value
        if fault == "rows_broadcast":  # a (B, 1) mask against a (B,) value
            boot = ((1 - ended)[:, None] * value[None, :]).mean(1)
        reward = batch["reward"] * (1.0 if fault == "reward_unscaled" else SCALE)
        return jax.lax.stop_gradient(reward + discount * boot)

    def _update(self, state, batch, key, config):
        k_target, k_actor = jax.random.split(key)
        target = self._target(state, batch, k_target, config)

        def critic_loss(critic):
            q = self._q(critic, state, batch["obs"], batch["action"], config)
            return 0.5 * jnp.mean((q - target[None]) ** 2, axis=1).sum()

        g_critic = jax.grad(critic_loss)(state["critic"])
        lr = LR * config.get("critic_lr_scale", 1.0)
        critic = jax.tree.map(lambda p, g: p - lr * g, state["critic"], g_critic)
        alpha = jnp.exp(state["log_alpha"])
        read = state["critic"] if self.fault == "actor_reads_old_critics" else critic

        def actor_loss(actor):
            action, log_prob = self._pi(actor, state, batch["obs"], k_actor, config)
            q = self._q(read, state, batch["obs"], action, config).min(0)
            return jnp.mean(alpha * log_prob - q), log_prob

        g_actor, log_prob = jax.grad(actor_loss, has_aux=True)(state["actor"])
        actor = state["actor"]
        if self.fault != "actor_never_steps":
            actor = jax.tree.map(lambda p, g: p - LR * g, actor, g_actor)

        def alpha_loss(log_alpha):  # eq. 18
            sign = -1.0 if self.fault == "temperature_sign" else 1.0
            return -sign * jnp.exp(log_alpha) * jnp.mean(log_prob + self.target_entropy)

        g_alpha = jax.grad(alpha_loss)(state["log_alpha"])
        steps = self.fault == "fixed_alpha_still_steps" or not config.get("fixed_alpha")
        log_alpha = state["log_alpha"] - (LR * g_alpha if steps else 0.0)
        tau = 1.0 if self.fault == "targets_copied" else TAU
        new_target = jax.tree.map(
            lambda t, c: (1 - tau) * t + tau * c, state["target"], critic
        )
        grads = [
            Gradient("critic", _flat(g_critic), np.asarray(g_critic["b2"])),
            Gradient("actor", _flat(g_actor)),
            Gradient("temperature", _flat(g_alpha)),
        ]
        new = {
            **state,
            "critic": critic,
            "target": new_target,
            "actor": actor,
            "log_alpha": log_alpha,
        }
        return new, grads

    # -- the adaptor ---------------------------------------------------------
    def _edited(self, state, edits):
        critic, target, actor = state["critic"], state["target"], state["actor"]
        if edits.quiet:
            critic = {**critic, "w2": 0 * critic["w2"], "b2": 0 * critic["b2"]}
            target = {**target, "w2": 0 * target["w2"], "b2": 0 * target["b2"]}
        if edits.shift is not None:
            members = (
                slice(None)
                if edits.shift_members is None
                else jnp.asarray(edits.shift_members)
            )
            target = {**target, "b2": target["b2"].at[members].add(edits.shift)}
        if edits.policy is not None:
            mean, log_std = edits.policy
            actor = {
                **actor,
                "w_mean": 0 * actor["w_mean"],
                "w_std": 0 * actor["w_std"],
                "b_mean": jnp.full(DIMS, mean),
                "b_std": jnp.full(DIMS, log_std),
            }
        state = {**state, "critic": critic, "target": target, "actor": actor}
        if edits.alpha is not None:
            state["log_alpha"] = jnp.log(jnp.asarray(edits.alpha))
        if edits.obs_norm is not None:
            state["norm"] = tuple(jnp.asarray(v) for v in edits.obs_norm)
        return state

    def _batch(self, b):
        rng = np.random.default_rng(1)
        obs, next_obs = rng.normal(size=(2, ROWS, OBS))
        action = rng.uniform(-1, 1, (ROWS, DIMS))
        reward = 0.2 * rng.normal(size=ROWS)
        bump = b.next_obs * rng.normal(size=(ROWS, OBS))
        if b.next_obs_rows is not None:
            keep = np.zeros((ROWS, 1))
            keep[list(b.next_obs_rows)] = 1.0
            bump = bump * keep
        return {
            "obs": jnp.asarray(obs + b.obs_shift),
            "action": jnp.asarray(action),
            "reward": jnp.asarray(reward + b.reward),
            "terminated": jnp.asarray(np.broadcast_to(b.terminated, ROWS), float),
            "truncated": jnp.full(ROWS, b.truncated),
            "next_obs": jnp.asarray(next_obs + bump + b.obs_shift),
            "discount": jnp.full(ROWS, GAMMA if b.discount is None else b.discount),
        }

    def _groups(self, state):
        return {
            "critic": _flat(state["critic"]),
            "target": _flat(state["target"]),
            "actor": _flat(state["actor"]),
            "temperature": _flat(state["log_alpha"]),
        }

    def run(self, run: Run):
        with enable_x64():  # the checks read gradient ratios; scoped to this call
            state = self._edited(_init(jax.random.PRNGKey(0)), run.edits)
            batch, key, steps = self._batch(run.batch), jax.random.PRNGKey(2), []
            for _ in range(run.updates):
                key, k = jax.random.split(key)
                before = self._groups(state)
                state, grads = self._update(state, batch, k, dict(run.config))
                steps.append(Step(grads, before, self._groups(state)))
            return steps
