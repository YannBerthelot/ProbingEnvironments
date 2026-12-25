"""A small soft actor-critic written from the papers, as the canaries' fixture.

One class runs four configurations (``ALGORITHMS``), each from its source:

- SAC: Haarnoja et al. 2018b, Algorithm 1 and eq. 5, 6, 7, 18: two critics,
  the target's minimum, target networks by Polyak averaging, the actor
  reading the stepped critics.
- REDQ: Chen et al. 2021, ten critics, the target's minimum over a random
  subset of two; the authors' redq_sac.py reads the critics before their step
  in the actor loss and a fixed alpha (0.2) in the first update's target.
- TQC: Kuznetsov et al. 2020, eq. 10-11: five critics of 25 quantiles, the
  pooled target atoms sorted and the top two per critic dropped, a
  quantile-Huber loss (kappa 1); the authors' code reads the critics before
  their step in the actor loss.
- CrossQ: Bhatt et al. 2024, no target network: the target reads the live
  critics under a stop-gradient; the actor and alpha step every third update
  (the authors' sbx sac.py:201). Its batch renormalisation is left out: the
  checks that it would tie rows together skip themselves for CrossQ.

Every configuration takes a reward scale s on the target (y = s r + ...),
each row's own bootstrap discount for n-step rows, and plain gradient steps.
``fault`` plants one bug, named in ``FAULTS`` (on SAC) or in
``ALGORITHM_FAULTS``.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

try:  # jax >= 0.8 has it at the top level
    from jax import enable_x64
except ImportError:  # the declared floor, jax 0.7
    from jax.experimental import enable_x64

from probing_environments.canaries import Gradient, Run, Step, Variants

OBS, DIMS, HIDDEN, ROWS = 3, 2, 16, 256
GAMMA, SCALE, TAU, LR, INITIAL_ALPHA = 0.9, 2.0, 0.05, 1e-2, 0.2


@dataclasses.dataclass(frozen=True)
class Algorithm:  # pylint: disable=too-many-instance-attributes
    critics: int = 2
    atoms: int = 1  # quantiles per critic (TQC)
    dropped: int = 0  # top atoms dropped per critic (TQC)
    subset: int = 0  # critics in the target's minimum (REDQ); 0 means all
    next_value: str = "target"  # "online": the live critics (CrossQ)
    actor_reads: str = "stepped"  # or "current": the critics before their step
    actor_combine: str = "min"  # how the actor loss combines the critics
    delay: int = 1  # the actor and alpha step on updates k with k % delay == 0
    alpha_from: int = 1  # the first update whose target reads the learned alpha


ALGORITHMS = {
    "SAC": Algorithm(),
    "REDQ": Algorithm(
        critics=10, subset=2, actor_reads="current", actor_combine="mean", alpha_from=2
    ),
    "TQC": Algorithm(
        critics=5, atoms=25, dropped=2, actor_reads="current", actor_combine="mean"
    ),
    "CrossQ": Algorithm(next_value="online", delay=3),
}

# Each planted bug on SAC, and the mechanism of the specification it breaks.
FAULTS = {
    "bootstraps_through_termination": "the target masks V(s') on terminated rows",
    "truncation_ends_the_return": "a truncated row still bootstraps",
    "discounts_twice": "V(s') is discounted by gamma, once",
    "reward_unscaled": "the target reads s r",
    "ignores_row_discount": "an n-step row discounts by its own gamma^n",
    "no_entropy_in_target": "the target subtracts alpha log pi",
    "entropy_added_to_target": "the target subtracts alpha log pi",
    "entropy_on_terminated_rows": "a terminated row drops the whole bootstrap",
    "log_prob_without_tanh": "log pi carries the tanh correction",
    "log_prob_not_summed": "log pi sums over the action dimensions",
    "max_of_critics": "the target takes the minimum of the critics",
    "mean_of_critics": "the target takes the minimum of the critics",
    "per_critic_targets": "every critic regresses to one combined target",
    "target_reads_obs": "the target reads s', not s",
    "actor_reads_old_critics": "the actor loss reads the stepped critics",
    "actor_never_steps": "the actor steps on every update",
    "critic_never_steps": "the critics step on every update",
    "temperature_never_steps": "alpha steps on every update",
    "nan_gradient": "every gradient is finite",
    "temperature_sign": "alpha rises when the entropy is below its target",
    "fixed_alpha_still_steps": "a fixed temperature never moves",
    "targets_copied": "the targets follow Polyak averaging at rate tau",
    "rows_broadcast": "each row's target reads its own row only",
    "critic_reads_raw_obs": "every network reads normalised observations",
    "actor_reads_raw_obs": "every network reads normalised observations",
}
# Bugs only another configuration can show.
ALGORITHM_FAULTS = {
    "TQC": {"no_atoms_dropped": "the top atoms of the pool are dropped"},
    "REDQ": {"actor_reads_stepped_critics": "the actor reads the critics before"},
    "CrossQ": {"actor_steps_every_update": "the actor steps every third update"},
}


def _flat(tree) -> np.ndarray:
    return np.concatenate([np.ravel(np.asarray(x)) for x in jax.tree.leaves(tree)])


class ReferenceSAC:
    """The ``UpdateAdaptor`` of the reference agent. ``gamma_variant=False``
    leaves out ``Variants.gamma``, so the checks read at ``gamma``;
    ``x64=False`` runs in float32."""

    reward_scale, tau = SCALE, TAU
    dims, rows, target_entropy = DIMS, ROWS, -float(DIMS)
    min_log_std = -np.inf

    def __init__(
        self,
        fault=None,
        algorithm="SAC",
        gamma=GAMMA,
        gamma_variant=True,
        x64=True,
    ):
        known = {**FAULTS, **ALGORITHM_FAULTS.get(algorithm, {})}
        assert fault is None or fault in known, fault
        self.fault, self.algo, self.gamma, self.x64 = (
            fault,
            ALGORITHMS[algorithm],
            gamma,
            x64,
        )
        self.variants = Variants(
            all_critics={"all_critics": True},
            critic_step_scale=lambda f: {"critic_lr_scale": f},
            fixed_alpha={"fixed_alpha": True},
            n_step=lambda n: {"n_step": n},
            normalise={"normalise": True},
            gamma=(lambda g: {"gamma": g}) if gamma_variant else None,
        )

    # -- the networks -------------------------------------------------------
    def _init(self, key):
        n, a = self.algo.critics, self.algo.atoms
        k = jax.random.split(key, 5)

        def normal(key, *shape):
            return jax.random.normal(key, shape) / jnp.sqrt(shape[-2])

        critic = {
            "w1": normal(k[0], n, OBS + DIMS, HIDDEN),
            "b1": jnp.zeros((n, HIDDEN)),
            "w2": normal(k[1], n, HIDDEN, a),
            "b2": jnp.zeros((n, a)),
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

    def _normalised(self, state, obs, config):
        mean, scale = state["norm"]
        return (obs - mean) / scale if config.get("normalise") else obs

    def _q(self, params, state, obs, action, config):
        """Q atoms, (critics, rows, atoms)."""
        raw = self.fault == "critic_reads_raw_obs"
        x = obs if raw else self._normalised(state, obs, config)
        x = jnp.concatenate([x, action], axis=-1)
        hidden = jax.nn.relu(
            jnp.einsum("bi,nih->nbh", x, params["w1"]) + params["b1"][:, None]
        )
        return jnp.einsum("nbh,nha->nba", hidden, params["w2"]) + params["b2"][:, None]

    def _pi(self, actor, state, obs, key, config):
        raw = self.fault == "actor_reads_raw_obs"
        x = obs if raw else self._normalised(state, obs, config)
        hidden = jax.nn.relu(x @ actor["w1"] + actor["b1"])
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

    # -- one update ----------------------------------------------------------
    def _alpha(self, state, update, config):
        if update < self.algo.alpha_from:
            return jnp.asarray(INITIAL_ALPHA)
        return jnp.exp(state["log_alpha"])

    # One branch per planted fault: a fixture, kept flat to read against FAULTS.
    def _target(  # pylint: disable=too-many-branches
        self, state, batch, key, config, update
    ):
        fault, algo = self.fault, self.algo
        k_pi, k_subset = jax.random.split(key)
        if algo.next_value == "target":
            params = state["target"]
        else:
            params = jax.lax.stop_gradient(state["critic"])
        reads = batch["obs"] if fault == "target_reads_obs" else batch["next_obs"]
        action, log_prob = self._pi(state["actor"], state, reads, k_pi, config)
        q = self._q(params, state, reads, action, config)  # (N, B, A)
        soft = -self._alpha(state, update, config) * log_prob  # (B,)
        if fault == "no_entropy_in_target":
            soft = 0.0 * soft
        if fault == "entropy_added_to_target":
            soft = -soft
        if algo.atoms > 1:  # TQC: pool, sort, drop the top atoms
            pool = jnp.sort(jnp.transpose(q, (1, 0, 2)).reshape(q.shape[1], -1), axis=1)
            dropped = 0 if fault == "no_atoms_dropped" else algo.dropped
            value = pool[:, : algo.critics * (algo.atoms - dropped)]  # (B, K)
            soft = soft[:, None]
        else:
            q = q[..., 0]  # (N, B)
            if algo.subset and not config.get("all_critics"):
                q = q[jax.random.choice(k_subset, algo.critics, (algo.subset,), False)]
            if fault == "per_critic_targets":
                value = q  # (N, B): each critic its own target
            else:
                combine = {"max_of_critics": jnp.max, "mean_of_critics": jnp.mean}
                value = combine.get(fault, jnp.min)(q, axis=0)  # (B,)
        discount = batch["discount"]
        if fault == "ignores_row_discount":
            discount = jnp.full_like(discount, self._gamma(config))
        if fault == "discounts_twice":
            discount = discount * self._gamma(config)
        ended = batch["terminated"]
        if fault == "bootstraps_through_termination":
            ended = jnp.zeros_like(ended)
        if fault == "truncation_ends_the_return":
            ended = jnp.maximum(ended, batch["truncated"])
        live = 1 - ended if value.ndim == 1 or algo.atoms == 1 else (1 - ended)[:, None]
        if fault == "entropy_on_terminated_rows":
            boot = live * value + soft
        else:
            boot = live * (value + soft)
        if fault == "rows_broadcast":  # a (B, 1) mask against a (B,) value
            boot = ((1 - ended)[:, None] * (value + soft)[None, :]).mean(1)
        reward = batch["reward"] * (1.0 if fault == "reward_unscaled" else SCALE)
        reward = reward[:, None] if algo.atoms > 1 else reward
        d = discount[:, None] if algo.atoms > 1 else discount
        return jax.lax.stop_gradient(reward + d * boot)

    def _critic_loss(self, critic, state, batch, target, config):
        q = self._q(critic, state, batch["obs"], batch["action"], config)
        if self.algo.atoms == 1:
            return 0.5 * jnp.mean((q[..., 0] - target) ** 2, axis=-1).sum()
        # Quantile Huber (TQC eq. 11), kappa 1: every predicted atom against
        # every kept target atom.
        u = target[None, :, None, :] - q[..., None]  # (N, B, A, K)
        tau = (jnp.arange(self.algo.atoms) + 0.5) / self.algo.atoms
        huber = jnp.where(jnp.abs(u) <= 1.0, 0.5 * u**2, jnp.abs(u) - 0.5)
        weight = jnp.abs(tau[None, None, :, None] - (u < 0))
        return jnp.mean(weight * huber, axis=(1, 2, 3)).sum()

    def _gamma(self, config):
        return config.get("gamma", self.gamma)

    def _update(self, state, batch, key, config, update):
        fault, algo = self.fault, self.algo
        k_target, k_actor = jax.random.split(key)
        target = self._target(state, batch, k_target, config, update)
        g_critic = jax.grad(self._critic_loss)(
            state["critic"], state, batch, target, config
        )
        if fault == "nan_gradient":
            g_critic = {**g_critic, "b1": g_critic["b1"].at[0, 0].set(jnp.nan)}
        lr = LR * config.get("critic_lr_scale", 1.0)
        critic = state["critic"]
        if fault != "critic_never_steps":
            critic = jax.tree.map(lambda p, g: p - lr * g, critic, g_critic)
        grads = [
            Gradient("critic", _flat(g_critic), np.asarray(g_critic["b2"]).sum(-1))
        ]
        new = {**state, "critic": critic}
        if algo.next_value == "target":
            tau = 1.0 if fault == "targets_copied" else TAU
            new["target"] = jax.tree.map(
                lambda t, c: (1 - tau) * t + tau * c, state["target"], critic
            )
        due = update % algo.delay == 0 or fault == "actor_steps_every_update"
        if not due:
            return new, grads
        reads_current = algo.actor_reads == "current"
        if fault in ("actor_reads_old_critics",):
            reads_current = True
        if fault == "actor_reads_stepped_critics":
            reads_current = False
        read = state["critic"] if reads_current else critic
        alpha = jnp.exp(state["log_alpha"])

        def actor_loss(actor):
            action, log_prob = self._pi(actor, state, batch["obs"], k_actor, config)
            q = self._q(read, state, batch["obs"], action, config).mean(-1)
            q = q.min(0) if algo.actor_combine == "min" else q.mean(0)
            return jnp.mean(alpha * log_prob - q), log_prob

        g_actor, log_prob = jax.grad(actor_loss, has_aux=True)(state["actor"])
        if fault != "actor_never_steps":
            new["actor"] = jax.tree.map(
                lambda p, g: p - LR * g, state["actor"], g_actor
            )

        def alpha_loss(log_alpha):  # eq. 18
            sign = -1.0 if fault == "temperature_sign" else 1.0
            return -sign * jnp.exp(log_alpha) * jnp.mean(log_prob + self.target_entropy)

        g_alpha = jax.grad(alpha_loss)(state["log_alpha"])
        steps = fault == "fixed_alpha_still_steps" or not config.get("fixed_alpha")
        if fault == "temperature_never_steps":
            steps = False
        new["log_alpha"] = state["log_alpha"] - (LR * g_alpha if steps else 0.0)
        grads += [
            Gradient("actor", _flat(g_actor)),
            Gradient("temperature", _flat(g_alpha)),
        ]
        return new, grads

    # -- the adaptor ---------------------------------------------------------
    def _edited(self, state, edits):
        critic, target, actor = state["critic"], state["target"], state["actor"]
        if edits.quiet:
            critic = {**critic, "w2": 0 * critic["w2"], "b2": 0 * critic["b2"]}
            target = {**target, "w2": 0 * target["w2"], "b2": 0 * target["b2"]}
        if edits.shift is not None:  # V(s') raised: the targets, else the live critics
            members = (
                slice(None)
                if edits.shift_members is None
                else jnp.asarray(edits.shift_members)
            )
            if self.algo.next_value == "target":
                target = {**target, "b2": target["b2"].at[members].add(edits.shift)}
            else:
                critic = {**critic, "b2": critic["b2"].at[members].add(edits.shift)}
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

    def _batch(self, b, config):
        rng = np.random.default_rng(1)
        obs, next_obs = rng.normal(size=(2, ROWS, OBS))
        action = rng.uniform(-1, 1, (ROWS, DIMS))
        reward = 0.2 * rng.normal(size=ROWS)
        bump = b.next_obs * rng.normal(size=(ROWS, OBS))
        if b.next_obs_rows is not None:
            keep = np.zeros((ROWS, 1))
            keep[list(b.next_obs_rows)] = 1.0
            bump = bump * keep
        discount = self._gamma(config) if b.discount is None else b.discount
        return {
            "obs": jnp.asarray(obs + b.obs_shift),
            "action": jnp.asarray(action),
            "reward": jnp.asarray(reward + b.reward),
            "terminated": jnp.asarray(np.broadcast_to(b.terminated, ROWS), float),
            "truncated": jnp.full(ROWS, b.truncated),
            "next_obs": jnp.asarray(next_obs + bump + b.obs_shift),
            "discount": jnp.full(ROWS, discount),
        }

    def _groups(self, state):
        target = state["target"] if self.algo.next_value == "target" else None
        return {
            "critic": _flat(state["critic"]),
            "target": _flat(target) if target is not None else np.zeros(0),
            "actor": _flat(state["actor"]),
            "temperature": _flat(state["log_alpha"]),
        }

    def _run(self, run: Run):
        config = dict(run.config)
        state = self._edited(self._init(jax.random.PRNGKey(0)), run.edits)
        batch, key, steps = self._batch(run.batch, config), jax.random.PRNGKey(2), []
        for update in range(1, run.updates + 1):
            key, k = jax.random.split(key)
            before = self._groups(state)
            state, grads = self._update(state, batch, k, config, update)
            steps.append(Step(grads, before, self._groups(state)))
        return steps

    def run(self, run: Run):
        if not self.x64:
            return self._run(run)
        with enable_x64():  # the checks read gradient ratios; scoped to this call
            return self._run(run)
