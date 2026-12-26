"""Stable-Baselines3 agents for ``run_ladder`` and ``prove``. Needs the
``[sb3]`` extra.

``SB3(PPO, n_steps=32)`` trains a fresh model per task, with your settings,
at the probe's discount and seed. Supported: on-policy actor-critics (PPO,
A2C), SAC and TD3 (V(s) read as the smallest critic's Q(s, mu(s))), and DQN
(V(s) = max_a Q(s, a), the greedy policy). The library sets nothing else:
pick settings whose rollout and warm-up fit the probe's budget, or the probe
reports that no update ran.
"""

from typing import Any, Callable

import numpy as np

try:
    import torch
    from stable_baselines3.common.vec_env import DummyVecEnv
except ImportError as error:  # pragma: no cover - exercised by the install gate
    raise ImportError(
        "The SB3 adaptor needs Stable-Baselines3: "
        "pip install 'probing-environments[sb3]'"
    ) from error

from probing_environments.probes import Readouts
from probing_environments.results import Unsupported
from probing_environments.runner import Task


class SB3:
    """An SB3 algorithm class and its settings, as a runner ``Agent``:
    ``SB3(algo, policy="MlpPolicy", n_envs=1, **settings)``. Each task
    trains a fresh ``algo(policy, env, gamma=task.gamma, seed=task.seed,
    device="cpu", **settings)`` on ``n_envs`` copies of the probe's
    environment; ``settings`` may override the device."""

    def __init__(
        self, algo: type, policy: str = "MlpPolicy", n_envs: int = 1, **settings: Any
    ):
        self.algo, self.policy, self.n_envs, self.settings = (
            algo,
            policy,
            n_envs,
            settings,
        )

    def train(self, task: Task) -> Readouts:
        env = DummyVecEnv([task.env] * self.n_envs)
        if task.probe.spec.continuous and not _accepts_box(self.algo):
            raise Unsupported(f"{self.algo.__name__} takes discrete actions only")
        if not task.probe.spec.continuous and not _accepts_discrete(self.algo):
            raise Unsupported(f"{self.algo.__name__} takes continuous actions only")
        if "memory" in task.probe.readouts:
            raise Unsupported("the SB3 adaptor has no memory readout")
        settings = {"device": "cpu", **self.settings, **task.settings}
        model = self.algo(
            self.policy, env, gamma=task.gamma, seed=task.seed, **settings
        )
        if task.budget:
            model.learn(task.budget)
        return readouts(model)


def _accepts_box(algo: type) -> bool:
    return algo.__name__ not in ("DQN", "QRDQN")


def _accepts_discrete(algo: type) -> bool:
    return algo.__name__ not in ("SAC", "TD3", "DDPG", "TQC", "CrossQ")


def _tensor(policy, obs: np.ndarray):
    return torch.as_tensor(np.asarray(obs, np.float32)[None], device=policy.device)


def readouts(model) -> Readouts:
    """The readouts of an SB3 model, trained or not: for checking a model you
    trained yourself, ``pe.probe(id).check(value=r.value, policy=r.policy,
    action=r.action)``. V is the critic's value (PPO, A2C), the smallest
    critic's Q(s, mu(s)) (SAC, TD3) or max_a Q(s, a) (DQN, whose policy reads
    as greedy; a Q-value that is not finite reads as diverged)."""
    policy = model.policy
    no_grad = torch.no_grad()

    def wrap(fn: Callable) -> Callable:
        def call(obs):
            with no_grad:
                return fn(_tensor(policy, obs))

        return call

    value = policy_fn = None
    if hasattr(policy, "predict_values"):  # PPO, A2C
        value = wrap(lambda x: policy.predict_values(x).cpu().numpy())
        if hasattr(model.action_space, "n"):  # a categorical policy
            policy_fn = wrap(
                lambda x: policy.get_distribution(x).distribution.probs.cpu().numpy()[0]
            )
    elif hasattr(policy, "q_net"):  # DQN
        value = wrap(lambda x: policy.q_net(x).max(1).values.cpu().numpy())
        policy_fn = wrap(_greedy(policy))
    elif hasattr(policy, "critic"):  # SAC, TD3

        def v(x):
            action = (
                policy.actor(x, deterministic=True)
                if _takes_deterministic(policy)
                else policy.actor(x)
            )
            return (
                torch.min(torch.cat(policy.critic(x, action), dim=1), dim=1)
                .values.cpu()
                .numpy()
            )

        value = wrap(v)

    def action(obs):
        out, _ = model.predict(np.asarray(obs, np.float32), deterministic=True)
        return np.asarray(out, dtype=float).reshape(-1)

    return Readouts(
        value=value, policy=policy_fn, action=action, updates=int(model._n_updates)
    )  # pylint: disable=protected-access


def _greedy(policy) -> Callable:
    def probs(x):
        q = policy.q_net(x)[0].cpu().numpy()
        if not np.isfinite(q).all():  # argmax of NaN is 0: never a pass
            return np.full(q.shape, np.nan)
        out = np.zeros(q.shape[0])
        out[int(q.argmax())] = 1.0
        return out

    return probs


def _takes_deterministic(policy) -> bool:
    return "deterministic" in policy.actor.forward.__code__.co_varnames
