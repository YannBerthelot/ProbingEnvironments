"""The Gymnasium environments, generated from ``probing_environments.specs``.

NumPy and Gymnasium only: importing this module loads no JAX. Importing it
also registers one Gymnasium id per probe, for example
``gymnasium.make("ProbingEnvironments/Discounting-v0")``.

Each environment returns float32 observations inside its declared space
(an integer for ``TwoChoiceMDP``), a float reward, and ``terminated`` and
``truncated`` that are never both true. ``reset(seed=s)`` seeds the
environment's own generator, as Gymnasium specifies.
"""

from typing import Any, Optional

import gymnasium as gym
import numpy as np

from probing_environments import specs
from probing_environments.specs import ProbeSpec


class ProbeEnv(gym.Env):
    """A probe environment generated from its ``probe_spec``."""

    probe_spec: ProbeSpec
    metadata: dict[str, Any] = {"render_modes": []}

    def __init__(
        self, render_mode: Optional[str] = None, time_limit: Optional[int] = None
    ):
        table = self.probe_spec
        self.render_mode = render_mode
        self.time_limit = table.time_limit if time_limit is None else time_limit
        if table.integer_obs:
            self.observation_space = gym.spaces.Discrete(len(table.obs))
        else:
            self.observation_space = gym.spaces.Box(
                table.obs_low, table.obs_high, (1,), np.float32
            )
        if table.continuous:
            self.action_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)
        else:
            self.action_space = gym.spaces.Discrete(table.num_actions)
        self._starts = np.flatnonzero(np.asarray(table.start) > 0)
        self._state: Optional[int] = None
        self._time = 0

    def _observation(self):
        value = self.probe_spec.obs[self._state]
        if self.probe_spec.integer_obs:
            return int(value)
        return np.array([value], dtype=np.float32)

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        if len(self._starts) == 1:
            self._state = int(self._starts[0])
        else:
            self._state = int(self.np_random.choice(self._starts))
        self._time = 0
        return self._observation(), {}

    def step(self, action):
        if self._state is None:
            raise RuntimeError("call reset() before step()")
        table, s = self.probe_spec, self._state
        if table.continuous:
            obs = np.float32(table.obs[s])
            reward = table.reward_of(np, s, np.asarray(action, np.float32), obs)
            column = 0
        else:
            column = int(np.asarray(action).reshape(()))
            reward = table.reward_of(np, s, column, None)
        self._state = int(table.next_state[s][column])
        self._time += 1
        terminated = table.length is not None and self._time >= table.length
        truncated = not terminated and self._time >= self.time_limit
        return self._observation(), float(reward), terminated, truncated, {}


class ValueLossOrOptimizerEnv(ProbeEnv):
    """One observation (1.0), one step, reward 1: V = 1."""

    probe_spec = specs.VALUE_LOSS


class ValueBackpropEnv(ProbeEnv):
    """Observation 0 or 1 at random, one step, reward equal to it: V(o) = o."""

    probe_spec = specs.BACKPROP


class RewardDiscountingEnv(ProbeEnv):
    """Observation 0, then 1, then the end; reward 1 on the last step:
    V(1) = 1 and V(0) = gamma."""

    probe_spec = specs.DISCOUNTING


class AdvantagePolicyLossPolicyUpdateEnv(ProbeEnv):
    """Observation 1.0, one step; action 0 pays 1 and action 1 pays 0."""

    probe_spec = specs.ADVANTAGE


class PolicyAndValueEnv(ProbeEnv):
    """Observation 0 or 1 at random, one step; the matching action pays 1."""

    probe_spec = specs.COUPLING


class RecurrentValueEnv(ProbeEnv):
    """The first observation, 0 or 1, is the reward two steps later; the
    middle observation is 2 either way."""

    probe_spec = specs.MEMORY


class ValueLossOrOptimizerEnvContinuous(ProbeEnv):
    """The value-loss probe with a continuous action that pays nothing."""

    probe_spec = specs.VALUE_LOSS_CONTINUOUS


class ValueBackpropEnvContinuous(ProbeEnv):
    """The backprop probe with a continuous action that pays nothing."""

    probe_spec = specs.BACKPROP_CONTINUOUS


class RewardDiscountingEnvContinuous(ProbeEnv):
    """The discounting probe with a continuous action that pays nothing."""

    probe_spec = specs.DISCOUNTING_CONTINUOUS


class AdvantagePolicyLossPolicyUpdateEnvContinuous(ProbeEnv):
    """Observation 1.0, one step; the action in [-1, 1] pays itself."""

    probe_spec = specs.ADVANTAGE_CONTINUOUS


class PolicyAndValueEnvContinuous(ProbeEnv):
    """Observation -1 or 1; the action in [-1, 1] pays itself times the
    observation."""

    probe_spec = specs.COUPLING_CONTINUOUS


class TwoChoiceMDP(ProbeEnv):
    """Two reward cycles from state 0, of average reward 1/5 and 2/5. It
    never terminates; episodes end at the time limit, as truncated."""

    probe_spec = specs.TWO_CHOICE


ENVS: dict[str, type[ProbeEnv]] = {
    cls.probe_spec.id: cls
    for cls in (
        ValueLossOrOptimizerEnv,
        ValueBackpropEnv,
        RewardDiscountingEnv,
        AdvantagePolicyLossPolicyUpdateEnv,
        PolicyAndValueEnv,
        RecurrentValueEnv,
        ValueLossOrOptimizerEnvContinuous,
        ValueBackpropEnvContinuous,
        RewardDiscountingEnvContinuous,
        AdvantagePolicyLossPolicyUpdateEnvContinuous,
        PolicyAndValueEnvContinuous,
        TwoChoiceMDP,
    )
}


def _register() -> None:
    """One Gymnasium id per probe, for example ProbingEnvironments/Discounting-v0."""
    for cls in ENVS.values():
        env_id = specs.gymnasium_id(cls.probe_spec)
        if env_id not in gym.registry:
            gym.register(id=env_id, entry_point=f"{__name__}:{cls.__name__}")


_register()
