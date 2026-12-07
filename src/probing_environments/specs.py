"""Every probe environment, defined once, as data. NumPy only.

A probe is a tiny Markov decision process. Its states are rows of a table:
what each state shows (``obs``), where an episode starts (``start``), where
each action leads (``next_state``) and what it pays (``reward``). Both the
Gymnasium classes (``probing_environments.envs``) and the gymnax classes
(``probing_environments.gymnax_envs``) are generated from these tables, and
the answers a correct agent must reach are solved from them too
(``values``), so the three cannot drift apart.

Continuous-action probes pay through ``pay(xp, obs, action)``, written with
operators NumPy and ``jax.numpy`` share, so both flavours run the same line.
Their transitions never depend on the action.

Every episode has a fixed ``length`` and ends with ``terminated``; a
continuing probe (``length=None``) ends only at its time limit, reported as
``truncated``. The two are never both true.
"""

import dataclasses
from typing import Callable, Optional

import numpy as np

Pay = Callable[..., object]  # (xp, obs, action) -> reward


@dataclasses.dataclass(frozen=True, eq=False)
class ProbeSpec:  # pylint: disable=too-many-instance-attributes
    """One probe environment. ``obs``, ``start`` and ``next_state`` have one
    entry per state; ``next_state`` and ``reward`` have one column per action
    (one column for a continuous action, which never changes the transition).
    """

    id: str  # the probe id: pe.make(id), and Gymnasium's ProbingEnvironments/<Id>-v0
    name: str  # the class name, the same in envs and gymnax_envs
    obs: tuple[float, ...]
    start: tuple[float, ...]
    next_state: tuple[tuple[int, ...], ...]
    length: Optional[int]
    reward: Optional[tuple[tuple[float, ...], ...]] = None  # discrete actions
    pay: Optional[Pay] = None  # continuous actions, in [-1, 1]
    integer_obs: bool = False  # a Discrete observation space instead of a Box
    time_limit: int = 1000

    def __post_init__(self):
        n = len(self.obs)
        assert len(self.start) == n and len(self.next_state) == n, self.name
        assert np.isclose(sum(self.start), 1.0), self.name
        assert (self.reward is None) != (self.pay is None), self.name

    @property
    def continuous(self) -> bool:
        return self.pay is not None

    @property
    def num_actions(self) -> int:
        """The number of discrete actions, or 1 for a one-dimensional box."""
        return 1 if self.continuous else len(self.next_state[0])

    @property
    def obs_low(self) -> float:
        """The observation box's bounds: every observation, and at least
        [0, 1], so a probe with one observation has no empty box."""
        return float(min(*self.obs, 0.0))

    @property
    def obs_high(self) -> float:
        return float(max(*self.obs, 1.0))

    def reward_of(self, xp, state: int, action, obs) -> object:
        """What ``action`` pays in ``state``, whose observation is ``obs``."""
        if self.pay is not None:
            return self.pay(xp, obs, action)
        return xp.asarray(self.reward, dtype=xp.float32)[state, action]

    def values(self, gamma: float, policy: str = "best") -> np.ndarray:
        """V of every state when it is visited, under the best policy or a
        uniform random one, solved exactly: the oracle the probes' answers are
        checked against. A state reached only by ending has no value (0).
        A continuous probe's best action is found on a grid of [-1, 1]."""
        if self.pay is None:
            pay = np.asarray(self.reward, dtype=float)
        else:
            grid = np.linspace(-1.0, 1.0, 2001)
            pay = np.asarray([[self.pay(np, o, a) for a in grid] for o in self.obs])
        nxt = np.asarray(self.next_state)
        combine = np.max if policy == "best" else np.mean
        if self.length is None:  # continuing: the discounted fixed point
            v = np.zeros(len(self.obs))
            for _ in range(100_000):
                new = combine(pay + gamma * v[nxt], axis=1)
                if np.max(np.abs(new - v)) < 1e-12:
                    return new
                v = new
            raise RuntimeError(f"{self.name}: no fixed point at gamma {gamma}")
        when, v, out = (
            self.visit_times(),
            np.zeros(len(self.obs)),
            np.zeros(len(self.obs)),
        )
        for left in range(1, self.length + 1):
            v = combine(pay + gamma * v[nxt], axis=1)
            out[when == self.length - left] = v[when == self.length - left]
        return out

    def visit_times(self) -> np.ndarray:
        """The step at which each state is seen, or -1 for a state reached
        only by ending (fixed-length probes see each state at one step)."""
        when = np.full(len(self.obs), -1)
        here = np.asarray(self.start) > 0
        for t in range(self.length or 0):
            assert not np.any(here & (when >= 0)), f"{self.name}: a state recurs"
            when[here] = t
            step = np.zeros_like(here)
            step[np.asarray(self.next_state)[here].ravel()] = True
            here = step & (when < 0)
        return when


def _clip(xp, action):
    return xp.clip(xp.reshape(xp.asarray(action, dtype=xp.float32), ()), -1.0, 1.0)


# ---------------------------------------------------------------------------
# The ladder. Each docstring-like comment says what a correct agent learns.
# ---------------------------------------------------------------------------

# One state, observed as 1.0; one step; reward 1. V = 1.
VALUE_LOSS = ProbeSpec(
    "value-loss",
    "ValueLossOrOptimizerEnv",
    obs=(1.0,),
    start=(1.0,),
    next_state=((0,),),
    reward=((1.0,),),
    length=1,
)
# Observation 0 or 1 at random, one step, reward equal to it. V(o) = o.
BACKPROP = ProbeSpec(
    "backprop",
    "ValueBackpropEnv",
    obs=(0.0, 1.0),
    start=(0.5, 0.5),
    next_state=((0,), (1,)),
    reward=((0.0,), (1.0,)),
    length=1,
)
# 0 -> 1 -> end (observed as 2), reward 1 on the last step. V(1) = 1, V(0) = g.
DISCOUNTING = ProbeSpec(
    "discounting",
    "RewardDiscountingEnv",
    obs=(0.0, 1.0, 2.0),
    start=(1.0, 0.0, 0.0),
    next_state=((1,), (2,), (2,)),
    reward=((0.0,), (1.0,), (0.0,)),
    length=2,
)
# Two actions, one step; action 0 pays 1, action 1 pays 0.
ADVANTAGE = ProbeSpec(
    "advantage",
    "AdvantagePolicyLossPolicyUpdateEnv",
    obs=(1.0,),
    start=(1.0,),
    next_state=((0, 0),),
    reward=((1.0, 0.0),),
    length=1,
)
# Observation 0 or 1; the action that matches it pays 1, the other 0.
COUPLING = ProbeSpec(
    "coupling",
    "PolicyAndValueEnv",
    obs=(0.0, 1.0),
    start=(0.5, 0.5),
    next_state=((0, 0), (1, 1)),
    reward=((1.0, 0.0), (0.0, 1.0)),
    length=1,
)
# The first observation, 0 or 1, is the reward two steps later; in between the
# agent sees 2 either way, so only memory can tell. V(middle) = first obs.
MEMORY = ProbeSpec(
    "memory",
    "RecurrentValueEnv",
    obs=(0.0, 1.0, 2.0, 2.0, 3.0),
    start=(0.5, 0.5, 0.0, 0.0, 0.0),
    next_state=((2, 2), (3, 3), (4, 4), (4, 4), (4, 4)),
    reward=((0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (1.0, 1.0), (0.0, 0.0)),
    length=2,
)
# Nine states in two cycles of five steps from state 0: action 0 pays 1 once
# per cycle (gain 1/5), action 1 pays 2 once (gain 2/5). It never terminates.
_CYCLE = [(1, 5), (2, 2), (3, 3), (4, 4), (0, 0), (6, 6), (7, 7), (8, 8), (0, 0)]
TWO_CHOICE = ProbeSpec(
    "two-choice",
    "TwoChoiceMDP",
    obs=tuple(float(s) for s in range(9)),
    start=(1.0,) + (0.0,) * 8,
    next_state=tuple(_CYCLE),
    reward=tuple(
        tuple(1.0 if n == 1 else 2.0 if n == 8 else 0.0 for n in row) for row in _CYCLE
    ),
    length=None,
    integer_obs=True,
)

# Continuous actions in [-1, 1]. The first three ignore the action.
VALUE_LOSS_CONTINUOUS = dataclasses.replace(
    VALUE_LOSS,
    id=VALUE_LOSS.id + "-continuous",
    reward=None,
    pay=lambda xp, obs, a: xp.float32(1.0),
)
BACKPROP_CONTINUOUS = dataclasses.replace(
    BACKPROP,
    id=BACKPROP.id + "-continuous",
    reward=None,
    pay=lambda xp, obs, a: xp.float32(obs),
)
DISCOUNTING_CONTINUOUS = dataclasses.replace(
    DISCOUNTING,
    id=DISCOUNTING.id + "-continuous",
    reward=None,
    pay=lambda xp, obs, a: xp.float32(obs == 1.0),
)
# One step at observation 1.0; the action pays itself, clipped to [-1, 1].
ADVANTAGE_CONTINUOUS = ProbeSpec(
    "advantage-continuous",
    ADVANTAGE.name,
    obs=(1.0,),
    start=(1.0,),
    next_state=((0,),),
    pay=lambda xp, obs, a: _clip(xp, a),
    length=1,
)
# Observation -1 or 1; the action pays its clipped value times the observation.
COUPLING_CONTINUOUS = ProbeSpec(
    "coupling-continuous",
    COUPLING.name,
    obs=(-1.0, 1.0),
    start=(0.5, 0.5),
    next_state=((0,), (1,)),
    pay=lambda xp, obs, a: _clip(xp, a) * obs,
    length=1,
)

DISCRETE = (VALUE_LOSS, BACKPROP, DISCOUNTING, ADVANTAGE, COUPLING, MEMORY)
CONTINUOUS = (
    VALUE_LOSS_CONTINUOUS,
    BACKPROP_CONTINUOUS,
    DISCOUNTING_CONTINUOUS,
    ADVANTAGE_CONTINUOUS,
    COUPLING_CONTINUOUS,
)
ALL = DISCRETE + CONTINUOUS + (TWO_CHOICE,)
BY_ID = {spec.id: spec for spec in ALL}
assert len(BY_ID) == len(ALL)


def gymnasium_id(spec: ProbeSpec) -> str:
    """``value-loss-continuous`` -> ``ProbingEnvironments/ValueLossContinuous-v0``."""
    return "ProbingEnvironments/" + spec.id.title().replace("-", "") + "-v0"
