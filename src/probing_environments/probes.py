"""The probes: what a correct agent must read on each environment.

Each answer is solved from the environment's table (``specs``) and each
named wrong answer is derived by hand for one bug, never taken from a run.
The names say what a bad reading looks like; only the answer judges.

Check your own training (one reading per query)::

    result = pe.probe("discounting").check(value=my_critic)
    result.raise_on_failure()

or let the library train through an adaptor (``runner.run_ladder``).
"""

import dataclasses
import math
from typing import Callable, Literal, Mapping, Optional, Sequence

import numpy as np

from probing_environments import specs
from probing_environments.results import Status, Unsupported, Verdict

CEILING = 0.1  # however far the nearest wrong answer, a value band is no wider
Readout = Literal["value", "policy", "action", "memory"]


@dataclasses.dataclass(frozen=True)
class Query:
    """One reading, through one ``readout``, at ``obs`` (a sequence of
    observations for ``memory``). It passes inside [low, high]: given
    explicitly for a threshold, or ``truth`` +- ``band`` for a value."""

    name: str
    readout: Readout
    obs: tuple[float, ...]
    truth: float
    wrong: Mapping[str, float] = dataclasses.field(default_factory=dict)
    action: Optional[int] = None  # the action whose probability is read
    low: Optional[float] = None
    high: Optional[float] = None

    @property
    def band(self) -> float:
        """Half the gap to the nearest wrong answer, at most ``CEILING``."""
        gaps = [0.5 * abs(self.truth - w) for w in self.wrong.values()]
        return min([CEILING, *gaps])

    def interval(self, tolerance: Optional[float] = None) -> tuple[float, float]:
        """Where a reading passes. A ``tolerance`` may narrow a value's band,
        never widen it."""
        if self.low is not None or self.high is not None:
            if tolerance is not None:
                raise ValueError(f"{self.name}: a threshold takes no tolerance")
            low = -math.inf if self.low is None else self.low
            return low, math.inf if self.high is None else self.high
        band = self.band
        if tolerance is not None:
            if tolerance > band:
                raise ValueError(f"{self.name}: a tolerance cannot exceed the band")
            band = tolerance
        return self.truth - band, self.truth + band

    def nearest_wrong(self, reading: float) -> Optional[str]:
        if not self.wrong or not np.isfinite(reading):
            return None
        return min(self.wrong, key=lambda k: abs(self.wrong[k] - reading))


@dataclasses.dataclass
class Readouts:
    """What an agent can be asked, all optional. Each takes a raw observation
    (float32, shape (1,)) and returns a number or an array of size 1, except
    ``policy`` (one probability per action) and ``memory`` (one value per
    observation of a sequence, read with the agent's memory carried along).
    ``updates`` counts the gradient updates the agent ran, so a run that did
    not train cannot pass."""

    value: Optional[Callable] = None
    policy: Optional[Callable] = None
    action: Optional[Callable] = None
    memory: Optional[Callable] = None
    updates: Optional[int] = None


def read(query: Query, readouts: Readouts, num_actions: Optional[int] = None) -> float:
    """One query's reading from ``readouts``. A missing readout raises
    ``Unsupported``; an output of the wrong shape, or a policy that is not
    one probability per action (``num_actions``) summing to 1, raises
    ``ValueError``: it is never read as an answer."""
    fn = getattr(readouts, query.readout)
    if fn is None:
        raise Unsupported(f"the agent has no {query.readout!r} readout")
    if query.readout == "memory":
        seq = np.asarray(query.obs, dtype=np.float32).reshape(-1, 1)
        out = np.asarray(fn(seq), dtype=float).reshape(-1)
        if out.size != len(seq):
            raise ValueError(
                f"{query.name}: expected one value per observation of the"
                f" sequence ({len(seq)}), got {out.size}"
            )
        return float(out[-1])
    out = np.asarray(fn(np.asarray(query.obs, dtype=np.float32)), dtype=float)
    if query.readout == "policy":
        return _probability(query, out.reshape(-1), num_actions)
    if out.size != 1:
        raise ValueError(f"{query.name}: expected one number, got shape {out.shape}")
    reading = float(out.reshape(()))
    # An action is judged as the environment executes it, inside its box.
    return float(np.clip(reading, -1.0, 1.0)) if query.readout == "action" else reading


def _probability(query: Query, probs: np.ndarray, num_actions: Optional[int]) -> float:
    if not np.isfinite(probs).all():
        return math.nan  # read as diverged, never as a greedy choice
    sized = num_actions is None or probs.size == num_actions
    if not sized or np.any(probs < -1e-6) or abs(float(probs.sum()) - 1.0) > 1e-3:
        raise ValueError(
            f"{query.name}: expected one probability per action"
            f"{'' if num_actions is None else f' ({num_actions})'} summing to 1,"
            f" got {np.round(probs, 4).tolist()}"
        )
    return float(probs[query.action])


def describe(
    query: Query,
    reading: float,
    tolerance: Optional[float] = None,
    bounds: Optional[tuple[float, float]] = None,
) -> str:
    """One report line: the interval the reading had to fall in (narrowed by
    ``tolerance``, or ``bounds`` as given), the reading, and, outside, the
    nearest named wrong answer."""
    low, high = bounds or query.interval(tolerance)
    line = f"  {query.name}: wants [{low:.3f}, {high:.3f}]; read {reading:.3f}"
    if not low <= reading <= high:
        name = query.nearest_wrong(reading)
        if name:
            line += f", nearest {name!r} ({query.wrong[name]:.3f})"
    return line


@dataclasses.dataclass(frozen=True)
class Probe:
    """``spec`` is the environment; ``gamma`` the discount the answers hold
    at; ``budget`` the default training in environment steps; ``causes``
    where to look when it fails."""

    id: str
    spec: specs.ProbeSpec
    gamma: float
    queries: tuple[Query, ...]
    budget: int
    causes: str

    @property
    def gymnasium_env(self) -> type:
        from probing_environments import envs  # pylint: disable=import-outside-toplevel

        return envs.ENVS[self.spec.id]

    def make_gymnax(self):
        """The gymnax environment and its default parameters (needs the
        ``[jax]`` extra)."""
        # pylint: disable-next=import-outside-toplevel
        from probing_environments.gymnax_envs._base import gymnax_class

        env = gymnax_class(self.spec.id)()
        return env, env.default_params

    @property
    def readouts(self) -> frozenset:
        return frozenset(q.readout for q in self.queries)

    def check(
        self,
        value: Optional[Callable] = None,
        policy: Optional[Callable] = None,
        action: Optional[Callable] = None,
        memory: Optional[Callable] = None,
    ) -> Verdict:
        """Judge one trained agent's readouts against the answers."""
        readouts = Readouts(value, policy, action, memory)
        try:
            readings = [read(q, readouts, self.spec.num_actions) for q in self.queries]
        except Unsupported as error:
            return Verdict("not_tested", f"{self.id}: {error}")
        lines = "\n".join(describe(q, r) for q, r in zip(self.queries, readings))
        if not all(np.isfinite(readings)):
            return Verdict("diverged", f"a reading is not finite\n{lines}")
        ok = all(
            q.interval()[0] <= r <= q.interval()[1]
            for q, r in zip(self.queries, readings)
        )
        status: Status = "passed" if ok else "flagged"
        hint = "" if ok else f"\nIf it fails, look at {self.causes}."
        return Verdict(status, f"{self.id} at gamma {self.gamma}\n{lines}{hint}")


def _gamma(gamma: float) -> float:
    if not 0 < gamma < 1:
        raise ValueError(f"gamma must lie strictly between 0 and 1, got {gamma}")
    return gamma


def _value(name: str, obs: float, truth: float, **wrong: float) -> Query:
    named = {k.replace("_", " "): v for k, v in wrong.items()}
    # A wrong answer equal to the truth names nothing at this gamma.
    named = {k: v for k, v in named.items() if not math.isclose(v, truth)}
    return Query(name, "value", (obs,), truth, named)


def value_loss(gamma: float = 0.5, continuous: bool = False) -> Probe:
    """V = 1. Bootstrapping into the next episode's start gives 1/(1-gamma)."""
    _gamma(gamma)
    spec = specs.VALUE_LOSS_CONTINUOUS if continuous else specs.VALUE_LOSS
    q = _value("V(1)", 1.0, 1.0, bootstraps_past_the_end=1 / (1 - gamma))
    return Probe(spec.id, spec, gamma, (q,), 2000, "the value loss or the optimiser")


def backprop(gamma: float = 0.5, continuous: bool = False) -> Probe:
    """V(0) = 0 and V(1) = 1. A critic blind to the observation reads the
    mean, 0.5; bootstrapping past the end adds gamma * 0.5 / (1 - gamma)."""
    _gamma(gamma)
    spec = specs.BACKPROP_CONTINUOUS if continuous else specs.BACKPROP
    past = gamma * 0.5 / (1 - gamma)
    queries = tuple(
        _value(
            f"V({o:g})",
            o,
            o,
            ignores_the_observation=0.5,
            bootstraps_past_the_end=o + past,
        )
        for o in (0.0, 1.0)
    )
    causes = "backpropagation through the value network, or what it observes"
    return Probe(spec.id, spec, gamma, queries, 2000, causes)


def discounting(gamma: float = 0.8, continuous: bool = False) -> Probe:
    """s0 -> s1 -> end, reward 1 on the last step: V(1) = 1, V(0) = gamma.

    Wrong answers: discounting twice, gamma^2; the complement as the
    discount, 1 - gamma; no discounting, 1; a done flag stored one step off,
    which cuts the bootstrap, 0. Bootstrapping past the end into the next
    episode's start (the done mask ignored) gives V(1) = 1/(1 - gamma^2)
    and V(0) = gamma/(1 - gamma^2)."""
    _gamma(gamma)
    spec = specs.DISCOUNTING_CONTINUOUS if continuous else specs.DISCOUNTING
    v0 = _value(
        "V(0)",
        0.0,
        gamma,
        gamma_squared=gamma**2,
        **{"1_-_gamma": 1 - gamma},
        no_discount=1.0,
        done_flag_one_step_late=0.0,
        done_mask_ignored=gamma / (1 - gamma**2),
    )
    v1 = _value("V(1)", 1.0, 1.0, done_mask_ignored=1 / (1 - gamma**2))
    causes = "the discounting, the done mask and the bootstrap"
    return Probe(spec.id, spec, gamma, (v0, v1), 2000, causes)


def advantage(gamma: float = 0.5) -> Probe:
    """Action 0 pays 1 and action 1 pays 0: P(action 0) must exceed 0.9."""
    _gamma(gamma)
    q = Query(
        "P(0)", "policy", (1.0,), 1.0, {"prefers the worse action": 0.0}, 0, 0.9, 1.0
    )
    causes = "the advantage, the policy loss or the policy update"
    return Probe("advantage", specs.ADVANTAGE, gamma, (q,), 2000, causes)


def coupling(gamma: float = 0.5) -> Probe:
    """The action matching the observation pays 1: P(match) > 0.9 for both
    observations and V = 1. An actor blind to the observation earns 0.5."""
    _gamma(gamma)
    queries = []
    for o in (0, 1):
        wrong = {"actor ignores the observation": 0.5}
        queries.append(
            Query(f"P({o}|{o})", "policy", (float(o),), 1.0, wrong, o, 0.9, 1.0)
        )
        queries.append(
            _value(f"V({o})", float(o), 1.0, actor_ignores_the_observation=0.5)
        )
    causes = "how the actor and the critic are fed, for example stale batches"
    return Probe("coupling", specs.COUPLING, gamma, tuple(queries), 2000, causes)


def memory(gamma: float = 0.5) -> Probe:
    """After a first observation x and a middle observation 2, V = x. An
    agent without memory reads 0.5 for both."""
    _gamma(gamma)
    queries = tuple(
        _value(f"V(2 after {x:g})", 0.0, x, no_memory=0.5) for x in (0.0, 1.0)
    )
    queries = tuple(
        dataclasses.replace(q, readout="memory", obs=(x, 2.0))
        for q, x in zip(queries, (0.0, 1.0))
    )
    causes = "the memory, or how the hidden state is carried and reset"
    return Probe("memory", specs.MEMORY, gamma, queries, 2000, causes)


def advantage_continuous(gamma: float = 0.5, threshold: float = 0.9) -> Probe:
    """The action pays itself in [-1, 1]: the action must reach ``threshold``."""
    _gamma(gamma)
    wrong = {"prefers the worse action": -1.0, "not learned": 0.0}
    q = Query("a(1)", "action", (1.0,), 1.0, wrong, None, threshold, 1.0)
    causes = "the advantage, the policy loss, the policy update or the action box"
    return Probe(
        "advantage-continuous", specs.ADVANTAGE_CONTINUOUS, gamma, (q,), 2000, causes
    )


def saturation(gamma: float = 0.5) -> Probe:
    """``advantage-continuous`` asked to reach 0.98 within 50,000 steps. A
    tanh-squashed policy that recomputes log-probabilities by inverting its
    tanh stalls near 0.95. Not in the default ladder."""
    probe = advantage_continuous(gamma, threshold=0.98)
    causes = "log-probabilities recomputed through the inverse of tanh"
    return dataclasses.replace(probe, id="saturation", budget=50_000, causes=causes)


def coupling_continuous(gamma: float = 0.5) -> Probe:
    """The action pays its value times the observation, -1 or 1: the action
    must take the observation's sign, and V must lie in [0.8, 1.1] (a
    stochastic policy earns a little under 1)."""
    _gamma(gamma)
    queries = []
    for o in (-1.0, 1.0):
        sign = {"ignores the observation": 0.0, "sign flipped": -o}
        low, high = (1e-6, 1.0) if o > 0 else (-1.0, -1e-6)
        queries.append(Query(f"a({o:g})", "action", (o,), o, sign, None, low, high))
        queries.append(
            Query(
                f"V({o:g})",
                "value",
                (o,),
                1.0,
                {"actor ignores the observation": 0.0},
                None,
                0.8,
                1.1,
            )
        )
    causes = "how the actor and the critic are fed, for example stale batches"
    return Probe(
        "coupling-continuous",
        specs.COUPLING_CONTINUOUS,
        gamma,
        tuple(queries),
        20_000,
        causes,
    )


_FACTORIES: Mapping[str, Callable[..., Probe]] = {
    "value-loss": value_loss,
    "backprop": backprop,
    "discounting": discounting,
    "advantage": advantage,
    "coupling": coupling,
    "memory": memory,
    "value-loss-continuous": lambda gamma=0.5: value_loss(gamma, continuous=True),
    "backprop-continuous": lambda gamma=0.5: backprop(gamma, continuous=True),
    "discounting-continuous": lambda gamma=0.8: discounting(gamma, continuous=True),
    "advantage-continuous": advantage_continuous,
    "coupling-continuous": coupling_continuous,
    "saturation": saturation,
}
LADDER: tuple[str, ...] = (
    "value-loss",
    "backprop",
    "discounting",
    "advantage",
    "coupling",
    "memory",
)
CONTINUOUS_LADDER: tuple[str, ...] = (
    "value-loss-continuous",
    "backprop-continuous",
    "discounting-continuous",
    "advantage-continuous",
    "coupling-continuous",
)


def probe(probe_id: str, gamma: Optional[float] = None) -> Probe:
    """A probe by id, at its default discount or at ``gamma``."""
    if probe_id not in _FACTORIES:
        raise KeyError(f"no probe {probe_id!r}; the probes are {', '.join(_FACTORIES)}")
    factory = _FACTORIES[probe_id]
    return factory() if gamma is None else factory(gamma)


def ids() -> Sequence[str]:
    """Every probe id, the default ladders first."""
    return tuple(_FACTORIES)
