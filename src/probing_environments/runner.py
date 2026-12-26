"""Let the library train: run probes through an agent adaptor.

An adaptor is one method, ``train(task) -> Readouts``: train a fresh agent on
``task.env`` for ``task.budget`` environment steps at ``task.gamma`` with
seed ``task.seed``, and return what it can be asked. A budget of 0 asks for
the untrained agent, which is how a rule checks that a probe could fail.

The verdict comes from a rule. ``provisional`` is the only rule so far: it
holds only what every candidate rule shares, and a frozen rule will replace
it. Its results are not yet a stable promise.
"""

import dataclasses
from typing import Any, Callable, Mapping, Optional, Protocol, Sequence

import numpy as np

from probing_environments.faults import Fault
from probing_environments.probes import (
    CONTINUOUS_LADDER,
    LADDER,
    Probe,
    Query,
    Readouts,
    describe,
)
from probing_environments.probes import probe as get_probe
from probing_environments.probes import read
from probing_environments.results import Proof, Report, Unsupported, Verdict

Readings = Mapping[str, np.ndarray]  # by query name, one value per seed
Read = Callable[[tuple[int, ...], int], Readings]  # (seeds, how far to train)
Rule = Callable[[Sequence[Query], Read], Verdict]
UPDATES = "updates"  # the readings' key for each seed's update counter
SEEDS = tuple(range(8))


@dataclasses.dataclass(frozen=True)
class Task:
    """What an adaptor trains. ``settings`` are extra library settings, for
    example a planted fault's; the adaptor passes them on unchanged."""

    probe: Probe
    seed: int
    budget: int
    gamma: float
    settings: Mapping[str, Any] = dataclasses.field(default_factory=dict)

    @property
    def env(self) -> type:
        """The probe's Gymnasium environment class."""
        return self.probe.gymnasium_env

    def make_gymnax(self):
        """The probe's gymnax environment and parameters (``[jax]`` extra)."""
        return self.probe.make_gymnax()


class Agent(Protocol):  # pylint: disable=too-few-public-methods
    """What the runner needs from a library."""

    def train(self, task: Task) -> Readouts:
        """Train a fresh agent on ``task`` and return its readouts."""


def reader(
    probe: Probe, agent: Agent, settings: Optional[Mapping[str, Any]] = None
) -> Read:
    """``read(seeds, at)`` for a rule: every query and the update counter,
    one value per seed. ``settings["gamma"]`` overrides the probe's discount
    (the answers still hold at the probe's)."""
    extra = dict(settings or {})
    gamma = extra.pop("gamma", probe.gamma)

    def one(seed: int, at: int) -> dict[str, float]:
        readouts = agent.train(Task(probe, seed, at, gamma, extra))
        n = probe.spec.num_actions
        out = {q.name: read(q, readouts, n) for q in probe.queries}
        return out if readouts.updates is None else {**out, UPDATES: readouts.updates}

    def read_all(seeds: tuple[int, ...], at: int) -> Readings:
        rows = [one(seed, at) for seed in seeds]
        return {k: np.array([row.get(k, np.nan) for row in rows]) for k in rows[0]}

    return read_all


def provisional(
    at: int,
    seeds: Sequence[int] = SEEDS,
    tolerances: Optional[Mapping[str, float]] = None,
    escalations: int = 1,
) -> Rule:
    """Every seed must train (its update counter moves) and end inside every
    query's interval. There is no vote. The row must also have been able to
    fail: before training, at least one seed reads some query outside its
    interval (a control on the row, not on each seed, so a greedy policy
    that starts right on some seeds can still pass). A row that
    could not have failed is ``not_tested``, not a catch.

    A finite seed outside is escalated before the row is flagged: trained
    again at twice the budget, up to ``escalations`` times. One that comes
    inside was slow, not wrong, and the report names it; one that stays
    outside is flagged. A reading that is not finite is ``diverged`` at once:
    it is never escalated. A bug that reads a wrong answer reads it at any
    budget."""
    ids = tuple(seeds)
    if not ids:
        raise ValueError("a rule needs at least one seed")

    def rule(queries: Sequence[Query], read_fn: Read) -> Verdict:
        unknown = set(tolerances or {}) - {q.name for q in queries}
        if unknown:
            raise KeyError(f"tolerances for no query: {sorted(unknown)}")
        bounds = [q.interval((tolerances or {}).get(q.name)) for q in queries]
        try:
            start, end, trained = _readings(queries, read_fn, ids, at)
            note = ""
            if trained is not None and trained.any():
                if np.isfinite(np.asarray(end, float)[:, trained]).all():
                    note = _escalate(
                        queries, bounds, read_fn, (ids, trained), end, at, escalations
                    )
        except Unsupported as error:
            return Verdict("not_tested", str(error))
        except Exception as error:  # pylint: disable=broad-exception-caught
            return Verdict("crashed", f"{type(error).__name__}: {error}")
        return _judge(queries, bounds, (start, end), trained, note, ids)

    return rule


def _readings(queries, read_fn: Read, ids, at: int):
    """Each query's readings before and after training, and which seeds'
    update counters moved (None when the agent reports no counter)."""
    n = len(ids)
    before, after = read_fn(ids, 0), read_fn(ids, at)
    start = [_row(before, q.name, n) for q in queries]
    end = [_row(after, q.name, n) for q in queries]
    if UPDATES not in before or UPDATES not in after:
        return start, end, None
    return start, end, _row(after, UPDATES, n) > _row(before, UPDATES, n)


# One return per status, in the order the statuses outrank each other.
def _judge(  # pylint: disable=too-many-return-statements
    queries, bounds, readings, trained, note: str, ids
) -> Verdict:
    start, end = (np.asarray(r, float) for r in readings)
    lines = "\n".join(_line(q, r, b) for q, r, b in zip(queries, end, bounds))
    if trained is None:
        # No counter: it cannot pass, but a wrong reading is still a flag.
        why = (
            "the agent's Readouts carry no `updates` count; the runner needs it,"
            " so that a run that did not train cannot pass"
        )
        if not np.isfinite(end).all():
            return Verdict("diverged", f"a reading is not finite; {why}\n{lines}")
        if not _within(end, bounds).all():
            return Verdict("flagged", f"a reading is outside; {why}\n{lines}")
        return Verdict("not_tested", f"{why}\n{lines}")
    # A run that did not train says nothing about what follows.
    if not trained.any():
        why = "no update counter moved: is a rollout or warm-up longer than the budget?"
        return Verdict("not_tested", f"{why}\n{lines}")
    if not np.isfinite(end[:, trained]).all():
        return Verdict("diverged", f"a reading is not finite\n{lines}")
    within = _within(end, bounds)
    idle = [ids[i] for i in np.flatnonzero(~trained)]
    idle_note = f"\nseeds {idle} did not train: no verdict on them" if idle else ""
    report = (
        f"{int(within[trained].sum())} of {int(trained.sum())} trained seeds within"
    )
    report += f"{note}{idle_note}\n{lines}"
    if not within[trained].all():
        return Verdict("flagged", report)
    if idle:
        return Verdict("not_tested", report)
    if not np.isfinite(start).all():
        return Verdict(
            "not_tested", f"a reading before training is not finite\n{report}"
        )
    if not np.any(~_within_each(start, bounds)):
        return Verdict("not_tested", f"it could not have failed\n{report}")
    return Verdict("passed", report)


def _row(readings: Readings, name: str, n: int) -> np.ndarray:
    return np.asarray(readings[name], float).reshape(n)


def _within_each(readings: Sequence[np.ndarray], bounds) -> np.ndarray:
    return np.array([(lo <= r) & (r <= hi) for r, (lo, hi) in zip(readings, bounds)])


def _within(readings: Sequence[np.ndarray], bounds) -> np.ndarray:
    return np.all(_within_each(readings, bounds), axis=0)


def _escalate(queries, bounds, read_fn: Read, seeds, end, at: int, times: int) -> str:
    """Retrain the trained seeds outside at twice the budget, up to ``times``
    times, writing their new readings into ``end``; say which came inside.
    ``seeds`` is the seed ids and which of them trained."""
    ids, trained = seeds
    note, budget = "", at
    for _ in range(times):
        within = _within(end, bounds) | ~trained
        if within.all():
            break
        budget *= 2
        slow = tuple(seed for seed, ok in zip(ids, within) if not ok)
        again = read_fn(slow, budget)
        for k, q in enumerate(queries):
            redo = _row(again, q.name, len(slow))
            for j, seed in enumerate(slow):
                end[k][ids.index(seed)] = redo[j]
        if not np.isfinite(np.asarray(end, float)[:, trained]).all():
            break  # diverged on the retry: judged as such
        now = _within(end, bounds) | ~trained
        cleared = [ids[i] for i in np.flatnonzero(~within & now)]
        if cleared:
            note += f"\nseeds {cleared} came inside at {budget} steps: slow, not wrong"
    return note


def _line(q: Query, readings: np.ndarray, bounds: tuple[float, float]) -> str:
    median = float(np.median(readings))
    text = describe(q, median, bounds=bounds).replace("; read", "; median", 1)
    return f"{text}; readings {readings.round(3)}"


def run(probe: Probe, agent: Agent, rule: Optional[Rule] = None) -> Verdict:
    """One probe through ``agent``, judged by ``rule`` (``provisional`` at the
    probe's budget by default)."""
    rule = rule or provisional(at=probe.budget)
    return rule(probe.queries, reader(probe, agent))


def run_ladder(
    agent: Agent,
    probes: Sequence[str] = LADDER + CONTINUOUS_LADDER,
    seeds: Sequence[int] = SEEDS,
    budgets: Optional[Mapping[str, int]] = None,
) -> Report:
    """Every probe in ``probes`` (by default both ladders, ``LADDER`` then
    ``CONTINUOUS_LADDER``; ``saturation`` runs only when named), in order, on
    every seed of ``seeds`` (by default ``SEEDS``, 0 to 7), each at its
    default budget unless ``budgets`` names another. A
    probe the agent cannot run (an action space it lacks, a readout it does
    not give) is ``not_tested``."""
    if isinstance(probes, str):  # one id, not its characters
        probes = (probes,)
    unknown = set(budgets or {}) - set(probes)
    if unknown:
        raise KeyError(f"budgets for no probe in this ladder: {sorted(unknown)}")
    rows = []
    for probe_id in probes:
        probe = get_probe(probe_id)
        at = (budgets or {}).get(probe_id, probe.budget)
        rows.append((probe_id, run(probe, agent, provisional(at, seeds))))
    return Report(rows)


def prove(probe: Probe, agent: Agent, fault: Fault, rule: Rule) -> Proof:
    """Run the probe healthy and with ``fault``, judged by one rule against
    the probe's own answers: the fault cannot move what it is judged by."""
    healthy = rule(probe.queries, reader(probe, agent))
    faulted = rule(probe.queries, reader(probe, agent, fault.settings))
    return Proof(probe.id, fault.id, healthy, faulted)
