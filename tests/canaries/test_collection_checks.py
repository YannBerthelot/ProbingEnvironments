"""The collection canaries on a reference collector: the correct one passes
every check, and each planted bug flags the check for the mechanism it
breaks (the pairs in ``reference_collector.FAULTS``, written from the
mechanisms before the first run). Small: no JAX, no training.
"""

import dataclasses

import numpy as np
import pytest
from reference_collector import FAULTS, ReferenceCollector

from probing_environments import canaries


def test_a_correct_collector_passes_every_check():
    results = canaries.run_collect(ReferenceCollector())
    assert [(r.name, r.measured) for r in results if r.status != "passed"] == []
    assert len(results) == 17


@pytest.mark.parametrize("fault", sorted(FAULTS))
def test_a_planted_bug_flags_the_check_for_its_mechanism(fault):
    status = {r.name: r.status for r in canaries.run_collect(ReferenceCollector(fault))}
    assert status[FAULTS[fault]] == "flagged", status


def test_every_check_is_flagged_by_some_planted_bug():
    # Each check must be able to fail: making any one of them always pass
    # leaves some planted bug uncaught (TESTING.md's two-edit test).
    names = {r.name for r in canaries.run_collect(ReferenceCollector())}
    flagged = {
        r.name
        for f in FAULTS
        for r in canaries.run_collect(ReferenceCollector(f))
        if r.status == "flagged"
    }
    assert names <= flagged, names - flagged


def test_a_box_given_as_per_dimension_arrays_is_read():
    class ArrayBox(ReferenceCollector):
        def step(self, setup, uniform=False, policy=None):
            step = super().step(setup, uniform, policy)
            low, high = step.box
            return dataclasses.replace(step, box=(np.full(2, low), np.full(2, high)))

    assert all(r.status == "passed" for r in canaries.run_collect(ArrayBox()))


def test_a_box_that_differs_per_dimension_is_unscaled_per_component():
    class Wide(ReferenceCollector):
        def step(self, setup, uniform=False, policy=None):
            step = super().step(setup, uniform, policy)
            if setup != "plain":
                return step
            low, high = np.array([-1.0, -3.0]), np.array([1.0, 3.0])
            executed = low + (step.stored["action"] + 1) / 2 * (high - low)
            return dataclasses.replace(step, executed=executed, box=(low, high))

    status = {r.name: r.status for r in canaries.run_collect(Wide())}
    assert status["collect.row_action"] == "passed"


def test_an_ends_set_up_without_running_returns_skips_only_the_episode_checks():
    class Fresh(ReferenceCollector):
        def step(self, setup, uniform=False, policy=None):
            step = super().step(setup, uniform, policy)
            zero = np.zeros_like(step.running[0])
            return dataclasses.replace(step, running=(zero, step.running[1]))

    status = {r.name: r.status for r in canaries.run_collect(Fresh())}
    episode = {n for n in status if n.startswith("collect.episode_")}
    assert {status[n] for n in episode} == {"not_tested"} and len(episode) == 3
    assert status["collect.row_next_obs"] == status["collect.row_reward"] == "passed"


def test_every_planted_bug_is_caught():
    healthy = canaries.run_collect(ReferenceCollector())
    faulted = {f: canaries.run_collect(ReferenceCollector(f)) for f in FAULTS}
    assert canaries.catch_rate(canaries.score(healthy, faulted)) == 1.0


def test_a_setup_whose_ends_did_not_happen_is_not_tested():
    class NoEnds(ReferenceCollector):
        def step(self, setup, uniform=False, policy=None):
            step = super().step(setup, uniform, policy)
            if setup == "ends":
                step.env["truncated"][1] = False
            return step

    assert canaries.run_collect(NoEnds())[-1].status == "not_tested"


def test_a_collector_that_raises_is_crashed():
    class Broken:
        def step(self, setup, uniform=False, policy=None):
            raise RuntimeError("no such set-up")

    (result,) = canaries.run_collect(Broken())
    assert result.status == "crashed" and "no such set-up" in result.measured
