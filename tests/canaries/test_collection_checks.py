"""The collection canaries on a reference collector: the correct one passes
every check, and each planted bug flags the check for the mechanism it
breaks (the pairs in ``reference_collector.FAULTS``, written from the
mechanisms before the first run). Small: no JAX, no training.
"""

import pytest
from reference_collector import FAULTS, ReferenceCollector

from probing_environments import canaries


def test_a_correct_collector_passes_every_check():
    results = canaries.run_collect(ReferenceCollector())
    assert [(r.name, r.measured) for r in results if r.status != "passed"] == []
    assert len(results) == 15


@pytest.mark.parametrize("fault", sorted(FAULTS))
def test_a_planted_bug_flags_the_check_for_its_mechanism(fault):
    status = {r.name: r.status for r in canaries.run_collect(ReferenceCollector(fault))}
    assert status[FAULTS[fault]] == "flagged", status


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
