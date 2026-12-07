"""The update checks on a reference SAC: healthy passes, each planted bug is
flagged by the check for the mechanism it breaks.

Contract (the checks' specification, Haarnoja et al. 2018b, Algorithm 1 and
eq. 5, 6, 7, 18; the reference agent in ``reference_sac.py`` is written from
the same paper):
- A correct SAC passes every update check, and none is left untested: the
  reference agent offers every setting the checks vary.
- Each bug in ``reference_sac.FAULTS`` breaks one named mechanism, and the
  check for that mechanism must be flagged. The pairs in ``MUST_FLAG`` were
  written from the mechanisms before the first run.
- Acceptance (the owner's): the catch rate on the planted bugs is 1.

The module is medium: the healthy pass takes a few seconds on CPU.
"""

import pytest
from reference_sac import FAULTS, ReferenceSAC

from probing_environments import canaries

pytestmark = pytest.mark.medium

MUST_FLAG = {
    "bootstraps_through_termination": "discount.terminated",
    "truncation_ends_the_return": "discount.truncated",
    "discounts_twice": "discount.live",
    "reward_unscaled": "discount.live",
    "ignores_row_discount": "discount.n_step",
    "no_entropy_in_target": "entropy.target",
    "entropy_added_to_target": "entropy.target",
    "log_prob_without_tanh": "entropy.target",
    "log_prob_not_summed": "entropy.target",
    "max_of_critics": "combine.min",
    "mean_of_critics": "combine.min",
    "actor_reads_old_critics": "actor_reads",
    "actor_never_steps": "trains.actor@1",
    "temperature_sign": "temperature.narrow",
    "fixed_alpha_still_steps": "temperature.fixed",
    "targets_copied": "trains.polyak",
    "rows_broadcast": "rows_mix",
    "critic_reads_raw_obs": "normalised_inputs.critic",
}


@pytest.fixture(scope="module")
def healthy():
    return canaries.run_all(ReferenceSAC(), canaries.SAC)


@pytest.fixture(scope="module")
def faulted():
    return {f: canaries.run_all(ReferenceSAC(f), canaries.SAC) for f in FAULTS}


def test_a_correct_sac_passes_every_check_and_none_is_skipped(healthy):
    not_passed = [
        (r.name, r.status, r.measured, r.expected)
        for r in healthy
        if r.status != "passed"
    ]
    assert not not_passed
    assert {r.name.split(".")[0].split("@")[0] for r in healthy} == {
        "trains", "discount", "entropy", "combine", "next_state", "rows_mix",
        "actor_reads", "temperature", "normalised_inputs",
    }  # fmt: skip


def test_every_planted_bug_has_a_check_it_must_flag():
    assert set(MUST_FLAG) == set(FAULTS)


@pytest.mark.parametrize("fault", sorted(MUST_FLAG))
def test_a_planted_bug_flags_the_check_for_its_mechanism(fault, faulted):
    status = {r.name: r.status for r in faulted[fault]}
    assert status[MUST_FLAG[fault]] == "flagged", status


def test_no_planted_bug_crashes_a_check(faulted):
    crashed = [
        (f, r.name, r.measured)
        for f, rs in faulted.items()
        for r in rs
        if r.status == "crashed"
    ]
    assert not crashed


def test_the_catch_rate_on_the_planted_bugs_is_one(healthy, faulted):
    outcomes = canaries.score(healthy, faulted)
    assert canaries.catch_rate(outcomes) == 1.0, outcomes


def test_two_runs_of_one_call_read_the_same_gradients():
    # The checks compare runs with each other, so a run must be repeatable.
    a, b = (ReferenceSAC().run(canaries.Run())[0].grads[0].flat for _ in range(2))
    assert (a == b).all()
