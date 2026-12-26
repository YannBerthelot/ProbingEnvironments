"""The update checks on a reference agent: each configuration passes when
correct, and each planted bug flags the check for the mechanism it breaks.

Contract (the checks' specification and the papers ``Spec.source`` cites;
the reference agent in ``reference_sac.py`` is written from the same papers):
- A correct SAC, REDQ, TQC and CrossQ each pass every check that applies to
  them. SAC leaves none untested: the reference agent offers every setting
  the checks vary. CrossQ skips only what its spec rules out (no target
  network, no n-step setting, rows tied by batch statistics).
- Each bug in ``reference_sac.FAULTS`` (on SAC) and ``ALGORITHM_FAULTS``
  breaks one named mechanism, and the check for that mechanism must be
  flagged. The pairs in ``MUST_FLAG`` were written from the mechanisms
  before the first run. Every check is flagged by some bug, so making any
  check always pass fails a test (TESTING.md's two-edit test).
- At gamma 0.99, with no gamma variant, a correct SAC still passes and one
  that discounts twice is still flagged: the tolerance never reaches half the
  distance to a named wrong answer.
- A correct SAC run in float32 passes: equality checks use the dtype's
  rounding.
- An adaptor whose runs do not repeat gets no verdict.
- Acceptance (the owner's): the catch rate on the planted bugs is 1.

The module is medium: each configuration's pass takes a few seconds on CPU.
"""

import pytest
from reference_sac import ALGORITHM_FAULTS, ALGORITHMS, FAULTS, ReferenceSAC

from probing_environments import canaries
from probing_environments.canaries import Run

pytestmark = pytest.mark.medium

MUST_FLAG = {
    "bootstraps_through_termination": "discount.terminated",
    "truncation_ends_the_return": "discount.truncated",
    "discounts_twice": "discount.live",
    "reward_unscaled": "discount.live",
    "ignores_row_discount": "discount.n_step",
    "no_entropy_in_target": "entropy.target",
    "entropy_added_to_target": "entropy.target",
    "entropy_on_terminated_rows": "entropy.terminated",
    "log_prob_without_tanh": "entropy.target",
    "log_prob_not_summed": "entropy.target",
    "max_of_critics": "combine.min",
    "mean_of_critics": "combine.min",
    "per_critic_targets": "combine.min",
    "target_reads_obs": "next_state.live",
    "actor_reads_old_critics": "actor_reads",
    "actor_never_steps": "trains.actor@1",
    "critic_never_steps": "trains.critic@1",
    "temperature_never_steps": "trains.temperature@1",
    "nan_gradient": "trains.finite",
    "temperature_sign": "temperature.narrow",
    "fixed_alpha_still_steps": "temperature.fixed",
    "targets_copied": "trains.polyak",
    "rows_broadcast": "rows_mix",
    "critic_reads_raw_obs": "normalised_inputs.critic",
    "actor_reads_raw_obs": "normalised_inputs.actor",
}
ALGORITHM_MUST_FLAG = {
    ("TQC", "no_atoms_dropped"): "combine.truncated",
    ("REDQ", "actor_reads_stepped_critics"): "actor_reads",
    ("CrossQ", "actor_steps_every_update"): "trains.actor@1",
}
CROSSQ_SKIPS = {"trains.polyak", "discount.n_step", "next_state.terminated", "rows_mix"}


@pytest.fixture(scope="module")
def healthy():
    return {
        algo: canaries.run_all(ReferenceSAC(algorithm=algo), canaries.SPECS[algo])
        for algo in ALGORITHMS
    }


@pytest.fixture(scope="module")
def faulted():
    return {f: canaries.run_all(ReferenceSAC(f), canaries.SAC) for f in FAULTS}


def _not_passed(results):
    return [
        (r.name, r.status, r.measured, r.expected)
        for r in results
        if r.status != "passed"
    ]


def test_a_correct_sac_passes_every_check_and_none_is_skipped(healthy):
    assert not _not_passed(healthy["SAC"])
    assert {r.name.split(".")[0].split("@")[0] for r in healthy["SAC"]} == {
        "trains", "discount", "entropy", "combine", "next_state", "rows_mix",
        "actor_reads", "temperature", "normalised_inputs",
    }  # fmt: skip


@pytest.mark.parametrize("algo", ["REDQ", "TQC"])
def test_a_correct_redq_and_tqc_pass_every_check(algo, healthy):
    assert not _not_passed(healthy[algo])


def test_a_correct_crossq_passes_and_skips_only_what_its_spec_rules_out(healthy):
    skipped = {r.name for r in healthy["CrossQ"] if r.status == "not_tested"}
    assert skipped == CROSSQ_SKIPS
    assert not [x for x in _not_passed(healthy["CrossQ"]) if x[0] not in CROSSQ_SKIPS]


def test_every_planted_bug_has_a_check_it_must_flag():
    assert set(MUST_FLAG) == set(FAULTS)
    assert {f for _, f in ALGORITHM_MUST_FLAG} == {
        f for faults in ALGORITHM_FAULTS.values() for f in faults
    }


@pytest.mark.parametrize("fault", sorted(MUST_FLAG))
def test_a_planted_bug_flags_the_check_for_its_mechanism(fault, faulted):
    status = {r.name: r.status for r in faulted[fault]}
    assert status[MUST_FLAG[fault]] == "flagged", status


@pytest.mark.parametrize("algo, fault", sorted(ALGORITHM_MUST_FLAG))
def test_a_bug_only_another_configuration_shows_is_flagged(algo, fault):
    results = canaries.run_all(
        ReferenceSAC(fault, algorithm=algo), canaries.SPECS[algo]
    )
    status = {r.name: r.status for r in results}
    assert status[ALGORITHM_MUST_FLAG[(algo, fault)]] == "flagged", status


def test_every_check_is_flagged_by_some_planted_bug(healthy, faulted):
    names = {r.name for r in healthy["SAC"]}
    flagged = {
        r.name for results in faulted.values() for r in results if r.status == "flagged"
    }
    assert names <= flagged, names - flagged


def test_no_planted_bug_crashes_a_check(faulted):
    crashed = [
        (f, r.name, r.measured)
        for f, rs in faulted.items()
        for r in rs
        if r.status == "crashed"
    ]
    assert not crashed


def test_the_catch_rate_on_the_planted_bugs_is_one(healthy, faulted):
    outcomes = canaries.score(healthy["SAC"], faulted)
    assert canaries.catch_rate(outcomes) == 1.0, outcomes


def test_at_gamma_099_without_a_gamma_variant_the_cap_still_separates_gamma_squared():
    correct = canaries.run_all(
        ReferenceSAC(gamma=0.99, gamma_variant=False), canaries.SAC
    )
    assert not _not_passed(correct)
    twice = canaries.run_all(
        ReferenceSAC("discounts_twice", gamma=0.99, gamma_variant=False), canaries.SAC
    )
    assert {r.name: r.status for r in twice}["discount.live"] == "flagged"


def test_a_correct_sac_in_float32_passes_every_check():
    assert not _not_passed(canaries.run_all(ReferenceSAC(x64=False), canaries.SAC))


def test_an_adaptor_whose_runs_do_not_repeat_gets_no_verdict():
    class Drifting(ReferenceSAC):
        calls = 0

        def run(self, run):
            Drifting.calls += 1
            steps = super().run(run)
            steps[0].grads[0].flat[0] += Drifting.calls  # noise between calls
            return steps

    (result,) = canaries.run_all(Drifting(), canaries.SAC)
    assert (result.name, result.status) == ("repeatable", "not_tested")


def test_two_runs_of_one_call_read_the_same_gradients():
    a, b = (ReferenceSAC().run(Run())[0].grads[0].flat for _ in range(2))
    assert (a == b).all()


def test_an_adaptor_that_raises_is_crashed_not_an_error():
    class Broken(ReferenceSAC):
        def run(self, run):
            raise RuntimeError("no such layer")

    (result,) = canaries.run_all(Broken(), canaries.SAC)
    assert result.status == "crashed" and "no such layer" in result.measured
