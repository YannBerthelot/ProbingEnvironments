"""The probes' answers, readouts and reports.

Contract (the probes' docstrings and README, derived by hand):
- value-loss: V = 1. backprop: V(0) = 0, V(1) = 1. discounting at gamma g:
  V(0) = g, V(1) = 1. memory: V(middle) = the first observation.
  advantage: P(action 0) >= 0.9. coupling: P(matching action) >= 0.9 and
  V = 1. coupling-continuous: the action takes the observation's sign and V
  lies in [0.8, 1.1]. advantage-continuous: action >= 0.9; saturation >= 0.98.
- The same answers come out of each environment's table (``values``).
- ``check`` passes inside every interval, flags outside and names the
  nearest wrong answer, reports ``diverged`` for a non-finite reading and
  ``not_tested`` for a missing readout. An action is judged after clipping to
  [-1, 1]; an output of more than one number is an error.
- ``raise_on_failure`` raises ``ProbeFailure`` (an ``AssertionError``) on
  flagged, diverged and crashed, ``ProbeSkipped`` on not_tested.
"""

import inspect
import unittest

import numpy as np
import pytest

import probing_environments as pe
from probing_environments import specs
from probing_environments.results import Report, Verdict


def critic(table):
    return lambda obs: table[float(obs[0])]


@pytest.mark.parametrize(
    "probe_id, gamma, values",
    [
        ("value-loss", 0.5, {1.0: 1.0}),
        ("backprop", 0.5, {0.0: 0.0, 1.0: 1.0}),
        ("discounting", 0.8, {0.0: 0.8, 1.0: 1.0}),
        ("discounting", 0.62, {0.0: 0.62, 1.0: 1.0}),
        ("value-loss-continuous", 0.5, {1.0: 1.0}),
        ("discounting-continuous", 0.8, {0.0: 0.8, 1.0: 1.0}),
    ],
)
def test_hand_values_pass_and_agree_with_the_table(probe_id, gamma, values):
    probe = pe.probe(probe_id, gamma)
    assert probe.check(value=critic(values)).status == "passed"
    solved = probe.spec.values(gamma)
    for o, v in values.items():
        assert solved[probe.spec.obs.index(o)] == pytest.approx(v)


def test_memory_answers_are_the_first_observation():
    probe = pe.probe("memory")
    assert probe.check(memory=lambda seq: [0.0, float(seq[0, 0])]).status == "passed"
    assert probe.check(memory=lambda seq: [0.0, 0.5]).status == "flagged"
    assert specs.MEMORY.values(0.5)[[2, 3]].tolist() == [0.0, 1.0]


def test_no_discount_is_flagged_and_named_on_discounting():
    got = pe.probe("discounting").check(value=critic({0.0: 1.0, 1.0: 1.0}))
    assert got.status == "flagged"
    assert "'no discount'" in got.report and "discounting" in got.report


@pytest.mark.parametrize(
    "probs, status",
    [([0.95, 0.05], "passed"), ([0.9, 0.1], "passed"), ([0.6, 0.4], "flagged")],
)
def test_advantage_needs_action_0_above_0_9(probs, status):
    assert pe.probe("advantage").check(policy=lambda obs: probs).status == status


def test_coupling_needs_the_matching_action_and_v_1():
    good = pe.probe("coupling").check(
        policy=lambda obs: [1.0, 0.0] if obs[0] == 0 else [0.0, 1.0],
        value=lambda obs: 1.0,
    )
    blind = pe.probe("coupling").check(
        policy=lambda obs: [0.5, 0.5], value=lambda obs: 0.5
    )
    assert (good.status, blind.status) == ("passed", "flagged")
    assert "actor ignores the observation" in blind.report


@pytest.mark.parametrize(
    "act, status",
    [
        (lambda o: o, "passed"),
        (lambda o: 3 * o, "passed"),
        (lambda o: -o, "flagged"),
        (lambda o: 0 * o, "flagged"),
    ],
)
def test_coupling_continuous_needs_the_sign_judged_after_clipping(act, status):
    got = pe.probe("coupling-continuous").check(action=act, value=lambda o: 0.9)
    assert got.status == status


@pytest.mark.parametrize(
    "probe_id, reading, status",
    [
        ("advantage-continuous", 0.95, "passed"),
        ("saturation", 0.95, "flagged"),
        ("saturation", 0.99, "passed"),
    ],
)
def test_saturation_asks_more_of_the_same_environment(probe_id, reading, status):
    assert pe.probe(probe_id).check(action=lambda o: reading).status == status
    assert pe.probe("saturation").budget == 50_000


def test_a_non_finite_reading_diverged_and_a_missing_readout_is_not_tested():
    probe = pe.probe("value-loss")
    assert probe.check(value=lambda o: np.nan).status == "diverged"
    assert probe.check(policy=lambda o: [1.0]).status == "not_tested"


def test_an_output_of_two_numbers_is_an_error_not_a_broadcast():
    with pytest.raises(ValueError, match="one number"):
        pe.probe("value-loss").check(value=lambda o: np.ones(2))


def test_failures_raise_assertion_errors_and_skips_skip():
    with pytest.raises(AssertionError):
        Verdict("flagged", "x").raise_on_failure()
    with pytest.raises(unittest.SkipTest):
        Verdict("not_tested", "x").raise_on_failure()
    with pytest.raises(AssertionError):
        Verdict("not_tested", "x").raise_on_failure(strict=True)
    Verdict("passed", "x").raise_on_failure()


def test_a_report_names_the_first_failure_as_the_place_to_start():
    report = Report(
        [
            ("value-loss", Verdict("passed", "")),
            ("backprop", Verdict("flagged", "")),
            ("coupling", Verdict("crashed", "")),
        ]
    )
    assert not report.passed and report.first_failure() == "backprop"
    assert "Start with backprop" in str(report)
    with pytest.raises(pe.ProbeFailure):
        report.raise_on_failure()


def test_an_unknown_probe_lists_the_valid_ids():
    with pytest.raises(KeyError, match="value-loss"):
        pe.probe("discount")


def test_every_ladder_probe_exists_and_each_env_has_one_id():
    assert set(pe.LADDER + pe.CONTINUOUS_LADDER) <= set(pe.ids())
    assert {pe.probe(i).spec.id for i in pe.LADDER} == {s.id for s in specs.DISCRETE}


# --- review fixes, 2026-12-26 ----------------------------------------------------


@pytest.mark.parametrize("probe_id", list(pe.ids()))
@pytest.mark.parametrize("gamma", [0.0, 1.0, 1.5])
def test_every_probe_refuses_a_gamma_outside_zero_one(probe_id, gamma):
    with pytest.raises(ValueError, match="gamma"):
        pe.probe(probe_id, gamma)


@pytest.mark.parametrize(
    "probs", [0.95, [0.92, 0.92], [0.95, 0.0], [1.2, -0.2], [0.95, 0.03, 0.02]]
)
def test_a_policy_that_is_not_one_probability_per_action_is_an_error(probs):
    with pytest.raises(ValueError, match="one probability per action"):
        pe.probe("advantage").check(policy=lambda obs: probs)


def test_a_policy_with_nan_is_diverged_not_a_choice():
    got = pe.probe("advantage").check(policy=lambda obs: [np.nan, np.nan])
    assert got.status == "diverged"


def test_a_memory_readout_must_give_one_value_per_observation():
    with pytest.raises(ValueError, match="one value per observation"):
        pe.probe("memory").check(memory=lambda seq: [1.0])


def test_coupling_continuous_bounds_the_value_from_above():
    # 0.6 accepted any V >= 0.8, so V = 100 (a bootstrap past the end) passed.
    got = pe.probe("coupling-continuous").check(
        action=lambda o: o, value=lambda o: 100.0
    )
    assert got.status == "flagged"


def test_discounting_names_the_ignored_done_mask_on_v0():
    g = 0.8
    reading = {0.0: g / (1 - g**2), 1.0: 1 / (1 - g**2)}
    got = pe.probe("discounting").check(value=critic(reading))
    assert "nearest 'done mask ignored'" in got.report.splitlines()[1]


def test_a_report_that_tested_nothing_fails_never_skips():
    # A skip leaves pytest green; a ladder that tested nothing must not.
    with pytest.raises(pe.ProbeFailure, match="no probe was tested"):
        Report(
            [("memory", Verdict("not_tested", "no memory readout"))]
        ).raise_on_failure()
    Report(
        [("value-loss", Verdict("passed", "")), ("memory", Verdict("not_tested", ""))]
    ).raise_on_failure()  # something was tested and nothing failed


def test_the_default_ladder_runs_both_action_spaces():
    default = inspect.signature(pe.run_ladder).parameters["probes"].default
    assert tuple(default) == pe.LADDER + pe.CONTINUOUS_LADDER
    assert "saturation" not in default


def test_run_ladder_refuses_a_budget_for_no_probe():
    with pytest.raises(KeyError, match="value_loss"):
        pe.run_ladder(object(), ["value-loss"], budgets={"value_loss": 10})


class Recording:
    """A fake agent: exact answers after training, and a log of what it was
    asked to train."""

    def __init__(self):
        self.asked = []

    def train(self, task):
        self.asked.append((task.probe.id, task.seed, task.budget, task.gamma))
        values, obs = task.probe.spec.values(task.gamma), task.probe.spec.obs
        return pe.Readouts(
            value=lambda o: values[obs.index(float(o[0]))] if task.budget else 0.0,
            updates=task.budget,
        )


def test_run_ladder_trains_these_seeds_at_these_budgets_before_and_after():
    agent = Recording()
    report = pe.run_ladder(
        agent, ["value-loss", "backprop"], seeds=(3, 5), budgets={"backprop": 77}
    )
    assert report.passed, report
    assert set(agent.asked) == {
        ("value-loss", 3, 0, 0.5),
        ("value-loss", 5, 0, 0.5),
        ("value-loss", 3, 2000, 0.5),
        ("value-loss", 5, 2000, 0.5),
        ("backprop", 3, 0, 0.5),
        ("backprop", 5, 0, 0.5),
        ("backprop", 3, 77, 0.5),
        ("backprop", 5, 77, 0.5),
    }


def test_run_ladder_takes_one_probe_id_as_a_string():
    report = pe.run_ladder(Recording(), "value-loss", seeds=(0,))
    assert [p for p, _ in report.rows] == ["value-loss"] and report.passed
