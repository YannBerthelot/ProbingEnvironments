"""The canaries' closed forms, scorer and crash handling. No agent, no JAX.

Contract:
- ``log_prob_mean`` and ``log_prob_mean_unit`` are E[log pi(a)] for
  a = tanh(u), u Gaussian per dimension, with
  log pi(a) = log N(u) - sum log(1 - tanh(u)^2) (Haarnoja et al. 2018b,
  appendix C). The tests integrate that definition numerically.
- ``score``: a fault is CAUGHT if a check that passes on the healthy agent is
  flagged with the fault planted; CRASHED if none is and a check crashed;
  MISSED otherwise. ``catch_rate`` is the share caught; a crash is no catch.
- ``run_all``: a check that raises is reported ``crashed``, never passed.
- The package's core needs NumPy only (the owner's decision, 2026-12-07).
"""

import subprocess
import sys

import numpy as np
import pytest

from probing_environments import canaries
from probing_environments.canaries import Result, checks

# Gauss-Hermite: E[f(z)], z ~ N(0, 1), is sum w f(sqrt(2) x) / sqrt(pi).
NODES, WEIGHTS = np.polynomial.hermite.hermgauss(80)


def gaussian_mean(f, mean=0.0, std=1.0):
    return float(np.sum(WEIGHTS * f(mean + std * np.sqrt(2) * NODES)) / np.sqrt(np.pi))


def log_pi_one_dim(u, mean, std):
    log_normal = -0.5 * ((u - mean) / std) ** 2 - np.log(std) - 0.5 * np.log(2 * np.pi)
    return log_normal - np.log(1 - np.tanh(u) ** 2)


def test_the_constant_is_the_gaussian_mean_of_log_cosh():
    integral = gaussian_mean(lambda z: np.log(np.cosh(z)))
    assert checks.E_LOG_COSH == pytest.approx(integral, abs=1e-6)


@pytest.mark.parametrize("dims", [1, 2, 6])
def test_the_unit_policys_expected_log_prob_matches_its_integral(dims):
    integral = dims * gaussian_mean(lambda u: log_pi_one_dim(u, 0.0, 1.0))
    assert checks.log_prob_mean_unit(dims) == pytest.approx(integral, abs=1e-5 * dims)


@pytest.mark.parametrize("mean, log_std", [(0.8, -4.0), (0.0, -4.0), (-0.5, -3.0)])
def test_a_narrow_policys_expected_log_prob_matches_its_integral(mean, log_std):
    std = np.exp(log_std)
    integral = 2 * gaussian_mean(lambda u: log_pi_one_dim(u, mean, std), mean, std)
    # The closed form takes the tanh term at the mean: its error is of order
    # std^2 per dimension, at most 0.0025 at log_std -3.
    assert checks.log_prob_mean(mean, log_std, 2) == pytest.approx(integral, abs=5e-3)


def passed(name):
    return Result(name, "passed")


def flagged(name):
    return Result(name, "flagged")


HEALTHY = [passed("a"), passed("b"), flagged("always_red")]


def test_a_fault_that_flags_a_healthy_check_is_caught():
    assert canaries.score(HEALTHY, {"f": [flagged("a"), passed("b")]}) == {
        "f": "CAUGHT"
    }


def test_a_check_already_flagged_when_healthy_catches_nothing():
    got = canaries.score(
        HEALTHY, {"f": [passed("a"), passed("b"), flagged("always_red")]}
    )
    assert got == {"f": "MISSED"}


def test_a_crash_without_a_flag_is_crashed_not_caught():
    crashed = Result("a", "crashed")
    assert canaries.score(HEALTHY, {"f": [crashed, passed("b")]}) == {"f": "CRASHED"}


def test_a_flag_outranks_a_crash_on_another_check():
    crashed = Result("a", "crashed")
    assert canaries.score(HEALTHY, {"f": [crashed, flagged("b")]}) == {"f": "CAUGHT"}


def test_a_check_that_was_not_tested_catches_nothing():
    got = canaries.score(HEALTHY, {"f": [Result("a", "not_tested"), passed("b")]})
    assert got == {"f": "MISSED"}


def test_the_catch_rate_counts_only_catches():
    outcomes = {"f": "CAUGHT", "g": "CRASHED", "h": "MISSED", "i": "CAUGHT"}
    assert canaries.catch_rate(outcomes) == 0.5


def test_a_catch_rate_needs_a_fault():
    with pytest.raises(ValueError):
        canaries.catch_rate({})


def test_a_check_that_raises_is_reported_crashed_with_its_error():
    def broken(ad, spec):
        raise KeyError("no such group")

    def fine(ad, spec):
        return [passed("fine")]

    got = canaries.run_all(None, canaries.SAC, checks=[broken, fine])

    assert [(r.name, r.status) for r in got] == [
        ("broken", "crashed"),
        ("fine", "passed"),
    ]
    assert "KeyError" in got[0].measured and "no such group" in got[0].measured


def test_every_algorithm_spec_names_its_source():
    assert set(canaries.SPECS) == {"SAC", "REDQ", "TQC", "CrossQ"}
    assert all(spec.source for spec in canaries.SPECS.values())


def test_importing_the_canaries_loads_no_jax_or_torch():
    code = (
        "import sys, probing_environments.canaries;"
        "print([m for m in ('jax', 'torch', 'gymnax', 'flax') if m in sys.modules])"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "[]", out.stdout + out.stderr
