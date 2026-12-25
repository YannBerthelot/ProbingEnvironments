"""The runner through a real library: Stable-Baselines3.

Contract (the README and ``adaptors/sb3.py``): with settings whose rollout
fits the budget, a correct PPO passes the discrete ladder but memory, which
it cannot run (``not_tested``); DQN and SAC pass their value-loss probe; and
``prove`` shows that discounting catches PPO trained at gamma 1, with no
edit to SB3. One seed each keeps the module in the medium tier; the release
runs the default eight. The settings were fixed before the first run: the
existing tests' n_steps 32 and learning rate 1e-3.
"""

import pytest
import torch
from stable_baselines3 import DQN, PPO, SAC

import probing_environments as pe
from probing_environments.adaptors import SB3
from probing_environments.adaptors.sb3 import readouts
from probing_environments.faults import no_discount

pytestmark = pytest.mark.medium
ONE = (0,)


def test_ppo_passes_the_ladder_but_memory_which_it_cannot_run():
    report = pe.run_ladder(SB3(PPO, n_steps=32, learning_rate=1e-3), seeds=ONE)
    status = {probe: v.status for probe, v in report.rows}
    assert status.pop("memory") == "not_tested", report
    assert set(status.values()) == {"passed"}, report


def test_dqn_and_sac_pass_their_value_loss_probe():
    dqn = SB3(DQN, learning_starts=100, target_update_interval=100, learning_rate=1e-3)
    sac = SB3(SAC, learning_starts=100, learning_rate=1e-3)
    report = pe.run_ladder(dqn, ["value-loss"], ONE)
    assert report.passed, report
    report = pe.run_ladder(
        sac, ["value-loss-continuous"], ONE, budgets={"value-loss-continuous": 1000}
    )
    assert report.passed, report


def test_an_algorithm_without_the_action_space_is_not_tested():
    report = pe.run_ladder(SB3(DQN), ["advantage-continuous"], ONE)
    assert report.rows[0][1].status == "not_tested"


def test_ppo_proves_discounting_catches_no_discount():
    agent = SB3(PPO, n_steps=32, learning_rate=1e-3)
    got = pe.prove(
        pe.probe("discounting"), agent, no_discount, pe.provisional(2000, ONE)
    )
    assert got.healthy.status == "passed", got.healthy.report
    assert got.faulted.status == "flagged", got.faulted.report
    assert "no discount" in got.faulted.report
    assert got.proven


def test_a_setting_the_library_refuses_is_a_crash_not_a_catch():
    probe = pe.probe("discounting")
    got = pe.run(probe, SB3(PPO, not_a_setting=1.0), pe.provisional(1, ONE))
    assert got.status == "crashed" and "not_a_setting" in got.report


def test_a_dqn_whose_q_values_are_nan_reads_as_diverged_not_greedy():
    # 0.6 read argmax over NaN Q-values as action 0, a false pass on advantage.
    model = DQN("MlpPolicy", pe.probe("advantage").gymnasium_env(), device="cpu")
    with torch.no_grad():
        for param in model.policy.q_net.parameters():
            param.fill_(float("nan"))
    got = pe.probe("advantage").check(policy=readouts(model).policy)
    assert got.status == "diverged", got.report


def test_an_untrained_greedy_policy_can_still_pass_advantage():
    # The positive control is per row (the owner's D24): a DQN whose untrained
    # greedy policy already picks action 0 on some seeds can pass.
    dqn = SB3(DQN, learning_starts=100, target_update_interval=100, learning_rate=1e-3)
    report = pe.run_ladder(dqn, ["advantage"], seeds=(0, 1, 2, 3))
    assert report.passed, report
