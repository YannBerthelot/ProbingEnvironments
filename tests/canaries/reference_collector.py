"""A small off-policy collector written from its specification, as the
collection canaries' test fixture, with switchable planted bugs.

The specification is SB3's off-policy collection (``collect_rollouts`` and
``_store_transition``) and Gymnasium's vector API: one step per env per
call; a uniform warm-up draw per action component; a tanh-squashed Gaussian
sample in [-1, 1], rescaled to the env's box, with the [-1, 1] action
stored; each env's own reward and flags in its replay row; on truncation,
the final observation stored as s'; independent resets; and episode returns
as Gymnasium's RecordEpisodeStatistics keeps them.
"""

import numpy as np

from probing_environments.canaries.collection import CollectStep

FAULTS = {
    "counter_counts_calls": "collect.counter",
    "warmup_shares_one_draw": "collect.warmup_independent",
    "acts_with_the_mean": "collect.samples",
    "box_not_rescaled": "collect.box_high",
    "stores_the_box_action": "collect.stored_units_high",
    "rows_shifted_across_envs": "collect.row_reward",
    "truncation_stored_as_termination": "collect.row_terminated",
    "stores_the_reset_obs": "collect.truncated_next_obs",
    "envs_reset_alike": "collect.resets_independent",
    "return_kept_after_truncation": "collect.episode_restart",
    "last_reward_left_out": "collect.episode_return",
    "stores_a_second_sample": "collect.row_action",
    "stores_the_pre_step_obs": "collect.row_next_obs",
    "truncation_flag_dropped": "collect.row_truncated",
    "running_return_not_updated": "collect.episode_running",
    "low_edge_clipped_to_minus_one": "collect.box_low",
    "stores_low_actions_unscaled": "collect.stored_units_low",
}
SETUPS = {  # (envs, box, the step at which each env terminates or truncates)
    "plain": (4, (-1.0, 1.0), [None] * 4),
    "box": (2, (-2.0, 2.0), [None] * 2),
    "ends": (3, (-1.0, 1.0), ["terminated", "truncated", None]),
}
OBS = 3


class Walk:
    """A random walk paying -|action|^2 / 10, plus a little noise from its own
    generator; it ends where the set-up says, on the first step."""

    def __init__(self, box, end, seed):
        self.box, self.end = box, end
        self.rng = np.random.default_rng(seed)

    def reset(self):
        return self.rng.normal(size=OBS)

    def step(self, action):
        obs = self.rng.normal(size=OBS)
        reward = -0.1 * float(np.sum(action**2)) + 0.01 * self.rng.normal()
        return obs, reward, self.end == "terminated", self.end == "truncated"


class ReferenceCollector:
    def __init__(self, fault=None):
        assert fault is None or fault in FAULTS, fault
        self.fault = fault

    def step(self, setup, uniform=False, policy=None):
        fault, rng = self.fault, np.random.default_rng(7)
        n, box, ends = SETUPS[setup]
        seeds = [0] * n if fault == "envs_reset_alike" else range(100, 100 + n)
        envs = [Walk(box, end, s) for end, s in zip(ends, seeds)]
        obs = np.stack([e.reset() for e in envs])
        low, high = box
        timestep, running = 10, np.array([0.3, 0.5, 0.7, 0.9][:n])
        # The action in the policy's [-1, 1] units, then rescaled to the box.
        if uniform:
            raw = rng.uniform(
                -1, 1, (1, 1) if fault == "warmup_shares_one_draw" else (n, 2)
            )
            raw = np.broadcast_to(raw, (n, 2))
        else:
            mean, log_std = policy
            noise = 0.0 if fault == "acts_with_the_mean" else rng.normal(size=(n, 2))
            raw = np.broadcast_to(np.tanh(mean + np.exp(log_std) * noise), (n, 2))
        executed = (
            raw if fault == "box_not_rescaled" else low + (raw + 1) / 2 * (high - low)
        )
        if fault == "low_edge_clipped_to_minus_one":
            executed = np.maximum(executed, -1.0)
        out = [e.step(a) for e, a in zip(envs, executed)]
        nxt, reward = np.stack([o[0] for o in out]), np.array([o[1] for o in out])
        term, trunc = np.array([o[2] for o in out]), np.array([o[3] for o in out])
        resets = np.stack(
            [e.reset() if t or u else o for e, o, t, u in zip(envs, nxt, term, trunc)]
        )
        stored_next = resets if fault == "stores_the_reset_obs" else nxt
        if fault == "stores_the_pre_step_obs":
            stored_next = obs
        action = executed if fault == "stores_the_box_action" else raw
        if fault == "stores_low_actions_unscaled":
            action = np.where(raw < 0, executed, raw)
        if fault == "stores_a_second_sample" and not uniform:
            action = np.tanh(policy[0] + np.exp(policy[1]) * rng.normal(size=(n, 2)))
        stored = {
            "action": action,
            "reward": (
                np.roll(reward, 1) if fault == "rows_shifted_across_envs" else reward
            ),
            "terminated": (
                term | trunc if fault == "truncation_stored_as_termination" else term
            ),
            "truncated": (
                np.zeros_like(trunc) if fault == "truncation_flag_dropped" else trunc
            ),
            "next_obs": stored_next,
        }
        after = running if fault == "running_return_not_updated" else running + reward
        last = np.where(
            term | trunc, running if fault == "last_reward_left_out" else after, 0.0
        )
        done = term if fault == "return_kept_after_truncation" else term | trunc
        added = 1 if fault == "counter_counts_calls" else n
        return CollectStep(
            executed=executed,
            env={
                "reward": reward,
                "terminated": term,
                "truncated": trunc,
                "next_obs": nxt,
            },
            stored=stored,
            next_obs=resets,
            timestep=(timestep, timestep + added),
            running=(running, np.where(done, 0.0, after)),
            last_return=last,
            box=box,
        )
