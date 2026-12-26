"""Every environment, in both flavours, against its table and its docs.

Contract (``specs`` and the envs' docstrings; Gymnasium's ``Env`` API;
gymnax 1.0's ``step``):
- The Gymnasium and the gymnax environment of a probe agree with each other
  and with the probe's table, step for step: observation, reward,
  terminated, truncated.
- ``terminated`` and ``truncated`` are never both true; only ``TwoChoiceMDP``
  truncates, at its time limit.
- Every observation lies in the declared observation space; the reward is a
  float; a continuous action box is [-1, 1].
- Every Gymnasium environment passes ``check_env`` and is reachable by its
  registered id; importing ``envs`` loads no JAX.
- The gymnax environments run under ``jit`` and ``vmap``, and a subclass that
  overrides ``get_obs`` or rebuilds ``EnvState(x=, time=)`` keeps working
  (the surface Ajax relies on).
- Shape-(1,) discrete actions act as scalars.
"""

import functools
import subprocess
import sys

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import probing_environments as pe
from probing_environments import envs, specs
from probing_environments.gymnax_envs import continuous_actions
from probing_environments.gymnax_envs._base import EnvState, gymnax_class

IDS = [s.id for s in specs.ALL]
HAND = {  # (first observation, [(reward, next observation, terminated)]) by hand
    "value-loss": (1.0, [(1.0, 1.0, True)]),
    "discounting": (0.0, [(0.0, 1.0, False), (1.0, 2.0, True)]),
    "advantage": (1.0, [(1.0, 1.0, True)]),  # action 0
}


def _actions(spec):
    if spec.continuous:
        return [np.array([a], np.float32) for a in (-1.0, -0.3, 0.0, 0.7, 1.0, 2.5)]
    return list(range(spec.num_actions))


def _gymnasium_episode(spec, seed, action, steps):
    env = envs.ENVS[spec.id]()
    obs, _ = env.reset(seed=seed)
    out = [np.asarray(obs, float).reshape(-1)[0]]
    for _ in range(steps):
        obs, reward, terminated, truncated, _ = env.step(action)
        assert env.observation_space.contains(obs)
        assert isinstance(reward, float)
        out += [reward, np.asarray(obs, float).reshape(-1)[0], terminated, truncated]
        if terminated or truncated:
            break
    return out


@functools.lru_cache(maxsize=None)
def _gymnax_env(env_id):  # one instance per class: its jitted step compiles once
    return gymnax_class(env_id)()


def _gymnax_episode(spec, start_obs, action, steps):
    env = _gymnax_env(spec.id)
    params = env.default_params
    # A state built from its observation alone, as 0.6 code builds one: the
    # row is found from x (every start observation names its row).
    dtype = jnp.int32 if spec.integer_obs else jnp.float32
    state = EnvState(x=jnp.asarray(start_obs, dtype), time=0)
    out = [float(start_obs)]
    for _ in range(steps):
        obs, state, reward, term, trunc, info = env.step(
            jax.random.PRNGKey(1), state, jnp.asarray(action), params
        )
        final = info["final_observation"]
        assert env.observation_space(params).contains(final)
        out += [float(reward), float(final[0]), bool(term), bool(trunc)]
        if term or trunc:
            break
    return out


@pytest.mark.parametrize("env_id", [i for i in IDS if i != "two-choice"])
def test_both_flavours_agree_step_for_step(env_id):
    spec = specs.BY_ID[env_id]
    for seed in range(4):
        for action in _actions(spec):
            ours = _gymnasium_episode(spec, seed, action, steps=4)
            theirs = _gymnax_episode(spec, ours[0], action, steps=4)
            np.testing.assert_allclose(ours, theirs, rtol=0, atol=1e-6)


@pytest.mark.parametrize("env_id, hand", HAND.items())
def test_hand_written_episodes(env_id, hand):
    first, steps = hand
    got = _gymnasium_episode(specs.BY_ID[env_id], 0, 0, steps=4)
    want = [first] + [x for r, o, t in steps for x in (r, o, t, False)]
    assert got == want


def test_backprop_pays_its_observation_and_starts_on_both():
    seen = {tuple(_gymnasium_episode(specs.BACKPROP, s, 0, 1)[:2]) for s in range(20)}
    assert seen == {(0.0, 0.0), (1.0, 1.0)}


@pytest.mark.parametrize(
    "obs, action, reward", [(0.0, 0, 1.0), (0.0, 1, 0.0), (1.0, 1, 1.0), (1.0, 0, 0.0)]
)
def test_coupling_pays_the_action_that_matches(obs, action, reward):
    for flat in (action, np.array([action])):  # a shape-(1,) action is a scalar
        got = _gymnax_episode(specs.COUPLING, obs, flat, steps=1)
        assert got[1] == reward


@pytest.mark.parametrize(
    "obs, action, reward",
    [(1.0, 0.5, 0.5), (-1.0, 0.5, -0.5), (1.0, 3.0, 1.0), (-1.0, -3.0, 1.0)],
)
def test_coupling_continuous_pays_the_clipped_action_times_the_observation(
    obs, action, reward
):
    got = _gymnax_episode(
        specs.COUPLING_CONTINUOUS, obs, np.array([action], np.float32), 1
    )
    assert got[1] == pytest.approx(reward)


def test_memory_pays_the_first_observation_two_steps_later():
    for first in (0.0, 1.0):
        got = _gymnax_episode(specs.MEMORY, first, 0, steps=3)
        assert got == [first, 0.0, 2.0, False, False, first, 3.0, True, False]


def test_two_choice_cycles_and_truncates_at_its_time_limit():
    env = envs.TwoChoiceMDP(time_limit=12)
    env.reset(seed=0)
    rewards, flags = [], []
    for t in range(12):
        _, r, term, trunc, _ = env.step(1 if t % 5 == 0 else 0)
        rewards.append(r)
        flags.append((term, trunc))
    assert rewards == [0, 0, 0, 2, 0] * 2 + [0, 0]
    assert flags == [(False, False)] * 11 + [(False, True)]


@pytest.mark.parametrize("env_id", IDS)
def test_gymnasium_env_passes_check_env_and_its_id_makes_it(env_id):
    cls = envs.ENVS[env_id]
    check_env(cls(), skip_render_check=True)
    assert isinstance(gym.make(specs.gymnasium_id(cls.probe_spec)).unwrapped, cls)


@pytest.mark.parametrize("env_id", IDS)
def test_gymnax_env_runs_under_jit_and_vmap(env_id):
    env, params = pe.make(env_id)
    keys = jax.random.split(jax.random.PRNGKey(0), 4)
    obs, state = jax.jit(jax.vmap(env.reset, in_axes=(0, None)))(keys, params)
    action = jax.vmap(env.action_space(params).sample)(keys)
    out = jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0, None)))(
        keys, state, action, params
    )
    assert out[2].dtype == jnp.float32 and out[2].shape == (4,)
    assert not bool(jnp.any(out[3] & out[4]))
    assert env.name == env.probe_spec.name


def test_a_continuous_action_box_is_minus_one_to_one():
    for spec in specs.CONTINUOUS:
        box = envs.ENVS[spec.id]().action_space
        assert (box.low[0], box.high[0]) == (-1.0, 1.0)


def test_legacy_step_returns_five_values():
    env, params = pe.make("value-loss", legacy_step=True)
    obs, state = env.reset(jax.random.PRNGKey(0), params)
    assert len(env.step(jax.random.PRNGKey(1), state, 0, params)) == 5


def test_subclasses_relying_on_the_0_6_surface_still_work():
    class ObserveSeven(continuous_actions.PolicyAndValueEnv):
        def get_obs(self, state, params=None, key=None):
            return jnp.array([7.0])

    class Rebuilt(continuous_actions.RewardDiscountingEnv):
        def step_env(self, key, state, action, params):
            state = type(state)(x=jnp.float32(state.time + 1), time=state.time + 1)
            obs = self.get_obs(state)
            return obs, state, 0.0, self.is_terminated(state, params), {}

    for cls in (ObserveSeven, Rebuilt):
        env = cls()
        params = env.default_params.replace(max_steps_in_episode=10_000)
        obs, state = env.reset(jax.random.PRNGKey(0), params)
        env.step(jax.random.PRNGKey(1), state, jnp.zeros(1), params)
    assert float(ObserveSeven().reset(jax.random.PRNGKey(0), params)[0][0]) == 7.0


@pytest.mark.medium  # it starts a Python process
def test_importing_the_package_registers_the_ids_and_loads_no_jax_or_torch():
    # A fresh process, as a user's script: importing the package alone must
    # make every Gymnasium id work, and load neither JAX nor torch.
    code = (
        "import sys, gymnasium, probing_environments, probing_environments.canaries;"
        "gymnasium.make('ProbingEnvironments/Discounting-v0');"
        "print([m for m in ('jax', 'torch', 'gymnax') if m in sys.modules])"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "[]"


@pytest.mark.parametrize(
    "env_id, x, action, reward",
    [
        ("coupling", 1.0, 1, 1.0),
        ("coupling", 1.0, 0, 0.0),
        ("coupling", 0.0, 0, 1.0),
        ("backprop", 1.0, 0, 1.0),
        ("backprop", 0.0, 0, 0.0),
    ],
)
def test_a_state_built_from_x_and_time_steps_from_its_observation(
    env_id, x, action, reward
):
    env, params = pe.make(env_id)
    state = EnvState(x=jnp.float32(x), time=0)
    out = env.step(jax.random.PRNGKey(0), state, jnp.int32(action), params)
    assert float(out[2]) == reward


def test_a_discounting_state_built_at_its_last_step_pays_and_ends():
    env, params = pe.make("discounting")
    out = env.step(
        jax.random.PRNGKey(0), EnvState(x=jnp.float32(1.0), time=1), 0, params
    )
    assert (float(out[2]), bool(out[3]), float(out[5]["final_observation"][0])) == (
        1.0,
        True,
        2.0,
    )


def test_make_takes_a_probe_id_and_returns_its_environment():
    env, _ = pe.make("saturation")
    assert env.probe_spec.id == "advantage-continuous"


def test_a_task_makes_the_gymnax_environment_of_its_probe():
    task = pe.Task(pe.probe("saturation"), seed=0, budget=0, gamma=0.5)
    env, params = task.make_gymnax()
    assert env.probe_spec.id == "advantage-continuous"
    assert params.max_steps_in_episode == 1000
    assert task.env is envs.AdvantagePolicyLossPolicyUpdateEnvContinuous


@pytest.mark.parametrize(
    "env_id, starts",
    [
        ("backprop", {0.0, 1.0}),
        ("coupling", {0.0, 1.0}),
        ("memory", {0.0, 1.0}),
        ("coupling-continuous", {-1.0, 1.0}),
        ("discounting", {0.0}),
    ],
)
def test_gymnax_reset_starts_on_every_start_observation(env_id, starts):
    # The start observations by hand, from each probe's description.
    env, params = pe.make(env_id)
    keys = jax.random.split(jax.random.PRNGKey(0), 64)
    obs, _ = jax.vmap(env.reset, in_axes=(0, None))(keys, params)
    assert set(np.asarray(obs).ravel().tolist()) == starts
