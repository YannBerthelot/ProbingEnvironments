"""The gymnax classes, generated from ``probing_environments.specs``.

Needs the ``[jax]`` extra. Each class keeps the surface subclasses rely on:
``EnvState(x, time)`` with ``x`` the observation, a no-argument constructor,
the five-value ``step_env``, ``get_obs(state, params=None, key=None)``,
``is_terminated(state, params)`` and ``EnvParams.max_steps_in_episode``.
"""

from typing import Any, Optional

try:
    import jax
    import jax.numpy as jnp
    from flax import struct
    from gymnax.environments import environment, spaces
except ImportError as error:  # pragma: no cover - exercised by the install gate
    raise ImportError(
        "The gymnax environments need JAX: pip install 'probing-environments[jax]'"
    ) from error

from probing_environments.specs import ProbeSpec


@struct.dataclass
class EnvState:
    """``x`` is what the agent observes; ``s`` is the row of the probe's
    table. A state built as ``EnvState(x=..., time=...)`` leaves ``s`` at -1,
    and the row is then found from ``x``: every probe's observation names
    its row, except the memory probe's middle step, which needs ``s``."""

    x: Any
    time: Any = 0
    s: Any = -1


@struct.dataclass
class EnvParams:
    """The time limit, reported as ``truncated``. Every probe but
    ``TwoChoiceMDP`` ends long before it."""

    max_steps_in_episode: int = 1000


class ProbeEnv(environment.Environment):
    """A probe environment generated from its ``spec``."""

    probe_spec: ProbeSpec

    def __init__(self):
        super().__init__()
        self.obs_shape = (1,)
        self.action_shape = (1,)
        dtype = jnp.int32 if self.probe_spec.integer_obs else jnp.float32
        self._obs = jnp.asarray(self.probe_spec.obs, dtype=dtype)
        starts = [i for i, p in enumerate(self.probe_spec.start) if p > 0]
        assert len(set(self.probe_spec.start[i] for i in starts)) == 1, "uniform starts"
        self._starts = jnp.asarray(starts, dtype=jnp.int32)

    @property
    def default_params(self) -> EnvParams:
        return EnvParams(max_steps_in_episode=self.probe_spec.time_limit)  # type: ignore[call-arg]

    def row(self, state) -> jax.Array:
        """The table row of ``state``: ``s``, or the first row whose
        observation is ``x`` when ``s`` was left unset (-1)."""
        found = jnp.argmax(self._obs == jnp.asarray(state.x, self._obs.dtype))
        return jnp.where(jnp.asarray(state.s) >= 0, state.s, found).astype(jnp.int32)

    def step_env(self, key, state, action, params):
        spec = self.probe_spec
        row = self.row(state)
        if spec.continuous:
            column = 0
            reward = spec.reward_of(jnp, row, action, state.x)
        else:
            column = jnp.reshape(jnp.asarray(action), ()).astype(jnp.int32)
            reward = spec.reward_of(jnp, row, column, state.x)
        s = jnp.asarray(spec.next_state, dtype=jnp.int32)[row, column]
        state = EnvState(x=self._obs[s], time=state.time + 1, s=s)
        return (
            jax.lax.stop_gradient(self.get_obs(state)),
            jax.lax.stop_gradient(state),
            jnp.asarray(reward, dtype=jnp.float32),
            self.is_terminated(state, params),
            {"discount": self.discount(state, params)},
        )

    def reset_env(self, key, params):
        if self._starts.shape[0] == 1:
            s = self._starts[0]
        else:
            s = jax.random.choice(key, self._starts)
        state = EnvState(x=self._obs[s], time=0, s=s)
        return self.get_obs(state), state

    def get_obs(self, state, params=None, key=None):
        return jnp.array([state.x])

    def is_terminated(self, state, params) -> jax.Array:
        if self.probe_spec.length is None:
            return jnp.zeros((), dtype=bool)
        return jnp.asarray(state.time >= self.probe_spec.length)

    def is_truncated(self, state, params) -> jax.Array:
        over = state.time >= params.max_steps_in_episode
        return jnp.logical_and(over, jnp.logical_not(self.is_terminated(state, params)))

    @property
    def name(self) -> str:
        return self.probe_spec.name

    @property
    def num_actions(self) -> int:
        return self.probe_spec.num_actions

    def action_space(self, params: Optional[EnvParams] = None):
        if self.probe_spec.continuous:
            return spaces.Box(-1.0, 1.0, (1,), dtype=jnp.float32)
        return spaces.Discrete(self.probe_spec.num_actions)

    def observation_space(self, params: Optional[EnvParams] = None):
        if self.probe_spec.integer_obs:
            return spaces.Discrete(len(self.probe_spec.obs))
        low, high = self.probe_spec.obs_low, self.probe_spec.obs_high
        return spaces.Box(low, high, (1,), dtype=jnp.float32)

    def state_space(self, params: Optional[EnvParams] = None):
        params = params or self.default_params
        n = len(self.probe_spec.obs)
        if self.probe_spec.integer_obs:
            x = spaces.Discrete(n)
        else:
            x = spaces.Box(
                self.probe_spec.obs_low, self.probe_spec.obs_high, (), jnp.float32
            )
        return spaces.Dict(
            {
                "x": x,
                "time": spaces.Discrete(params.max_steps_in_episode + 1),
                "s": spaces.Discrete(n),
            }
        )


def gymnax_class(env_id: str) -> type:
    """The gymnax class for a probe id, for example ``discounting``."""
    # pylint: disable-next=import-outside-toplevel,cyclic-import
    from probing_environments.gymnax_envs import continuous_actions, env_list

    # pylint: disable-next=import-outside-toplevel
    from probing_environments.gymnax_envs.average_reward.two_choice_MDP import (
        TwoChoiceMDP,
    )

    classes = [*env_list, *continuous_actions.env_list, TwoChoiceMDP]
    by_id = {cls.probe_spec.id: cls for cls in classes}
    if env_id not in by_id:
        raise KeyError(f"no environment {env_id!r}; they are {', '.join(by_id)}")
    return by_id[env_id]
