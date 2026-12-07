"""RecurrentValueEnv: generated from ``probing_environments.specs.MEMORY``."""

from probing_environments import specs
from probing_environments.gymnax_envs._base import EnvParams, EnvState, ProbeEnv

__all__ = ["EnvParams", "EnvState", "RecurrentValueEnv"]


class RecurrentValueEnv(ProbeEnv):
    """The first observation, 0 or 1, is the reward two steps later; in between
    the agent sees 2 either way. V at the middle step equals the first
    observation only for an agent that remembers it."""

    probe_spec = specs.MEMORY
