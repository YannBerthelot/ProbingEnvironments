"""PolicyAndValueEnv: generated from ``probing_environments.specs.COUPLING_CONTINUOUS``."""

from probing_environments import specs
from probing_environments.gymnax_envs._base import EnvParams, EnvState, ProbeEnv

__all__ = ["EnvParams", "EnvState", "PolicyAndValueEnv"]


class PolicyAndValueEnv(ProbeEnv):
    """Observation -1 or 1 at random, one step; the action in [-1, 1] pays its
    clipped value times the observation. The best action is the
    observation's sign, and then V = 1."""

    probe_spec = specs.COUPLING_CONTINUOUS
