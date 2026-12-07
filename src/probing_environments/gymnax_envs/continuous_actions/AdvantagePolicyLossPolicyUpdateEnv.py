"""AdvantagePolicyLossPolicyUpdateEnv: generated from ``probing_environments.specs.ADVANTAGE_CONTINUOUS``."""

from probing_environments import specs
from probing_environments.gymnax_envs._base import EnvParams, EnvState, ProbeEnv

__all__ = ["EnvParams", "EnvState", "AdvantagePolicyLossPolicyUpdateEnv"]


class AdvantagePolicyLossPolicyUpdateEnv(ProbeEnv):
    """Observation 1.0, one step; the action in [-1, 1] pays itself, clipped.
    The best action is 1."""

    probe_spec = specs.ADVANTAGE_CONTINUOUS
