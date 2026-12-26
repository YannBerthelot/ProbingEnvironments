"""AdvantagePolicyLossPolicyUpdateEnv: generated from ``probing_environments.specs.ADVANTAGE``."""

from probing_environments import specs
from probing_environments.gymnax_envs._base import EnvParams, EnvState, ProbeEnv

__all__ = ["EnvParams", "EnvState", "AdvantagePolicyLossPolicyUpdateEnv"]


class AdvantagePolicyLossPolicyUpdateEnv(ProbeEnv):
    """Observation 1.0, one step; action 0 pays 1 and action 1 pays 0. An agent
    that does not come to prefer action 0 has a broken advantage, policy loss
    or policy update."""

    probe_spec = specs.ADVANTAGE
