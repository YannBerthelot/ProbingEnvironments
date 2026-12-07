"""PolicyAndValueEnv: generated from ``probing_environments.specs.COUPLING``."""

from probing_environments import specs
from probing_environments.gymnax_envs._base import EnvParams, EnvState, ProbeEnv

__all__ = ["EnvParams", "EnvState", "PolicyAndValueEnv"]


class PolicyAndValueEnv(ProbeEnv):
    """Observation 0 or 1 at random, one step; the action equal to the
    observation pays 1, the other 0. The policy must match the observation
    and V = 1 for both; a failure here, after the earlier probes pass, points
    at how the actor and the critic are fed."""

    probe_spec = specs.COUPLING
