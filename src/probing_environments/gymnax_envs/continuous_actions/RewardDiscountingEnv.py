"""RewardDiscountingEnv: generated from ``probing_environments.specs.DISCOUNTING_CONTINUOUS``."""

from probing_environments import specs
from probing_environments.gymnax_envs._base import EnvParams, EnvState, ProbeEnv

__all__ = ["EnvParams", "EnvState", "RewardDiscountingEnv"]


class RewardDiscountingEnv(ProbeEnv):
    """The discounting probe with a continuous action in [-1, 1], which pays
    nothing: V(1) = 1 and V(0) = gamma."""

    probe_spec = specs.DISCOUNTING_CONTINUOUS
