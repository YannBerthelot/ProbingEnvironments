"""RewardDiscountingEnv: generated from ``probing_environments.specs.DISCOUNTING``."""

from probing_environments import specs
from probing_environments.gymnax_envs._base import EnvParams, EnvState, ProbeEnv

__all__ = ["EnvParams", "EnvState", "RewardDiscountingEnv"]


class RewardDiscountingEnv(ProbeEnv):
    """Observation 0, then 1, then the end (observed as 2), reward 1 on the last
    step: V(1) = 1 and V(0) = gamma. A wrong V(0) points at the discounting."""

    probe_spec = specs.DISCOUNTING
