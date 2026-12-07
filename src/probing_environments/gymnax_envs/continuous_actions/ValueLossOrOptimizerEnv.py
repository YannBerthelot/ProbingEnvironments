"""ValueLossOrOptimizerEnv: generated from ``probing_environments.specs.VALUE_LOSS_CONTINUOUS``."""

from probing_environments import specs
from probing_environments.gymnax_envs._base import EnvParams, EnvState, ProbeEnv

__all__ = ["EnvParams", "EnvState", "ValueLossOrOptimizerEnv"]


class ValueLossOrOptimizerEnv(ProbeEnv):
    """The value-loss probe with a continuous action in [-1, 1], which pays
    nothing: V = 1."""

    probe_spec = specs.VALUE_LOSS_CONTINUOUS
