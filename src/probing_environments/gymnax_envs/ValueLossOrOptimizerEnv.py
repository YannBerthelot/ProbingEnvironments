"""ValueLossOrOptimizerEnv: generated from ``probing_environments.specs.VALUE_LOSS``."""

from probing_environments import specs
from probing_environments.gymnax_envs._base import EnvParams, EnvState, ProbeEnv

__all__ = ["EnvParams", "EnvState", "ValueLossOrOptimizerEnv"]


class ValueLossOrOptimizerEnv(ProbeEnv):
    """One observation (1.0), one step, reward 1: V = 1. An agent that cannot learn
    this has a broken value loss or optimiser."""

    probe_spec = specs.VALUE_LOSS
