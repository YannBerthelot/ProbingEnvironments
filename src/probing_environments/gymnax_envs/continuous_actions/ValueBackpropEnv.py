"""ValueBackpropEnv: generated from ``probing_environments.specs.BACKPROP_CONTINUOUS``."""

from probing_environments import specs
from probing_environments.gymnax_envs._base import EnvParams, EnvState, ProbeEnv

__all__ = ["EnvParams", "EnvState", "ValueBackpropEnv"]


class ValueBackpropEnv(ProbeEnv):
    """The backprop probe with a continuous action in [-1, 1], which pays
    nothing: V(o) = o."""

    probe_spec = specs.BACKPROP_CONTINUOUS
