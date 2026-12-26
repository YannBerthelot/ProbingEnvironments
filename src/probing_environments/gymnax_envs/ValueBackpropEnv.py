"""ValueBackpropEnv: generated from ``probing_environments.specs.BACKPROP``."""

from probing_environments import specs
from probing_environments.gymnax_envs._base import EnvParams, EnvState, ProbeEnv

__all__ = ["EnvParams", "EnvState", "ValueBackpropEnv"]


class ValueBackpropEnv(ProbeEnv):
    """Observation 0 or 1 at random, one step, reward equal to it: V(o) = o. An
    agent that learns the value-loss probe but not this one does not
    backpropagate through its value network."""

    probe_spec = specs.BACKPROP
