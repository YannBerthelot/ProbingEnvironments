"""TwoChoiceMDP: generated from ``probing_environments.specs.TWO_CHOICE``."""

from probing_environments import specs
from probing_environments.gymnax_envs._base import EnvParams, EnvState, ProbeEnv

__all__ = ["EnvParams", "EnvState", "TwoChoiceMDP"]


class TwoChoiceMDP(ProbeEnv):
    """Nine states in two cycles of five steps from state 0: action 0 pays 1 once
    per cycle (average reward 1/5), action 1 pays 2 (average reward 2/5). It
    never terminates; its episodes end at the time limit, as truncated."""

    probe_spec = specs.TWO_CHOICE
