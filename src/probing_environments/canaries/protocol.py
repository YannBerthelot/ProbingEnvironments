"""What a canary asks of a library, and what it reports. NumPy only.

The adaptor is the only library-specific part. It builds the agent, puts its
networks in the configuration ``Edits`` describes, feeds the update the batch
``Batch`` describes, and reports one ``Step`` per update.
"""

import dataclasses
from typing import Any, Callable, Literal, Mapping, Optional, Protocol, Sequence, Union

import numpy as np

from probing_environments.results import Status  # one vocabulary with the probes

Config = Mapping[str, Any]
Kind = Literal["critic", "actor", "temperature"]


@dataclasses.dataclass(frozen=True)
class Batch:
    """The batch the update is fed, as changes to the adaptor's own fixed batch
    of ``rows`` random transitions."""

    reward: float = 0.0  # added to every reward
    terminated: Union[float, Sequence[float]] = 0.0  # one flag, or one per row
    truncated: float = 0.0
    next_obs: float = 0.0  # the scale of the noise added to s'
    next_obs_rows: Optional[Sequence[int]] = None  # the rows that get it; all if None
    obs_shift: float = 0.0  # added to every observation, s and s'
    discount: Optional[float] = None  # each row's own bootstrap discount (n-step)


@dataclasses.dataclass(frozen=True)
class Edits:
    """The networks' configuration before the update. ``None`` leaves a part as
    the library initialised it."""

    quiet: bool = False  # critics and targets output 0
    shift: Optional[float] = None  # V(s') raised by this much...
    shift_members: Optional[Sequence[int]] = None  # ...for these critics; all if None
    policy: Optional[tuple[float, float]] = None  # state-blind N(mean, exp(log_std))
    alpha: Optional[float] = None  # the temperature
    obs_norm: Optional[tuple[float, float]] = None  # the normaliser's mean and scale


@dataclasses.dataclass(frozen=True)
class Run:
    """One call of the adaptor: ``updates`` updates on one batch."""

    batch: Batch = Batch()
    edits: Edits = Edits()
    config: Config = dataclasses.field(default_factory=dict)
    updates: int = 1


@dataclasses.dataclass(frozen=True)
class Gradient:
    """One gradient the update computed. ``output_bias`` is the gradient on each
    critic's output bias (one number per critic), for a critic loss."""

    kind: Kind
    flat: np.ndarray
    output_bias: Optional[np.ndarray] = None


@dataclasses.dataclass(frozen=True)
class Step:
    """One update: its gradients in call order, and every parameter group's
    flat values before and after. The groups are ``critic``, ``actor``,
    ``temperature``, ``target`` (empty without target networks) and, with batch
    statistics in the actor, ``actor_stats``."""

    grads: Sequence[Gradient]
    before: Mapping[str, np.ndarray]
    after: Mapping[str, np.ndarray]


@dataclasses.dataclass(frozen=True)
class Variants:
    """The settings a check needs to vary. ``None`` means the library has no
    such setting, and the check reports ``not_tested`` (``gamma`` is the
    exception: without it the target checks read at the adaptor's own
    ``gamma``, with a tolerance that tightens as gamma nears 1)."""

    one_critic_step: Config = dataclasses.field(default_factory=dict)
    all_critics: Config = dataclasses.field(default_factory=dict)  # no random subset
    critic_step_scale: Optional[Callable[[float], Config]] = None  # critic lr times f
    fixed_alpha: Optional[Config] = None
    n_step: Optional[Callable[[int], Config]] = None
    normalise: Optional[Config] = None
    # Sets the discount, so the target checks read at gamma 0.5, where every
    # named wrong answer stands apart; without it they read at ``gamma``.
    gamma: Optional[Callable[[float], Config]] = None


class UpdateAdaptor(Protocol):
    """A library's update, as the canaries drive it."""

    gamma: float
    reward_scale: float  # the target reads reward_scale * r
    tau: float  # Polyak rate
    dims: int  # action dimensions
    rows: int  # batch size
    target_entropy: float
    min_log_std: float  # the narrowest spread the policy head allows; -inf if none
    variants: Variants

    def run(self, run: Run) -> Sequence[Step]:
        """Build the agent at ``run.config``, apply ``run.edits``, and update
        ``run.updates`` times on the batch ``run.batch`` describes.

        Two calls with the same ``Run`` must give identical gradients: build
        from a fixed seed, and use fixed keys for the batch and for every
        sample the update draws. The checks compare runs that differ only by
        what their ``Run`` names, so noise would read as an effect."""


@dataclasses.dataclass(frozen=True)
class Result:
    """One check's reading against its expected value."""

    name: str
    status: Status
    measured: Any = None
    expected: Any = None
    note: str = ""
