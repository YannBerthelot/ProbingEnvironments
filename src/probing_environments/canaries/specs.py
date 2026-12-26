"""What one update must do, per algorithm, with the source of each item.

History, so a reader can weigh them: three items were written after a clean
library failed a first version of a check, then sourced. They are REDQ's
``alpha_from`` (the authors' code reads alpha 0.2 until its first step), the
Polyak check running at one critic step per update (REDQ's authors step the
targets after each one), and CrossQ's actor being read on the update where
it first steps (``delay``).
"""

import dataclasses
from typing import Literal, Mapping


@dataclasses.dataclass(frozen=True)
class Spec:  # pylint: disable=too-many-instance-attributes
    """What one update of an algorithm must do. ``critics`` is the paper's
    count (the checks read the library's own from its gradients);
    ``quantiles`` and ``dropped`` must match the library's TQC configuration
    (``dataclasses.replace(canaries.TQC, quantiles=..., dropped=...)``)."""

    name: str
    critics: int
    # "target": a target network; "online": the live critics, stop-gradient.
    next_value: Literal["target", "online"] = "target"
    # "min" over the critics, or "truncated": TQC's pooled quantiles.
    combine: Literal["min", "truncated"] = "min"
    quantiles: int = 1  # TQC: atoms per critic...
    dropped: int = 0  # ...and those dropped per critic
    # The critics the actor loss reads: after their step, or before it.
    actor_reads: Literal["stepped", "current"] = "stepped"
    delay: int = 1  # the actor and temperature step when update k % delay == 0
    polyak: bool = True
    alpha_from: int = 1  # the first update whose target reads the learned alpha
    rows_coupled: bool = False  # batch statistics tie rows together
    source: Mapping[str, str] = dataclasses.field(default_factory=dict)


SAC = Spec(
    "SAC",
    critics=2,
    source={"all": "Haarnoja et al. 2018b, Algorithm 1 and eq. 18"},
)
REDQ = Spec(
    "REDQ",
    critics=10,
    actor_reads="current",
    alpha_from=2,
    source={
        "actor_reads": "authors' redq_sac.py (the paper's Algorithm 2 says stepped)",
        "alpha_from": "authors' redq_sac.py:61, :80: alpha 0.2 until its first step",
    },
)
TQC = Spec(
    "TQC",
    critics=5,
    combine="truncated",
    quantiles=25,
    dropped=2,
    actor_reads="current",
    source={"all": "Kuznetsov et al. 2020, eq. 10-11; authors' code"},
)
CROSSQ = Spec(
    "CrossQ",
    critics=2,
    next_value="online",
    delay=3,
    polyak=False,
    rows_coupled=True,
    source={"delay": "adityab/CrossQ sbx/sac/sac.py:201", "rest": "Bhatt et al. 2024"},
)
SPECS = {spec.name: spec for spec in (SAC, REDQ, TQC, CROSSQ)}
