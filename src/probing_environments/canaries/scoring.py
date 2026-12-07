"""Score the checks against planted faults: which did they catch?"""

from typing import Literal, Mapping, Sequence

from probing_environments.canaries.protocol import Result

Outcome = Literal["CAUGHT", "CRASHED", "MISSED"]


def score(
    healthy: Sequence[Result], faulted: Mapping[str, Sequence[Result]]
) -> dict[str, Outcome]:
    """For each fault: ``CAUGHT`` if a check that passes on the healthy agent
    is flagged with the fault planted; ``CRASHED`` if none is and a check
    crashed, which shows nothing about the checks; ``MISSED`` otherwise."""
    clean = {r.name for r in healthy if r.status == "passed"}
    out: dict[str, Outcome] = {}
    for fault, results in faulted.items():
        if any(r.status == "flagged" and r.name in clean for r in results):
            out[fault] = "CAUGHT"
        elif any(r.status == "crashed" for r in results):
            out[fault] = "CRASHED"
        else:
            out[fault] = "MISSED"
    return out


def catch_rate(outcomes: Mapping[str, Outcome]) -> float:
    """The share of faults caught. A crash is not a catch."""
    if not outcomes:
        raise ValueError("no fault was scored")
    return sum(o == "CAUGHT" for o in outcomes.values()) / len(outcomes)
