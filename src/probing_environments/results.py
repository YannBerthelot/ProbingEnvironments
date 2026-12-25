"""What a check says about an agent, shared by the probes and the canaries."""

import dataclasses
import unittest
from typing import Literal, Sequence

Status = Literal["passed", "flagged", "not_tested", "crashed", "diverged"]
CAUGHT: tuple[Status, ...] = ("flagged", "diverged")
FAILED: tuple[Status, ...] = ("flagged", "diverged", "crashed")


class ProbeFailure(AssertionError):
    """A check flagged the agent, saw a non-finite reading, or crashed."""


class ProbeSkipped(unittest.SkipTest):
    """A check could not run: a missing readout, an unsupported action space,
    or a run that could not have failed. pytest reports it as skipped."""


class Unsupported(Exception):
    """Raised by an agent adaptor for a probe it cannot run; the probe is
    then ``not_tested``, with this message as the reason."""


@dataclasses.dataclass(frozen=True)
class Verdict:
    """``passed`` is the only clean state. ``flagged`` is a reading a person
    should look at; ``diverged`` a reading that is not finite. ``not_tested``
    and ``crashed`` say why there is no verdict on the agent."""

    status: Status
    report: str

    def raise_on_failure(self, strict: bool = False) -> None:
        """Raise ``ProbeFailure`` unless passed; ``not_tested`` raises
        ``ProbeSkipped``, or ``ProbeFailure`` when ``strict``."""
        if self.status in FAILED or (strict and self.status == "not_tested"):
            raise ProbeFailure(f"{self.status}: {self.report}")
        if self.status == "not_tested":
            raise ProbeSkipped(self.report)


@dataclasses.dataclass(frozen=True)
class Proof:
    """A probe and a fault, run healthy and faulted through one agent."""

    probe: str
    fault: str
    healthy: Verdict
    faulted: Verdict

    @property
    def proven(self) -> bool:
        """The healthy run passed and the rule caught the fault. A run that
        crashed or trained nothing shows nothing about the probe."""
        return self.healthy.status == "passed" and self.faulted.status in CAUGHT


@dataclasses.dataclass(frozen=True)
class Report:
    """One verdict per probe, in ladder order."""

    rows: Sequence[tuple[str, Verdict]]

    @property
    def passed(self) -> bool:
        return all(v.status == "passed" for _, v in self.rows)

    def first_failure(self) -> str | None:
        """The first probe that failed: where to start looking."""
        return next((p for p, v in self.rows if v.status in FAILED), None)

    def __str__(self) -> str:
        counts = {
            s: sum(v.status == s for _, v in self.rows)
            for s in ("passed", "flagged", "diverged", "not_tested", "crashed")
        }
        head = ", ".join(f"{n} {s}" for s, n in counts.items() if n)
        lines = [head]
        first = self.first_failure()
        if first:
            lines.append(f"Start with {first}: the probes after it assume it passes.")
        for probe, verdict in self.rows:
            lines.append(f"\n{probe}: {verdict.status}\n{verdict.report}")
        return "\n".join(lines)

    def raise_on_failure(self, strict: bool = False) -> None:
        """Raise ``ProbeFailure`` if any probe failed, or, when ``strict``,
        was not tested. Otherwise raise ``ProbeSkipped`` if no probe passed:
        a ladder that tested nothing is never a green test."""
        bad = FAILED + (("not_tested",) if strict else ())
        if any(v.status in bad for _, v in self.rows):
            raise ProbeFailure(str(self))
        if not any(v.status == "passed" for _, v in self.rows):
            raise ProbeSkipped(f"no probe was tested\n{self}")
