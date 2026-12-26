"""Bugs planted through ordinary settings, with no edit to the code under
test, so one fault runs on every library. Provisional, like the verdict
rule (``pe.provisional``)."""

import dataclasses
from typing import Mapping


@dataclasses.dataclass(frozen=True)
class Fault:
    """``settings`` reach the agent through its task: ``gamma`` becomes
    ``task.gamma``, the rest ``task.settings``. They are named as SB3 and Ajax
    both name them; a library that differs maps them in its adaptor."""

    id: str
    settings: Mapping[str, float]


no_discount = Fault("no_discount", {"gamma": 1.0})
