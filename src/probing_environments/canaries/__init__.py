"""Canaries: what one update of an agent must do, checked without training.

A canary feeds one update a chosen batch, with the networks in a known
configuration, and compares what the update computes with the algorithm's
specification. It takes seconds; the probes, which train briefly, cover the
same building blocks end to end.

    from probing_environments import canaries
    results = canaries.run_all(adaptor, canaries.SAC)     # one update
    results = canaries.run_collect(collector)             # one collection step
"""

from probing_environments.canaries.checks import CHECKS, run_all
from probing_environments.canaries.collection import (
    CollectAdaptor,
    CollectStep,
    collection,
    run_collect,
)
from probing_environments.canaries.protocol import (
    Batch,
    Edits,
    Gradient,
    Result,
    Run,
    Step,
    UpdateAdaptor,
    Variants,
)
from probing_environments.canaries.scoring import catch_rate, score
from probing_environments.canaries.specs import CROSSQ, REDQ, SAC, SPECS, TQC, Spec

__all__ = [
    "CHECKS",
    "CROSSQ",
    "REDQ",
    "SAC",
    "SPECS",
    "TQC",
    "Batch",
    "CollectAdaptor",
    "CollectStep",
    "Edits",
    "Gradient",
    "Result",
    "Run",
    "Spec",
    "Step",
    "UpdateAdaptor",
    "Variants",
    "catch_rate",
    "collection",
    "run_collect",
    "run_all",
    "score",
]
