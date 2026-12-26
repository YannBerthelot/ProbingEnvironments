"""Known-answer tests for deep RL agents.

Tiny environments whose right values and actions follow from their rules
(the probes), and checks of a single update against the algorithm's paper
(the canaries). Three ways in::

    import probing_environments as pe

    env, params = pe.make("discounting")              # a gymnax environment
    gymnasium.make("ProbingEnvironments/Discounting-v0")  # a Gymnasium one

    pe.probe("discounting").check(value=my_critic).raise_on_failure()

    pe.run_ladder(SB3(PPO, n_steps=32)).raise_on_failure()

Importing the package loads neither JAX nor torch: ``make`` and
``gymnax_envs`` need the ``[jax]`` extra, ``adaptors.SB3`` the ``[sb3]`` one.
"""

from importlib.metadata import PackageNotFoundError, version

# Registers the Gymnasium ids (ProbingEnvironments/<Id>-v0); NumPy and
# Gymnasium only, so importing the package still loads no JAX or torch.
# pylint: disable-next=unused-import
from probing_environments import envs as _envs  # noqa: F401
from probing_environments.probes import (
    CONTINUOUS_LADDER,
    LADDER,
    Probe,
    Query,
    Readouts,
    ids,
    probe,
)
from probing_environments.results import (
    ProbeFailure,
    ProbeSkipped,
    Proof,
    Report,
    Unsupported,
    Verdict,
)
from probing_environments.runner import (
    SEEDS,
    Agent,
    Task,
    prove,
    provisional,
    run,
    run_ladder,
)

try:
    __version__ = version("probing-environments")
except PackageNotFoundError:  # pragma: no cover - a source checkout
    __version__ = "0+unknown"


def make(env_id: str, legacy_step: bool = False):
    """The gymnax environment for an environment or probe id (for example
    ``discounting``, or ``saturation``, which runs on
    ``advantage-continuous``) and its default parameters.

    ``legacy_step=True`` wraps it in gymnax's ``LegacyStepAPIWrapper``,
    whose ``step`` returns five values with ``done = terminated or
    truncated``, for loops written before gymnax 1.0. Needs the ``[jax]``
    extra."""
    # pylint: disable-next=import-outside-toplevel
    from probing_environments.gymnax_envs._base import gymnax_class

    if env_id in ids():  # a probe id names its environment's id
        env_id = probe(env_id).spec.id
    env = gymnax_class(env_id)()
    params = env.default_params
    if legacy_step:
        # pylint: disable-next=import-outside-toplevel
        from gymnax.wrappers import LegacyStepAPIWrapper

        env = LegacyStepAPIWrapper(env)
    return env, params


__all__ = [
    "CONTINUOUS_LADDER",
    "LADDER",
    "SEEDS",
    "Agent",
    "Probe",
    "ProbeFailure",
    "ProbeSkipped",
    "Proof",
    "Query",
    "Readouts",
    "Report",
    "Task",
    "Unsupported",
    "Verdict",
    "__version__",
    "ids",
    "make",
    "probe",
    "prove",
    "provisional",
    "run",
    "run_ladder",
]
