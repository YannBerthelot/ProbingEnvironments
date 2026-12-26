"""Smoke checks on the installed package, one per install (RELEASING.md §2, step 4).

The release's package gate (``.github/workflows/package.yml``) installs the
built wheel in a fresh environment outside the checkout and runs this with
that environment's Python, once per install:

    python tests/release_smoke.py core   # probing-environments alone
    python tests/release_smoke.py jax    # probing-environments[jax]
    python tests/release_smoke.py sb3    # probing-environments[sb3]

It is a script, not a pytest module, so the suite never collects it.

Contract (the public entry points and the extras in ``pyproject.toml``):

core
    Importing the package, its Gymnasium environments and its canaries loads
    neither JAX nor torch. Every Gymnasium id makes an environment that passes
    ``check_env``. ``probe(...).check`` judges hand readouts: the answers pass,
    a no-discount critic is flagged. ``__version__`` is the wheel's version.
    ``make`` without the extra raises an ImportError that names it. The
    collection canaries pass the reference collector (tests/canaries, NumPy
    only) on every check.
jax
    ``make`` builds every gymnax environment, which resets and steps with the
    gymnax 1.0 API: six values, terminated and truncated never both true.
    The update canaries pass the reference SAC (tests/canaries) on every
    check.
sb3
    ``run_ladder`` with the SB3 adaptor passes the value-loss probe on one
    seed, and ``prove`` shows that discounting catches PPO at gamma 1.
"""

from __future__ import annotations

import os
import pathlib
import sys

# Before JAX could be imported: the gate's runners have no GPU.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
# The reference agents the canaries are tested against, run from the checkout.
CANARIES = pathlib.Path(__file__).resolve().parent / "canaries"

# The late imports are the point: each check imports only what its install has.
# pylint: disable=import-outside-toplevel


def core() -> None:
    import importlib.metadata
    import importlib.util

    import gymnasium as gym
    from gymnasium.utils.env_checker import check_env

    import probing_environments as pe

    # Importing the package alone registers the ids: before envs is imported here.
    gym.make("ProbingEnvironments/Discounting-v0")
    from probing_environments import canaries, envs, specs  # noqa: F401

    loaded = [m for m in ("jax", "torch", "gymnax") if m in sys.modules]
    assert not loaded, f"importing the core loaded {loaded}"
    assert pe.__version__ == importlib.metadata.version("probing-environments")
    for cls in envs.ENVS.values():
        check_env(gym.make(specs.gymnasium_id(cls.probe_spec)).unwrapped)
    print(f"ok {len(envs.ENVS)} Gymnasium environments")

    probe = pe.probe("discounting")
    assert (
        probe.check(value=lambda o: {0.0: 0.8, 1.0: 1.0}[float(o[0])]).status
        == "passed"
    )
    assert probe.check(value=lambda o: 1.0).status == "flagged"
    print("ok probe.check")

    sys.path.insert(0, str(CANARIES))
    from reference_collector import ReferenceCollector

    results = canaries.run_collect(ReferenceCollector())
    assert all(r.status == "passed" for r in results), results
    print(f"ok {len(results)} collection canaries")
    if importlib.util.find_spec("jax") is None:
        try:
            pe.make("discounting")
        except ImportError as error:
            assert "[jax]" in str(error), error
            print("ok make names the [jax] extra")
            return
        raise AssertionError("make worked without JAX")


def jax_() -> None:
    import jax

    import probing_environments as pe

    for env_id in pe.ids():
        if env_id == "saturation":
            continue
        env, params = pe.make(pe.probe(env_id).spec.id)
        k1, k2, k3 = jax.random.split(jax.random.PRNGKey(0), 3)
        _, state = env.reset(k1, params)
        out = env.step(k3, state, env.action_space(params).sample(k2), params)
        assert len(out) == 6 and not bool(out[3] & out[4]), env_id
    print("ok every gymnax environment")

    from probing_environments import canaries

    sys.path.insert(0, str(CANARIES))
    from reference_sac import ReferenceSAC

    results = canaries.run_all(ReferenceSAC(), canaries.SAC)
    assert all(r.status == "passed" for r in results), results
    print(f"ok {len(results)} update canaries")


def sb3() -> None:
    from stable_baselines3 import PPO

    import probing_environments as pe
    from probing_environments.adaptors import SB3
    from probing_environments.faults import no_discount

    agent = SB3(PPO, n_steps=32, batch_size=32, learning_rate=1e-3)
    report = pe.run_ladder(agent, ["value-loss"], seeds=(0,))
    assert report.passed, report
    print("ok run_ladder")
    proof = pe.prove(
        pe.probe("discounting"), agent, no_discount, pe.provisional(2000, (0,))
    )
    assert proof.proven, f"{proof.healthy.report}\n{proof.faulted.report}"
    print("ok prove")


if __name__ == "__main__":
    {"core": core, "jax": jax_, "sb3": sb3}[sys.argv[1]]()
