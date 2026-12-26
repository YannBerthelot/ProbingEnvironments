"""Collection canaries: one environment step of an agent's collector,
checked against what the environments themselves returned. NumPy only.

The adaptor runs one collection step on one of three set-ups:

- ``plain``: at least two envs with a continuous action box;
- ``box``: envs whose action box is not [-1, 1], for example [-2, 2];
- ``ends``: three envs; in this step env 0 terminates, env 1 reaches its time
  limit (truncates) and env 2 goes on. Envs 0 and 1 each have a nonzero
  running episode return before the step, so a return that restarts too
  early shows; without one, only the episode-return checks are skipped.

``uniform=True`` asks for a warm-up step (actions drawn uniformly from the
box); ``policy=(mean, log_std)`` sets a state-blind tanh-Gaussian policy.
"""

import dataclasses
from typing import Optional, Protocol

import numpy as np

from probing_environments.canaries.protocol import Result


@dataclasses.dataclass(frozen=True)
class CollectStep:  # pylint: disable=too-many-instance-attributes
    """One collection step over ``n`` envs, as the adaptor saw it."""

    executed: np.ndarray  # (n, A): the actions the envs received
    env: dict  # what the envs returned: reward, terminated, truncated (n,), and
    # next_obs (n, ...): each env's own next observation, the final one before
    # any reset
    stored: (
        dict  # the replay rows written: action, reward, terminated, truncated, next_obs
    )
    next_obs: np.ndarray  # the collector's next observations, after any reset
    timestep: tuple  # the collector's step counter, before and after
    running: tuple  # each env's running episode return, before and after
    last_return: np.ndarray  # each env's last finished episode's return, after
    box: tuple  # the action box's low and high


class CollectAdaptor(Protocol):  # pylint: disable=too-few-public-methods
    """A library's collector, as the canaries drive it."""

    def step(
        self,
        setup: str,
        uniform: bool = False,
        policy: Optional[tuple[float, float]] = None,
    ) -> CollectStep:
        """Run one collection step on ``setup`` and report it."""


def _result(name, ok, measured, expected, note="") -> Result:
    return Result(name, "passed" if ok else "flagged", measured, expected, note)


def collection(col: CollectAdaptor) -> list[Result]:
    """One collection step, checked against the envs' own returns:
    - the step counter adds one per env;
    - the warm-up draws every action component independently;
    - after it, each env's action is a sample of the policy, not its mean,
      and the replay stores that executed action in the policy's [-1, 1]
      units: (executed - low) / (high - low) * 2 - 1;
    - a saturated policy's action reaches the box's edges, while the replay
      keeps it in [-1, 1] (what SB3 stores, and what the critic scores);
    - each env's replay row holds that env's reward, flags and next
      observation; a truncated row keeps its final observation, not the
      reset one;
    - envs reset independently;
    - an episode's logged return sums its rewards and restarts at every end,
      terminated or truncated (Gymnasium's RecordEpisodeStatistics).
    Tolerances: float32 rounding (1e-5 relative, 1e-4 on sums); 1 % of the
    box for an edge, which tanh(5) = 0.99991 reaches."""
    out = []
    s = col.step("plain", uniform=True)
    n, dims = s.executed.shape
    added = s.timestep[1] - s.timestep[0]
    out.append(_result("collect.counter", added == n, added, n))
    distinct = len(np.unique(np.round(s.executed, 7)))
    out.append(
        _result("collect.warmup_independent", distinct == n * dims, distinct, n * dims)
    )
    s = col.step("plain", policy=(0.0, 0.0))
    distinct = len(np.unique(np.round(s.executed, 7), axis=0))
    note = "distinct actions of a state-blind N(0, 1) policy"
    out.append(_result("collect.samples", distinct == n, distinct, n, note))
    low, high = _bounds(s.box, s.executed)
    unscaled = (np.asarray(s.executed, float) - low) / (high - low) * 2 - 1
    err = float(np.max(np.abs(np.asarray(s.stored["action"], float) - unscaled)))
    note = "stored action against the executed one, in [-1, 1] units"
    out.append(_result("collect.row_action", err < 1e-4, err, 0.0, note))
    for name, mean, edge in (("high", 5.0, 1), ("low", -5.0, 0)):
        s = col.step("box", policy=(mean, -5.0))
        low, high = _bounds(s.box, s.executed)
        want = (low, high)[edge]
        err = float(np.max(np.abs(s.executed - want) / (high - low)))
        note = f"edge {np.unique(want).tolist()}, as a share of the box"
        out.append(_result(f"collect.box_{name}", err < 1e-2, err, 0.0, note))
        units = float(np.max(np.abs(s.stored["action"] - np.sign(mean))))
        out.append(_result(f"collect.stored_units_{name}", units < 1e-2, units, 0.0))
    return out + _ends(col)


def _ends(col: CollectAdaptor) -> list[Result]:
    """The ``ends`` set-up: each replay row against its env, resets and
    episode returns."""
    out: list[Result] = []
    s = col.step("ends", policy=(0.0, 0.0))
    env = {k: np.asarray(v) for k, v in s.env.items()}
    happened = (
        bool(env["terminated"][0]),
        bool(env["truncated"][1]),
        not (env["terminated"][2] or env["truncated"][2]),
    )
    if not all(happened):
        note = (
            "the set-up did not hold: env 0 terminates, env 1 truncates, env 2 goes on"
        )
        return out + [Result("collect.ends", "not_tested", happened, (True,) * 3, note)]
    for k in ("reward", "terminated", "truncated"):
        err = float(
            np.max(
                np.abs(
                    np.ravel(s.stored[k]).astype(float) - np.ravel(env[k]).astype(float)
                )
            )
        )
        out.append(_result(f"collect.row_{k}", err < 1e-5, err, 0.0))
    stored_next, env_next = (
        np.asarray(x, float).reshape(len(env["reward"]), -1)
        for x in (s.stored["next_obs"], env["next_obs"])
    )
    err = float(np.max(np.abs(stored_next - env_next)))
    out.append(
        _result(
            "collect.row_next_obs",
            err < 1e-5,
            err,
            0.0,
            "each env's own next observation",
        )
    )
    final = float(np.max(np.abs(stored_next[1] - env_next[1])))
    note = "the final observation, not the reset one"
    out.append(_result("collect.truncated_next_obs", final < 1e-5, final, 0.0, note))
    apart = float(np.max(np.abs(s.next_obs[0] - s.next_obs[1])))
    out.append(_result("collect.resets_independent", apart > 1e-6, apart, ">0"))
    r = np.ravel(env["reward"]).astype(float)
    if not np.all(np.asarray(s.running[0])[:2] != 0):
        note = "envs 0 and 1 need a nonzero running return before the step"
        names = (
            "collect.episode_restart",
            "collect.episode_return",
            "collect.episode_running",
        )
        return out + [Result(n, "not_tested", None, None, note) for n in names]
    restart = float(np.max(np.abs(s.running[1][:2])))
    out.append(_result("collect.episode_restart", restart < 1e-6, restart, 0.0))
    ended = float(np.max(np.abs(s.last_return[:2] - (s.running[0][:2] + r[:2]))))
    note = "a finished return is the running one plus the last reward"
    out.append(_result("collect.episode_return", ended < 1e-4, ended, 0.0, note))
    going = float(abs(s.running[1][2] - (s.running[0][2] + r[2])))
    out.append(_result("collect.episode_running", going < 1e-4, going, 0.0))
    return out


def _bounds(box, executed) -> tuple[np.ndarray, ...]:
    """The box's low and high, one per action component: a Box's bounds may
    be numbers or per-dimension arrays."""
    shape = np.shape(executed)
    return tuple(np.broadcast_to(np.asarray(b, float), shape) for b in box)


def run_collect(col: CollectAdaptor) -> list[Result]:
    """Every collection check on ``col``; a collector that raises is reported
    ``crashed``, never passed."""
    try:
        return collection(col)
    except Exception as error:  # pylint: disable=broad-exception-caught
        said = f"{type(error).__name__}: {error}"
        return [Result("collection", "crashed", said, "no error")]
