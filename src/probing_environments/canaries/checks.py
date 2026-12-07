"""The update checks. Each expected value comes from the algorithm's
specification (``Spec.source``), in closed form, never from an implementation.

**Reading the target through the critic's gradient.** With a squared or a
quantile-Huber critic loss, the gradient on a critic's output bias is a
weighted sum of the residuals Q - y. Two changes to the same rows move it in
the same direction, so the ratio of their effects is the ratio of their
changes to the residuals, whatever the loss's constants (mean or sum, the
1/2, a per-critic scaling). Every target check is such a ratio against a
reward shift, which the specification fixes: y moves by reward_scale * delta.

Tolerances, and their history. ``RATIO`` (2 %) was chosen before any run and
never moved; it is not derived. With a squared loss the ratio is exact to
float64 rounding, and TQC's quantile-Huber weighting stayed under 1 % in the
research runs; the wrong answers differ by a factor (gamma, 1 - gamma,
1/reward_scale) far above it. The entropy check's tolerance is the one set
after a result: see ``entropy``.
"""

import dataclasses
from typing import Callable, Optional, Sequence

import numpy as np

from probing_environments.canaries.protocol import (
    Batch,
    Edits,
    Kind,
    Result,
    Run,
    Step,
    UpdateAdaptor,
)
from probing_environments.canaries.specs import Spec

LOG_2PI = float(np.log(2 * np.pi))
# E[log cosh z] for z ~ N(0, 1), by Gauss-Hermite quadrature (the tests redo it).
E_LOG_COSH = 0.374_567
RATIO = 0.02  # relative, with a floor of 0.05 on the answer's size
SAME = 1e-9  # two gradients that must be equal, relative, in float64
QUIET = Edits(quiet=True)


def log_prob_mean(mean: float, log_std: float, dims: int) -> float:
    """E[log pi(a)] for a = tanh(u), u ~ N(mean, exp(log_std)) per dimension,
    for a narrow spread: the Gaussian's expected log density,
    -log_std - log(2 pi)/2 - 1/2, less log(1 - tanh(u)^2) taken at u = mean."""
    correction = np.log(1 - np.tanh(mean) ** 2)
    return float(dims * (-log_std - 0.5 * LOG_2PI - 0.5 - correction))


def log_prob_mean_unit(dims: int) -> float:
    """The same for u ~ N(0, 1), exactly: E[-log(1 - tanh(u)^2)] is
    2 E[log cosh u]."""
    return dims * (-0.5 * LOG_2PI - 0.5 + 2 * E_LOG_COSH)


def _result(name: str, ok: bool, measured, expected, note: str = "") -> Result:
    return Result(name, "passed" if ok else "flagged", measured, expected, note)


def _skipped(name: str, note: str, expected=None) -> Result:
    return Result(name, "not_tested", None, expected, note)


def _grad(steps: Sequence[Step], kind: Kind):
    """The first gradient of this kind, on whichever update it comes."""
    return next(g for step in steps for g in step.grads if g.kind == kind)


def _bias(ad: UpdateAdaptor, run: Run, members=None) -> np.ndarray:
    """The output-bias gradients of the last update's critic call."""
    bias = np.asarray(_grad(ad.run(run)[-1:], "critic").output_bias)
    return bias if members is None else bias[members]


def response(
    ad: UpdateAdaptor, base: Run, edited: Run, members=None, delta: float = 1e-2
) -> float:
    """How far ``edited`` moves the critics' output-bias gradients from
    ``base``, relative to adding ``delta`` to every reward."""
    rewarded = dataclasses.replace(
        base, batch=dataclasses.replace(base.batch, reward=base.batch.reward + delta)
    )
    start = _bias(ad, base, members)
    moved = _bias(ad, edited, members) - start
    reference = _bias(ad, rewarded, members) - start
    return float(np.dot(moved, reference) / np.dot(reference, reference))


def _close(measured: float, want: float) -> bool:
    return abs(measured - want) < RATIO * max(abs(want), 0.05)


def _relative(a: np.ndarray, b: np.ndarray, reference: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(reference))


def _narrow(ad: UpdateAdaptor, wanted: float = -4.0) -> float:
    """The narrowest spread the policy head allows, at most ``wanted``."""
    return max(wanted, ad.min_log_std + 0.05)


def trains(ad: UpdateAdaptor, spec: Spec) -> list[Result]:
    """Who trains what: the critics step on every update, the actor and the
    temperature only on updates k with k % delay == 0; every gradient is
    finite; the targets follow Polyak averaging,
    target' = (1 - tau) target + tau critic'."""
    steps = ad.run(Run(updates=spec.delay))
    out = []
    for k, step in enumerate(steps, 1):
        due = k % spec.delay == 0
        for group, should in (("critic", True), ("actor", due), ("temperature", due)):
            moved = bool(np.any(step.after[group] != step.before[group]))
            out.append(_result(f"trains.{group}@{k}", moved == should, moved, should))
        stats = step.before.get("actor_stats")
        if stats is not None and stats.size and not due:
            moved = bool(np.any(step.after["actor_stats"] != stats))
            note = "the critics' step samples a' with the actor in eval mode"
            out.append(
                _result(f"trains.actor_stats@{k}", not moved, moved, False, note)
            )
    finite = all(bool(np.all(np.isfinite(g.flat))) for s in steps for g in s.grads)
    out.append(_result("trains.finite", finite, finite, True))
    if not spec.polyak:
        return out + [_skipped("trains.polyak", "no target network")]
    # At one critic step per update: REDQ steps its targets after each one.
    step = ad.run(Run(config=ad.variants.one_critic_step))[0]
    want = (1 - ad.tau) * step.before["target"] + ad.tau * step.after["critic"]
    error = float(np.max(np.abs(step.after["target"] - want)))
    # 1e-6: float32 parameters of order 1 round at about 1e-7.
    return out + [_result("trains.polyak", error < 1e-6, error, 0.0, f"tau {ad.tau}")]


def discount(ad: UpdateAdaptor, spec: Spec, delta: float = 1e-2) -> list[Result]:
    """y = s r + gamma (1 - terminated) V(s'): raising V(s') by delta moves
    the residual by gamma (1 - terminated) delta, against s delta for the
    reward. A truncated row bootstraps. With the live critics as V (CrossQ),
    the raise also lifts Q(s, a), so the residual moves the other way, by
    (1 - gamma (1 - terminated)) delta."""
    out = []
    cases = (("live", 0.0, 0.0), ("terminated", 1.0, 0.0), ("truncated", 0.0, 1.0))
    for case, terminated, truncated in cases:
        base = Run(Batch(terminated=terminated, truncated=truncated), QUIET)
        raised = dataclasses.replace(base, edits=Edits(quiet=True, shift=delta))
        measured = response(ad, base, raised, delta=delta)
        boot = ad.gamma * (1 - terminated)
        want = boot if spec.next_value == "target" else -(1 - boot)
        want /= ad.reward_scale
        out.append(_result(f"discount.{case}", _close(measured, want), measured, want))
    return out


def n_step(
    ad: UpdateAdaptor, spec: Spec, n: int = 3, delta: float = 1e-2
) -> list[Result]:
    """An n-step row bootstraps n steps ahead: its target discounts
    V(s_{t+n}) by gamma^n, the row's own discount, not by gamma."""
    if ad.variants.n_step is None or spec.next_value != "target":
        return [_skipped("discount.n_step", "no n-step setting")]
    base = Run(Batch(discount=ad.gamma**n), QUIET, ad.variants.n_step(n))
    raised = dataclasses.replace(base, edits=Edits(quiet=True, shift=delta))
    measured = response(ad, base, raised, delta=delta)
    want = ad.gamma**n / ad.reward_scale
    return [_result("discount.n_step", _close(measured, want), measured, want)]


def entropy(
    ad: UpdateAdaptor,
    spec: Spec,
    mean: float = 0.8,
    alpha: float = 0.01,
    delta: float = 1e-3,
) -> list[Result]:
    """The soft target subtracts alpha log pi(a'|s'), a' ~ pi(s') through
    tanh: with a state-blind policy of known mean and narrow spread, raising
    alpha by delta moves the residual by gamma E[log pi] delta, against
    s delta for a reward shift. Read on update ``spec.alpha_from``."""
    log_std = _narrow(ad)
    base = Run(
        edits=Edits(quiet=True, policy=(mean, log_std), alpha=alpha),
        updates=spec.alpha_from,
    )
    warmer = dataclasses.replace(
        base, edits=dataclasses.replace(base.edits, alpha=alpha + delta)
    )
    measured = response(ad, base, warmer, delta=delta)
    expected_log_prob = log_prob_mean(mean, log_std, ad.dims)
    want = -ad.gamma * expected_log_prob / ad.reward_scale
    # Set after a result, so read it with care: it began as a fixed 5 %, and a
    # correct 1-D agent (TorchRL's SAC, spread floored at 0.1) then read 6.9 %
    # off on sampling noise alone. The faults it must still flag at 2-D: no
    # tanh term -18 %, log-prob not summed over dimensions -50 %, entropy
    # dropped -100 %, sign flipped +200 %; the tests plant all four.
    # The batch's own noise: the mean over the rows of sum_dims z^2 / 2 has a
    # standard error of sqrt(dims / (2 rows)). Four of them, or 5 % (the
    # closed form takes the tanh correction at the mean), whichever is larger.
    noise = 4 * ad.gamma * np.sqrt(ad.dims / (2 * ad.rows)) / ad.reward_scale
    tolerance = max(0.05 * abs(want), float(noise))
    note = f"E log pi = {expected_log_prob:.3f}, tolerance {tolerance:.3f}"
    ok = abs(measured - want) < tolerance
    return [_result("entropy.target", ok, measured, want, note)]


def combine(ad: UpdateAdaptor, spec: Spec, delta: float = 1e-2) -> list[Result]:
    """Raising one critic's next value by delta moves the other critics'
    residuals by what the combination passes on: nothing for a minimum (the
    raised critic is never below the rest), gamma n / (kept) delta for TQC,
    where n of the raised critic's atoms stay among those kept."""
    others = list(range(1, spec.critics))
    base = Run(edits=QUIET, config=ad.variants.all_critics)
    raised = dataclasses.replace(
        base, edits=Edits(quiet=True, shift=delta, shift_members=[0])
    )
    measured = response(ad, base, raised, members=others, delta=delta)
    want = 0.0
    if spec.combine == "truncated":
        kept = spec.critics * (spec.quantiles - spec.dropped)
        staying = max(spec.quantiles - spec.dropped * spec.critics, 0)
        want = ad.gamma * staying / kept / ad.reward_scale
    name = f"combine.{spec.combine}"
    return [_result(name, _close(measured, want), measured, want)]


def next_state(ad: UpdateAdaptor, spec: Spec, scale: float = 0.1) -> list[Result]:
    """The target reads s' through the critics: with a policy blind to the
    state, changing s' still moves the critics' gradient on live rows, and
    moves nothing on terminated rows (unless batch statistics tie rows)."""
    out = []
    for case, terminated in (("live", 0.0), ("terminated", 1.0)):
        name = f"next_state.{case}"
        if terminated and spec.rows_coupled:
            out.append(_skipped(name, "batch statistics tie rows (by design)"))
            continue
        blind = Edits(policy=(0.0, 0.0))
        start = _bias(ad, Run(Batch(terminated=terminated), blind))
        moved = _bias(ad, Run(Batch(terminated=terminated, next_obs=scale), blind))
        paid = _bias(ad, Run(Batch(terminated=terminated, reward=scale), blind))
        relative = _relative(moved, start, paid - start)
        # 1e-3 and 1e-6: a live row's response is of order 1, a masked row's is 0.
        ok = relative < 1e-6 if terminated else relative > 1e-3
        out.append(_result(name, ok, relative, "0" if terminated else ">1e-3"))
    return out


def rows_mix(ad: UpdateAdaptor, spec: Spec, scale: float = 0.5) -> list[Result]:
    """Rows do not mix: in a live batch with one terminated row, that row's
    s' reaches nothing. A term broadcast across rows, (B,) against (B, 1), or
    a mask on the wrong rows, makes it reach the others."""
    if spec.rows_coupled:
        return [_skipped("rows_mix", "batch statistics tie rows (by design)")]
    one_ended = Batch(terminated=[1.0] + [0.0] * (ad.rows - 1))

    def critic(batch: Batch) -> np.ndarray:
        return _grad(ad.run(Run(batch)), "critic").flat

    start = critic(one_ended)
    moved = critic(dataclasses.replace(one_ended, next_obs=scale, next_obs_rows=[0]))
    paid = critic(dataclasses.replace(one_ended, reward=scale))
    relative = _relative(moved, start, paid - start)
    return [_result("rows_mix", relative < SAME, relative, 0.0)]


def actor_reads(ad: UpdateAdaptor, spec: Spec) -> list[Result]:
    """The actor loss reads the critics before their step ("current") or
    after it ("stepped"): its gradient ignores the critics' learning rate
    exactly when it reads them before."""
    scale = ad.variants.critic_step_scale
    if scale is None:
        note = "the adaptor cannot vary the critics' step alone"
        return [_skipped("actor_reads", note, spec.actor_reads)]
    slow = _grad(ad.run(Run(config=scale(1.0))), "actor").flat
    fast = _grad(ad.run(Run(config=scale(10.0))), "actor").flat
    reads = "current" if np.allclose(slow, fast, rtol=1e-7, atol=1e-12) else "stepped"
    return [_result("actor_reads", reads == spec.actor_reads, reads, spec.actor_reads)]


def temperature(ad: UpdateAdaptor, spec: Spec) -> list[Result]:
    """J(alpha) = -alpha (log pi + H) (Haarnoja et al. 2018b, eq. 18), H the
    target entropy: alpha rises when the policy's entropy is below H and
    falls above it. A narrow policy is below, a unit one above."""
    narrow = _narrow(ad)
    cases = (
        ("narrow", narrow, log_prob_mean(0.0, narrow, ad.dims)),
        ("wide", 0.0, log_prob_mean_unit(ad.dims)),
    )
    out = []
    for case, log_std, expected_log_prob in cases:
        run = Run(edits=Edits(policy=(0.0, log_std)), updates=spec.delay)
        last = ad.run(run)[-1]
        moved = float(last.after["temperature"][0] - last.before["temperature"][0])
        want = np.sign(expected_log_prob + ad.target_entropy)
        note = f"E log pi = {expected_log_prob:.2f}"
        ok = bool(np.sign(moved) == want)
        out.append(_result(f"temperature.{case}", ok, moved, f"sign {want:+.0f}", note))
    return out


def fixed_temperature(ad: UpdateAdaptor, spec: Spec) -> list[Result]:
    """With the temperature fixed (Haarnoja et al. 2018a), alpha never moves."""
    if ad.variants.fixed_alpha is None:
        return [_skipped("temperature.fixed", "no fixed-temperature setting")]
    steps = ad.run(Run(config=ad.variants.fixed_alpha, updates=spec.delay))
    moved = any(
        bool(np.any(s.after["temperature"] != s.before["temperature"])) for s in steps
    )
    return [_result("temperature.fixed", not moved, moved, False)]


def normalised_inputs(
    ad: UpdateAdaptor, spec: Spec, shift: float = 1.0
) -> list[Result]:
    """Every network reads observations through the same normaliser: shifting
    all observations and the normaliser's mean together changes no gradient.
    A network that reads raw observations breaks this."""
    config = ad.variants.normalise
    if config is None:
        return [_skipped("normalised_inputs", "no observation normalisation")]
    here = ad.run(Run(Batch(), Edits(obs_norm=(0.3, 2.0)), config, spec.delay))
    there = ad.run(
        Run(
            Batch(obs_shift=shift),
            Edits(obs_norm=(0.3 + shift, 2.0)),
            config,
            spec.delay,
        )
    )
    out = []
    kinds: tuple[Kind, Kind] = ("critic", "actor")
    for kind in kinds:
        a, b = _grad(here, kind).flat, _grad(there, kind).flat
        relative = _relative(b, a, a)
        out.append(_result(f"normalised_inputs.{kind}", relative < SAME, relative, 0.0))
    return out


Check = Callable[[UpdateAdaptor, Spec], list[Result]]
CHECKS: tuple[Check, ...] = (
    trains,
    discount,
    n_step,
    entropy,
    combine,
    next_state,
    rows_mix,
    actor_reads,
    temperature,
    fixed_temperature,
    normalised_inputs,
)


def run_all(
    ad: UpdateAdaptor, spec: Spec, checks: Optional[Sequence[Check]] = None
) -> list[Result]:
    """Every check on one adaptor. A check that raises is ``crashed``, with
    the error in ``measured``: never a pass, and never a catch."""
    out: list[Result] = []
    for check in CHECKS if checks is None else checks:
        try:
            out += check(ad, spec)
        except Exception as error:  # pylint: disable=broad-exception-caught
            said = f"{type(error).__name__}: {error}"
            out.append(Result(check.__name__, "crashed", said, "no error"))
    return out
