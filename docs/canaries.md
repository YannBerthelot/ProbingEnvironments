# Canaries and probes

The package tests an agent at two depths.

| | Canaries | Probes |
|---|---|---|
| What runs | one update, on a batch the check chooses | a short training run on a tiny environment |
| Cost | seconds, no training | a few thousand steps per probe |
| What it reads | the update's gradients and parameter moves | the trained value or policy |
| What it needs from you | an adaptor around your update function | an adaptor around your training loop |
| Where the answer comes from | the algorithm's paper, in closed form | the environment's rules, in closed form |

Run the canaries first: they are cheaper and point at one line of the update.
The probes then show that the pieces learn together.

!!! note "Status"
    New in 0.7.0. The update checks cover SAC, REDQ, TQC and CrossQ; the
    collection checks cover any off-policy collector. On-policy algorithms
    have probes and no update canaries yet.

## Running the canaries

Specifications ship for four algorithms: `canaries.SAC`, `canaries.REDQ`,
`canaries.TQC` and `canaries.CROSSQ` (also by name in `canaries.SPECS`),
each with the source of every item it asserts.

A canary puts the networks in a known configuration (critics that output 0, a
policy blind to the state with a known mean and spread, a set temperature),
feeds one update a chosen batch, and compares what the update computes with
the specification.

```python
from probing_environments import canaries

results = canaries.run_all(MyAdaptor(), canaries.SAC)
for r in results:
    print(r.status, r.name, r.measured, r.expected, r.note)
```

Each result is `passed`, `flagged`, `not_tested` (your library has no such
setting, for example no n-step returns) or `crashed`. A `flagged` result is a
reading a person should look at.

`MyAdaptor` implements `canaries.UpdateAdaptor`: a few numbers (`gamma`,
`reward_scale`, `tau`, `dims`, `rows`, `target_entropy`, `min_log_std`), the
settings the checks vary (`variants`), and one method, `run(run)`, which
returns one `canaries.Step` per update: the gradients in call order and each
parameter group's values before and after. The adaptor belongs in your
library's tests. The package's own tests hold a complete one, for a small
agent written from the SAC, REDQ, TQC and CrossQ papers:
[`tests/canaries/reference_sac.py`](https://github.com/YannBerthelot/ProbingEnvironments/blob/main/tests/canaries/reference_sac.py).

Three rules for an adaptor:

- **Runs must repeat.** Two calls with the same `Run` must give identical
  gradients: build from a fixed seed, and use fixed keys for the batch and
  every sample the update draws. Every check compares runs that differ only
  by what they name, so noise would read as an effect. `run_all` runs the
  same `Run` twice first; if the gradients differ, it reports `repeatable`
  as `not_tested` and runs nothing else.
- **Give a `gamma` variant if you can.** With `Variants(gamma=...)`, a
  function from a discount to your config, the target checks read at γ = 0.5,
  where γ, γ², γⁿ and 1 stand far apart. Without one they read at your
  `gamma`, and their tolerance tightens to half the distance to the nearest
  wrong answer: at γ = 0.99, γ and γ² stand only 1 % apart.
- **Describe your configuration.** The checks take the number of critics
  from your gradients, but a TQC's quantiles per critic and atoms dropped
  come from the spec: for a TQC configured otherwise than the paper's,
  `dataclasses.replace(canaries.TQC, quantiles=..., dropped=...)`.

Equality checks use your gradients' dtype: float32 and float64 both work.

## What each canary checks

| Canary | The update must |
|---|---|
| `trains.*` | step the critics on every update, the actor and the temperature when they are due; keep every gradient finite; move the targets by Polyak averaging |
| `discount.live`, `.terminated`, `.truncated`, `.n_step` | discount V(s') by γ, drop it on a terminated row, keep it on a truncated one, and use γⁿ on an n-step row |
| `entropy.target`, `entropy.terminated` | subtract α log π(a'\|s') in the target, with the tanh term, summed over action dimensions, and drop it with the bootstrap on a terminated row |
| `combine.*` | combine the critics into one target as the algorithm says (the minimum, or TQC's truncated pool), not one target per critic |
| `next_state.*` | read s' in the target on live rows, and not on terminated rows |
| `rows_mix` | keep each row's target to its own row |
| `actor_reads` | have the actor loss read the critics the algorithm names (before or after their step) |
| `temperature.*` | raise α when the entropy is below its target and lower it above; leave a fixed α alone |
| `normalised_inputs.*` | give every network the same normalised observations |

## The collection step

`canaries.run_collect(collector)` checks one environment step of an
off-policy collector against what the environments themselves returned. The
collector implements `canaries.CollectAdaptor`: one method,
`step(setup, uniform=False, policy=None)`, returning a `canaries.CollectStep`
for one of three set-ups described in `probing_environments.canaries.collection`
(several envs; an action box other than [-1, 1]; one env terminating and one
truncating in the same step, both with a running episode return). The step
reports what the environments received and returned (`env` holds each
environment's reward, flags and its own next observation, the final one
before any reset) beside what the collector stored, so each replay row can
be compared with its environment.

| Canary | The collector must |
|---|---|
| `collect.counter` | count one step per environment |
| `collect.warmup_independent` | draw each warm-up action component independently |
| `collect.samples`, `collect.row_action` | act with a sample of the policy, not its mean, and store that executed action |
| `collect.box_*`, `collect.stored_units_*` | reach the action box's edges, and store the action in the policy's [-1, 1] units |
| `collect.row_reward`, `.row_terminated`, `.row_truncated`, `.row_next_obs` | store each environment's own reward, flags and next observation |
| `collect.truncated_next_obs` | store the final observation of a truncated episode, not the reset one |
| `collect.resets_independent` | reset environments independently |
| `collect.episode_*` | log episode returns that sum their rewards and restart at every end |

## Which probe covers the same building block

This pairing is a reading of what each test exercises, not a measured overlap.
A canary and its probe can disagree, and that is information: a passing canary
with a failing probe points outside the update (collection, replay,
schedules); a failing canary with a passing probe is a bug the short training
run did not need.

| Probe | Canaries on the same building block |
|---|---|
| `value-loss` | `trains.critic`, `trains.finite`, `discount.live` |
| `backprop` | `next_state.live`, `rows_mix`, `normalised_inputs` |
| `discounting` | `discount.live`, `discount.terminated`, `discount.truncated`, `discount.n_step`, `entropy.terminated` |
| `advantage`, `advantage-continuous` | `trains.actor`, `actor_reads`, `entropy.target`, `temperature.*` |
| `coupling`, `coupling-continuous` | `combine.*`, `actor_reads` |
| `memory` | none: no canary covers memory |

Two gaps to know about. No canary checks that the actor's step lowers its own
objective, which is what the advantage probe tests by training. And the
canaries cover the SAC family only; on-policy agents have probes and no
canaries yet.
