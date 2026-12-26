<h1 align="center">ProbingEnvironments</h1>

<p align="center">
  <b>Known-answer tests for deep RL agents.</b><br/>
  Tiny environments whose right values and actions follow from their rules, and checks of a single update against the algorithm's paper. A wrong answer points at the part that is broken, in seconds, without a long training run.
</p>

<p align="center">
  <a href="https://yannberthelot.github.io/ProbingEnvironments/"><img alt="Documentation" src="https://img.shields.io/badge/docs-yannberthelot.github.io%2FProbingEnvironments-blue"></a>
  <a href="https://github.com/YannBerthelot/ProbingEnvironments/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/YannBerthelot/ProbingEnvironments/ci.yml?branch=main&label=CI"></a>
  <a href="https://codecov.io/gh/YannBerthelot/ProbingEnvironments"><img alt="Coverage" src="https://img.shields.io/codecov/c/github/YannBerthelot/ProbingEnvironments"></a>
  <a href="https://pypi.org/project/probing-environments/"><img alt="PyPI" src="https://img.shields.io/pypi/v/probing-environments"></a>
  <a href="https://pypi.org/project/probing-environments/"><img alt="Python" src="https://img.shields.io/pypi/pyversions/probing-environments"></a>
  <a href="https://github.com/YannBerthelot/ProbingEnvironments/blob/main/LICENSE"><img alt="License" src="https://img.shields.io/badge/license-MIT-green"></a>
</p>

<p align="center">
  <a href="#install">Install</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#the-probes">The probes</a> ·
  <a href="#reading-a-result">Reading a result</a> ·
  <a href="#connecting-your-library">Connecting your library</a> ·
  <a href="https://yannberthelot.github.io/ProbingEnvironments/">Documentation</a>
</p>

A deep-RL agent that learns slowly, or not at all, can have a dozen causes,
and some bugs hide others. ProbingEnvironments takes them apart at two
depths:

- **Probes** train your agent briefly on a one- or two-step environment
  whose correct value or action is known in closed form. Each tests one part
  of an agent: the value loss, backpropagation, discounting, the policy
  update, the coupling of actor and critic, memory. Run them in order: the
  first that fails tells you where to look.
- **Canaries** need no training at all. They feed one update a chosen batch
  and compare its gradients and parameter moves with the algorithm's paper:
  the discount on terminated and truncated rows, the entropy term, how the
  critics combine, who trains when. They cover SAC, REDQ, TQC and CrossQ, and
  the collection step of any off-policy agent.

Both read an answer derived from the rules, never from a run, and both come
with planted bugs that the package's own tests require them to catch.

## Install

```bash
pip install probing-environments            # NumPy + Gymnasium only
pip install "probing-environments[jax]"     # adds the gymnax environments
pip install "probing-environments[sb3]"     # adds the Stable-Baselines3 adaptor
```

The core installs no deep-learning framework, and importing it loads none.
Python 3.11 to 3.14.

## Quickstart

Every snippet in this README runs as written, each in a fresh Python
process: the test suite executes them that way.

### Test a Stable-Baselines3 agent

```python
from stable_baselines3 import PPO

import probing_environments as pe
from probing_environments.adaptors import SB3

agent = SB3(PPO, n_steps=32, batch_size=32, learning_rate=1e-3)
report = pe.run_ladder(agent)  # both ladders, 8 seeds each, about 90 s on a CPU
print(report)
report.raise_on_failure()  # the line that makes it a test
```

`run_ladder` runs the discrete ladder (`pe.LADDER`) then the continuous one
(`pe.CONTINUOUS_LADDER`); a probe the agent cannot run, such as `memory` for
a feed-forward agent or a discrete probe for SAC, is `not_tested`. Pass a
list of probe ids to run fewer, `seeds=` to change the seeds and `budgets=`
(probe id to steps) to change a budget. Settings are yours:
`SB3(algo, policy="MlpPolicy", n_envs=1, **settings)` sets only the discount,
the seed and `device="cpu"` (which your settings may override), so pick a
rollout that fits the probe's budget (2,000 steps for most).

### Check your own training loop

Train on the probe's environment however you like, then hand `check` a
function that reads your critic or actor on a raw observation.

```python
import gymnasium as gym
import numpy as np

import probing_environments as pe

probe = pe.probe("discounting")  # gamma 0.8: V(0) = 0.8 and V(1) = 1
env = gym.make("ProbingEnvironments/Discounting-v0")

# Stand-in for your agent: tabular TD(0) at the probe's discount.
values = {0.0: 0.0, 1.0: 0.0, 2.0: 0.0}
for episode in range(300):
    obs, _ = env.reset(seed=episode)
    done = False
    while not done:
        nxt, reward, terminated, truncated, _ = env.step(0)
        target = reward + probe.gamma * (0.0 if terminated else values[float(nxt[0])])
        values[float(obs[0])] += 0.1 * (target - values[float(obs[0])])
        obs, done = nxt, terminated or truncated

result = probe.check(value=lambda obs: values[float(obs[0])])
print(result.status)  # passed
result.raise_on_failure()

# The same loop without discounting reads V(0) = 1: flagged, and named.
print(probe.check(value=lambda obs: 1.0).report)
```

### Use an environment directly

```python
import gymnasium as gym
import jax

import probing_environments as pe

genv = gym.make("ProbingEnvironments/Coupling-v0")  # Gymnasium, NumPy only
env, params = pe.make("coupling")                     # gymnax 1.0, needs [jax]
obs, state = env.reset(jax.random.PRNGKey(0), params)
obs, state, reward, terminated, truncated, info = env.step(
    jax.random.PRNGKey(1), state, 0, params
)
```

`pe.make(id, legacy_step=True)` returns gymnax's five-value step, for JAX
loops written before gymnax 1.0. The classes are importable too, from
`probing_environments.envs` (Gymnasium) and `probing_environments.gymnax_envs`
(gymnax), under the same names as in 0.6.

### Check one update, with no training

The canaries drive your update through a small adaptor: one method,
`run(run)`, that builds the agent from a fixed seed, puts its networks in
the configuration the canary asks for, runs the update on the batch it
describes and returns the gradients and parameters. See
[Canaries and probes](https://yannberthelot.github.io/ProbingEnvironments/latest/canaries/)
for the adaptor and the list of checks; the package's tests hold a complete
one, for a small agent written from the SAC, REDQ, TQC and CrossQ papers.

## The probes

Run them in this order: each assumes the ones before it pass. Every probe
but memory also has a continuous-action version, `<id>-continuous` (actions
in [-1, 1]; Gymnasium id `ProbingEnvironments/<Id>Continuous-v0`).

| Probe | Gymnasium id | Environment | A correct agent reads | If it fails, look at |
|---|---|---|---|---|
| `value-loss` | `ProbingEnvironments/ValueLoss-v0` | one observation, one step, reward 1 | V = 1 | the value loss or the optimiser |
| `backprop` | `ProbingEnvironments/Backprop-v0` | observation 0 or 1, reward equal to it | V(0) = 0, V(1) = 1 | backpropagation, or what the critic observes |
| `discounting` | `ProbingEnvironments/Discounting-v0` | 0, then 1, then the end; reward 1 at the end | V(0) = γ, V(1) = 1 | discounting, the done mask, the bootstrap |
| `advantage` | `ProbingEnvironments/Advantage-v0` | two actions; action 0 pays 1, action 1 pays 0 | P(action 0) ≥ 0.9 | the advantage, the policy loss or update |
| `coupling` | `ProbingEnvironments/Coupling-v0` | observation 0 or 1; the matching action pays 1 | P(match) ≥ 0.9 and V = 1 | how the actor and critic are fed |
| `memory` | `ProbingEnvironments/Memory-v0` | the first observation is the reward two steps later | V(middle) = first observation | the memory, or how hidden state is carried |
| `saturation` | `ProbingEnvironments/AdvantageContinuous-v0` | `advantage-continuous`, asked for action ≥ 0.98 in 50,000 steps | | log-probabilities recomputed through tanh's inverse |

`TwoChoiceMDP` (`ProbingEnvironments/TwoChoice-v0`), two reward cycles of
average reward 1/5 and 2/5, is there for average-reward agents; it has no
probe yet.

Each value is checked two-sided, within half the distance to the nearest
known wrong answer (at most 0.1), and a failure names that wrong answer:
*"V(0): wants [0.720, 0.880]; read 1.000, nearest 'no discount'"*. Two
answers are intervals instead: a probability or action threshold, and
`coupling-continuous`'s V, which must lie in [0.8, 1.1] because a stochastic
policy earns a little under 1. The discounting probe trains at γ = 0.8, the
others at 0.5; `pe.probe(id, gamma)` picks another.

## Reading a result

A check ends in one of five states:

| Status | Meaning |
|---|---|
| `passed` | every seed's every reading is inside its interval |
| `flagged` | a reading is outside: look at it, starting with the first flagged probe |
| `diverged` | a reading is not finite |
| `not_tested` | no verdict: the agent lacks a readout or the action space, no update ran, or the probe could not have failed |
| `crashed` | training raised; the error is in the report |

There is no vote: every seed must train and pass. A seed outside is first
retrained at twice the budget; one that comes inside was slow, not wrong,
and the report says so. A bug that reads a wrong answer reads it at any
budget. The probe must also have been able to fail: before training, at
least one seed must read some answer wrong.

A verdict's `raise_on_failure()` raises `ProbeFailure`, an
`AssertionError`, for `flagged`, `diverged` and `crashed`, and
`ProbeSkipped` (pytest shows it as a skip) for `not_tested`. A report's
raises `ProbeFailure` if any probe failed, and `ProbeSkipped` if no probe
passed, so a ladder that tested nothing never reads green; with
`strict=True`, any `not_tested` probe fails it too.

The rule that turns readings into a verdict, `pe.provisional`, is not yet a
stable promise: it holds only what every candidate rule shares, and a frozen
rule will replace it.

## Connecting your library

`run_ladder` needs one method from your library: train a fresh agent on a
task and return what it can be asked.

```python
import probing_environments as pe


class Oracle:
    """A stand-in that knows the answers; yours trains on task.env."""

    def train(self, task):
        spec, trained = task.probe.spec, task.budget > 0
        values = spec.values(task.gamma)  # exact, solved from the table

        def value(obs):
            return values[spec.obs.index(float(obs[0]))] if trained else 0.0

        def policy(obs):  # action 0 is the better one on "advantage"
            return [1.0, 0.0] if trained else [0.5, 0.5]

        return pe.Readouts(value=value, policy=policy, updates=task.budget)


report = pe.run_ladder(Oracle(), ["value-loss", "backprop", "discounting", "advantage"])
assert report.passed, report
```

A `task` carries the probe (`task.probe`, with its `id`, `gamma` and
`budget`), the Gymnasium environment class (`task.env`; the gymnax one
through `task.make_gymnax()`), the seed, the budget in environment steps (0
means untrained: the runner reads every probe before training too) and the
discount to train at. A `Readouts` field the agent cannot give stays
`None`, and the probes that need it are `not_tested`:

- `value(obs)`: V of a raw observation, a number;
- `policy(obs)`: one probability per action, summing to 1 (anything else is
  an error, never read as an answer);
- `action(obs)`: the deterministic continuous action;
- `memory(observations)`: V along a sequence of observations, one value per
  observation, the agent's memory carried along;
- `updates`: the number of gradient updates run. The runner needs it, so
  that a run that did not train cannot pass; without it every probe is
  `not_tested` and the report says why.

Raise `pe.Unsupported("why")` for a probe your library cannot run.

`pe.prove(probe, agent, fault, rule)` runs a probe healthy and with a planted
fault (`probing_environments.faults.no_discount` trains at γ = 1) and shows
that the probe catches it on your library.

## Upgrading from 0.5 and 0.6

0.7 replaces the `check_*` functions and the function adaptors with the API
above, moves JAX to the `[jax]` extra and makes the environments honest
(observation spaces, flags, names). The
[upgrade guide](https://yannberthelot.github.io/ProbingEnvironments/latest/upgrading/)
maps every 0.5 and 0.6 call to its 0.7 equivalent and lists each behaviour change.

## Related projects

- **[Debugging RL, Without the Agonizing Pain](https://andyljones.com/posts/rl-debugging.html)**,
  Andy L. Jones: the idea and the first five probes come from this post.
- **[bsuite](https://github.com/google-deepmind/bsuite)**: small experiments
  that measure an agent's capabilities, where these probes look for its bugs.
- **[gymnax](https://github.com/RobertTLange/gymnax)** and
  **[Gymnasium](https://github.com/Farama-Foundation/Gymnasium)**: the two
  environment APIs implemented here.
- **[Ajax](https://github.com/YannBerthelot/Ajax)**: JAX agents tested with
  these probes and canaries.

## Contributing, citing, license

Bug reports and new probes are welcome. A new probe is a table in
`specs.py`, a three-line class for it in `envs.py` and in `gymnax_envs/`
(registered in `ENVS` and `env_list`), and its answers in `probes.py`. The
classes take everything from the table, and a test steps both flavours of
every probe through every action against it.

```bash
git clone https://github.com/YannBerthelot/ProbingEnvironments.git
cd ProbingEnvironments
uv sync
make ci   # pre-commit, the small and medium tests with coverage, the docs
```

```bibtex
@misc{probingenvironments2023,
  title        = {ProbingEnvironments: Environments with Known Answers for Debugging Deep RL Agents},
  author       = {Yann Berthelot},
  year         = {2023},
  url          = {https://github.com/YannBerthelot/ProbingEnvironments},
}
```

ProbingEnvironments is MIT-licensed
([LICENSE](https://github.com/YannBerthelot/ProbingEnvironments/blob/main/LICENSE)).
