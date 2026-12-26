# Upgrading from 0.5 and 0.6

0.7 is a minor release with breaking changes (the package is below 1.0).
0.6.0 was never published, so from PyPI you upgrade from 0.5.1: also read
the 0.6.0 entry of the changelog (gymnax 1.0 and its six-value step,
`is_terminated`, pytest no longer installed).
The environment classes keep their names and import paths; the check
functions and the function adaptors are replaced.

## Install

JAX is no longer installed with the package. Code that imports
`probing_environments.gymnax_envs` or calls `probing_environments.make`
installs the `[jax]` extra:

```bash
pip install "probing-environments[jax]"
```

## The checks

| 0.5 / 0.6 | 0.7 |
|---|---|
| `check_loss_or_optimizer_value_net(PPO, init_agent, train_agent, get_value)` | `pe.run_ladder(SB3(PPO, n_steps=32, batch_size=32), ["value-loss"])` |
| `check_backprop_value_net(...)` | probe `backprop` |
| `check_reward_discounting(..., get_gamma)` | probe `discounting` (γ 0.8 by default) |
| `check_advantage_policy(...)` | probe `advantage` |
| `check_actor_and_critic_coupling(...)` | probe `coupling` |
| `check_recurrent_agent(...)` | probe `memory`, with a `memory` readout |
| `check_advantage_policy_continuous(...)` | probe `advantage-continuous` |
| `check_actor_and_critic_coupling_continuous(...)` | probe `coupling-continuous` |
| `check_boundary_action_saturation(...)` | probe `saturation` |
| `check_average_reward(...)` | removed: it could not fail meaningfully. `TwoChoiceMDP` stays. |
| a check with `gymnax=True` on your own JAX agent | train on `pe.make(id)`, then `pe.probe(id).check(value=...)` |
| the whole set, in your tests | `pe.run_ladder(agent).raise_on_failure()` |

A check no longer stops at its first failed `assert`: it returns a verdict
for every reading, and `raise_on_failure()` raises `ProbeFailure`, a subclass
of `AssertionError`, so a test that expected an `AssertionError` still does.
It works under `python -O`, where 0.6's checks passed silently.

## The adaptors

`init_agent`, `train_agent`, `get_value`, `get_policy`, `get_action` and
`get_gamma` are replaced by one method on one object:

```python
import probing_environments as pe


class MyAgent:
    """A stand-in: it reads V = 1 once trained. Yours trains on task.env."""

    def train(self, task):  # task.env, task.gamma, task.seed, task.budget
        trained = task.budget > 0
        return pe.Readouts(value=lambda obs: 1.0 if trained else 0.0, updates=task.budget)


report = pe.run_ladder(MyAgent(), ["value-loss"], seeds=(0,))
report.raise_on_failure()
```

`probing_environments.adaptors.SB3(PPO, **settings)` replaces the 0.6 SB3
functions. The `template`, `rlberry` and `ajax` adaptors are removed; Ajax
ships its own.

## Behaviour changes

Each change below is pinned by a test that records every environment's
behaviour, compared between 0.6.0 and 0.7.0.

**Every environment**

- Rewards are float32 (gymnax) or `float` (Gymnasium); some were integers.
- `terminated` and `truncated` are never both true. The discrete gymnax
  environments reported both on their last step, because their time limit
  equalled the episode's length; their `max_steps_in_episode` is now 1,000.
- `is_terminated(state, params)` is true only once the episode's last step
  has been taken; the one-step environments answered true for any state.
- `name` is the class name; seven environments reported
  `"ValueLossOrOptimizerEnv"`.
- The observation space contains every observation, the final one included.
- The gymnax state has a third field, `s` (the row of the probe's table).
  A state built as `EnvState(x=..., time=...)` leaves it at -1, and the
  environment then finds the row from the observation `x`, as 0.6 did. The
  memory probe's middle step is the exception: both rows there observe 2.0,
  so build that state with `s`.

**Changed answers or dynamics**

- `ValueLossOrOptimizerEnv` (both) and the discrete
  `AdvantagePolicyLossPolicyUpdateEnv` observe 1.0, not 0: a ReLU network
  with zero biases could only learn them through its output bias.
- The continuous `AdvantagePolicyLossPolicyUpdateEnv` declares the action box
  [-1, 1] (was [0, 1]) and pays the clipped action.
- The continuous `PolicyAndValueEnv` declares the action box [-1, 1] (was
  [0, 1]) and pays the clipped action times the observation, -1 or 1 (was
  +1 or -1 by the action's sign). The gymnax version already observed -1 or
  1; the Gymnasium one observed 0 or 1.
- The discrete `PolicyAndValueEnv` treats a shape-(1,) action as a scalar:
  action 1 given as `[1]` paid 0 for the right answer.
- `TwoChoiceMDP` reports `num_actions` 2 (was 1).

**Gymnasium environments**

- They are generated from the same tables as the gymnax ones and behave the
  same: the Gymnasium `PolicyAndValueEnv` pays 0, not -1, for the wrong
  action, and `AdvantagePolicyLossPolicyUpdateEnv` pays 0 for action 1.
- `AdvantagePolicyLossPolicyUpdateEnvContinuous` observes 1.0, not 0, and
  `PolicyAndValueEnvContinuous` observes -1 or 1, not 0 or 1.
- Observations are float32 arrays (an int for `TwoChoiceMDP`), inside the
  declared space; all eight now pass Gymnasium's `check_env`.
- `RewardDiscountingEnv`'s first episode is two steps long, like the others
  (it was three).
- `TwoChoiceMDP` ends at its time limit with `truncated`, not `terminated`.
- The constructors take `render_mode` and `time_limit`; the 0.6 `num_envs`
  and `sequential` arguments are gone.
- New classes: `RecurrentValueEnv`, and `ValueLossOrOptimizerEnvContinuous`,
  `ValueBackpropEnvContinuous`, `RewardDiscountingEnvContinuous`.
- Importing `probing_environments` registers every environment:
  `gymnasium.make("ProbingEnvironments/Discounting-v0")`.

**Draws.** The random start observations are drawn as in 0.6.0, from the
same keys and seeds.
