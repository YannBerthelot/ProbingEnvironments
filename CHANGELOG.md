# Changelog

Notable changes to ProbingEnvironments. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[semantic versioning](https://semver.org/).

## [Unreleased]

## [0.7.0]

### Upgrading from 0.5.1

0.6.0 was prepared but never published, so 0.7.0 follows 0.5.1 on PyPI; these
notes cover every step from 0.5.1. A minor release, because these changes
break code written for 0.5. The
[upgrade guide](https://yannberthelot.github.io/ProbingEnvironments/latest/upgrading/)
maps every 0.5 call to its 0.7 equivalent and lists each behaviour change.

- **JAX moved to the `[jax]` extra.** The core installs NumPy and Gymnasium
  only. Code that imports `probing_environments.gymnax_envs` or calls
  `probing_environments.make` installs `probing-environments[jax]`, which
  brings gymnax 1.0 or newer (0.5.1 required gymnax 0.0.9).
- **The gymnax environments follow the gymnax 1.0 API.** `env.step` returns
  six values, `(obs, state, reward, terminated, truncated, info)`: unpack the
  extra one, and bootstrap your value targets at `truncated` steps. Subclasses
  implement `is_terminated(state, params)`, not `is_terminal`, and `get_obs`
  takes `(state, params=None, key=None)`.
- **The check functions and the function adaptors are removed:**
  `probing_environments.checks`, the functions of `adaptors.sb3`,
  `adaptors.template`, `adaptors.rlberry` and `adaptors.ajax`. Use
  `pe.run_ladder(agent)` or `pe.probe(id).check(...)` instead.
- **The environments are honest, which changes some behaviour.** Rewards are
  floats; `terminated` and `truncated` are never both true; `name` is the
  class name; observation spaces contain every observation. The value-loss
  environments, the discrete advantage environment and the Gymnasium
  continuous advantage environment observe 1.0, not 0. The continuous
  advantage and coupling environments declare the box [-1, 1], and coupling
  pays the clipped action times its observation, -1 or 1 (the Gymnasium
  version observed 0 or 1). `TwoChoiceMDP` never terminates: its episodes end
  at the time limit, as `truncated`. The Gymnasium environments behave
  exactly as the gymnax ones.
- **The Gymnasium environments draw from their own generator:**
  `reset(seed=s)` seeds `env.np_random` instead of numpy's global generator,
  and a later `reset()` continues that stream. Their constructors take
  `render_mode` and `time_limit`; `num_envs` and `sequential` are gone.
- **The gymnax state has a third field, `s`** (the table row). A state built
  as `EnvState(x=..., time=...)` still steps from its observation `x`, except
  at the memory probe's middle step, which needs `s`.
- **pytest is no longer installed with this package.** Add it to your own
  dependencies if you relied on it.

### Added

- **One definition per environment.** Each probe is a table in
  `probing_environments.specs`; the Gymnasium and gymnax classes are
  generated from it, and the answers are solved from it.
- **Three ways in.** `pe.make(id)` for a gymnax environment (with
  `legacy_step=True` for the five-value step), a Gymnasium id per probe
  (`gymnasium.make("ProbingEnvironments/Discounting-v0")`),
  `pe.probe(id).check(value=..., policy=..., action=..., memory=...)` for your
  own training, and `pe.run_ladder(agent)` to let the library train through
  an adaptor with one method, `train(task) -> Readouts`.
- **`adaptors.SB3(Algo, **settings)`** runs PPO, A2C, SAC, TD3 and DQN
  (the `[sb3]` extra, Stable-Baselines3 2.7 or newer).
- **Verdicts with reasons.** `passed`, `flagged`, `diverged`, `not_tested`
  or `crashed`, with every reading, the interval it had to fall in and the
  nearest named wrong answer. `raise_on_failure()` raises `ProbeFailure`
  (an `AssertionError`) or `ProbeSkipped` (a skip under pytest).
- **`pe.prove(probe, agent, fault, rule)`** shows that a probe catches the
  bug it is named after on your library, with `faults.no_discount`.
- **Canaries: checks of one update or one collection step, with no
  training** (`probing_environments.canaries`). They compare an update's
  gradients and parameter moves with the paper: who trains what, the
  discount on live, terminated, truncated and n-step rows, the entropy term,
  the critic combination, the temperature, rows that must not mix,
  normalised inputs. Specifications ship for SAC, REDQ, TQC and CrossQ. The
  collection checks cover the step counter, warm-up draws, sampled actions,
  action boxes, every replay row against what the environments returned
  (action, reward, flags, next observation), resets and episode returns.
  Each check is tested against a reference agent written from the papers,
  with a planted bug for every check.
- New probes and environments: `memory` on Gymnasium, `value-loss`,
  `backprop` and `discounting` with continuous actions on Gymnasium, and the
  `saturation` probe.
- `probing_environments.__version__` and type information (`py.typed`).
- A documentation site with an upgrade guide, a page on canaries and probes,
  and an API reference.

### Changed

- **The provisional verdict rule** (`pe.provisional`) requires every seed to
  pass, a counter of updates that moved, and a reading that was wrong before
  training. A seed outside its interval is retrained once at twice the
  budget before the probe is flagged, and the report names the seeds that
  were only slow. The rule is not yet a stable promise.
- The discounting probe trains at γ = 0.8 by default (0.5 in 0.6), where
  every named wrong answer stands apart from the right one.
- Python 3.11 or newer, with no upper bound on the core.

### Removed

- `check_average_reward`: it accepted the wrong average reward and could not
  run on the gymnax environment. `TwoChoiceMDP` stays.
- The `mypy-extensions` and `chex` dependencies.

### Fixed

- Checks no longer pass under `python -O`.
- The continuous coupling check bounds V from above: V = 100 passed.
- `RecurrentValueEnv` kept its first observation on the instance, so
  vectorised copies shared it.
- The Gymnasium `RewardDiscountingEnv`'s first episode was three steps long.
- A NaN Q-value no longer reads as a greedy choice of action 0.

### Internal

- Characterization pins (`tests/characterization/`) record every
  environment's behaviour; this release's pin diff is the source of the
  upgrade notes.

## [0.6.0] - not published

Prepared but never released. Everything below ships in 0.7.0, whose notes
repeat its upgrade steps.

### Upgrading from 0.5.1

A minor release, because these changes break code written for 0.5.1:

- **gymnax 1.0 or newer is required.** 0.5.1 required gymnax 0.0.9, so it
  could not be installed next to gymnax 1.x, and its environments failed on
  their first step under gymnax 1.0. Upgrade gymnax to `>=1.0`.
- **The gymnax environments follow the gymnax 1.0 API.**
  - `env.step` returns six values,
    `(obs, state, reward, terminated, truncated, info)`, instead of five.
    Unpack the extra value, and bootstrap your value targets at `truncated`
    steps: a time limit is no longer folded into `done`.
  - Environments implement `is_terminated(state, params)` instead of
    `is_terminal`. Rename it in your subclasses.
  - `get_obs` takes `(state, params=None, key=None)`. Add the two optional
    arguments to your overrides.
- **The gymnax `TwoChoiceMDP` never terminates.** Its episodes now end only
  at the time limit, reported as `truncated`, so an agent should bootstrap
  there.
- **pytest is no longer installed with this package.** It moved to the
  development dependencies; add it to your own if you relied on it.
- **The Gymnasium environments draw from their own generator.**
  `reset(seed=s)` seeds `env.np_random`, as Gymnasium specifies, instead of
  reseeding numpy's global generator, and a later `reset()` continues that
  stream. Seeded start observations no longer match 0.5.1's, where only the
  first one depended on the seed. If your code relied on `reset` seeding
  `np.random`, seed it yourself.

### Added

- The `sb3` extra: `pip install "probing-environments[sb3]"` installs
  Stable-Baselines3 for the premade adaptor.
- A documentation site, versioned per release:
  https://yannberthelot.github.io/ProbingEnvironments/

### Changed

- `jax`, `flax` and `numpy` are declared as dependencies. The package
  imports them directly; before, they only arrived through gymnax.
- `six` is declared: gymnax 1.0.1 imports it without declaring it, so a fresh
  install could not import the package.
- Python 3.11 to 3.14 is supported; gymnax 1.0.1 supports Python below 3.15.
- The package is built with hatchling and versioned from git tags. Release
  tags are now named `vX.Y.Z`; earlier ones had no `v`.

### Deprecated

- `probing_environments.adaptors.ajax` warns on import and will be removed in
  0.7.0. Ajax ships its own probe adaptor in its test suite.
- 0.7.0 replaces the check functions and the function adaptors with a new
  API, and removes `probing_environments.checks`, the adaptor functions of
  `probing_environments.adaptors.sb3`, `adaptors.template` and
  `adaptors.rlberry` (which does not run with the current checks). They do
  not warn. The environment classes and their import paths stay.

### Fixed

- A seeded run through the SB3 adaptor is reproducible. The Gymnasium
  environments reseeded numpy's global generator from OS entropy on every
  automatic reset, so each run differed and the README's PPO example failed
  about once in 50 runs.
