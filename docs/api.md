# API reference

Generated from the docstrings. Everything here is importable from
`probing_environments` (as `pe`) unless its heading says otherwise.

## Probes

::: probing_environments.probe

::: probing_environments.probes.Probe

::: probing_environments.probes.Query

::: probing_environments.Readouts

::: probing_environments.ids

The ladders and the default seeds:

- `pe.LADDER`: the discrete probes, in order: `value-loss`, `backprop`,
  `discounting`, `advantage`, `coupling`, `memory`;
- `pe.CONTINUOUS_LADDER`: `value-loss-continuous`, `backprop-continuous`,
  `discounting-continuous`, `advantage-continuous`, `coupling-continuous`;
- `pe.SEEDS`: the seeds `run_ladder` and `provisional` use, 0 to 7.

## Running probes through an agent

::: probing_environments.run_ladder

::: probing_environments.run

::: probing_environments.Agent

::: probing_environments.Task

::: probing_environments.provisional

::: probing_environments.prove

::: probing_environments.faults

## Verdicts

::: probing_environments.Verdict

::: probing_environments.Report

::: probing_environments.Proof

::: probing_environments.ProbeFailure

::: probing_environments.ProbeSkipped

::: probing_environments.Unsupported

## Environments

::: probing_environments.make

::: probing_environments.specs.ProbeSpec

::: probing_environments.envs.ProbeEnv

## Adaptors

::: probing_environments.adaptors.sb3.SB3

::: probing_environments.adaptors.sb3.readouts

## Canaries

::: probing_environments.canaries.run_all

::: probing_environments.canaries.run_collect

::: probing_environments.canaries.UpdateAdaptor

::: probing_environments.canaries.Variants

::: probing_environments.canaries.Run

::: probing_environments.canaries.Batch

::: probing_environments.canaries.Edits

::: probing_environments.canaries.Step

::: probing_environments.canaries.Gradient

::: probing_environments.canaries.CollectAdaptor

::: probing_environments.canaries.CollectStep

::: probing_environments.canaries.Spec

The specs that ship: `canaries.SAC`, `canaries.REDQ`, `canaries.TQC` and
`canaries.CROSSQ`, also by name in `canaries.SPECS`.

::: probing_environments.canaries.Result

::: probing_environments.canaries.score

::: probing_environments.canaries.catch_rate
