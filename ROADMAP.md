# Gym roadmap

## G0. Prepare for the Arena handoff

**Current stage.** The code dependency is intentionally pending. Arena has
priority. A maintainer may prepare a short mapping from the published Arena
contracts to training observations, action records and replay assertions as
those contracts become available. Capture gaps locally. Do not build a second
evaluator, start model runs or keep polling for changes. If no eligible work
remains, leave a handoff and pause until a release is available.

Exit evidence: the [Arena A3 milestone](https://github.com/JunLin615/os-optics-arena/blob/c3cfd242714eb2b4a6acf3a755720b4d89d8e5b6/ROADMAP.md)
has passed its independent audit and a released bundle contains the following.

- A versioned task with a redistributable native Project, provenance and notices.
- A pinned OS Eval command and complete runtime recipe with artifact digests.
- A reference report with components, score, measurement validity, precision
  and a negative example.

An independent stage reviewer must verify this handoff before G1. Use the same
[review procedure](AGENTS.md) at each subsequent stage boundary.

## G1. Replay an archived design

First adopt the immutable bundle in a dedicated PR, updating the pending lock
and its validator together. Load the native task in a clean workspace and invoke
the released OS Eval. Check identity, each metric, hard constraints and total.
Test failure on a changed artifact and on the negative example.

Exit evidence: reproduce a published Arena result offline within the declared
precision without cloning other development branches or contacting a model.

## G2. Train on decisions

Add reset, action, observation and termination contracts. Record state
transitions and budgets. Map score changes to training rewards without changing
the judge. Track ancestry for generated variants and partition task families.

Exit evidence: replay a multi-step episode with a failed action and recovery.
Verify that the official final score matches Arena, training feedback cannot
change it and replay works without the original model provider.
