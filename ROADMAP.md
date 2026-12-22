# Gym roadmap

## G0. Prepare for the Arena handoff

**Current stage. Paused for Arena.** The [G0 handoff](docs/arena-handoff.md)
maps the pinned planning evidence to Gym observations, actions and replay
checks. The [integration lock](integration.lock.json) stays pending.
`python tools/check.py` validates the pending lock and planning links in
the text. The check skips HTML comments, inline code and fenced examples.
It cannot verify a release. Capture gaps here. Do not poll upstream, build
a second evaluator or start model runs.

Exit evidence: the [Arena A3 milestone](https://github.com/JunLin615/os-optics-arena/blob/c3cfd242714eb2b4a6acf3a755720b4d89d8e5b6/ROADMAP.md)
has passed its independent audit and a released bundle contains the following.

- A versioned task with a redistributable native Project, provenance and notices.
- A pinned OS Eval command and complete runtime recipe with artifact digests.
- A reference report with components, score, measurement validity, precision
  and a negative example.

Once that evidence is available, request independent Gym stage review of the
release and archive replay. Record the report under `docs/reviews/`, resolve
blocking findings and obtain independent verification before G1. Use the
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
