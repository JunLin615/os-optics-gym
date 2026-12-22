# Gym roadmap

**Current stage G0. Develop in parallel with Arena.** Start with the first
unfinished item below. The [integration lock](integration.lock.json) controls
official Arena adoption only. A pending lock allows development, tests and
merges of Gym features. Record upstream gaps in the [handoff](docs/arena-handoff.md)
and move to the next independent item without polling Arena.

## G0. Build a replayable offline environment

Ship the following in reviewable PRs. These items form one major stage.
Follow [AGENTS.md](AGENTS.md) for each PR and for the independent audit at
the end of the stage.

1. **Run one episode.** Start with a small MIT native OS Project with provenance
   and notices. Implement reset, a bounded design edit and a step result. Test
   a rejected edit that preserves the original state, followed by a valid edit
   and submission. Provide a documented offline command that exercises this path.
2. **Represent decisions.** Version the Gym task, observation, action and
   transition records. Preserve parent and resulting Project identities,
   units, diagnostics, agent and tool versions, seeds and optional Kit node
   references. Round-trip a real example and reject malformed or stale input.
3. **Account for resources.** Charge attempts including failures, enforce
   budgets and distinguish submission, exhaustion and unrecoverable errors.
   Test exact limits, repeated reset, isolation between episodes and attempts
   to act after termination.
4. **Replay trajectories.** Persist ordered transitions and verify each state,
   outcome and remaining budget offline. Detect missing, reordered or altered
   steps. Compare a direct edit with a failed attempt and recovery that reaches
   the same final Project.
5. **Separate evidence from rewards.** Accept recorded observations through
   a Gym-owned interface. Keep unavailable measurements explicit. Test that
   changing a training reward or resource penalty cannot change judge evidence.

Use deterministic local fixtures or explicitly pinned OS development inputs
with source identities. Label synthetic observations as test data. Keep them
out of official results. Never implement a competing optical solver or copy
Arena scoring formulas. No live model, contest service or Arena release is
required to complete G0.

Exit evidence: a clean offline run exercises the full episode and replay,
including recovery, budget exhaustion and tamper detection. Add behavior
tests to CI. Request an independent Gym stage audit with reproduction
commands, results and known limits. Resolve blockers before advancing.

## G1. Prepare training workloads independently

After the G0 audit, build deterministic task variants with ancestry and
family-level train/evaluation separation. Add batch rollouts using a scripted
policy, reproducible seeds and independent budgets. Export trajectories for
training with explicit evidence provenance. Keep training-only transformations
separate from recorded observations. No paid model calls or training jobs
are required.

Exit evidence: replay a batch offline, demonstrate reproducibility across run
order, reject family leakage and verify export and re-import without a model
provider. Obtain an independent stage audit. G1 has no Arena release dependency.

## Official Arena adoption

This work can proceed when [Arena A3](https://github.com/JunLin615/os-optics-arena/blob/c3cfd242714eb2b4a6acf3a755720b4d89d8e5b6/ROADMAP.md)
has passed its independent audit and the release includes a versioned task,
a redistributable native Project with notices, the pinned OS Eval command,
the complete runtime recipe and digests, a reference report with precision
and validity, and a negative example.

Follow the [handoff procedure](docs/arena-handoff.md). Require independent
Gym verification of an archived ranked entry before activating the lock.
Adopt the immutable release and update its validator in one dedicated PR.
Verify every constraint, component and total within the stated precision.
Reject modified artifacts. Preserve historical replay and rollback.
Until this evidence exists, continue all ready independent work.
