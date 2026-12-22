# Arena handoff for official Gym integration

**[G6 passed](reviews/g6.md). G7 remains pending.** The official lock
requires release evidence and independent verification.
At the [planning revision](../integration.lock.json),
the [Arena roadmap](https://github.com/JunLin615/os-optics-arena/blob/c3cfd242714eb2b4a6acf3a755720b4d89d8e5b6/ROADMAP.md)
is at A1 (one reproducible score). A2 plans a rehearsal. A3 requires running
the ladder, archiving it and releasing the Gym interface. No runnable OS Eval
command, task bundle or reference result is available in this snapshot.

## What the pin establishes

- The [season manifest](https://github.com/JunLin615/os-optics-arena/blob/c3cfd242714eb2b4a6acf3a755720b4d89d8e5b6/seasons/2027-S1/season.json)
  has `id` = `2027-S1`, `quarter` = `2027-Q1`, `status` = `draft` and
  `tracks` = portrait, microscopy, spectroscopy. `opens_at`,
  `cutoff_exclusive`, `standard` and `lock` are null. Selecting portrait
  identifies neither a versioned brief nor a starting Project.
- The [development baseline](https://github.com/JunLin615/os-optics-arena/blob/c3cfd242714eb2b4a6acf3a755720b4d89d8e5b6/versions.lock.json)
  (`schema` = `os-optics-arena.baseline.v1`, `purpose` = `development`) pins
  wheel files and SHA-256 digests for `os-optics` 0.18.0, `os-optics-kit` 0.9.0
  and `os-optics-lens` 0.3.0 plus catalog release `2026-10-28.1` and its digest.
  Matching all four still leaves the evaluator revision, transitive packages,
  platform, materials, numerical settings and sampling recipe unresolved.
  Never substitute this file for the season runtime lock.
- The [draft rules](https://github.com/JunLin615/os-optics-arena/blob/c3cfd242714eb2b4a6acf3a755720b4d89d8e5b6/RULES.md)
  propose recording server time, author ID, PR number and head SHA. An author's
  last pre-cutoff bundle can drop a track from an earlier one. A PR number
  alone cannot identify an evaluated Project. Arena owns intake and ranking.
- The [Arena constitution](https://github.com/JunLin615/os-optics-arena/blob/c3cfd242714eb2b4a6acf3a755720b4d89d8e5b6/CONSTITUTION.md)
  assigns Arena the OSDES weights for image quality, size including total length,
  cost, tolerance yield and design for manufacturing, assembly and testing
  (DFX). The pin supplies no metric keys, weights, units, bounds, precision
  or result schema.

## Proposed Gym use

Follow the [Gym charter](../CONSTITUTION.md). Use published MIT designs with
notices. Preserve variant ancestry and separate training and evaluation families.
Exclude credentials, private sessions and unpublished entries.

| Stage | Proposed observation or record | Deterministic replay check |
| --- | --- | --- |
| Task | Brief, hard limits, native Project and links to Kit design nodes when present. | Match task version, provenance and exact starting Project to the released fixture. |
| Identity | Bind each report to the evaluated Project, task, Arena revision, bundle and runtime digests, evaluator revision and challenge profile. | Verify inputs first. Use frozen numerical settings and sampling recipe, including any seeds. |
| OS Eval | Raw measurements, units, validity, diagnostics, constraints, components and total. Distinguish simulated yield from measured production yield. | Match each constraint outcome, validity and eligibility exactly. Compare each valid metric, component and total within declared precision. Invalid yield is never zero by default. |
| Action | Parent Project, action and inputs, Kit links, resulting state or failure, observation, resource use, remaining budget and model/tool versions. | Replay in order without a model provider. Check each parent, result and observation. Recompute budgets from recorded charges, including failed attempts. |
| Termination | Final step and reason such as submission, exhausted budget or unrecoverable error. | Check the stopping rule separately from Arena's verdict. A tool failure cannot establish a hard violation or an out-of-scope design. |

## From local sessions to a future adapter

The [G6 environment](rl.md#decisions-and-evidence) accepts generated
refinement briefs. It has no Arena task loader. Use the following
checks when connecting a released interface.

- `Refinement.reset()` charges for inspection and measurement. Match the
  released task and starting Project before taking a step. Keep the
  frozen brief intact through every curvature edit.
- Keep [policy inputs](rl.md#policy-input), `info["reading"]` and
  `info["reward_terms"]` separate. The reading links the measurements
  to a Project and Kit node. The local spot limit, ray floor and
  `meets` flag cannot establish eligibility or supply OSDES components.
- [Replay the calls](agent-tools.md#replay-a-design-decision) from
  `env.transcript()`. Match the exact `submitted` native Project to
  the evaluated input. Keep historical evaluation records out of
  [training](rl.md#ingestion-boundary).

### Same optics, different decisions

Use the [Ramsden example](rl.md#run-a-refinement). The numbers below
are percentages of starting curvature. The 200% probe is refused.
Each path ends with a local worst-field RMS of 4.72505253 µm.

| Actions after reset | Calls / work including reset | Outcome |
| --- | --- | --- |
| 82%, submit | 5 / 4 | Submitted |
| 200%, 82%, submit | 7 / 6 | Same submitted Project, 0.27 less default reward |
| 200%, 82%, 82%, 82% | 10 / 9 | Exhausted, meets local goal, `submitted` is null |

Zeroing the reward weights preserves the readings and charged history.
A good final measurement alone is insufficient for submission.

**Judge evidence.** Only Arena's official run establishes the score.
For identical evaluated inputs preserve the same archived report and
identity across both submission paths. Label local OS Eval replays
separately. Ignore entrant score claims. Never feed a reward or budget
penalty into OS Eval or overwrite a measurement with it.

## Activate official integration only with release evidence

1. Require Arena's independent A3 audit and an immutable release meeting
   [the official adoption criteria](../ROADMAP.md). Obtain a versioned task,
   a redistributable native Project with notices, the OS Eval command, the
   complete frozen runtime and digests, an archived reference report with
   precision and validity rules, and a negative example.
2. Have an independent Gym stage reviewer verify identities and reproduce an
   archived ranked entry offline from clean inputs using the released recipe.
   Check every constraint and validity flag. Compare components and
   total within Arena's precision. Record evidence and verdict under
   `docs/reviews/` per [AGENTS.md](../AGENTS.md). Missing evidence or
   an unresolved blocker keeps the official lock pending.
3. Only after verification, open a dedicated adoption PR. Update the
   lock and validator together, pin the release, bundle, runtime and fixtures,
   and preserve the previous lock for rollback. Test rejection of a modified
   artifact and the documented failure of the negative example.
4. Exercise the released OS Eval through the G6 environment. Vary the
   rewards and policy budgets on two paths to the same submitted design.
   Require unchanged official evidence. Check historical replay and rollback.
   Obtain an independent G7 audit of the integrated result, including the
   archived entry, provenance and negative case.
