# Arena handoff for Gym G0

**G0 is waiting for Arena.** At the [planning revision](../integration.lock.json),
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
| G1 task | Brief, hard limits, native Project and links to Kit design nodes when present. | Match task version, provenance and exact starting Project to the released fixture. |
| G1 identity | Bind each report to the evaluated Project, task, Arena revision, bundle and runtime digests, evaluator revision and challenge profile. | Verify inputs first. Use frozen numerical settings and sampling recipe, including any seeds. |
| G1 OS Eval | Raw measurements, units, validity, diagnostics, constraints, components and total. Distinguish simulated yield from measured production yield. | Match each constraint outcome, validity and eligibility exactly. Compare each valid metric, component and total within declared precision. Invalid yield is never zero by default. |
| G2 action | Parent Project, action and inputs, Kit links, resulting state or failure, observation, resource use, remaining budget and model/tool versions. | Replay in order without a model provider. Check each parent, result and observation. Recompute budgets from recorded charges, including failed attempts. |
| G2 termination | Final step and reason such as submission, exhausted budget or unrecoverable error. | Check the stopping rule separately from Arena's verdict. A tool failure cannot establish a hard violation or an out-of-scope design. |

**Same design, different decisions.** Suppose an agent shortens an air gap to
reduce total length. A rejected Kit edit leaves Project P unchanged. Record the
attempt with units, diagnostic and tool time. A retry from P produces Q. Compare
length and image quality. Editing P directly to Q may cost less and earn
different policy feedback.

**Judge evidence.** Only Arena's official run establishes the score. Preserve
the archived report and its identity for Q unchanged across both paths.
Label local OS Eval replays separately. Ignore entrant score claims. Never
feed a reward or budget penalty into OS Eval or overwrite a measurement with it.

## Resume only with release evidence

1. Require Arena's independent A3 audit and an immutable release meeting
   [every G0 exit criterion](../ROADMAP.md), including the negative example.
2. Have an independent Gym stage reviewer verify identities and reproduce an
   archived ranked entry offline from clean inputs using the released recipe.
   Compare each component and total within Arena's precision. Record evidence
   and verdict under `docs/reviews/` per [AGENTS.md](../AGENTS.md). Missing
   evidence or an unresolved blocker keeps G0 pending.
3. Only after verification, start G1 with a dedicated adoption PR. Update the
   lock and validator together, pin the release, bundle, runtime and fixtures,
   and preserve the previous lock for rollback. Test rejection of a modified
   artifact and the documented failure of the negative example.
