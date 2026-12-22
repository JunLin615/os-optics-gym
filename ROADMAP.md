# Gym roadmap

**G7 pending Arena release evidence.** G0 through [G6](docs/reviews/g6.md)
passed independent audits. The [handoff](docs/arena-handoff.md) describes
the required A3 release and independent verification. Keep the official
lock pending.

| Stage | Deliverable | Acceptance evidence |
| --- | --- | --- |
| G2 | Lens design actions | Edit and retrace a native prescription |
| G3 | Imaging task generation | Regenerate feasible briefs and disjoint families |
| G4 | Multi-step agent tools | Recover, compare branches and submit a Project |
| G5 | Parallel simulation | Reproduce serial results and measure throughput |
| G6 | RL interfaces | Run a local policy update and evaluate on held-out tasks |
| G7 | Official Arena adoption | Reproduce an archived score from a locked release |

### How to advance

- Ship reviewable changes under [AGENTS.md](AGENTS.md). Run the existing
  regression suite and add behavior tests. At each stage boundary obtain a
  separate independent audit, record evidence under `docs/reviews/`, resolve
  findings and obtain verification. After a pass, advance autonomously.
- For G2–G6 use native OS Projects, redistributable fixtures with notices and
  pinned public OS APIs. Record exact development inputs separately from the
  [official integration lock](integration.lock.json). Keep old replay fixtures
  working. Do not depend on sibling checkouts or follow upstream branches.
- Compute local measurements with Engine and Kit. Identify their provenance,
  validity and precision. Keep training rewards separate from optical evidence.
  Arena owns OSDES, eligibility and official scores. Never implement a second
  judge. Record upstream gaps in the [handoff](docs/arena-handoff.md) with a
  reproducer, then take the next independent item without polling Arena.
- Keep the offline examples usable without model credentials. Include a small
  live OS calculation in the development verification for physics changes.
  No paid services or large training runs are required.

## G0. Build a replayable offline environment

**Complete.** The [independent G0 audit](docs/reviews/g0.md) passed on the
integrated work through #9. It records the stage range, reproduction steps,
review evidence and remaining limits.

1. **Run one episode. Done.** Run `python -m optics_gym` for the
   [MIT focus Project](fixtures/focus/README.md). Reset, reject 120 mm without
   changing the Project, move to 105 mm and submit. The behavior tests exercise
   both rail limits and recovery. Official integration stays pending.
2. **Represent decisions. Done.** [Versioned records](docs/decisions.md)
   preserve Project identities, units, diagnostics, versions, seeds and
   optional Kit links. `tests/test_records.py` exercises real round trips and
   rejects malformed and stale decisions, including retries after reset.
3. **Account for resources. Done.** Compare `python -m optics_gym --attempts 2`
   and `--attempts 3`. Every attempt costs one, including failure. See the
   [budget rules](docs/decisions.md#attempts-and-termination) and
   `tests/test_budget.py` for export errors, exact limits, isolation and reset.
4. **Replay trajectories. Done.** [Save and replay](docs/decisions.md#replay)
   a complete episode and compare it with `python -m optics_gym --direct`.
   `tests/test_replay.py` checks every transition and covers missing,
   reordered and altered steps, including a fabricated Project digest.
5. **Separate evidence from rewards. Done.** [Inspect local OS readings](docs/decisions.md#measurements-and-feedback)
   and vary the training weights. `tests/test_evidence.py` verifies the
   pinned simulations, unavailable measurements and immutable evidence.
   Arena evidence remains unavailable.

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

**Complete.** The [independent G1 audit](docs/reviews/g1.md) passed on the
integrated work through #13. It includes the offline batch and training
reproduction commands, extended checks, review evidence and known limits.

1. **Generate task variants. Done.** [Two native families](docs/workloads.md)
   have separate train and evaluation assignments. Verify the ancestry,
   full starting range, replay and leakage failures in `tests/test_variants.py`.
2. **Run batches. Done.** `python -m optics_gym.batch` runs a
   [scripted search](docs/workloads.md#scripted-search) with independent
   budgets. `tests/test_batch.py` verifies order independence, exact policy
   replay and failure on inconsistent trajectories and recording identities.
3. **Export training trajectories. Done.** [Export and re-import](docs/workloads.md#training-export)
   training-only examples. `tests/test_training.py` checks source identities,
   reward isolation, decision-time inputs and refusal of evaluation data.

No paid model calls or training jobs are required.

Exit evidence: replay a batch offline, demonstrate reproducibility across run
order, reject family leakage and verify export and re-import without a model
provider. Obtain an independent stage audit. G1 has no Arena release dependency.

## G2. Edit real lens prescriptions

[Independent checkpoint audit passed](docs/reviews/g2.md).

1. **Edit a real radius. Done.** [Replay the N-BK7 singlet](fixtures/singlet/README.md)
   from 60 to 52 mm front radius. Both native Projects retrace on the fixed
   image plane with the pinned Engine. CI verifies spot change and provenance.
2. **Edit a prescription. Done.** [Apply bounded edits](docs/prescriptions.md)
   to curvature, centre thickness, air gaps, glass, stop location and aspheres.
   The native tests verify the source and detector stay fixed, check physical
   intersections and demonstrate recovery after glass substitution.
3. **Change topology. Done.** [Replay a two-lens session](docs/prescriptions.md#replay-a-two-lens-session).
   Insert and remove elements with stable identities. A failed edit costs
   an attempt and leaves the Project unchanged. Missing measurements have
   a separate outcome. CI reloads and remeasures the submitted Project.

Exit evidence: replay a multi-element design session with a failed edit,
recovery, material change and topology change. Reload the submitted Project
in a fresh Engine session and match the recorded measurements within stated
tolerances. Demonstrate a measurable change in image quality after a valid edit.

## G3. Generate imaging design tasks

[Independent checkpoint audit passed](docs/reviews/g3.md).

1. **Generate native variants. Done.** [Pinned OS Lens search and import](docs/lens-sources.md)
   supplies four MIT families. The [seeded generator](docs/imaging-tasks.md)
   preserves source, revision, configuration, permissions and transformations.
2. **Verify feasible tasks. Done.** Repair, refinement and redesign vary
   variables, constraints and allowed edits. Replay retained witnesses.
   Keep unresolved cases separate from verified tasks.
3. **Measure difficulty. Done.** [Regenerate and replay the study](docs/imaging-tasks.md#reproduce-task-difficulty).
   The generator varies field, wavelength and aperture, partitions sources
   and families before generation and hides witnesses from the policy.
   A curvature search met 8/12 default briefs and failed all four repairs.

Exit evidence: regenerate the same task set from fixed inputs, re-evaluate
witnesses and reject a leaked family and a broken witness. Demonstrate both
a multi-field imaging task and a structural repair task.

## G4. Run a tool-using optical agent

[Independent checkpoint audit passed](docs/reviews/g4.md).

1. **Expose design tools. Done.** The [Python and JSON interface](docs/agent-tools.md)
   supports inspection, retrieval, edits, measurement, branching,
   comparison, rollback and submission. It records Kit nodes and parents,
   restricts decision-time data and returns machine-readable errors.
2. **Test performance and robustness. Done.** [Bounded Kit optimization and seeded tolerance analysis](docs/agent-tools.md#optimize-one-radius-and-test-the-margin)
   record studies, failed probes and costs. Recheck the full aperture before
   comparing design goals. The Ramsden example shows why this matters.
3. **Run a scripted agent. Done.** [Replay the eyepiece decision](docs/agent-tools.md#replay-a-design-decision).
   Retrieve two training designs, recover from a rejected radius, compare
   two branches with paired perturbations and retrace the submitted Project.
   The general transcript replay needs no policy.

Exit evidence: replay the session without a model, verify branch isolation
and budget accounting, and independently remeasure the submitted design.
Reject stale actions and attempts to change the task through an edit.

## G5. Scale simulation and replay

[Independent checkpoint audit passed](docs/reviews/g5.md).

1. **Run a bounded workload. Done.** [Run and replay the fixed mix](docs/simulation.md)
   serially or in up to four spawned processes. Keep job seeds fixed when
   changing order. Resume after cancellation or worker failure using
   separate, verified episode checkpoints.
2. **Reuse complete results. Done.** [Cache optical episodes](docs/simulation.md#reuse-a-complete-simulation)
   by native inputs, recipe, runtime and seeds. Cache hits preserve every
   decision and logical cost. Fresh replay bypasses the cache.
3. **Benchmark simulation. Done.** [Compare cold and warm runs](docs/simulation.md#measure-throughput-and-latency)
   on the same four jobs. Reproduce the Linux measurements or inspect
   the raw samples, throughput, latency, peak memory and failure rates.
   CI checks accounting and a single cold and warm case.

Exit evidence: compare serial, parallel, shuffled and interrupted runs.
Match decisions and physical outputs within declared tolerances, excluding
timing metadata. Demonstrate recovery from a failed worker without duplicate
episodes or contamination of another run.

## G6. Connect reinforcement learning policies

[Independent checkpoint audit passed](docs/reviews/g6.md).

1. **Step a lens in a batch. Done.** [Refine a real prescription](docs/rl.md)
   with Gymnasium and the pinned Stable-Baselines3 adapter. Track action
   validity, spot readings, termination, truncation, costs and reward
   components. Verify that each finished lane resets independently.
2. **Export policy rollouts. Done.** [Replay a seeded A2C batch](docs/rl.md#export-and-check-a-rollout).
   Bind the policy, environment, sampled actions, trainer targets and
   optical lineage. The ingest check rejects held-out data and future
   outcomes inserted into policy inputs.
3. **Test a small policy update. Done.** [Train and reload on CPU](docs/rl.md#take-one-cpu-step).
   [Compare the initial and updated actors with a scripted search](docs/policy-comparison.md)
   under equal budgets on separate families. The script met all six
   briefs. Both actors missed all six. The report includes physical
   quality, invalid actions, decisions and evaluation costs.

Exit evidence: reproduce a local rollout, update and held-out evaluation
without an Arena checkout or hosted model. Verify that changing reward weights
cannot modify the measured optics. Reject evaluation records at training
ingest. Document the remaining limitations before the independent G6 audit.

## G7. Official Arena adoption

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
Exercise the released evaluator through the same Gym environment used at G6.
Keep its official result immutable under changes to rewards and policy budgets.

Exit evidence: the independent G7 audit reproduces an archived ranked entry
offline and verifies the negative example, provenance and rollback. If Arena
has not released the required evidence, finish all independent G2–G6 work
and leave a precise handoff. Keep the integration lock pending.
