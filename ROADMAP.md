# Gym roadmap

**Independent stages complete.** G0 through [G6](docs/reviews/g6.md)
and [G8](docs/reviews/g8.md) through [G13](docs/reviews/g13.md)
passed independent audits. [G7](#g7-official-arena-adoption) remains
pending. Review an audited immutable Arena A3 release at the next
eligible quarterly integration review. Require independent Gym
verification of the archived entry before changing the lock.

| Stage | Deliverable | Acceptance evidence |
| --- | --- | --- |
| G2 | Lens design actions | Edit and retrace a native prescription |
| G3 | Imaging task generation | Regenerate feasible briefs and disjoint families |
| G4 | Multi-step agent tools | Recover, compare branches and submit a Project |
| G5 | Parallel simulation | Reproduce serial results and measure throughput |
| G6 | RL interfaces | Run a local policy update and evaluate on held-out tasks |
| G7 | Official Arena adoption | Reproduce an archived score from a locked release |
| G8 | Lens design curriculum | Replay feasible tasks across families and difficulty levels |
| G9 | Language model tool calls | Reconstruct a native Project from a conversation |
| G10 | Hybrid optical design | Compare agent decisions and numerical search at equal cost |
| G11 | Supervised fine-tuning (SFT) | Train and reload a small tool-calling policy on CPU |
| G12 | Group relative policy optimization (GRPO) | Verify a grouped policy update against optical rollouts |
| G13 | Scaled training and evaluation | Resume a mixed workload and compare held-out performance |

### How to advance

- Ship focused changes under [AGENTS.md](AGENTS.md). Choose useful checks and
  add behavior tests where they help. When the owner assigns an independent
  stage audit, record its evidence under `docs/reviews/` and resolve its
  findings. Continue with ready work in the meantime.
- For all independent stages use native OS Projects, redistributable fixtures with notices and
  pinned public OS APIs. Record exact development inputs separately from the
  [official integration lock](integration.lock.json). Keep old replay fixtures
  working. They never depend on sibling checkouts or upstream branches.
  Everyday development can use those in an isolated environment.
- Compute local measurements with Engine and Kit. Identify their provenance,
  validity and precision. Keep training rewards separate from optical evidence.
  Arena owns OSDES, eligibility and official scores. Never implement a second
  judge. Record upstream gaps in the [handoff](docs/arena-handoff.md) with a
  reproducer, then take the next independent item without polling Arena.
- Keep the offline examples usable without model credentials. Include a small
  live OS calculation in the development verification for physics changes.
  No paid services or large training runs are required.
- Take G8–G13 in order. Update the next action after each audit. If an
  optional model, GPU or upstream feature is missing, exercise the supported
  CPU path and document the gap. Continue ready work within the stage.
  Review G7 separately at the quarterly integration review after a release.
  When the independent stages pass, hand off results and remaining gaps.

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
offline and verifies the negative example, provenance and rollback. Until
then keep the integration lock pending and continue independent training work.

## G8. Build a lens design curriculum

1. **Expand the G3 workload. Done.** The [native lens curriculum](docs/curriculum.md)
   adds three original MIT designs, including a finite relay. The first
   lesson records the object, fixed detector, fields, wavelength, aperture
   and allowed variables. Two more families are reserved for final tests.
2. **Coupled adjustments and structural repair. Done.** [Replay a
   spacer correction and a missing lens](docs/curriculum.md#check-a-spacer-and-replace-a-missing-lens).
   Seeded lessons retain a private retraceable witness. Keep failed
   attempts unresolved and report them separately in the baseline study.
3. **Partition and progression. Done.** The [baseline study](docs/curriculum.md#replay-the-search-and-choose-a-level)
   separates families before generation, reports unresolved witnesses
   and advances on training outcomes alone. G6 remains regression data.
   Reserve both fresh final families until G13.

[Independent audit passed](docs/reviews/g8.md). Next, expose the
brief and charged G4 tools through the G9 conversation interface.

Exit evidence: regenerate the curriculum offline, replay witnesses on the
fixed optical setup and reject a cross-split derivative. Report success,
worst-field error and work by level for the existing search baseline. Show
how a training run advances or repeats a level without reading test results.

## G9. Collect tool-using conversations

1. **Model-neutral tools. Done.** [Replay an optical conversation](docs/conversations.md).
   It exposes the brief, units, allowed calls and remaining budget.
   All G4 tools operate on native lessons with the full G8 goals.
2. **Scripted client. Done.** [Compare three Kit branches](docs/conversations.md#search-from-the-public-brief)
   through the public interface. Replay the rejected call, recovery,
   measured choice, costs and submitted Project. Check each request
   separately against its observed history.
3. **Training export and template. Done.** [Verify training turns
   and parse a Qwen call](docs/training-conversations.md). Each target
   has only its public history. Keep rejected attempts in the dialogue
   for analysis and recovery. Accept only regenerated training runs.

[Independent audit passed](docs/reviews/g9.md). Next, combine
structural or spacing choices with bounded Kit optimization in G10.

Exit evidence: replay the conversation without a model and independently
retrace the submitted Project. Check template rendering and parsing with
offline examples. Detect mismatched tool replies and verify that an invalid
edit consumes its prescribed budget without changing the lens.

## G10. Combine agent decisions with optical optimization

1. **Hybrid control. Done.** [Repair and replay a relay](docs/hybrid.md).
   Use Engine's first-order transfer to size a missing lens, choose a
   spacer, fit a radius with Kit and retain or undo the fit after a
   two-field aperture trace.
2. **Matched search comparison. Done.** [Regenerate the search panel](docs/hybrid.md#compare-bounded-searches).
   Compare scripted, Kit and two hybrid settings under equal limits.
   Report rejected attempts, internal trials and actual work alongside
   lens count, spacing, aperture and spot errors.
3. **Training demonstrations. Done.** [Regenerate hybrid targets](docs/hybrid-demonstrations.md)
   from training conversations. Keep discarded choices in the observed
   history, separate rollback targets and choose the controller from
   validation outcomes.

[Independent audit passed](docs/reviews/g10.md). Next, build
action-only training labels from complete G9 and G10 exchanges.

Exit evidence: replay a recovery and a successful multi-step design, retrace
the final lenses and report constraint satisfaction, physical errors and cost
by family. Show a case where the optimizer's internal objective alone would
give an incomplete design decision. Report losses as well as wins.

## G11. Fine-tune a tool-calling language model

1. **Supervised batches. Done.** [Build an action batch](docs/language.md).
   Check G9 and G10 sources, trim whole exchanges and verify exact
   labels through the turn terminator. Mask prompts, replies and padding.
2. **Local supervised training. Done.** [Train and reload Qwen2](docs/language.md#train-and-reload-a-tiny-qwen2).
   The pinned CPU recipe accepts local weights and runs on a tiny
   offline fixture. Verify the masked loss and AdamW update. Keep
   the sources, template, seeds, optimizer and checkpoint digests.
3. **Generated validation calls. Done.** [Replay the comparison](docs/language-validation.md)
   of initial and supervised policies on nine telephoto briefs under
   equal limits. Separate free-form parsing, model choices and host
   calls. Verify changes, work, constraints and spot radii.

[Independent audit passed](docs/reviews/g11.md). Next, sample
independent training rollouts from one frozen G11 snapshot per group.

Exit evidence: independently check masked loss and a parameter update,
reproduce generation after reload and reject evaluation data at ingest.
Distinguish the small CPU experiment from any full-model results. A failed
design remains a valid experimental outcome when measured correctly.

## G12. Train on groups of optical trajectories

1. **Training groups. Done.** [Verify six relay attempts](docs/groups.md).
   Freeze one snapshot per group. Keep independent Projects, streams
   and budgets, action probabilities, termination and optical evidence.
2. **Training feedback and loss. Done.** [Check the group-relative
   objective](docs/group-objective.md) on a binary example and real
   submissions. Use within-brief advantages and clipped ratios on
   sampled tokens. Keep the reward and optical evidence separate.
3. **Bounded CPU GRPO. Done.** [Reload the three group checkpoints](docs/grpo.md)
   and compare on fixed validation streams. Both endpoints met 0/18.
   The run retains native outcomes, training rewards and optimization
   statistics separately.

[Independent audit passed](docs/reviews/g12.md).

Exit evidence: reproduce advantages, probability ratios, loss and a gradient
step on a hand-checkable batch. Exercise equal rewards and a failed design.
Verify a real OS rollout group, reload the policy and show that reward
changes cannot alter recorded optics or leak future information into calls.

## G13. Scale and evaluate the training loop

1. **Bounded workers. Done.** [Schedule native training groups](docs/scaling.md)
   with the G5 workers, one frozen sampler per group, bounded CPU, memory
   and queues, and a learner that accounts for retries and incomplete groups.
2. **Restart and benchmark. Done.** [Resume mid-group](docs/scaling.md#compare-with-uninterrupted-training)
   with the saved learner, streams and slots. Require exact equality to
   uninterrupted execution on the pinned CPU stack. [Compare throughput,
   tail latency, memory and worker utilization](docs/training-benchmark.md)
   and time generation, tracing, verification and learning separately.
   Use the same bounded pool to regenerate each attempt and retrace
   every submission before learning.
3. **Held-out evaluation. Done.** [Freeze both endpoints and the analysis](docs/comparison-protocol.md)
   before opening the final split. [Replay the five policies](docs/final-comparison.md)
   at equal budget limits. All 100 attempts submitted. The hybrid met
   20/20, scripted and numerical search each met 6/20, and SFT and
   GRPO each met 3/20. Only the symmetric lens qualified. All
   retrofocus witnesses missed the edge limit.

[Independent audit passed](docs/reviews/g13.md). Preserve the frozen
comparison and its exclusions. [Issue #64](https://github.com/JunLin615/os-optics-gym/issues/64)
records the coverage gap for a future experiment on new families.

Exit evidence: reproduce a bounded end-to-end run offline from native tasks
to submitted Projects. Verify no duplicated updates or missing charges after
restart. Compare serial and parallel runs and independently retrace final
designs. Report where learning helps or fails, including inconclusive results.
Publish reproduction commands and resource requirements in the stage report.
