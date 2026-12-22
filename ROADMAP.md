# Gym roadmap

**G0 and G1 passed independent audits.** The offline items below are complete.
The next listed milestone is [official Arena adoption](#official-arena-adoption).
The [integration lock](integration.lock.json) controls official adoption only.
A pending lock allows development, tests and merges of independent Gym features.
Record upstream gaps in the [handoff](docs/arena-handoff.md) without polling Arena.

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
