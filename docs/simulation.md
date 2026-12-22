# Bounded optical simulation

Run a private mix of [G3 baseline cases](imaging-tasks.md) and
[G4 agent sessions](agent-tools.md#replay-a-design-decision). The mix
contains training and held-out families, including private witnesses.
Use these records only for simulation and replay. Never send them to
a policy or a training importer. Preserve the MIT notice in `plan.json`
and the embedded Lens source attributions with derived designs.

## Repeat a run

Use Linux, Python 3.12 and the [cached development wheels](../tools/agent-requirements.txt).
Keep numerical libraries single-threaded. Select new directories on a
local filesystem supporting file locks and hard links.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
pinned_python() {
  uv run --offline --no-project --python 3.12 --with-requirements tools/agent-requirements.txt python "$@"
}
OUT=$(mktemp -d)
simulations() {
  pinned_python -m optics_gym.simulation "$@"
}
simulations "$OUT/serial"
simulations "$OUT/parallel" --workers 2
simulations "$OUT/reversed" --workers 2 --reverse
simulations "$OUT/interrupted" --workers 2 --stop-after 2
simulations "$OUT/interrupted" --resume --reverse
simulations "$OUT/interrupted" --replay
for directory in parallel reversed interrupted; do
  diff -qr "$OUT/serial" "$OUT/$directory"
done
```

The four complete runs should give the same digest and identical files
on the same pinned host. Replay constructs a new Engine or Kit session
for each episode. It checks the original G3 baseline or G4 policy
decisions, costs, inputs, issues, validity and submitted Project. It
allows aperture RMS drift up to 0.00001 µm and requires exact remaining
evidence. The byte comparison above is stricter.

### Default schedule

| Workload | Source | Task | Task seed | Tolerance seed |
| --- | --- | --- | --- | --- |
| G4 | Ramsden | refine | 0 | 24 |
| G3 | Triplet | repair | 1 | — |
| G4 | Huygens | refine | 1 | 24 |
| G3 | Four lenses | redesign | 2 | — |

`--seed` adds the same nonnegative offset to each listed seed. The
starting seed must leave room for the largest offset in a signed 64-bit
integer. The triplet is a useful negative control. The G3 baseline lacks
an insertion action and cannot replace the missing lens. A design missing
its goals is a completed episode.

## Scheduling and recovery

`optics_gym.simulation.simulate(jobs, directory, workers=1)` accepts a
list or tuple of 1–64 distinct `Job` values. A job identifies the
workload, source, task kind, task seed and optional tolerance seed.
The serial reference runs inline. With 2–4 workers, a spawned process
pool admits at most one outstanding episode per worker. Each G4 episode
creates its own temporary Kit tree with single-worker studies. The
parent alone publishes results. Use Python's `if __name__ == "__main__":`
guard when starting a process pool in a script.

Use the installed recipes unchanged. Spawned processes import the
installed field profiles and layouts independently. A parent-only
override of a module variable can put results for a different field
in the cache. Such overrides are unsupported. Select a different
field with the task seed.

Serial execution, workers and replay use the same private 28-digit
decimal context with round-half-to-even. This keeps prescription text
and native identities independent of caller precision. The caller's
decimal context is restored after each job.

- Set `stop_after=N` to admit up to N new jobs. Pass a `threading.Event`
  as `cancel` to stop admission cooperatively. Already admitted jobs
  drain before return. Check `run["complete"]` before using the results.
- A new run requires a new directory. On interruption or worker failure,
  run again with `--resume` and the original job selection. Worker count
  and order can change. A worker error propagates to the caller. Completed
  episodes remain available. Unpublished work can run again.
- The directory lock excludes simultaneous writers. A plan binds the job
  set to source and fixture digests, pins and runtime versions. Each JSON
  completion binds one result to its job and inputs with a content digest.
  A flushed file is linked into place without replacing any completion.
  Restart skips verified completions and ignores abandoned partial files.
  Damaged, misplaced or unexpected JSON records stop recovery.
- Use trusted local storage. Digests detect accidental changes and provide
  no authentication. `--replay` checks a completed run against fresh
  optical calculations. It cannot fill a missing episode.

## Reuse a complete simulation

Use a separate trusted cache directory for repeated workloads. Each
output still gets its own plan and checkpoints. Use a fresh temporary
directory to reproduce a cold run and a warm run.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
pinned_python() {
  uv run --offline --no-project --python 3.12 --with-requirements tools/agent-requirements.txt python "$@"
}
OUT=$(mktemp -d)
simulations() {
  pinned_python -m optics_gym.simulation "$@"
}
simulations "$OUT/first" --cache "$OUT/cache"
simulations "$OUT/second" --workers 2 --reverse --cache "$OUT/cache"
diff -qr "$OUT/first" "$OUT/second"
simulations "$OUT/second" --replay
simulations "$OUT/changed" --workers 2 --seed 1 --cache "$OUT/cache"
```

The first run executes four jobs. The second reads four complete
results and writes identical files. Fresh replay bypasses the cache.
The seed change runs all four jobs again. A different scheduling order
or worker count does not change a job's identity.

In Python, pass `cache=path` to `simulate`. The optional callback
`on_event(job, event)` receives `checkpoint` for a verified completion
from the same output. For a pending job, it receives `admitted`, then
`executed` or `cache` after publication. Timing and cache status stay
outside the deterministic result. Cache hits count toward `stop_after`.
A hit saves computation and retains the same logical work, failures,
policy decisions, measurements and terminal reason.

Reuse requires the same job including seeds, local optical code and
fixture hashes, Lens index, requirement files, field profiles, source
layouts, decimal settings, Python, platform and installed wheel payload identities.
The latter use distribution metadata from the pinned wheels. Keep the
installation fixed and use trusted storage. Cached JSON is checked for
corruption and wrong keys. A damaged entry stops the run. Resume without
`--cache` for a fresh computation of the missing jobs.

A single local writer locks the cache for the run. Only completed
episodes are stored, including physically unsuccessful designs. The
cache has no automatic eviction. It can contain private held-out
records and witnesses, just like the original simulation directories.

## Measure throughput and latency

Use the default schedule above in fresh processes. Alternate the worker
order across four trials. Start each cold run with a new, empty result
cache and include the cost of writing it. Reuse it just once for the warm
run. Leave Linux filesystem caches alone. Use the same pinned Linux
environment as for simulation.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
OUT=$(mktemp -d)
run_bench() {
  uv run --offline --no-project --python 3.12 --with-requirements tools/agent-requirements.txt python -m optics_gym.benchmark "$@"
}
for trial in 1 2 3 4; do
  order="1 2"
  if [ $((trial % 2)) -eq 0 ]; then order="2 1"; fi
  for workers in $order; do
    name=$trial-$workers
    for phase in cold warm; do
      run_bench run "$OUT/$name-$phase" --workers "$workers" --cache "$OUT/$name-cache" > "$OUT/$name-$phase.json"
    done
    diff -qr "$OUT/$name-cold" "$OUT/$name-warm"
  done
done
run_bench summary "$OUT"/*.json
```

The summary requires successful, fully cold or fully warm trials with
identical hardware, code and complete run digests. It pools the episode
count over total seconds. Timing stays outside the optical records.

- Wall time starts before building the schedule and ends when simulation
  returns. It includes loading the optical stack, hashing, scheduling,
  worker startup and shutdown, cache I/O and publication. It excludes
  interpreter startup, importing the benchmark module and reporting.
  Setup ends at the first job admission.
- Each latency runs from admission to checkpoint publication. It includes
  any wait for the worker after admission. It excludes setup, waiting
  for admission and final pool shutdown. Percentiles are nearest ranks
  over all published episodes for that condition.
- Memory uses Linux `ru_maxrss` over each fresh process lifetime up to
  simulation return. The table shows separate peaks for the parent and
  the largest child that the parent waited for. Neither measures the
  simultaneous process tree peak or apportions shared pages. Warm runs
  can serve all hits from the parent without starting a worker.
- Failure rate is the fraction of admitted jobs without a published
  checkpoint. A reported simulation failure gives a nonzero exit and
  an incomplete record with counts for unpublished and skipped jobs.
  Keep it for diagnosis. The summary refuses incomplete trials.
  An unmet optical target counts as a completed measurement.

### Measured trade-offs

[Samples and source hashes](simulation-benchmark.json) from 2026-12-22
on an Intel Core i7-11700 (16 logical CPUs visible, 62,743 MiB of RAM),
Linux x86-64 7.0.0-34-generic, Python 3.12.16. Each row covers 16 episodes
across four trials. Wall and setup are means per four-job run.
Peak values are rounded up to whole MiB.

| Cache | Workers | Wall s | Setup s | Episodes/s | p50 s | p95 s | Parent MiB | Child MiB | Failure rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cold | 1 | 16.95 | 2.29 | 0.236 | 3.3971 | 5.4336 | 217 | 0 | 0 |
| cold | 2 | 13.49 | 2.30 | 0.297 | 3.4345 | 7.5940 | 174 | 211 | 0 |
| warm | 1 | 2.32 | 2.30 | 1.722 | 0.0035 | 0.0108 | 174 | 0 | 0 |
| warm | 2 | 2.32 | 2.30 | 1.726 | 0.0037 | 0.0100 | 175 | 0 | 0 |

All 64 jobs published. Every run had digest
`8807745fd75490f5df18bd16157e90da75a877abe4a13d92e9c67f12969f4b6a`.
Both eyepieces met their goals at 41 work units each. The four-lens
redesign met its goals with five measurements. The triplet repair
missed after one measurement. Reuse preserved all four decisions.

Two workers processed about 26% more cold episodes per second but
raised p95 latency by about 40%. The first pair includes worker startup.
For example, mean triplet latency rose from 1.12 to 3.42 s. On one
worker the two eyepieces took 10.19 s of the 16.95 s mean wall time.
Warm runs spent about 99% of their time before the first admission.
For identical repeats, reuse saves more time here than extra workers.
For changing designs, budget for the cold cost and child memory.

These results describe a short mixed workload on one shared host.
With 16 observations the nearest-rank p95 is the maximum. Run more
trials on the intended machine before sizing a larger study. CI tests
a small physical case, injected failure and arithmetic without imposing
a speed target.
