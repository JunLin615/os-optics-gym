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
