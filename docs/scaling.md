# Interrupt a native training group

Use Python 3.12 on Linux, cached [CPU pins](../CONTRIBUTING.md)
and the tiny supervised `$run` from the [G11 example](language.md#train-and-reload-a-tiny-qwen2).
Use one numerical thread per process. The commands use the same
three teaching briefs, six attempts per group, model, clipped loss
and two SGD steps per informative group as the [G12 run](grpo.md).

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
paused="$(mktemp -d)/training"
uv run --offline --no-project --no-python-downloads --python 3.12 --with-requirements tools/lm-requirements.txt python -m optics_gym.scaling "$run" "$paused" --workers 2 --stop-after 8
uv run --offline --no-project --no-python-downloads --python 3.12 --with-requirements tools/lm-requirements.txt python -m optics_gym.scaling "$run" "$paused" --workers 1 --resume
```

The first command stops two slots into the second group.
`--stop-after` limits **new admissions** and lets dispatched
work finish. `--resume` can change worker count. Each run
directory is private to one writer. Keep it on a local filesystem
supporting atomic links, directory renames and Linux file locks.

| State | Slots complete | Calls | Work | SGD steps | Published models |
| --- | ---: | ---: | ---: | ---: | ---: |
| Paused | 8/18 | 33 | 71 | 2 | 1 |
| Resumed | 18/18 | 82 | 186 | 6 | 3 |

The first group records four passing focus submissions. Two completed
objective attempts remain on disk with their charges. Neither enters
an update until the other four
arrive and the entire group passes verification. On completion
the final checkpoint is
`6e6a7dfbe8e7165886258a6ac468fa9831ab8791e17fde7daf9a3a3905fb1f4e`
on the audited CPU stack. No validation or final data is needed.

## Compare with uninterrupted training

Use `$out` from G12. Expect no differences in the raw groups,
policy files or training totals. Checkpoint digests, decisions,
parameters and reported optics must match exactly on the same
pinned runtime. Repeated runs should use separate output directories.

```sh
diff -q "$out/training.json" "$paused/training.json"
for i in 0 1 2; do
    diff -q "$out/group-$i.json" "$paused/group-$i.json"
    diff -rq "$out/policy-$i" "$paused/policy-$i"
done
```

## Resource limits

The [G5 scheduler](../optics_gym/simulation.py) runs serially in
the learner or reuses two spawned workers. At most one slot per
worker is in flight. A slot includes policy generation and all
charged tools against its own Project and Kit history. A process
caches at most one frozen sampling checkpoint. Each group has
two to eight trajectories in slot order. Once collection finishes,
the same workers independently replay all slots. They discard the
sampling decoder and reload the frozen parent for each replay.
Workers receive the original plan, slot and parent identity. Each
reconstructs the public decisions, Project and Kit history and
separately retraces a submitted design. The learner compares the
entire regenerated group to the saved records before extracting
training prefixes. It performs SGD while the workers are idle.

The schedule accepts one to sixteen groups with distinct streams.
The Linux process and its children have a 4 GiB address
space ceiling each, subject to any stricter inherited limit. This
is a safety limit. Measured resident memory is a different quantity.

## Recovery and accounting

- `schedule.json` binds the training plans, stream seeds, limits,
  supervised checkpoint, optical inputs, code and pins. Resume with
  the same experiment and code. Rebuild the slot RNG from its seed.
- `slots/` has one reservation per admission. A completed slot has a
  separate checksum-bound result keyed by the reservation, including
  its frozen parent. Only the learner writes these files. Reuse all
  published results, even after a worker failure. Each spawned
  worker has a waiting thread that exits the process on loss of its
  parent. A killed learner cannot send normal pool shutdown messages.
  Python's resource tracker may report semaphore cleanup after a kill.
- Recovery retries an unreported slot once at the same seed. If
  a process dies before publishing, the true cost is unknown.
  Retain the entire 20-call, 26-work reservation for that admission.
  `calls` and `work` sum known debits exactly once, including any
  completed slots in an incomplete group. `upper_bound` adds the
  outstanding reservations. A charged tool rejection is a real
  outcome and never grants another attempt.
- For example, losing the second relay slot to a worker crash and
  retrying it gives eight known calls and 21 work over two completed
  attempts. One lost admission puts the upper bound at 28 calls and
  47 work. The learner still uses two slots. If a retry also fails,
  inspect with `--resume --stop-after 0`. No third try is admitted.
- A replay failure leaves the completed group on disk without
  publishing a new model. Resume to verify it again, even with
  `--stop-after 0`. Verification adds no admissions or policy
  charges. A mismatch blocks learning.
- A complete `policy-i` directory becomes visible by one rename.
  If the process exits between passes, retry from the unchanged
  parent. If it exits after publication, restore the new checkpoint
  and rebuild the `step-i.json` summary. SGD has no momentum, scheduler
  or random minibatch state. Ties keep the weights unchanged.
  Only a complete schedule produces `training.json`.

These guarantees cover process interruption after initialization
on an intact local filesystem. They exclude storage loss and
machine power failure. Regeneration and verification are real CPU
costs outside the policy's optical budget. [Measure the cost of each
phase](training-benchmark.md) and compare a single worker with two.
