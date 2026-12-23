# Time a complete optical training run

Use the Linux CPU environment, thread limits and supervised
`$run` in [the restart example](scaling.md). Run each trial
in a fresh interpreter. Time a complete run from the supervised
checkpoint through three groups and the final publication. Include
pool startup, barriers, checkpoint I/O, independent replay, learning
and pool shutdown. The timer starts after CLI imports. Training the
supervised model is a separate experiment.

```sh
set -eu
directory=$(mktemp -d)
trial=0
for workers in 1 2 2 1 1 2; do
    output="$directory/run-$trial"
    uv run --offline --no-project --no-python-downloads --python 3.12 --with-requirements tools/lm-requirements.txt python -m optics_gym.scaling.benchmark run "$run" "$output" --workers "$workers" > "$output.json"
    if [ "$trial" -gt 0 ]; then
        diff -rq "$directory/run-0" "$output"
    fi
    trial=$((trial + 1))
done
uv run --offline --no-project --no-python-downloads --python 3.12 --with-requirements tools/lm-requirements.txt python -m optics_gym.scaling.benchmark summary "$directory"/run-*.json
```

The training directories must match byte for byte. Keep the six
timing files alongside those directories. The summary requires
identical hardware metadata, sampler schedule, profiling code and
training results. Inspect the raw files for each individual slot
and group. Incomplete jobs produce no successful timing report.

## Reading the numbers

- Divide all completed attempts or SGD steps by total elapsed
  seconds across trials with the same worker count. The latency
  clock starts after recording the reservation and ends after
  saving the result. It includes dispatch, data transfer and
  startup for the first slots. Use nearest ranks for p50 and p95.
- A collection window spans a group's first admission through
  its last completion. A verification window covers dispatch,
  regeneration, independent retracing and comparison before SGD.
  For each window divide the summed service seconds inside the
  corresponding worker functions by workers × window seconds.
  Divide both service totals together by workers × wall seconds
  for overall utilization (`combined_busy_fraction`).
  `busy_fraction` retains the sampling-only share of the whole
  run. Process CPU time is reported separately.
- Linux `ru_maxrss` gives the peak resident set in KiB for the
  coordinator and the largest child it has reaped. Convert to MiB.
  For two samplers add twice that child's peak to the parent peak
  as an upper bound for the three processes. Shared pages may be
  counted repeatedly and peaks can occur at different times.
  The serial sampler runs in the coordinator.
- Python 3.12 call events time menu generation including encoding,
  geometric aperture measurements, paraxial calculations and Kit
  optimization including verification of the fit. Construction
  calls and independent checks take real time outside the policy
  budget. The learner span includes loading, gradient steps and
  saving. Each group timing in version 2 includes a separate
  entry for every replay. The coordinator's verification time
  already includes those calls. Avoid adding nested spans or
  interpreting summed worker seconds as elapsed seconds. The
  summary command still accepts version 1 reports as a separate
  set. Keep different versions in separate directories.

### Failed measurements

A traced call ends on return or exception. Python 3.12 reports
exceptional exits through a process-wide event. The observer times
only the selected functions and releases its event settings on exit.
An unhandled exception still stops the run.

The tests force a failed trace after Kit fitting on relay slot 1.
The client can still submit. Four aperture calls cover construction,
inspection of the initial design, the failed check and submission.
The budget records three tool calls and 17 work, including the full
15-unit reservation for the failed fit. The timing fields never
adjust that charge. In a separate two-slot test, both submissions
fail during measurement. The timed and untimed groups are identical
and retain all eight calls and 21 work.

## Measurements on one host

Three fresh trials per worker count ran on a 2.50 GHz Intel Core
i7-11700 with 16 logical CPUs, Linux x86-64,
Python 3.12.16, Engine 0.18.0, Kit 0.9.0 and
the [local CPU pins](../tools/lm-requirements.txt). Each run
completed 18 attempts across the relay and objective, took six SGD
steps and charged 82 calls and 186 work. The three raw groups,
three policy directories and training report matched the [G12
reference](reviews/g12.md) exactly.

| Workers | Wall s by trial | Mean s | Collection s | Attempts/s | Steps/s | p50 / p95 s |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 97.49, 99.41, 95.02 | 97.31 | 45.90 | 0.1850 | 0.0617 | 2.56 / 3.82 |
| 2 | 70.21, 72.21, 71.86 | 71.43 | 37.24 | 0.2520 | 0.0840 | 3.03 / 12.89 |

Each percentile uses 54 slot latencies. The next table reports worker
utilization over collection, over verification and over the whole
run including both kinds of service. Memory columns are peaks in
MiB over the three trials for each worker count.

| Workers | Collection | Verification | Overall | Parent | Largest worker | RSS bound |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 99.6% | 99.9% | 97.4% | 594.6 | In parent | 594.6 |
| 2 | 71.0% | 96.5% | 78.9% | 560.1 | 501.2 | 1562.4 |

The table below gives mean summed worker seconds per trial.
Workers made 38 generation calls, 74 aperture measurements,
24 first-order calculations and eight Kit fits during sampling.
Replay repeated those calls and independently traced 18 more
submissions. Per-process CPU time includes the rest of the slot
work such as loading models and constructing the design trees.

| Workers | Phase | Generation | Aperture | First order | Kit | CPU |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Sample | 0.561 | 20.559 | 0.249 | 7.748 | 44.410 |
| 1 | Replay | 0.553 | 24.193 | 0.245 | 7.592 | 47.725 |
| 2 | Sample | 0.608 | 24.858 | 0.273 | 8.860 | 51.475 |
| 2 | Replay | 0.616 | 31.674 | 0.269 | 9.067 | 58.376 |

The coordinator tracks elapsed seconds for verification and learning.
The earlier [serial verification measurements](https://github.com/JunLin615/os-optics-gym/blob/fc9eb2f42f8c352b6ef11269831a1f82d86b07c3/docs/training-benchmark.md)
used the same training inputs and worker counts. Each row gives
means over three trials per version. The two versions ran at
different times on the same host.

| Workers | Old verification | New verification | Old learning | New learning | Old wall | New wall |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 53.833 | 49.141 | 2.076 | 2.060 | 106.669 | 97.309 |
| 2 | 55.530 | 31.015 | 2.144 | 2.187 | 99.798 | 71.427 |

Two workers delivered 36.2% higher end-to-end throughput than
one in these six trials. Verification took 31.01 seconds on
average with two workers and 49.14 with one. The pair spent
96.5% of its available verification time reconstructing slots.
The two longest latencies in every parallel trial were on
the first two admissions, including worker startup.

For this workload one worker reduced tail latency and used less
memory. Two workers finished the complete workload sooner on
average. Host load can vary between experiments. The
comparison with the earlier scheduler shows observed costs and cannot
isolate the effect of the code change.
