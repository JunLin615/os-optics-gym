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
- Add up slot service seconds inside the sampling functions.
  Divide by workers × wall seconds for overall utilization or by
  workers × collection seconds for utilization during sampling.
  A collection window spans a group's first admission through its
  last completion. Idle workers at a verification barrier lower
  overall utilization. Process CPU time is reported separately.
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
  saving. Verification includes the nested generation and optical
  spans during replay. Avoid adding nested spans or interpreting
  summed worker seconds as elapsed seconds.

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
| 1 | 78.60, 116.69, 124.71 | 106.67 | 50.56 | 0.1687 | 0.0562 | 2.79 / 4.48 |
| 2 | 86.07, 109.94, 103.38 | 99.80 | 40.76 | 0.1804 | 0.0601 | 3.25 / 14.51 |

Each latency percentile uses 54 slots. Utilization is the fraction
of worker capacity spent servicing attempts. Memory columns are
peaks in MiB over the three runs in each row.

| Workers | Busy over run | Busy in collection | Sampler CPU s/run | Parent | Largest worker | RSS bound |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 47.2% | 99.6% | 48.94 | 585.5 | In parent | 585.5 |
| 2 | 29.2% | 71.6% | 56.07 | 592.7 | 498.5 | 1588.1 |

The next table shows mean summed seconds per run. The four
middle columns time 38 generation calls, 74 aperture measurements,
24 first-order calculations and eight Kit fits during sampling.
Verification repeats those calls and independently traces 18 more
submissions. It includes all that work in its own elapsed time.

| Workers | Generation | Aperture | First order | Kit | Verification | Learning |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.612 | 22.996 | 0.261 | 8.803 | 53.833 | 2.076 |
| 2 | 0.659 | 27.861 | 0.272 | 10.057 | 55.530 | 2.144 |

Two workers raised collection throughput by 24.0% and overall
throughput by 6.9% in this sample. The wall-time ranges overlap.
All three parallel trials saw their two highest latencies on the
first two slots, which include starting the workers. The slowest
slot took 17.78 seconds from admission to publication with 4.98
seconds inside the sampling function. One worker used less memory
and had a shorter tail.

Serial verification occupied 55.6% of the two-worker run. The
next experiment uses the same two workers for verification while
retaining regeneration of every decision and a separate native
retrace of each submitted design.
