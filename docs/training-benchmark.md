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
| 1 | 79.86, 78.85, 82.01 | 80.24 | 37.57 | 0.2243 | 0.0748 | 2.11 / 3.20 |
| 2 | 77.65, 76.90, 77.55 | 77.37 | 32.37 | 0.2327 | 0.0776 | 2.61 / 11.84 |

Each latency percentile uses 54 slots. Utilization is the fraction
of worker capacity spent servicing attempts. Memory columns are
peaks in MiB over the three runs in each row.

| Workers | Busy over run | Busy in collection | Sampler CPU s/run | Parent | Largest worker | RSS bound |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 46.6% | 99.5% | 36.05 | 580.5 | In parent | 580.5 |
| 2 | 29.3% | 70.1% | 43.93 | 588.1 | 499.9 | 1587.6 |

The next table shows mean summed seconds per run. The four
middle columns time 38 generation calls, 74 aperture measurements,
24 first-order calculations and eight Kit fits during sampling.
Verification repeats those calls and independently traces 18 more
submissions. It includes all that work in its own elapsed time.

| Workers | Generation | Aperture | First order | Kit | Verification | Learning |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.453 | 16.668 | 0.203 | 6.303 | 40.785 | 1.722 |
| 2 | 0.513 | 21.391 | 0.231 | 7.736 | 42.331 | 1.772 |

Two workers improved sampling throughput by 16.1% and end-to-end
throughput by 3.7% on this host. The slowest two attempts in each
parallel run were the first two dispatched. They included process
startup, and p95 rose from 3.20 to 11.84 s. For a single short run
one worker saves memory and reduces tail latency. Verification
alone occupied 54.7% of elapsed time with two workers. The next
experiment will test reusing those workers for verification while
preserving a fresh decision history and an independent retrace
for every submission. Three trials per setting show local variation
only. Timing depends on host load.
