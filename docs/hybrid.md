# Hybrid optical design

A [conversation client](conversations.md) uses the public prescription,
constraints and measurements to choose an assembly, fit a surface and
keep or undo the change. Everything runs on the [local development
wheels](../tools/agent-requirements.txt). Use Python 3.12 on Linux
x86-64 and cache the pinned wheels before running offline.

## Repair and replay a relay

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
uv run --offline --no-project --no-python-downloads --python 3.12 --with-requirements tools/agent-requirements.txt python - <<'PY'
from optics_gym.curriculum.tasks import Lesson
from optics_gym.dialogue import replay
from optics_gym.dialogue.client import check_decisions, retrace
from optics_gym.hybrid import OPTIONS, choose, example
from optics_gym.imaging.baseline import peak

for level in ("repair", "coupled"):
    spec = Lesson("relay", level, 0)
    saved = example(spec, "train")
    fresh = replay(saved, spec, "train", **OPTIONS)
    check_decisions(fresh, choose)
    conversation = fresh["conversation"]
    print([m["name"] for m in conversation["messages"][1::2]])
    print(level, conversation["state"]["remaining"], peak(retrace(fresh)))
PY
```

Both runs use the finite object at −170 mm, 550 nm, a 3 mm radius
stop and a fixed detector at z = 62.300414 mm. The full trace checks
the axis and 1.5° field, at least 4,690 fine rays per field, converged
geometric RMS radius ≤15 µm, and the brief's assembly constraints.

## Propose a missing lens

`first_order=True` enables one additional tool, `paraxial()`. It charges
one call and one work unit for Engine's reduced ABCD matrix from the
first entrance vertex to the last exit vertex. It records the current
Kit node, Project digest, ordered elements, planes and wavelength.
It consumes no aperture measurement and leaves the design intact.
The extension is bound to the initial cursor and session. Omit it to
replay the original G9 dialogues.

For the G8 coaxial benches the surrounding index is one. Normalize an
axial ray to 1 mm height at the entrance. Its reduced angle is zero for
infinity or 1 mm divided by the distance from the finite object. Multiply
by ABCD and translate over a proposed 6 mm gap, shortened if necessary
for 2 mm clearance. Let `q` be reduced angle divided by height here.

Propose a 3 mm thick symmetric N-BK7 lens with approximate index
`n = 1.52`, reduced thickness `t = 3 mm / n` and radii `R, −R`.
Both surfaces have power `p = (n − 1)/R`. For a unit incident height,
the first surface gives slope `q − p`. The second receives height
`h = 1 + t(q − p)` and sends out slope `q − p − ph`.
For distance `d` from its rear vertex to the detector, solve

```text
h + d(q − p − ph) = 0
dt p² − (t + d(2 + tq)) p + 1 + (t + d)q = 0
```

Use the weak root and clamp the radius magnitude to 15–500 mm.
An ill-conditioned or infeasible proposal can be skipped. The controller
uses this approximation only to request a native edit. OS checks the
solid and traces the real dispersion at the assigned wavelength.

## Decide from the full aperture

1. Measure the original branch. Fork and correct a spacer to the
   midpoint of its interval, insert a proposed lens or leave the
   assembly alone for a focus task. Measure any accepted edit.
2. Run [Kit](agent-tools.md#optimize-one-radius-and-test-the-margin)
   for up to 12 evaluations of L1 S1, preserving its sign. Clip the
   interval from 0.5 to 1.6 times the starting magnitude to 15–500 mm.
   Count the search, verification, geometry and full-aperture trace.
   A reproduced candidate can reach the trial cap without converging.
3. Prefer a design meeting all goals. Break ties with the smaller
   worst-field RMS among available readings with enough rays. Undo
   a worse fit on the same branch. If the brief still fails, or with
   `choose(client, polish=True)`, try ±10% curvature about this choice.
   Use up to one more edit at the [quadratic estimate](conversations.md#search-from-the-public-brief)
   and roll back to the best measured node. Compare with the original
   branch before submission. Retrace the selected Project.

| Green training relay | First RMS | After assembly | After Kit | Submitted | Calls | Work |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Missing lens | 1,271.294 | 6.369 | 7.272 | 6.369 | 9 | 20 |
| Coupled spacing and radius | 62.684 | 141.991 | 6.752 | 6.752 | 7 | 19 |

All four optical columns are worst-field RMS radii in µm. On the
repair, the replacement has radii ±76.269765 mm. Fitting L1 to
+98.385827 mm reduces the Euclidean norm of Kit's two 48-ray beam
radii from 0.63655 to 0.47942 µm. The aperture trace has 4,708 fine
rays per field and gets worse. Rollback preserves +98.56 mm on L1.

For the coupled task, fitting L1 at the starting 10 mm gap gives
6.654 µm. The gap exceeds the permitted 7.75–8.25 mm interval.
Choosing 8 mm initially makes the spot larger. Fitting L1 to
+88.208402 mm then satisfies the whole brief despite a slightly
larger final spot than the infeasible alternative.

The cap is 20 calls and 26 work units including submission. The most
expensive path spends one on the starting trace, one on ABCD, two on
insertion and measurement, up to 15 on Kit, six on curvature probes
and one on submission. Failed studies pay the full reservation when
the work cannot be recovered. The separate replay and independent
retrace verify a run outside the controller budget. Keep the private
record with its Project and notices. No official score is available.

## Compare bounded searches

Run the same generated starts with a common ceiling of 20 calls and
26 work units. Each policy receives the public brief, all 12 functions
and its own native Project and Kit tree.

| Controller | Decision |
| --- | --- |
| Scripted | Use [G9 curvature probes](conversations.md#search-from-the-public-brief) with the common budget. |
| Numerical | Fit only L1 S1 at the starting assembly and submit the Kit result, retaining the start on a refused fit. |
| Hybrid | Adjust the assembly if needed. Fit and check the aperture. Probe curvature only if the brief still fails. |
| Polished | Use the same hybrid controller and probe curvature even after success. |

Both hybrid settings and the numerical baseline give the same signed
interval and 12 search trials to one Kit call. Each can stop early.
The experiment compares decisions at equal limits. It reports actual
cost even when the cheaper policy wins.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
run_search() {
    uv run --offline --no-project --no-python-downloads --python 3.12 --with-requirements tools/agent-requirements.txt python -m optics_gym.hybrid "$@"
}
mkdir -p runs
d=$(mktemp -d runs/search.XXXXXXXX)
run_search --split validation --seed 3 --save "$d/validation.json"
run_search --split validation --seed 3 --verify "$d/validation.json"
```

Use `--all` in place of `--seed 3` for seeds 0–3. The validation
panel has one unresolved witness at seed 3. The training panel
(`--split train`) also has one. Both are excluded before any controller
runs. Private records retain the calls, trial history and Projects.
Verification regenerates the chosen panel and requires exact canonical
results on the pinned runtime. Every run checks decisions against public
history and retraces the submitted Project. Construction, replay and
these independent retraces are outside policy budgets.

Sum the seven work columns for the total. Edit attempts include refusals.
Each aperture unit is one measurement of both fields. Count every actual
Kit trial including invalid probes and finite differences, plus separate
Kit verification and geometry charges. Cache hits cost no work.
A study failing before complete accounting is charged its reservation
and the internal count remains unknown. Failed calls, failed work,
invalid trials and cache hits are additional diagnostics and never
added to the total a second time.

## Results on the open families

Each row covers the verified lessons for one family at all four seeds.
The relay and objective are training families. The telephoto is for
validation. Mean and maximum use each submission's worse of two field
radii in µm, including designs that missed a constraint. The remaining
columns are totals. Aperture counts include submissions and measurements
inside Kit studies.

| Family | Search | Met | Mean | Max | Calls | Work | Aperture | Kit trials |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| objective | scripted | 4/12 | 276.700 | 1193.907 | 168 | 108 | 60 | 0 |
| objective | numerical | 4/12 | 19.106 | 179.951 | 24 | 192 | 24 | 144 |
| objective | hybrid | 12/12 | 3.547 | 4.337 | 82 | 224 | 44 | 144 |
| objective | polished | 12/12 | 1.444 | 1.861 | 166 | 296 | 80 | 144 |
| relay | scripted | 4/11 | 393.787 | 1152.049 | 154 | 99 | 55 | 0 |
| relay | numerical | 4/11 | 214.234 | 696.129 | 22 | 176 | 22 | 132 |
| relay | hybrid | 11/11 | 6.414 | 7.191 | 76 | 205 | 40 | 132 |
| relay | polished | 11/11 | 2.795 | 2.990 | 153 | 271 | 73 | 132 |
| telephoto | scripted | 4/11 | 43.983 | 265.537 | 154 | 99 | 55 | 0 |
| telephoto | numerical | 4/11 | 14.149 | 56.721 | 22 | 176 | 22 | 132 |
| telephoto | hybrid | 11/11 | 9.297 | 9.752 | 74 | 205 | 40 | 132 |
| telephoto | polished | 11/11 | 3.643 | 3.835 | 151 | 271 | 73 | 132 |

Across 136 submissions, 1,246 tool calls used 2,322 work units.
The seven categories were 282 edit attempts, 24 first-order analyses,
588 aperture measurements, 1,224 Kit trials, 102 Kit verifications,
102 candidate geometry checks and zero incomplete reservations. The
scripted edits include 34 charged refusals. The other searches saw
629 cache hits and no invalid Kit trials. All readings were available.

All controllers solved all 12 focus cases. Scripted and numerical
search left all ten spacers out of bounds and all 12 repairs one
element short. Ten scripted and seven numerical repairs also missed
the spot limit. Both hybrid settings solved all 34 admitted tasks.

Polishing improved worst-field RMS on all 34 over the basic hybrid
and cost six additional work units each. On focus it lost to scripted
search in three of 12 comparisons, the relay at seeds 2 and 3 and the
telephoto at seed 1. At relay seed 2 the script reached 2.564 µm in
nine work units against 2.685 µm in 23. The numerical baseline matched
the basic hybrid on every focus result for one less work unit.

These starts share their family roots and include familiar wavelengths.
They diagnose controller choices. They provide no independent estimate
of transfer to new families.

| All-seed study | Canonical SHA-256 |
| --- | --- |
| Training | `7d20cedc92666046bd8f93cb293e91eeed9d7cef6d6aabf9d785ae473e1a3869` |
| Validation | `5a15565f5aa5a0ea839da392db677e5891e63c7016e1c7588fdc23b4e4db6097` |
