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
