# Native lens curriculum

Work offline with Python 3.12 and the [cached OS stack](agent-tools.md).
The source prescriptions are original Gym designs on the [MIT singlet
bench](../fixtures/singlet/README.md). Keep the notice, source record
and lineage with derived designs. No Arena score is available.

## Restore the focus of a finite relay

Use the known radius here for a physical check. A policy gets only
the verified brief and its observations.

```sh
uv run --offline --no-project --python 3.12 --with-requirements tools/agent-requirements.txt python - <<'PY'
from optics_gym.curriculum.tasks import Lesson, apply, generate, verify
from optics_gym.imaging.baseline import peak
from optics_gym.imaging.engine import measure
from optics_gym.imaging.tasks import meets
from optics_gym.records import digest

selection = Lesson("relay", "focus", 0)
private = generate(selection, "train")
brief = verify(private, selection, "train")
start = brief["initial"]
edit = {"op": "radius", "element": "L1", "surface": "S1", "unit": "mm", "value": 88}
candidate = apply(brief, start, edit)
for project in (start, candidate):
    reading = measure(project)
    print(peak(reading), meets(brief, project, reading))
print("Private record", digest(private))
PY
```

At 550 nm the relay starts at +98.56 mm on L1 S1. Restoring +88 mm
reduces worst-field geometric RMS spot radius from 59.41536 to
8.10629 µm. Both fields must converge at the physical aperture,
retain at least 4,690 fine-grid arrivals each and stay at or below
15 µm. The detector stays at z = 62.300414 mm.

## Source assignments

[Original prescriptions](../optics_gym/curriculum/families.py) specify
signed spherical radii, centre thicknesses, axial gaps in mm and
inline N-BK7 or fused silica dispersion. Assignment applies before any
wavelength or starting edit is selected. Do not train on validation
cases or on the [published G6 comparison](policy-comparison.md).
The G3 families remain available for regression.

| Split | Source | Optical form | Object |
| --- | --- | --- | --- |
| Train | relay | Symmetric pair of positive lenses | z = −170 mm |
| Train | objective | Positive, negative, positive camera triplet | Infinity |
| Validation | telephoto | Positive front group and negative rear element | Infinity |
| Final | retrofocus | Negative front group and positive rear element | Infinity |
| Final | symmetric | Four-element copy lens | z = −240 mm |

The last two roots were reserved before generation. Only the
[G13 comparison](final-comparison.md) opens them, after checking
the [frozen protocol](comparison-protocol.md) and both checkpoints.
They remain excluded from training and validation.
`generate` requires an explicit matching split. `verify` rebuilds the
authoring record from the caller's selection, replays the witness and
returns a detached public brief. Source identities, nominal designs,
transforms, seeds and witness actions belong to the private record.
A failed witness remains unresolved and cannot release a brief.

## Conjugates and sampling

Each task uses a single vacuum wavelength. Seeds modulo three select
550, 500 or 620 nm. Both fields propagate in vacuum through a 3 mm
radius stop at z = 0. The axial and 1.5° chief rays pass through its
centre. Lens clear radii are 6 mm. For each wavelength the unperturbed
native Engine paraxial matrix from first to last vertex sets the image
plane once. For an object at infinity use the back focal length.
For a finite object a distance s before the first vertex use
−(A s + B)/(C s + D) from the last vertex. Round the detector
coordinate to 0.000001 mm. All subsequent edits keep it fixed.

For finite fields the native Gaussian sources at z = −5 mm launch
rays whose backward extensions intersect the object points. At the
relay's edge that point is x = −4.451607 mm, z = −170 mm. For distance
R from object point to launch centre along the chief ray, set
1/q = 1/R − i λ/(π w²), with wavelength λ in mm. The launch radius
w scales a 1 mm beam at the stop back to the source along the cone.
The real and imaginary parts of q give the distance from the Gaussian
waist and its Rayleigh range. The object point is the centre of
curvature of this wavefront. A source with a plane wavefront instead
gives 587.83873 µm on this same relay.

The [finite-object control](../tests/native/test_conjugates.py) launches
192 rays from the two object points through the same stop coordinates
using Engine `trace_system_pupil`. Directions must agree within 1e-12
and image intercepts within 1e-9 mm. These rays check the conjugate.
The actual metrics use the [uniform aperture trace](../fixtures/singlet/README.md#replay)
at 40 and 80 samples per axis with a 0.00001 µm replay tolerance.
Engine measures centroid distances in the plane normal to the
mean exiting ray direction. For the green relay's edge this gives
8.10629 µm. Taking distances in the detector's raw coordinates gives
8.10860 µm. These geometric spots exclude diffraction and make no
transmission claim.

## Focus lesson

A deterministic offset of ±8%, ±12% or ±18% changes the first radius
of L1. Only this surface may change, by signed radius or reciprocal
curvature using the [prescription units](prescriptions.md#action-fields).
The seed selects from finite choices and different seeds can coincide.
The record binds the exact family, bench, reference and native edits.

On seeds 0, 1 and 2 all nine training and validation starts missed.
The witnesses restored both fields in every case, with 4,708 fine-grid
arrivals per field. These are feasibility checks using private answers.

## Check a spacer and replace a missing lens

Replay two private feasibility checks. Each starts with the same
finite conjugate and detector as the focus example.

```sh
uv run --offline --no-project --python 3.12 --with-requirements tools/agent-requirements.txt python - <<'PY'
from optics_gym.curriculum.tasks import Lesson, apply, generate, satisfied, verify
from optics_gym.imaging.baseline import peak
from optics_gym.imaging.engine import measure

for level in ("coupled", "repair"):
    spec = Lesson("relay", level, 0)
    lesson = generate(spec, "train")
    brief = verify(lesson, spec, "train")
    project = brief["initial"]
    for action in [None, *lesson["witness"]["actions"]]:
        if action:
            project = apply(brief, project, action)
        evidence = measure(project)
        print(level, action["op"] if action else "start", peak(evidence),
              satisfied(brief, project, evidence))
PY
```

**Coupled adjustment.** The starting prescription has an additional
2 mm between L1 and L2. The goal includes an inclusive spacer interval
in mm. Use the actual on-axis distance from the rear vertex of L1 to
the front vertex of L2. Changing this gap translates L2 alone. It can
also reduce clearance to the next lens. Engine checks the solids.
The brief permits the same L1 front-surface edits as in focus.

At seed 0 the relay starts at 62.684 µm and the 10 mm gap exceeds
the 7.75–8.25 mm range. Restoring the gap alone worsens the spot to
141.991 µm. Restoring the radius alone gives 70.828 µm. Together they
give 8.106 µm and the nominal 8 mm spacer. A curvature search at
10 mm finds a smaller 2.555 µm spot and fails the package constraint.
Use `curriculum.tasks.satisfied` for the full decision. The older
`imaging.tasks.meets` checks only the optical and element goals.

**Structural repair.** The last refractor is missing and the first
radius is disturbed. Insert a spherical two-surface lens in the vacant
slot and recover power at L1. The policy chooses the glass, centre
thickness, axial gap and both radii under the [native edit
limits](prescriptions.md#action-fields). The element count is mandatory.
Any reachable prescription that meets the goals is acceptable.
Only the private record includes the removed prescription. In the
relay example the missing lens leaves a 1,271.294 µm spot. Insertion
alone gives 59.415 µm. Correcting the front surface restores 8.106 µm.

**Admission.** Every other block of three coupled seeds, starting
with 3–5, tightens the spot limit to 6 µm. At seed 3 the objective's
4.559 µm witness qualifies. The relay witness measures 8.106 µm.
It stays unresolved, with actions and readings available for diagnosis.
A failed witness does not establish that a solution is impossible.

## Replay the search and choose a level

The example training run starts at focus, advances to coupled
adjustments, then stops at the first repeat. It reads no validation
result. Check the complete baseline separately, including repairs,
with the same four seeds (0–3) for every family. The following
commands use cached wheels and new private files.

```sh
run_curriculum() {
    uv run --offline --no-project --python 3.12 --with-requirements tools/agent-requirements.txt python -m optics_gym.curriculum "$@"
}
run_curriculum --split train --train-from focus
mkdir -p runs
for part in train validation
do
    run_curriculum --split "$part" --save "runs/$part.json"
    run_curriculum --split "$part" --replay "runs/$part.json"
done
```

The study retains each native brief, original notice, hidden witness,
trial parent, attempted edit and measured outcome. Keep these files
out of policy inputs. Replay rebuilds the caller-selected split and
levels from source, reruns the search and compares every record, with
the same 0.00001 µm tolerance inside Engine readings. Only a fresh run
can supply the next training level. A switch from validation to
training fails even if the file's split label is changed.

### Decision rule

The [G3 search](imaging-tasks.md#reproduce-task-difficulty) sees the
detached public brief. Starting at L1, it probes ±10% curvature and
may fit one further trial to squared worst-field RMS. It makes no
change when the lens count is wrong. Preserve its original trial and
choice in `legacy_search`. Use `result.met` on the actual chosen
Project to include the spacer constraint. Count one unit per edit
attempt, including refusals, and one per two-field measurement,
including unavailable results. Private generation, replay and checks
are outside this policy budget.

Advance after all admitted training cases at a level pass, with at
least one admitted case from every training family. Otherwise repeat
that level. A perfect repair level completes the sequence. Unresolved
witnesses consume no policy work and appear separately. A run without
an available selection counts as a miss and contributes no RMS. The
validation panel gives diagnostics only. G6 data stays in regression.

### Baseline results

All 34 admitted briefs had available readings. The next two columns
after unresolved show the mean and maximum of the selected designs'
worst-field geometric RMS radii, in µm. Each brief counts once.

| Split | Level | Met / admitted | Unresolved | Mean (µm) | Max (µm) | Edits | Measurements | Work |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Train | Focus | 8/8 | 0 | 2.287 | 3.047 | 24 | 32 | 56 |
| Train | Coupled | 0/7 | 1 | 2.089 | 3.026 | 21 | 28 | 49 |
| Train | Repair | 0/8 | 0 | 1,244.011 | 1,536.656 | 0 | 8 | 8 |
| Validation | Focus | 4/4 | 0 | 4.030 | 4.466 | 12 | 16 | 28 |
| Validation | Coupled | 0/3 | 1 | 4.009 | 4.192 | 9 | 12 | 21 |
| Validation | Repair | 0/4 | 0 | 423.572 | 696.481 | 0 | 4 | 4 |

Every coupled choice meets the optical limit but leaves the spacer
1.75 mm above its upper bound. At repair the single-surface search
leaves the starting Project intact. These are diagnostics on three
source designs. Variants of one source share a prescription and do
not constitute independent evidence of performance on unseen families.
