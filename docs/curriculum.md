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
| Final | retrofocus | Negative front group and positive rear element | Reserved |
| Final | symmetric | Four-element copy lens | Reserved |

The last two roots are reserved before generation. No final tasks
are opened or measured until the G13 training choices are frozen.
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
They cover geometric spots, without diffraction or a transmission claim.

## Focus lesson

A deterministic offset of ±8%, ±12% or ±18% changes the first radius
of L1. Only this surface may change, by signed radius or reciprocal
curvature using the [prescription units](prescriptions.md#action-fields).
The seed selects from finite choices and different seeds can coincide.
The record binds the exact family, bench, reference and native edits.

On seeds 0, 1 and 2 all nine training and validation starts missed.
The witnesses restored both fields in every case, with 4,708 fine-grid
arrivals per field. These are feasibility checks using private answers.
