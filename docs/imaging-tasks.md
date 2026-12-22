# Generate a local imaging problem

Use the [pinned Lens and Engine inputs](lens-sources.md) offline. Start
Python in the repository root with the wheels cached.

```sh
uv run --offline --no-project --python 3.12 --with-requirements tools/imaging-requirements.txt python
```

## Replace a missing lens

```python
from optics_gym.imaging.engine import measure
from optics_gym.imaging.tasks import Spec, generate, verify

spec = Spec("triplet", "repair", 1)
record = generate(spec)       # Private authoring evidence
brief = verify(record, spec)  # Detached policy input
for project in (brief["initial"], record["witness"]["project"]):
    print([s["rms_um"] for s in measure(project)["spots"]])
```

On this held-out blue task the initial lenses give 1081.04 and
1079.37 µm geometric RMS radius. The retained witness inserts a third
lens, giving 10.12 and 11.93 µm. The detector stays at z = 49.1 mm.
Each field must reach 15 µm or less and retain at least 4,690 fine-grid
rays. A small spot formed by a heavily clipped ray bundle would fail.

## Generating a brief

The four [MIT sources](lens-sources.md#source-partition) have fixed
splits before generation. Every derived Project uses the
[singlet bench and notice](../fixtures/singlet/README.md) and the source
attribution in `origin.import.selected`. Preserve both with derivatives.
The license text is identical. Each design takes its lens order, signed
spherical radii, planes and centre thicknesses from the selected
compound's native surface sequences. It replaces the mounts, stop,
materials, source and detector for local design exercises.

| Source | Radius multipliers in optical order | Air gaps (mm) | Glass in optical order | Image z (mm) |
| --- | --- | --- | --- | --- |
| ramsden | 2, 2 | 18 | BK, Si | 57.5 |
| huygens | 3.4, 3.4 | 14 | BK, BK | 59.1 |
| triplet | 1, 1.8, 1 | 5.585, 6.51 | BK, Si, BK | 49.1 |
| four | 0.8, 0.8, 0.8, 0.8 | 3, 5.4, 9 | BK, BK, Si, BK | 70.7 |

BK denotes N-BK7 and Si denotes fused silica. Gym uses 6 mm clear radii,
a stop at z = 0 and L1 at z = 4 mm. Each image position was selected
once on the adapted bench near the green focus. The changes are recorded
in `origin.transformations` with the native parent identity, element
mapping, actions and resulting Project digests. The source's original
focal length and field claims do not apply to this bench.

Both monochromatic beams aim through the original stop centre. One is
on axis. The other rotates about +Y. Each task measures both fields.
The default profile follows the nonnegative seed modulo three.

| Remainder | Profile | Off axis | Wavelength | Stop radius | RMS limit per field | Fine-grid minimum |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | green | 2° | 550 nm | 3 mm | 10 µm | 4,690 |
| 1 | blue | 1.5° | 500 nm | 3 mm | 15 µm | 4,690 |
| 2 | red | 2.5° | 620 nm | 2.5 mm | 20 µm | 3,250 |

The arrival floors allow small sampling differences from roughly 4,708
and 3,268 rays on the 80 × 80 grid. They guard against clipping. These
are geometric aperture measurements. They establish neither sensor
capture nor throughput. See the [G2 audit](reviews/g2.md#limits-and-next-action).

- **Refine** perturbs the first curved surface of L1 by ±8%, ±12% or
  ±18%, selected by a digest of the specification. Adjust shape,
  thickness or gap using [these units and bounds](prescriptions.md).
- **Repair** removes the last element. Restore the required count.
  Insertion and removal are also allowed. A plane may require a second
  edit setting curvature to zero after insertion.
- **Redesign** changes L1 to fused silica and perturbs its shape.
  Meet the brief with N-BK7 in L1. Glass and stop edits are enabled in
  addition to the refinement controls.

Variants are finite. Distinct seeds can produce the same brief. Use the
canonical brief digest for design identity. Splitting by seed would leak
the family.

## Verification boundary

Only pass the result of `verify(record, trusted_spec)` to the policy.
Keep the generation record, witness, transformation history, split,
source label, seed and future measurements in the harness. Verification
reimports the pinned source, reconstructs the brief and applies the
permitted witness actions through the same geometry checks as an agent.
It checks all fields exactly except for 0.00001 µm absolute spot drift.
A reintroduced material can change native array order. The witness
preserves the actual order resulting from the edits.

A verified record demonstrates one feasible prescription. An unresolved
record retains the measurements but supplies no policy brief. For example,
`Spec("ramsden", "refine", 0, "probe")` sets a 2.75 mm stop at 500 nm.
The spot fails the Engine convergence check. This does not prove
infeasibility. All constraints are local Gym exercises and no Arena score
is produced.
