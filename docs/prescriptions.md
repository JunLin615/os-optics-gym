# Editing a native imaging prescription

Run these examples in the [pinned OS development environment](../fixtures/singlet/README.md#replay).
Keep the [MIT notice](../fixtures/singlet/LICENSE) with derivatives.
The original design has a physical stop, a two-surface N-BK7 lens and a
fixed image plane. The local geometric RMS spot radius is in micrometres.

## Change glass and recover focus

```python
from optics_gym.imaging.design import edit, singlet
from optics_gym.imaging.engine import measure

initial = singlet()
silica = edit(initial, {"op": "glass", "element": "L1", "value": "FUSED-SILICA"})
repaired = edit(silica, {"op": "radius", "element": "L1", "surface": "S1",
                         "value": 41, "unit": "mm"})
for project in (initial, silica, repaired):
    print(measure(project)["spots"][0]["rms_um"])
```

The radii are about 153.96, 375.12 and 2.90 µm. Changing the dispersion
while retaining the shape worsens the spot. Increasing the front
curvature recovers focus without moving the detector. These are geometric
results. The model omits diffraction and does not establish transmission.

## Action fields

Each action sets an absolute `value` on one component `element` by native
instance ID. Supply the exact `unit` below for numeric actions. Surface
actions also take `surface`, the element's local `S1` or `S2` ID.

| `op` | `unit` | Meaning and limits on this bench |
| --- | --- | --- |
| `radius` | `mm` | Signed radius, magnitude 15–500. Positive centres lie toward +Z. |
| `curvature` | `1/mm` | Signed reciprocal of a permitted radius. Zero resets the surface to a plane, clearing its radius, conic and polynomial terms. |
| `conic` | `1` | Conic constant from −3 to 3 on a surface with a finite radius. |
| `a4` | `mm^-3` | Coefficient of the fourth power of radial distance, magnitude at most 5e-5. |
| `a6` | `mm^-5` | Sixth-order coefficient, magnitude at most 5e-7. |
| `thickness` | `mm` | Centre thickness 0.5–10. The front vertex stays fixed. |
| `gap` | `mm` | Move this lens to 2–30 mm after the preceding rear vertex or stop. Name that component in `after`. |
| `stop` | `mm` | Move `element` = `stop` along Z to −2 through 2. |
| `glass` | omit | `N-BK7` or `FUSED-SILICA`. Use the exact declared dispersion. |

The [silica model](../fixtures/singlet/silica.json) uses the Malitson
Sellmeier coefficients and vacuum convention of the pinned Engine's
built-in fused silica. Each glass travels with its native Project.
Unused material definitions are removed on substitution.

Gap requests are checked before conversion to the native absolute pose.
If rounding would move a boundary gap outside the range, Gym uses the
adjacent representable position inside the range.

Edits return a detached document. Gym requires unchanged optical order,
at least 2 mm of axial clearance between elements and before the image
plane, and one dedicated model per lens. OS validates the native surface
sequence and checks physical solids before the edit succeeds. The caller
keeps the original on failure. An accepted edit still needs measurement.
For example, a launch disc that fails to reach the physical pupil gives
a null aperture spot even when the Engine trace completes.
