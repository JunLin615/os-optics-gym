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

Each single-parameter action sets an absolute `value` on one component `element` by native
instance ID. Supply the exact `unit` below for numeric actions. Surface
actions also take `surface`, the element's local `S1` or `S2` ID.

| `op` | `unit` | Meaning and limits on this bench |
| --- | --- | --- |
| `radius` | `mm` | Signed radius, magnitude 15–500. Positive centres lie toward +Z. |
| `curvature` | `1/mm` | Signed reciprocal of a permitted radius. Zero resets the surface to a plane, clearing its radius, conic and polynomial terms. |
| `conic` | `1` | Conic constant from −3 to 3. A nonzero value needs a finite radius. |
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

Edits return a detached document. Retained elements keep their relative
order. Gym requires at least 2 mm of axial clearance between elements
and before the image plane, plus one dedicated model per lens. OS validates the native surface
sequence and checks physical solids before the edit succeeds. The caller
keeps the original on failure. An accepted edit still needs measurement.
For example, a launch disc that fails to reach the physical pupil gives
a null aperture spot even when the Engine trace completes.

## Replay a two-lens session

From the root, with the pinned wheels cached, write a session and a separate
native Project to new files. The second command starts a fresh process.

```sh
uv run --offline --no-project --python 3.12 --with-requirements tools/native-requirements.txt python -m optics_gym.imaging.session --save session.json --output pair.json
uv run --offline --no-project --python 3.12 --with-requirements tools/native-requirements.txt python -m optics_gym.imaging.session --replay session.json
```

The initial spot is 153.96 µm. Reducing L1 to 0.5 mm would intersect its
surfaces. The rejected edit leaves the Project unchanged. The example then
substitutes fused silica and adds a positive N-BK7 meniscus. The spot is
now 254.46 µm. Changing L1's front radius to 45 mm brings it to 8.26 µm
at the same image plane. Check the exported prescription independently
in the same pinned environment.

```python
import json
from pathlib import Path
from optics_gym.imaging.engine import check_measurement, measure

project = json.loads(Path("pair.json").read_bytes())
saved = json.loads(Path("session.json").read_bytes())
check_measurement(saved["session"]["steps"][-1]["evidence"], measure(project))
```

The `gym.prescription-session.v1` record includes a starting Project hash,
attempt limit, all actions and outcomes, before and after hashes, remaining
attempts, measurements, terminal reason and any submitted Project. Replay
starts at the pinned singlet and rechecks the full record. Only spot radii
permit drift, at most 0.00001 µm absolute. Supply the original printed
digest with `--expected-sha256` to detect replacement with a different valid
session. The embedded digest alone checks consistency.

## Change topology

```python
from optics_gym.imaging.session import ImagingSession

session = ImagingSession(4)
insert = {"op": "insert", "element": "L2", "after": "L1", "gap_mm": 6,
          "thickness_mm": 3, "front_mm": 100, "back_mm": 150, "glass": "N-BK7"}
assert session.step(insert)["outcome"] == "edited"
session.step({"op": "remove", "element": "L2"})
assert session.step(insert)["outcome"] == "invalid_edit"
session.step({"op": "submit"})
record = session.finish()
```

Give each new spherical lens a fresh ID from L1 to L99. The gap follows
the predecessor's rear vertex or stop. Specify both signed radii, gap,
centre thickness and glass within the bounds above. Other lenses stay put.
At least one lens must remain. The session retires removed IDs. The pure
`edit` function alone sees only the current Project.

Each JSON action costs one of 1–100 attempts, including an `invalid_edit`,
a `measure` or a `submit`. The latter two retrace the current Project.
`unavailable` means one or more required aperture spots are missing or
invalid. Submission ends the session even when measurement is unavailable.
Running out of attempts without submission leaves no submitted Project.
This local example assumes a trusted initial bench and monochromatic
beam sources. It has no policy, training reward or Arena score.
