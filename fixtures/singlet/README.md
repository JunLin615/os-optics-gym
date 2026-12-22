# Fixed-plane imaging with an N-BK7 singlet

This is an original Gym design under the [MIT notice](LICENSE). Keep the
notice with both Projects and identify further derivatives. The only change
from [initial](initial.json) to [edited](edited.json) is the front radius of
L1, from +60 to +52 mm. A positive radius places the centre of curvature
toward +Z. The rear radius stays −50 mm, the centre thickness 4 mm, and the
front vertex at z = 4 mm. The 3 mm radius stop stays at z = 0 mm.

The native surface sequence carries the N-BK7 Sellmeier coefficients from
`optics/materials/library.py` in the MIT-licensed os-optics 0.18.0 wheel
[identified here](../../tools/native-requirements.txt). We declared the
catalogue convention of wavelength and index relative to standard air
through the Engine's inline prescription material format. No catalog fetch
or glass substitution is needed.

## Replay

Run this from the repository root. First use may download the pinned
development wheels. Add `--offline` to `uv run` once cached.

```sh
uv run --no-project --python 3.12 --with-requirements tools/native-requirements.txt python -m optics_gym.imaging
```

Add `--output submitted.json` to save the verified native Project to a new
file. The command replays [the edit](radius.json), compares the whole Project
and retraces both prescriptions in fresh local OS sessions. It checks the
Engine inputs, build, analysis settings, ray counts and validity exactly.
The absolute replay tolerance is 0.00001 µm. That tolerance measures
repeatability at the same sampling settings, not physical accuracy.

OS imaging retraces the on-axis 550 nm source as a uniformly illuminated
pupil. A 3.1 beam-radius launch disc overfills the stop. With 40 and 80
samples per axis, 1,176 and 4,708 rays reach the fixed z = 56 mm image
plane. Both refinements converge. The geometric RMS radius about the
centroid falls from 153.958101 to 14.211882 µm. This analysis excludes
diffraction. The Engine reports unknown bulk absorption, so no throughput
claim follows. Neither measurement is an official Arena score.
