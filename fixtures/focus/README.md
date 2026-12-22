# Green laser focus

This is an original design created for Gym in 2026. It uses no catalog product,
external design or private data. Distribute the [MIT notice](LICENSE) with the
[Project](project.json) and mark edits as derivatives. The original file's
SHA-256 is `4c8b1ce7a5bc79d78a3001318ac7da7adf644278517b9c706935c747157f014c`.

A 532 nm Gaussian source illuminates an ideal 50 mm positive lens along +Z.
The screen is fixed at 155 mm. Try to bring the beam radius to at most
0.020 mm by positioning the lens on the rail. Gym allows integer millimetre
positions from 95 through 110. A legal position can still miss the optical
target. The ideal model omits aberrations and does not predict production
performance.

The fixture is a native `opensci.project` 2.0 document. It was loaded and run
with [os-optics 0.18.0](https://pypi.org/project/os-optics/0.18.0/).
The wheel SHA-256 is
`81730c5d3bfbb72ce897260009026469f4dddf665edee5da0e97916001fc88c0`.
The local Engine reported radii of about 0.07568 mm at 100 mm and 0.01129 mm
at 105 mm. These are simulations on this model. Neither is an Arena score.

[Recorded readings](readings.json) cover all 16 rail positions. Each sample
links the Gym Project identity to the native Project and Engine input hashes.
The local `spot` target is met at 104, 105 and 106 mm. `UNMET` denotes a
valid simulated radius above the target. The recording includes the build,
numerical configuration and SHA-256 of the pinned requirements file.
Gym verifies the recording's bytes before accepting a reading.

To reproduce this optional development check from the repository root,
use the [pinned inputs](../../tools/native-requirements.txt). First use
may download wheels. The Gym episode and tests use only Python 3.12.

```sh
uv run --no-project --python 3.12 --with-requirements tools/native-requirements.txt python -m tools.verify_native
```

The check requires identical metadata, input hashes and assessments, and
allows an absolute difference of 1e-12 mm for the simulated radius. Append
`--dump` to print the fresh simulation data instead of comparing it.
