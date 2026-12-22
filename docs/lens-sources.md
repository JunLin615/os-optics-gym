# Find an imaging starting point

Search the four reviewed MIT records in the pinned
[OS Lens 0.3.0 wheel](../tools/imaging-requirements.txt). Use Python 3.12
from the repository root. First use may download the published wheels.
Add `--offline` to the first command once cached.

```sh
uv run --no-project --python 3.12 --with-requirements tools/imaging-requirements.txt python -m optics_gym.imaging.sources --split train --focal-mm 25 26
uv run --offline --no-project --python 3.12 --with-requirements tools/imaging-requirements.txt python -m optics_gym.imaging.sources --split train --record lens-1876620c3706 --output ramsden
```

The first command finds two different ways to build a roughly 25.4 mm
eyepiece. The Ramsden's two curved faces point toward each other. In
the Huygenian, both elements have plane front faces. The range filters
the **published effective focal length** in mm. Each hit retains its
source wavelength and calculation basis. Neither this search nor the
import establishes image quality on a new bench.

The second command creates a new directory. Keep these files together.

- `project.json` contains the exact native compound Project from Lens.
- `LICENSE` carries the required MIT notice, identical to Gym's notice.
- `provenance.json` records the query, pinned index, source citation and
  locator, attribution, permissions, family, revision, configuration,
  input digests, transformations and Engine identity.

The imported Project has no transformations. Each record is revision 1,
with no named configuration. Use it as written. The source records cite
Engine 0.14.0. Import reopens the Project with the [pinned Engine
0.18.0](../tools/native-requirements.txt) and validates the physical solids.

## Source partition

The index snapshot is `d32b80cb713d6440`. The loader checks the entire
bundled SQLite file by SHA-256 before opening it explicitly. It ignores
machine-local index settings. Only the four selected records enter the
search. The four attribution and permission records are also bound by a
separate digest. They specify MIT redistribution and require only `LICENSE`. No raw source handbook or patent documents are bundled.

| Split | Name | Lens ID | Optical family | Source |
| --- | --- | --- | --- | --- |
| train | ramsden | lens-1876620c3706 | fam-7168141fae2d | MIL-HDBK-141, Table 14.2 |
| train | huygens | lens-23948afff1ba | fam-4665fb17620d | MIL-HDBK-141, Table 14.1 |
| evaluation | triplet | lens-0bac46cb8be8 | fam-712dff3f4c0b | DE2706498, example 1 |
| evaluation | four | lens-48adfbafc0ae | fam-c7b18298ab66 | JP1955009472, example 1 |

The same publication and all records in an optical family must stay on
one side. These assignments precede filtering and any derived variants.
Import repeats the selection and refuses a record outside it. For example,
searching the evaluation split for 49–51 mm finds the triplet alone.

```python
from optics_gym.imaging.sources import import_lens, search

hit, = search("evaluation", focal_mm=(49, 51))["matches"]
data, provenance = import_lens("evaluation", hit["record_id"], focal_mm=(49, 51))
print(hit["title"], len(data), provenance["os_project_hash"])
```

These are development references for Gym. The pending official integration
lock has no role in local Lens retrieval.
