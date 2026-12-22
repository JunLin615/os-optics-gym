# Demonstrations from hybrid search

Use the [matched panel](hybrid.md#results-on-the-open-families) to
choose a controller, then regenerate each training example separately
from its own lesson. No validation dialogue enters the training set.

## Choose the default

Run the full validation panel on Python 3.12 with the
[cached optical wheels](../tools/agent-requirements.txt).

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
uv run --offline --no-project --no-python-downloads --python 3.12 --with-requirements tools/agent-requirements.txt python - <<'PY'
from optics_gym.hybrid.demonstrations import DEFAULT, selection

result = selection()
print(result)
assert result["choice"] == DEFAULT
PY
```

Prefer more complete briefs, then fewer unavailable results, then lower
mean worst-field RMS over available measurements. Break ties by lower
total work, then prefer the simpler hybrid. Count all verified starts.
Both settings completed 11/11 telephoto tasks. The coupled seed 3
witness was unresolved. The extra curvature probes cut mean worst-field
RMS from 9.297 to 3.643 µm at a cost of 271 versus 205 work units.
Use `polished` by default. This selects for optical quality before
work within the agreed cap. An application concerned with work first
could choose `hybrid`.

The validation script and Kit alone each missed all three admitted
spacer constraints and all four structural repairs. The failed
telephoto repair at seed 3 had a 3.144 µm scripted spot, smaller
than the passing polished design's 3.221 µm. Keep lens count, ray
coverage and placement in the success test.

## Replay one demonstration

```sh
uv run --offline --no-project --no-python-downloads --python 3.12 --with-requirements tools/agent-requirements.txt python - <<'PY'
from optics_gym.curriculum.tasks import Lesson
from optics_gym.hybrid.demonstrations import export, verify
from optics_gym.records import digest

spec = Lesson("relay", "repair", 0)
data = export(spec)
checked = verify(data, spec)
print(len(checked["decisions"]), checked["omitted"])
turn, = checked["recovery"]
print(turn["context"]["next_id"], turn["target"]["name"])
print(digest(checked))
PY
```

Each target pairs one action with its [public G9 prefix](training-conversations.md).
Labels use hindsight only to select examples. The model receives neither
the selection reasons nor the outcomes of future calls.

- `decisions` includes successful observations, navigation and submission.
  Keep assembly edits on the submitted Kit path even if they temporarily
  worsen the spot, successful fits on that path and the final curvature.
  A measurement request can be useful even when it reveals a poor design.
- `recovery` holds explicit rollback and branch restoration requests.
  The input includes the evidence that led to restoration.
- `omitted` lists call IDs and reasons only. Exclude refusals, discarded
  branches, fits that miss the brief and overwritten curvature probes.
  Keep the original exchanges in later contexts to preserve causality.

The seed 0 relay repair has 12 ordinary decisions. Call 6 produced
a valid but worse Kit design. Call 7 restores its parent. Calls 9
and 11 probe curvature before the final edit in call 13. The recovery
and the three exclusions are recorded separately.

`export(spec, strategy="hybrid", recorded=record)` also accepts an
original recovery-only hybrid dialogue for comparison. Recreate the
declared strategy on the training split and compare canonical records.
Only solved training runs qualify. Pass the same explicit strategy to
`verify` for that variant. Retain the native Project, private source
record and MIT notices with the derived examples.

## Check the training set

Using the [all-seed training study](hybrid.md#results-on-the-open-families)
in recorded order, skip the one unresolved start and keep one variant
at a time. The two settings share starts and many decisions.

| Variant | Runs | Decisions | Recovery | Discarded fits | Overwritten probes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hybrid | 23 | 148 | 5 | 5 | 0 |
| Polished | 23 | 263 | 5 | 5 | 46 |

The polished seed 0 relay repair demonstration has canonical digest
`f7ca92d07871873fd6b89e2c8d661067819f6855804fa89a0ddd61a19a6b2452`.
Keep this check separate from admission. Always verify the complete
record against fresh training inputs before fitting a policy.
