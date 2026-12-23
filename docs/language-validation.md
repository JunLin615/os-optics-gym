# Validate generated optical calls

[Train the fixture](language.md#train-and-reload-a-tiny-qwen2) and keep
its `$run` path. Use the same CPU and offline settings. The validation
runner reloads both checkpoints, saves all calls and native Projects,
then checks them with a fresh pair.

```sh
panel="$(mktemp -d)/validation.json"
uv run --offline --no-project --no-python-downloads --python 3.12 --with-requirements tools/lm-requirements.txt python -m optics_gym.language.validation "$run" "$panel"
```

## What the model controls

Compare two ways to use the same public history.

1. **Free-form syntax check.** Generate greedily until the turn
   terminator or 192 tokens. Parse with the G9 adapter. Record text and
   tokens without dispatching this diagnostic. Run it once per brief
   and model from the public prefix at the first live choice.
2. **Restricted live calls.** The host first measures the starting
   Project and asks for the paraxial system on a repair task. Each
   model samples a call using the public menu below. Parse the actual
   tokens and send the resulting function and arguments to Gym.
   Charge a host aperture check after an accepted manual edit.
   When the only remaining option is submission, the host issues it.
   Every host tool call uses the same budget as a model call.

| Decision | Available calls |
| --- | --- |
| First intervention | Bend the initial L1 S1 curvature to 90% or 110%, or fit the radius with Kit. When applicable, also offer the midpoint of the allowed spacer range or the [first-order replacement](hybrid.md) computed from the observed matrix. |
| After manual edit | Try the bounded Kit fit, undo the edit if it changed the node, or submit. |
| After Kit | Undo a changed node or submit. |
| After undo | Submit the restored Project. |

The menu supplies the candidate values and the tool sequence limits.
It has no private target or future spot reading. Kit gets the G10
signed range and up to 12 trials. A fit can change the Project and
still miss the brief. The host never picks the best measured lens.

The sampler encodes each offered call through `<|im_end|>`. At a
shared prefix it takes the sorted set of distinct possible next
token IDs. A single continuation has probability one. Otherwise
apply softmax to **only** those logits in float64 at temperature one,
sample one token and discard incompatible suffixes. Recurse to the
terminator. This defines a local distribution at each choice. For
example, two curvature alternatives behind the same `edit` token
share that token's probability. Each record keeps the prompt IDs,
dropped exchanges, output IDs, positions of the sampled tokens,
allowed IDs and selected natural log probabilities. Forced tokens
contribute zero log probability. Host calls have no sampled positions.

## Paired telephoto results

Use the open validation family at focus, coupled and repair levels
with lesson seeds 0, 1 and 2 (550, 500 and 620 nm). For each of the
nine briefs pair two streams across the policies. A pilot reused
seeds 21 and 22 directly, which repeated the first random draws across
tasks. The panel uses these as replica labels. Take the first eight
hex digits of the [canonical digest](../optics_gym/records.py) of
`{"lesson": asdict(spec), "replica": replica}` as a base-16 integer
and start a fresh CPU generator per rollout. All 18 seeds are distinct.
Each run gets at most 20 calls and 26 work units. Generation costs
are separate. Training and final evaluation families are excluded.

Both models used all 192 tokens on each free-form attempt and parsed
**0 of 9**. With the menu every generated call parsed and every
episode submitted. The small supervised run lowered training loss.
It **did not improve validation completion** on this sample.

| Live result | Initial | Supervised |
| --- | ---: | ---: |
| Met all constraints | 1/18 | 0/18 |
| Parsed and executed model calls | 37/37 | 38/38 |
| Host calls | 45 | 51 |
| Changed Projects via edit / Kit | 11 / 8 | 15 / 5 |
| Rollbacks / model submissions | 10 / 8 | 12 / 6 |
| Output tokens / sampled positions | 2,188 / 53 | 2,325 / 62 |
| Work units / Kit trials | 184 / 96 | 147 / 60 |
| Mean worst-field RMS (µm) | 233.320 | 307.864 |
| Failed spot / spacer / count | 16 / 5 / 5 | 17 / 6 / 6 |

Project changes include later rollbacks. Failures can overlap. All 36
final readings were available and passed the aperture check. There
were no refused calls. Each row below covers six starts per policy.
Errors are means of the larger of the two geometric RMS spot radii
on each submitted Project, including failures.

| Level | Initial met | Trained met | Initial µm | Trained µm | Work before / after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Focus | 1 | 0 | 212.108 | 307.305 | 50 / 39 |
| Coupled | 0 | 0 | 161.737 | 117.200 | 65 / 52 |
| Repair | 0 | 0 | 326.115 | 499.086 | 69 / 56 |

On focus seed 1, replica 22, the initial policy kept a Kit fit
at 9.752 µm. The trained policy submitted a curvature probe at
402.801 µm. On repair seed 2, replica 22, the initial policy
inserted a replacement but missed the 15 µm limit at 15.394 µm.
One family with repeated starts gives limited evidence for transfer.
No published weights were tested.

## Replay a sharp mechanical failure without a model

With the same saved panel, use just the optical dependencies.
For this example both policies chose Kit and submitted. Check the
spacer from the rear vertex of L1 to the front of L2 in the native
Project. The 21 mm gap exceeds the allowed 18.75 to 19.25 mm. Both
fields pass the optical limit at 7.674 and 9.802 µm.

```sh
uv run --offline --no-project --no-python-downloads --python 3.12 --with-requirements tools/agent-requirements.txt python - "$panel" <<'PY'
from pathlib import Path
import sys
from optics_gym.checkpoint import read
from optics_gym.curriculum.tasks import Lesson, spacer_mm
from optics_gym.dialogue import replay
from optics_gym.dialogue.client import retrace

panel = read(Path(sys.argv[1]))
case = next(c for c in panel["cases"] if c["lesson"] == {
    "source": "telephoto", "level": "coupled", "seed": 1} and c["replica"] == 22)
item = case["runs"]["trained"]
record = replay(item["record"], Lesson("telephoto", "coupled", 1), "validation",
                expected_sha256=item["record_sha256"], policy="qwen-menu-v1:" + item["policy"],
                seed=1137891314, calls=20, work=26, first_order=True)
print("spacer in mm", spacer_mm(record["session"]["submitted"]))
print("field RMS in micrometres", [s["rms_um"] for s in retrace(record)["spots"]])
print("met", record["conversation"]["messages"][-1]["content"]["result"]["meets"])
PY
```

The full check replays every action using the selected brief, policy
identity, seed and limits. It independently retraces each submission,
checks both field measurements and regenerates the choices and greedy
diagnostic from the corresponding public prefixes. Retain the printed
panel digest separately for file identity. All measurements are local
OS development evidence. Official integration remains pending.
