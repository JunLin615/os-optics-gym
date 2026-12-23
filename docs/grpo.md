# A bounded optical GRPO experiment

## Train and reload

Use the pinned offline environment and `$run` from the [tiny G11
experiment](language.md#train-and-reload-a-tiny-qwen2). This example
uses its local 58,528-parameter Qwen2 fixture. Keep the experiment
and its trusted manifest identities together.

```sh
out="$(mktemp -d)/grpo"
uv run --offline --no-project --no-python-downloads --python 3.12 --with-requirements tools/lm-requirements.txt python -m optics_gym.groups.train "$run" "$out"
```

1. Take six [independent attempts](groups.md) on each of the three
   teaching briefs in order. They reuse the supervised training tasks. Each group uses one frozen checkpoint.
   Regenerate the raw calls, tokens and optical results before any
   gradient step. Incomplete or inconsistent groups stop the run.
2. Apply the [clipped group-relative objective](group-objective.md)
   twice on the same group. Use one CPU thread, float32 parameters,
   float64 legal-token normalization and plain SGD at 0.03. There
   is no momentum, weight decay or reference penalty. Start with
   ratios within 2 × 10⁻⁶ of one. Keep the old probabilities fixed.
   A tied group saves its lineage with zero steps and unchanged weights.
3. Save the new checkpoint and reload before sampling the next brief.
   Write `training.json` before validation. The last checkpoint is the
   endpoint regardless of validation results.
4. Compare the supervised and updated endpoints on the nine [telephoto
   validation briefs](language-validation.md#paired-telephoto-results).
   Use both G11 streams per brief, the same menu, 20 calls and 26 work
   units per episode. Keep `validation.json` separate. Reload, regenerate
   the choices, replay every tool and independently retrace the lenses.

## What the groups taught

Each row describes a newly sampled group. The last two columns
rescore those fixed choices after the second gradient step. Count
all ratios outside [0.8, 1.2], including unfavorable changes where
the unclipped loss still applies.

| Brief and seed | Sampler | Met | Calls / work | Sampled tokens | Mean reward | Loss | Ratios outside |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Relay focus 0 | 31 | 4/6 | 23 / 63 | 15 | 1.398628 | −0.103566 | 7 |
| Objective coupled 1 | 32 | 0/6 | 27 / 50 | 19 | 0.183267 | −0.072470 | 6 |
| Relay repair 0 | 33 | 0/6 | 32 / 73 | 24 | −0.038931 | −0.054358 | 3 |

On the objective, the best sampled return went to an out-of-spec
spacer. On the repair brief, all six designs lacked an element.
A 1,207.35 µm miss at five work units earned −0.013095. Reducing
the spot to 630.88 µm for 20 units earned −0.065311. The work
penalty outweighed the small increase in spot credit this far from
the 15 µm goal. Neither earned assembly or success credit.
A positive advantage can reinforce a failed design.

`group-i.json` holds each raw native conversation and its token
probabilities, indexed from zero. Inspect `policy-i/manifest.json`
for the parent's digest, the group's digest, rewards, settings,
per-pass gradient norms, losses, advantages and ratios. Inspect
`training.json` for the plan, policy chain and all charges.
The command uses a work price of 0.1. For separate sensitivity
runs, `learn` carries the price supplied to `prepare` into the new
policy manifest. The same optical group can support both prices.

```sh
python - "$out" <<'PY'
from pathlib import Path
from statistics import fmean
import sys
from optics_gym.checkpoint import read
from optics_gym.records import digest

root = Path(sys.argv[1])
training = read(root / "training.json")
previous = training["sft"]
for i, row in enumerate(training["groups"]):
    group = read(root / f"group-{i}.json")
    manifest = read(root / f"policy-{i}/manifest.json")
    recipe = manifest["provenance"]
    assert digest(group) == recipe["group_sha256"] == row["group_sha256"]
    assert previous == recipe["parent"] == row["parent"] == group["policy"]
    previous = digest(manifest)
    assert previous == row["policy"]
    print(i, fmean(recipe["rewards"]), [s["gradient_l2"] for s in recipe["steps"]],
          recipe["after"]["loss"], recipe["after"]["outside"])
print("final checkpoint", previous)
PY
```

## Repair the spacer before fitting

Reissue the sampled slot 2 on the objective. For a separate control,
set the air gap to the middle of the allowed 4.75–5.25 mm interval
and measure before applying the same 12-evaluation radius fit.
Both use the original detector and the same budget. This control is
outside training.

| Design | Gap (mm) | Axis / edge RMS (µm) | Calls / work | Met |
| --- | ---: | ---: | ---: | --- |
| Sampled fit | 7 | 1.962160 / 3.560622 | 3 / 17 | No |
| Correct spacing first | 5 | 1.945742 / 3.465225 | 5 / 19 | Yes |

Both fields had 4,708 fine rays. Repeat without model dependencies.

```sh
uv run --offline --no-project --no-python-downloads --python 3.12 --with-requirements tools/agent-requirements.txt python - "$out" <<'PY'
from pathlib import Path
import sys
from optics_gym.checkpoint import read
from optics_gym.curriculum.tasks import Lesson, spacer_mm
from optics_gym.dialogue import replay
from optics_gym.dialogue.client import run, retrace
from optics_gym.hybrid import LIMITS, bounds
from optics_gym.hybrid.report import usage
from optics_gym.records import digest
root = Path(sys.argv[1])
group = read(root / "group-1.json")
spec = Lesson("objective", "coupled", 1)
item = group["attempts"][2]
seed = item["record"]["session"]["seed"]
start = replay(item["record"], spec, "train", seed=seed,
               policy="qwen-menu-v1:" + group["policy"],
               expected_sha256=item["record_sha256"], **LIMITS)
brief = start["conversation"]["messages"][0]["content"]["brief"]
gap = next(x for x in brief["variables"] if x["op"] == "gap")
target = sum(brief["goals"]["spacer_mm"]) / 2
first_fit = next(m for m in start["conversation"]["messages"][1::2] if m["name"] == "optimize")
assert first_fit["arguments"] == bounds(brief)

def repair(client):
    client.call("measure")
    assert client.call("edit", action=gap | {"unit": "mm", "value": target})["ok"]
    client.call("measure")
    assert client.call("optimize", **bounds(brief))["ok"]
    client.call("submit")

opts = {"policy": "spacer-control", "seed": seed, **LIMITS}
saved = run(spec, "train", repair, **opts)
other = replay(saved, spec, "train", expected_sha256=digest(saved), **opts)
assert start["session"]["brief_sha256"] == other["session"]["brief_sha256"]
print("allowed mm", brief["goals"]["spacer_mm"])
for record in (start, other):
    submitted = record["session"]["submitted"]
    assert submitted["observations"] == brief["initial"]["observations"]
    spots = retrace(record)["spots"]
    final = record["conversation"]["messages"][-1]["content"]["result"]
    print("gap mm", spacer_mm(submitted), "RMS µm", [s["rms_um"] for s in spots],
          "fine rays", [s["rays_arrived"][-1] for s in spots],
          "calls", usage(record)["calls"], "work", usage(record)["work"], "met", final["meets"])
PY
```

## Matched validation

Each row covers six episodes per policy. Report the larger of the two
geometric RMS radii at the fixed detector, including every failure.

| Level | SFT mean µm | GRPO mean µm | SFT work | GRPO work |
| --- | ---: | ---: | ---: | ---: |
| Focus | 307.305 | 307.305 | 39 | 24 |
| Coupled | 117.200 | 85.290 | 52 | 52 |
| Repair | 499.086 | 364.592 | 56 | 58 |
| All | 307.864 | 252.396 | 147 | 134 |

**Both met 0/18.** All 36 attempts submitted with usable readings
and sufficient aperture. Four paired spots improved, 13 tied and one
worsened. The largest error rose from 696.481 to 747.288 µm.
All six coupled attempts per policy missed spacing and all six repair
attempts missed element count. In repair seed 0, replica 21, GRPO
kept a fit with 6.039 and 7.622 µm spots. That one-element lens
missed a two-element requirement. SFT rolled back to 237.945 µm.

| Other observations | SFT | GRPO |
| --- | ---: | ---: |
| Missed the spot limit | 17 | 16 |
| Model / host calls | 38 / 51 | 38 / 46 |
| Output / sampled tokens | 2,325 / 62 | 2,001 / 64 |
| Successful edits / fits changing the Project | 15 / 5 | 16 / 4 |
| Rollbacks / Kit trials | 12 / 60 | 6 / 48 |

The host takes measurements, supplies the menu and closes mandatory
submissions. The comparison tests constrained decisions only. No
free-form generation test was run here. The lower mean error on
one validation family offers no evidence of improved task completion.
Keep the failing records. The [G13 comparison](final-comparison.md)
uses the frozen endpoints on a separate split.
All feedback is local to Gym and official integration remains pending.
