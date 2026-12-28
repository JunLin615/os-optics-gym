# OS Optics Gym

A training environment under development for optical design agents in the
[OS Optics](https://github.com/JunLin615/os-optics) ecosystem. Agents will work
on native Projects and learn from the same engineering measurements used by
[OS Optics Arena](https://github.com/JunLin615/os-optics-arena).

Offline episodes, prescription editing, generated tasks, multi-step
agent tools, parallel simulation and a local CPU policy experiment
have passed [independent audits through G6](docs/reviews/g6.md).
Independent audits verified the [lens curriculum](docs/reviews/g8.md),
[tool-using conversations](docs/reviews/g9.md) and [hybrid optical
search](docs/reviews/g10.md). The [supervised training audit](docs/reviews/g11.md)
reproduced the CPU update and its negative validation result.
The [group training audit](docs/reviews/g12.md) checked the policy
gradients and all 36 paired validation submissions.
The [G13 audit](docs/reviews/g13.md) reproduced parallel training,
interruption recovery and all 100 [held-out submissions](docs/final-comparison.md).
[Official adoption](ROADMAP.md#g7-official-arena-adoption) awaits
an audited Arena A3 release and independent Gym verification.

## Edit a real lens

Change the [N-BK7 singlet](fixtures/singlet/README.md) front surface
from 60 to 52 mm radius. Retrace both native Projects offline after
caching the pinned development wheels.

```sh
uv run --no-project --python 3.12 --with-requirements tools/native-requirements.txt python -m optics_gym.imaging
```

The image plane stays fixed. The local OS geometric RMS spot radius
improves from 153.96 to 14.21 µm. Add `--output edited.json` to save
a verified native Project. Try [changing glass and recovering focus](docs/prescriptions.md)
without moving the detector, or [replay a two-lens session](docs/prescriptions.md#replay-a-two-lens-session)
with a failed edit and a submitted native Project.

[Search OS Lens and import a starting point](docs/lens-sources.md) with
its publication, original prescription and MIT notice. Compare two
25.4 mm eyepieces or [repair a missing element](docs/imaging-tasks.md)
in a multi-field camera task. [Replay the baseline](docs/imaging-tasks.md#reproduce-task-difficulty)
to see where a single-surface search fails. Use the [agent tools](docs/agent-tools.md)
to try competing designs in a local Kit tree. [Optimize a radius and test
its tolerance](docs/agent-tools.md#optimize-one-radius-and-test-the-margin)
to see a candidate pass a small beam test and miss a full-aperture goal.
[Replay a scripted agent](docs/agent-tools.md#replay-a-design-decision)
that compares a scaled eyepiece against the search and submits its choice.

[Run four optical episodes](docs/simulation.md) in serial or with a small
process pool. Interrupt a run, change the worker count and replay the
recovered decisions. [Reuse earlier simulations](docs/simulation.md#reuse-a-complete-simulation)
without changing the work charged to a policy. [Measure throughput and
latency](docs/simulation.md#measure-throughput-and-latency) before
choosing how many workers to use.

[Step a real lens with Gymnasium](docs/rl.md) or run a pair of training
tasks in Stable-Baselines3. Compare a charged refusal, a successful edit
and the remeasured submission on the same detector. [Export an A2C
rollout](docs/rl.md#export-and-check-a-rollout) and check it against fresh
actions and measurements before using any training data. [Run a CPU
update and reload the policy](docs/rl.md#take-one-cpu-step) using eight
verified decisions. [Compare with a scripted search](docs/policy-comparison.md)
on six held-out imaging tasks. The script met all six briefs, and the
learned policy missed all six.

[Restore a finite relay](docs/curriculum.md#restore-the-focus-of-a-finite-relay)
on a fixed detector. Compare the results of a radius edit at two object
points and check the rays against direct point-source launches.
[Restore the spacer and repair a missing lens](docs/curriculum.md#check-a-spacer-and-replace-a-missing-lens).
A 2.56 µm spot can still fail the mechanical requirement.
[Run the curriculum search](docs/curriculum.md#replay-the-search-and-choose-a-level)
to see why eight successful focus corrections advance training and
seven optically sharp designs leave it on the coupled level.
[Recover from a rejected tool call](docs/conversations.md) and
let Kit fit a permitted radius. Replay the conversation and trace
the submitted Project without a model.
[Run a scripted client](docs/conversations.md#search-from-the-public-brief)
to compare three branches and check every decision against the
observations available when it was made. [Export verified training
turns and render one for Qwen](docs/training-conversations.md)
without downloading model weights.
[Size a replacement lens](docs/hybrid.md) with Engine's first-order
transfer, then undo a Kit fit that worsens the full-aperture spot.
[Compare the controller with scripted and numerical search](docs/hybrid.md#compare-bounded-searches)
on matched starting lenses and budgets.
[Collect hybrid demonstrations](docs/hybrid-demonstrations.md) with separate
labels for rollbacks and an explicit record of discarded actions.
[Prepare supervised action targets](docs/language.md) with the complete
preceding tool reply and masked prompt tokens.
[Fine-tune and reload a tiny Qwen2](docs/language.md#train-and-reload-a-tiny-qwen2)
on 38 verified decisions with local CPU weights.
[Compare generated calls on telephoto tasks](docs/language-validation.md).
The lower training loss came with fewer completed validation briefs.
[Sample six attempts on one relay](docs/groups.md) and recover the
probabilities and work behind each native submission.
[Check a clipped policy gradient](docs/group-objective.md) by hand and
on the relay with only the sampled tokens active.
[Train a tiny GRPO policy and replay its submissions](docs/grpo.md).
It used less work and produced a smaller mean spot on validation.
Both endpoints missed all 18 briefs.
[Interrupt parallel training mid-group](docs/scaling.md) and resume
with one worker. Compare every policy file and charged attempt with
an uninterrupted run. The same workers verify each group from
freshly loaded weights and independently retrace its submissions.
[Time sampling, verification and learning](docs/training-benchmark.md)
on the same three groups before choosing a worker count.
[Check the five-policy comparison protocol](docs/comparison-protocol.md)
and the two fixed checkpoints without generating held-out designs.
[Compare the submitted lenses](docs/final-comparison.md). The hybrid
passed all 20 symmetric-lens attempts. SFT and GRPO passed the same
three. No retrofocus witness qualified.

## Run a focus episode

From the repository root with Python 3.12, run the following offline.

```sh
python -m optics_gym
```

A 532 nm laser illuminates a movable lens. The [native Project](fixtures/focus/README.md)
sets a maximum beam radius of 0.020 mm at a fixed screen. Watch the example
reject an out-of-range move to 120 mm, keep the lens at 100 mm, move it to
105 mm and submit. Add `--project submitted.json` to save a new native
Project. Keep the [MIT notice](fixtures/focus/LICENSE) with derived designs.

Compare `python -m optics_gym --attempts 2` with `--attempts 3`. Both reach
105 mm. The first exhausts its budget before submission. The second uses
the last attempt to submit. A failed file export ends the episode with
`unrecoverable_error` and a nonzero command exit.

Save a completed episode to a new file, verify it offline and compare it
with a shorter path to the same Project.

```sh
python -m optics_gym --trajectory recovery.json
python -m optics_gym --replay recovery.json
python -m optics_gym --direct
```

The direct path saves one attempt. Compare the two Project and trajectory
hashes. For a trusted comparison, pass the original trajectory hash to
[`--expected-sha256`](docs/decisions.md#replay) during replay.

Both paths end at a recorded local OS beam radius of about 0.01129 mm.
The default training reward is 8 for the direct route and 7 for recovery.
With two attempts, recovery reaches the same spot but cannot submit and
earns −2. See [measurements and feedback](docs/decisions.md#measurements-and-feedback)
to change the training weights while keeping the evidence intact.

The episode needs no downloads, model or service. Submission ends a local
episode. Official Arena integration is pending.

## Try a different design

Generate [task variants](docs/workloads.md) from the green training bench
and a separate red two-lens evaluation layout. The same 105 mm move that
meets the green target misses the red one. Both families have recorded
local simulations, a fixed split and replayable ancestry.

## Run a scripted search

```sh
python -m optics_gym.batch --save searches.json
python -m optics_gym.batch --reverse
python -m optics_gym.batch --replay searches.json
```

Compare the six runs and their batch hash. The [search policy](docs/workloads.md#scripted-search)
uses the beam radii it has observed so far. It reserves attempts to
recover a better position and submit. Add `--split train` to run only
the training family, or `--seed 1` to try another exploration order.

## Export decisions for training

```sh
python -m optics_gym.batch --split train --save train.json
python -m optics_gym.training --export train.json --output decisions.json
python -m optics_gym.training --verify decisions.json
```

This produces 12 examples from three scripted episodes. Verification
replays the actions and checks the recorded measurements, source identities
and training labels. Mixed and evaluation batches are refused. See
[reading an example](docs/workloads.md#training-export) for the Python API.
All commands run offline without training a model.

## Develop against current OS sources

The commands above use the recorded wheels. To try the current `main` of
Engine and Kit, or your own checkout, make a
[development environment](docs/development.md) beside them. By default it
keeps the recorded Lens wheel for the fixed imaging tasks.

```sh
python -m tools.dev_env --stack native --venv .venv/dev --source os-optics=../os-optics
.venv/dev/bin/python -m tools.verify_native --development
```

## Start here

- [Constitution](CONSTITUTION.md) defines the boundary between training and judging.
- [Roadmap](ROADMAP.md) lists the work available now and the Arena prerequisite.
- The [decision guide](docs/decisions.md) shows how to bind actions to observations,
  inspect Project lineage and serialize a transition.
- [Arena handoff](docs/arena-handoff.md) maps the planning evidence to Gym decisions
  and lists what an independent reviewer must still verify.
- [Integration lock](integration.lock.json) records the dependency state.
- [Agent instructions](AGENTS.md) describe continuous implementation and review.
- [Contributing](CONTRIBUTING.md) explains how to propose a change.

Run the offline checks with Python 3.12.

```sh
python tools/check.py
python -m unittest discover -s tests -v
```

[MIT License](LICENSE)
