# Compare five policies on held-out optical designs

The hybrid met every goal on **20 of 20** attempts. The two tiny
Qwen2 policies met the same **3 of 20**. Six GRPO updates reduced
work by 15 units over SFT but delivered no additional passing design.
Only the symmetric lens qualified, so these results describe one
finite-conjugate family. All measurements are local to Gym.

## Run and verify

Use the supervised `$run` and the completed `$paused` directories
from the [restart example](scaling.md). Use the same pinned CPU
environment and one numerical thread per process. The program checks
both training reports, the two checkpoints and the frozen protocol
before constructing a final Project.

```sh
panel="$(mktemp -d)/panel"
final_comparison() {
    uv run --offline --no-project --no-python-downloads --python 3.12 --with-requirements tools/lm-requirements.txt python -m optics_gym.evaluation "$@"
}
final_comparison run "$run" "$paused" "$panel" --workers 2
final_comparison replay "$run" "$paused" "$panel" --workers 1
```

1. `selection.json` records every candidate and its witness spots,
   the source and lesson digests, environment and complete recipe.
   Each admitted brief gets replicas 21 and 22.
2. Each stream has one file with five matched attempts.
   For example, `symmetric-focus-0-21.json` keeps the prescriptions,
   native Projects, Kit lineage, conversations, measured fields,
   debits and sampled decisions. No policy receives the witness,
   result of another run or a reward.
3. The coordinator writes `comparison.json` only after replaying
   all the calls, regenerating decisions from public prefixes and
   independently tracing every submitted Project. The replay command
   also reconstructs the summary and checks it against the file.
   Use a new directory for each run. An incomplete directory carries
   no result.

Keep the private files out of teaching datasets. Preserve the
source notice and action history with any derived Project. The
[regular split checks](curriculum.md#source-assignments) stay in
force for curriculum, validation and training callers.

On Linux x86-64 with Python 3.12.16, Engine 0.18.0, Kit 0.9.0
and the [CPU pins](../tools/lm-requirements.txt), the run reproduced these
[canonical digests](../optics_gym/records.py).

| Record | SHA-256 |
| --- | --- |
| Selection | `93f4a962c98212ab5f0a398ad1de779131b993812ab68f13f653ae8ee7fea63e` |
| Comparison | `25f3b631aa880f22aaf3e9a74e438d62e74b78180adb6fc73e6298c145dfee13` |

The report binds the source files, environment, case digests and
policy evidence. Exact regeneration depends on that stack. The
Engine check allows 0.00001 µm spot drift. The full saved comparison
must also reproduce exactly.

### Replay an optical decision without a model

Keep the stream file beside its original `comparison.json`. With
only the [agent dependencies](../tools/agent-requirements.txt),
reissue the repair calls and inspect the fit and rollback.

```sh
for policy in sft grpo hybrid
do
    uv run --offline --no-project --no-python-downloads --python 3.12 --with-requirements tools/agent-requirements.txt python -m optics_gym.evaluation.optics "$panel/symmetric-repair-1-21.json" "$policy"
done
```

This command accepts only streams bound by the comparison digest
above. It replays the recorded actions against the original brief,
checks the entire conversation and retraces the submitted Project.
Use the full replay to check how the policy chose each call.

## Which lenses qualified

The [frozen protocol](comparison-protocol.md) specifies 24 candidates
across two original MIT prescriptions. The starting lens varies by
level and seed. All decisions use the [fixed detector and pupil](curriculum.md#conjugates-and-sampling).
A witness is a private candidate design used to check feasibility. Missing
the witness threshold leaves the task unresolved. It does not prove
that no feasible design exists.

| Family | Object | Verified unique briefs | Unresolved | Duplicate | Attempts per policy |
| --- | --- | ---: | ---: | ---: | ---: |
| Retrofocus doublet | Infinity | 0 | 12 | 0 | 0 |
| Symmetric four-element | −240 mm | 10 | 1 | 1 | 20 |

The following geometric RMS radii in µm come from the restored
witness Projects. The two fields are axial and 1.5°. The 3 mm
stop radius and zero pressure are common to both families.

| Wavelength | Retrofocus axis / edge | Symmetric axis / edge |
| ---: | ---: | ---: |
| 500 nm | 14.299 / 16.956 | 6.323 / 8.290 |
| 550 nm | 14.231 / 16.892 | 6.323 / 8.299 |
| 620 nm | 14.160 / 16.826 | 6.323 / 8.308 |

Every retrofocus edge missed 15 µm. The symmetric witness missed
the stricter 6 µm target for coupled seed 3. Symmetric focus seed 3
repeated the public brief of seed 0. No cases were substituted.
There is **no retrofocus policy estimate**.

## Outcomes on the symmetric lens

All 100 attempts submitted. Each retained usable aperture readings
on both fields. The tables use the larger geometric RMS radius per
attempt, including designs that missed the spacer or element count.
Failure counts overlap. Every admitted task had a 15 µm ceiling.

| Policy | Focus | Coupled | Repair | Total | Mean µm | Max µm | Missed spot / spacer / count |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scripted | 6/6 | 0/6 | 0/8 | 6/20 | 774.377 | 2,353.906 | 8 / 6 / 8 |
| Numerical | 6/6 | 0/6 | 0/8 | 6/20 | 134.461 | 759.726 | 4 / 6 / 8 |
| Hybrid | 6/6 | 6/6 | 8/8 | 20/20 | 2.637 | 2.963 | 0 / 0 / 0 |
| SFT | 1/6 | 0/6 | 2/8 | 3/20 | 526.445 | 2,673.054 | 14 / 6 / 5 |
| GRPO | 1/6 | 0/6 | 2/8 | 3/20 | 534.029 | 2,673.054 | 14 / 6 / 5 |

### Three engineering decisions

Inspect replica 21 in the corresponding stream file.

- **Coupled, seed 0.** The scripted client reached 2.539 µm but
  left a 6 mm spacer outside 3.75–4.25 mm. Both learned policies
  fit the first surface with Kit and got 6.550 µm at the same
  wrong gap. The hybrid restored a 4 mm gap, then fit and probed
  the radius to reach 2.557 µm. The detector stayed at 123.480075 mm.
- **Repair, seed 1.** SFT, GRPO and the hybrid inserted a 3 mm
  N-BK7 lens with radii ±76.164812 mm. SFT found a passing fit
  at 6.288 µm, rolled back and submitted 15.803 µm. GRPO submitted
  the same miss without the fit. The hybrid refined the passing
  lens to 2.603 µm. Submission determines the outcome.
- **Repair, seed 3.** Both learned policies inserted a fourth
  element with radii ±66.649201 mm and kept the Kit fit. The
  resulting 4.384 and 6.808 µm spots met both field limits.

## Paired differences

Each row subtracts the second policy from the first across 20
matched streams. Negative RMS differences favor the first. Success
differences are in percentage points. The ranges use the [frozen
wavelength blocks](comparison-protocol.md#uncertainty-from-the-small-optical-panel)
within the only populated family. All 27 draws gave defined
contrasts. With three blocks the nearest ranks are the extremes.

| Contrast | First only / second only | Success difference [range] | Mean RMS difference [range], µm |
| --- | ---: | ---: | ---: |
| GRPO − SFT | 0 / 0 | 0 [0, 0] | +7.583 [−25.714, +23.957] |
| GRPO − hybrid | 0 / 17 | −85 [−100, −75] | +531.392 [+382.561, +689.810] |
| SFT − hybrid | 0 / 17 | −85 [−100, −75] | +523.809 [+362.285, +715.524] |

After GRPO two worst-field radii improved, 15 tied and three worsened. The
mean rose despite the [decrease on validation](grpo.md#matched-validation).
The direction changes with the wavelength mix. The zero success
difference reflects identical pass sets on these draws. Neither
result establishes equivalence or generalization. There are only
ten distinct briefs, two streams per brief and one training run.
The deterministic controls repeat their designs across replicas.

## Cost over 20 attempts per policy

Each attempt allowed up to 20 calls and 26 optical work units,
including submission. The 20 scripted refusals were intentional zero-radius
requests. Each cost one call and one work unit. No other call
failed. Of 1,355 optical work units, 636 were Kit trials, 53 fit
verifications, 53 geometry checks, 401 aperture measurements, 188
edit attempts and 24 paraxial calls. The 332 Kit cache hits were free.

| Policy | Calls | Work | Model-selected calls | Output tokens | Sampled tokens | Uncached input tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Scripted | 280 | 180 | 0 | 0 | 0 | 0 |
| Numerical | 40 | 320 | 0 | 0 | 0 | 0 |
| Hybrid | 280 | 496 | 0 | 0 | 0 | 0 |
| SFT | 98 | 187 | 44 | 2,630 | 68 | 86,049 |
| GRPO | 91 | 172 | 43 | 2,243 | 68 | 85,440 |

For focus alone the scripted client met all six attempts for 54
units. Kit alone used 96 and the hybrid used 138 for the same pass
count. On repairs only the hybrid passed all eight attempts. It
spent all 26 units on each one. Equal limits allowed very different
actual costs.

The learned policies chose from a [public menu](language-validation.md).
The host took diagnostics and closed forced calls. Each sampled
token used one forward pass. Forced output tokens count toward
length. Only live policy actions enter this table. Construction
and independent replay require additional CPU time.

## Optical checks

All 46 distinct submitted Projects retained the fixed detector.
The fine grid gave 4,708 axial and 4,712 edge arrivals per design,
above the 4,690 minimum. For a sensitivity check, increasing the
40/80 grid to 60/120 gave 10,596 and 10,594. All fields converged.
The largest absolute spot change was 1.04235 µm on a 2,673 µm
miss. The largest relative change was about 0.1254%.
No field crossed 15 µm. The 15.803 µm edge above became 15.794 µm.
This changes the sampling recipe and cannot replace the original
readings or establish precision on other designs.

A separate Engine `trace_system_pupil` launch from the physical
object points used 433,320 rays across the 46 designs. Reconstructing
the centroid RMS in the plane normal to the mean exit direction
reproduced all 92 field readings within 0.000005 µm on the original
fine grid.
