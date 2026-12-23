# Frozen comparison on the G8 final families

This protocol fixes the policies, tasks, budgets and analysis before
any final Project is generated. Reproduce the choices on the pinned
Linux CPU stack. These are local Gym measurements. The official Arena
lock stays pending.

## Check the two endpoints

Use the supervised `$run` and completed `$paused` directories from the
[restart example](scaling.md). An uninterrupted [G12 run](grpo.md)
with the same identities also works. No validation report is needed.

```sh
uv run --offline --no-project --no-python-downloads --python 3.12 --with-requirements tools/lm-requirements.txt python -m optics_gym.evaluation.protocol "$run" "$paused"
```

The [protocol](../optics_gym/evaluation/protocol.py) checks both reports
and policy manifests, verifies the checkpoint files, reloads the two
policies for inference and prints their identities. It never draws a
final task. Use the same machine and CPU stack for exact regeneration.
Different hardware or kernels can change float32 weights. If the
identities differ, stop before evaluation.

| Fixed input | Canonical SHA-256 |
| --- | --- |
| Comparison protocol | `973bad8df386ab1d0b6775028052a5c847cf5a68ae87c9005817fb64ce6f88b6` |
| Supervised report | `a34003a0142118da98a9e5108e9538962676e391908901d83e63768d98e2013f` |
| SFT | `106989a3cfd9b63a7906a78991657f087b64f606c39f0fb907f4edf03a804573` |
| Group training report | `d149ef1584137d377fac51b925f9ffc1a8b5584b1c2d74f42bbe53e17d5f46a0` |
| GRPO | `6e6a7dfbe8e7165886258a6ac468fa9831ab8791e17fde7daf9a3a3905fb1f4e` |

## Matched comparisons

Use the [implementation snapshot](https://github.com/JunLin615/os-optics-gym/tree/6570ca492f56212ef743789517b608a6e69ed1c0)
and [G10 costs](hybrid.md). Every episode starts from a fresh native
Project, with 20 calls and 26 optical work units including submission.
Paraxial measurements are enabled for everyone. No extra attempts,
score shaping, checkpoint selection or policy updates on final data.

| Policy | Choice made before evaluation |
| --- | --- |
| Scripted | G9 curvature probes, the intentional zero-radius refusal, interpolation and rollback |
| Numerical | One signed-radius Kit fit with 12 evaluations |
| Hybrid | [Validation-selected](hybrid-demonstrations.md#choose-the-default) G10 polished assembly, Kit fit and aperture probes |
| SFT | Last [G11](reviews/g11.md) tiny Qwen2 checkpoint after 19 AdamW steps |
| GRPO | Last [G12](reviews/g12.md) checkpoint after six additional SGD steps |

Both learned policies use the same public menu and host diagnostics.
Count model-selected calls, emitted tokens including forced tokens,
sampled tokens and uncached input tokens separately from optical
charges. One forward pass at a choice with zero-based position *i*
reads the prompt plus *i* output tokens. Sum these lengths over all
choices. The three deterministic controls have zero model inference.
Report the workload of one live attempt per stream. Exclude dataset
construction and audit replays from policy costs.

Generate the negative-front retrofocus at infinity and the four-element
symmetric lens with object at −240 mm, in that order. For each, take
focus, coupled and repair, each with seeds 0, 1, 2 and 3. Log all 24
candidates. An unresolved witness admits no policy. Admit the first
verified occurrence of each public brief digest and record duplicates.
Do not replace excluded cases. For every admitted task, pair replicas
21 and 22 using the [G11 stream](../optics_gym/language/validation.py)
across all five policies, including the deterministic ones. This gives
at most 240 episodes. Preserve every record for replay. Independently
retrace each submitted Project and check its policy decisions before
reporting results.

## Read the outcomes

Count attempts meeting every goal over all admitted attempts per policy.
Count attempts ending without a submission as misses. Report by lens
family and overall, with call failures, work and each unmet constraint.
One attempt can miss more than one goal.

The primary contrast is the GRPO success fraction minus the SFT success
fraction. Also report both learned policies minus hybrid. For each pair
count cases where only the first or only the second succeeds.
Report the mean and maximum of the worse of two geometric RMS spot radii
in µm on the fixed detector. Require converged measurements with at least
4,690 fine rays per field. Keep valid spots from designs missing the lens
count or spacer target. Report missing readings and use only matched
readings for paired RMS differences. Never assign a substitute RMS.
A smaller spot can still leave an unusable mechanical design.

### Uncertainty from the small optical panel

Within each family keep a wavelength's lessons and replicas together.
Seeds 0 and 3 share the same nominal 550 nm optics. Repeating a
deterministic control adds no independent optical designs.
[Enumerate](../optics_gym/evaluation/statistics.py) every ordered draw
of *n* blocks with replacement from the *n* nonempty wavelengths in
that family. For the overall estimate take the Cartesian product
across families. With three wavelengths per family this gives
27 × 27 = 729 equally weighted draws.

For each draw pool the paired differences over its included attempts,
with multiplicity. Report the nearest ranks at 2.5% and 97.5% of
defined draws. A draw with no comparable spots contributes only to
the success contrast. Show how many draws had a defined result.
These ranges describe sensitivity to the observed wavelength mix.
They cannot establish generalization to other lens families or
precision across model initializations.
