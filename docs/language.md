# Supervised optical tool calls

## Build an action batch

Use Linux x86-64, Python 3.12 and the optional [CPU wheels](../tools/lm-requirements.txt).
They extend the [G6 environment](rl.md) with Transformers 5.25.0,
tokenizers 0.23.3 and safetensors 0.8.0. These commands assume cached
wheels. For the initial setup, omit `--offline` from the package command.
The example learns a small byte-pair vocabulary from training text.
It uses no model weights or online tokenizer service.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1
uv run --offline --no-project --no-python-downloads --python 3.12 --with-requirements tools/lm-requirements.txt python - <<'PY'
from optics_gym.language.batches import IGNORE, Window, batch, example
from optics_gym.language.codec import fixture
from optics_gym.language.turns import collect
from optics_gym.records import digest

turns, manifest = collect()
codec = fixture(turns)
rows = [example(t, codec, Window()) for t in turns]
tensors = batch(rows, codec.pad)
print("Training manifest", digest(manifest))
print("Tokenizer", codec.identity)
print("Shape", tensors["labels"].shape)
print("Action tokens", (tensors["labels"] != IGNORE).sum().item())
print("Trimmed examples", sum(row.dropped > 0 for row in rows))
print(codec.decode(rows[2].ids[rows[2].prompt_size:]))
PY
```

The first correction follows the rejected zero-radius edit. Its prompt
contains that error. The label requests L1 S1 curvature +0.0091315 mm⁻¹
and ends with `<|im_end|>`. It has no future measurement.

| Verified source | Level | Seed | Targets |
| --- | --- | ---: | ---: |
| [Scripted relay](training-conversations.md) | Focus | 0 | 13 |
| [Polished objective](hybrid-demonstrations.md) | Coupled | 1 | 12 |
| Polished relay | Repair | 0 | 13 |

`collect()` reconstructs the declared selection on the training
split. It restores chronological order for ordinary and recovery
targets and keeps the source notices, record and export digests in
the manifest. If using saved exports, pass a list to
`collect(documents=...)` in the same order. Every document must match
the newly generated one exactly. Only regenerated targets are used.
Choose alternative training lessons with a tuple of `Source` objects
in `optics_gym.language.turns`. A validation family cannot be selected.

## Token boundaries

1. Render the [pinned Qwen format](training-conversations.md) with a
   2,048-token window including 192 tokens reserved for an action.
   Make this choice before looking at the answer. Preserve the system
   and user messages plus the longest fitting suffix of complete
   assistant/tool exchanges. Require the most recent pair when present.
   Refuse a window too small for this minimum or for the whole answer.
2. Append just one assistant call through its turn terminator. Check
   that tokenizing the joined text keeps exactly the same prompt boundary.
   A vocabulary must round-trip every byte and preserve atomic markers.
3. Right-pad to the longest row. The attention mask is one through the
   last action token and zero over padding. Set labels for the prompt,
   including all previous calls and replies, and padding to −100.
   Labels are unshifted. The logit at the last prompt token predicts
   the first action token and the last scored target is the terminator.

The offline fixture has 768 tokens. It produces 38 rows of width
1,881 after padding, 22 shortened histories, 1,338 active targets,
55,399 prompt positions and 14,741 padding positions. Counts apply
only to this training fixture. A user-supplied Qwen tokenizer has its
own vocabulary and token lengths.

| Identity | SHA-256 |
| --- | --- |
| Training manifest | `ff84600394777adc4b221e46ee5f930202ca47522207cad08155bc8eb1f01323` |
| Serialized fixture tokenizer | `2e6bcd9dccdea5735cf9a146f6dcc8cf526bcdd51d396568de2f259f051d7176` |

`codec.local(directory)` reads a local `tokenizer.json` and checks
the embedded `chat_template` in `tokenizer_config.json` against the
pinned template digest. Gym renders its narrow supported subset.
The tokenizer loader requires no Python code from the model directory.
This batch check measures serialization and target placement only.

## Train and reload a tiny Qwen2

Use the same offline environment above. This creates two independent
inference snapshots in a new directory and loads the trained one in
another process. Keep `$run` for validation. To keep the experiment
longer, choose a new directory under `runs/` instead.

```sh
run="$(mktemp -d)/experiment"
uv run --offline --no-project --no-python-downloads --python 3.12 --with-requirements tools/lm-requirements.txt python -m optics_gym.language.sft "$run"
uv run --offline --no-project --no-python-downloads --python 3.12 --with-requirements tools/lm-requirements.txt python - "$run" <<'PY'
from pathlib import Path
import sys
from optics_gym.checkpoint import read
from optics_gym.language import policy

path = Path(sys.argv[1])
report = read(path / "experiment.json")
policy.cpu(815)
model, tokenizer, window, recipe = policy.restore(path / "trained", report["trained"])
assert recipe["initial"] == report["initial"]
assert recipe["before"] == report["before"] and recipe["after"] == report["after"]
print(len(recipe["steps"]), "updates", recipe["after"], tokenizer.identity)
PY
```

The fixture initializes a real Qwen2 causal transformer from seed
815. One layer has width 32, four query heads, two key/value heads and
an intermediate width of 64. Separate embedding and output matrices
bring the total to 58,528 parameters. Training uses one CPU thread,
float32, deterministic Torch operations, scaled dot-product attention
and zero dropout. Use the pinned CPU stack and the same machine for
byte comparisons.

- Regenerate the three training demonstrations before fitting the
  tokenizer. The optical records carry the original MIT lineage.
  The initial manifest binds these sources, the exact token rows,
  the configuration, weights, vocabulary, template and package versions.
- Shuffle once with a separate Torch generator seeded at 816. Make one
  AdamW update per pair of examples in that order, across all parameters.
  Use a constant rate of 0.003, β₁ = 0.9, β₂ = 0.999, ε = 10⁻⁸, zero
  decay, no clipping and neither fused nor foreach updates.
- For an action token at position `t`, score the logit vector at
  `t − 1`. Average `logsumexp(logits) − logits[target]` across the
  active tokens of both examples. Project only these hidden states to
  the vocabulary. The independent test uses all logits, gathers from
  the raw prompt boundaries and checks the first bias-corrected step
  against `w − lr × g / (|g| + ε)`.
- Measure the fixed policy before and after training on the same
  1,338 targets. Weight each token equally across all examples.
  The fixture went from **6.660808 to 4.362290 nats/token** in 19
  updates. A separate full-logit run agreed within 0.000002 nats/token
  at both endpoints. This is training fit only. A lens still needs
  a generated decision and a trace on held-out tasks.

The trained manifest records its parent, example order, optimizer,
loss and gradient norm for every update. Each snapshot includes
`model.safetensors`, JSON configuration and the tokenizer. It omits
optimizer state. Rerun the small epoch from the beginning for reproduction.
Retain the printed digests separately if transferring snapshots.
`policy.restore` verifies the expected digest and file hashes before
loading weights. Edit protection assumes a trusted digest. An interrupted
run without `experiment.json` is incomplete. The command refuses to
overwrite an existing directory.

### Use a local checkpoint

For a trusted compatible Qwen2.5 Instruct directory, pass
`--weights /path/to/model` to the training command. Check the
weight and tokenizer licenses for the intended use. Supply the full,
unquantized `model.safetensors` in one file, `config.json` with
`model_type` set to `qwen2`, `tokenizer.json` and the pinned template
in `tokenizer_config.json`. Use matching turn markers, model vocabulary,
zero attention dropout and enough positional capacity. A model may
have extra output rows for alignment. Use `--context` to increase
the total window if required. Keep the complete action reserve of
192 tokens. The loader uses the local Qwen2 class and rejects missing
or unexpected weights. The same full-parameter recipe uses a rate of
0.00001 for supplied weights.

The command performs no model download. Budget at least 16 bytes per
parameter for float32 weights, gradients and two moments, plus activations,
workspace and temporary storage. The two saved model copies need about
eight bytes per parameter on disk. The supplied-weight test used a local
tiny model. No published model weights were trained or benchmarked.
[Compare the two snapshots on validation lenses](language-validation.md).
