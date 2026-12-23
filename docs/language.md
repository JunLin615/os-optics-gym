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
