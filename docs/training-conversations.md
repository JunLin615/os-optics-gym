# Training conversations

Use Python 3.12 and the cached [optical tools](agent-tools.md).
The exporter admits a **solved training run** of a known, deterministic
controller. It builds a new conversation for the caller's training
lesson. Supplying an earlier record requires an exact match, including
its structured errors, tool output, costs, Project and Kit ancestry.
Neither a policy label nor a split string from a file authorizes data.

## Export and verify

Start with the [scripted relay](conversations.md#search-from-the-public-brief).
Use new paths for both records.

```sh
mkdir -p runs
uv run --offline --no-project --python 3.12 --with-requirements tools/agent-requirements.txt python -m optics_gym.dialogue --save runs/private-relay.json
uv run --offline --no-project --python 3.12 --with-requirements tools/agent-requirements.txt python -m optics_gym.dialogue.export --record runs/private-relay.json --save runs/training-relay.json
uv run --offline --no-project --python 3.12 --with-requirements tools/agent-requirements.txt python -m optics_gym.dialogue.export --verify runs/training-relay.json
```

The private file keeps all 14 exchanges. The `gym.training-dialogue.v1`
file pairs a detached public context before each accepted call with
that call's exact target. Only `decisions` supply model examples.
The MIT notice, policy ID and hashes binding the source, public brief
and raw record stay in metadata. Verification reconstructs the whole
file, including every example, from the trusted selection. It returns
the fresh copy. Training integrity here is exact, even for RMS.

There are 13 examples. Call 3, the rejected zero-radius proposal,
is absent from the targets. Its charged failure appears in the
history for call 4. That recovery uses the original curvature and
a 90% probe. The model cannot see the outcome of the probe at this
decision. The last target is submission. Its resulting measurement
stays in the private file.

A valid tool action can be exploratory. A probe with a larger spot
can still inform the fit. Keep the complete private run for diagnosis,
including unsuccessful branches. A failed submission, such as the
coupled objective's overlong spacer, stays outside this imitation set.
Use the validation and final families only for their assigned roles.

## Qwen example without weights

The optional [adapter](../optics_gym/dialogue/qwen.py) supports a
single function per assistant turn in the
[Qwen2.5-0.5B-Instruct template](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/tokenizer_config.json).
The pinned revision is `7ae557604adf67be50417f59c2c2f167def9a775`.
The SHA-256 of the UTF-8 `chat_template` value is
`cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f`.
No model package, tokenizer download or account is required.

Render the context for call 4. Round-trip the target as if it had
arrived from a decoder. The server supplies its ID and cursor.

```sh
uv run --offline --no-project --python 3.12 --with-requirements tools/agent-requirements.txt python - runs/training-relay.json <<'PY'
from optics_gym.checkpoint import read
from optics_gym.curriculum.tasks import Lesson
from optics_gym.dialogue.export import verify
from optics_gym.dialogue.qwen import assistant, completion, messages, parse, render
from pathlib import Path
import sys

data = verify(read(Path(sys.argv[1])), Lesson("relay", "focus", 0))
turn = data["decisions"][2]
context = turn["context"]
prompt = render(messages(context))
label = completion(assistant(turn["target"]))
assert parse(label, context) == turn["target"]
print(context["next_id"], len(prompt.encode("utf-8")), "prompt bytes")
print(label)
PY
```

The expected action sets L1 S1 to +0.0091315 mm⁻¹. The adapter uses
an explicit system message describing Gym's functions. Pass the
messages to the pinned template with `tools` unset. Set
`add_generation_prompt=True` to render a context. To render the
completed exchange append the assistant message and set the flag
to false. The resulting bytes equal the context, completion and
one newline. The action includes the end-of-turn token. Parsing
accepts that token or a decoder-stripped terminator and rejects
extra text, duplicate keys, nonfinite values and multiple calls.

The compact prompt summarizes the public prescription, previous
commands, observed outcomes and remaining resources. The full native
Project and original results remain in the neutral record. To limit
the context, remove only complete old exchanges, keeping the system
and user messages together. The [offline fixture](../tests/curriculum/test_export.py)
checks the bytes from a pinned-template example with a complete
tool exchange and a second call.

In a separate comparison, 56 prompts and completions from the relay,
objective and validation telephoto examples matched the pinned template
byte for byte. Validation was used only for this format check.
The reference used Jinja2 3.1.6 with UTF-8 JSON serialization of
function arguments. This checks serialization and parsing only.
No model was trained or evaluated here.
