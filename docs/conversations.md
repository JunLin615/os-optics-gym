# Optical tool conversations

A harness can run a local or external function-calling policy on a
[verified lens lesson](curriculum.md). The transport is ordinary JSON.
The agent sees a detached view. Only the harness chooses the split,
lesson, policy ID, seed and budget and holds the Kit workspace.

## Recover from a rejected edit

Start at the repository root with Python 3.12 and the cached [Kit
development stack](agent-tools.md). The caller tries the wrong surface,
asks Kit to fit the allowed radius, submits and replays the result.

```sh
uv run --offline --no-project --python 3.12 --with-requirements tools/agent-requirements.txt python - <<'PY'
from optics_gym.curriculum.tasks import Lesson
from optics_gym.dialogue import Conversation, replay, request
from optics_gym.imaging.baseline import peak
from optics_gym.imaging.engine import measure

spec = Lesson("relay", "focus", 0)
options = dict(policy="kit-probe", calls=4, work=18)
with Conversation(spec, "train", **options) as client:
    for name, args in [
        ("measure", {}),
        ("edit", {"action": {"op": "radius", "element": "L1", "surface": "S2",
                             "unit": "mm", "value": -35}}),
        ("optimize", {"element": "L1", "surface": "S1", "lower_mm": 30,
                      "upper_mm": 130, "evaluations": 12}),
        ("submit", {}),
    ]:
        reply = client.step(request(client.view(), name, **args))
        result = reply["content"]
        print(reply["call_id"], name, result["error"], result["cost"])
    saved = client.finish()
fresh = replay(saved, spec, "train", **options)
project = fresh["session"]["submitted"]
print("Final RMS (µm)", peak(measure(project)))
PY
```

At a fixed z = 62.300414 mm, the green relay starts at 59.41536 µm
worst-field RMS. The S2 edit fails with `invalid_edit` and leaves both
the Project and Kit node unchanged. Kit spends 12 search evaluations
and one verification on S1. One geometry check and one full-aperture
measurement bring optimization to 15 work units. The budget stops
the solver. The reproduced candidate has radius +88.22849 mm and
measures 6.62378 µm. This establishes a feasible candidate without
a claim of convergence to a minimum.

Submission uses the fourth call and last unit of work for a fresh
trace. The final check above uses another independent Engine session
outside the policy budget. No provider, model or competition service
takes part.

## One exchange

1. Call `view()` on the harness side. Send only this `gym.conversation.v1`
   object to the policy. Its user message contains the public brief and
   starting state. Each tool has a name, description and argument schema.
   The latest state shows remaining calls and work, branch tips, the
   current Project and Kit node identities, cursor and terminal reason.
2. Request one assistant message with `role`, `call_id`, `cursor`,
   `name` and `arguments`. Copy `next_id` and the latest cursor, or
   use `request` as above. IDs start at `call_1` within each conversation.
   Arguments form a JSON object. A rejected optical action still costs
   one call and one work unit. A stale cursor, wrong ID or malformed
   envelope raises `ValueError` without recording a decision.
3. `step` returns a tool message with the matching name and ID. Its
   `content` holds the [G4 response](agent-tools.md#json-interface),
   including result, error, exact cost and new state. Retain unsuccessful
   calls. Every dispatched call advances the ID and cursor.
4. Stop when `next_id` is null. Save `finish()` as a private
   `gym.dialogue-record.v1`. The session header adds the selection,
   runtime pins, policy identity, source lineage and notice. Only
   submission returns a native Project in `session.submitted`.
   Missing a goal and exhausting the budget are different outcomes.

The existing tool limits and branch rules apply. `retrieve` reads
training references only. `edit`, `optimize` and `tolerance` respect
the variable selectors. Kit's beam objective can be feasible while
the physical aperture or spacer fails. Use the full `meets` flag for
each design and each tolerance sample. A coupled lesson inherits the
same spacer throughout a radius-only study.

Replay requires the caller's original selection and limits. It rebuilds
the lesson and design tree, reissues each request and checks the entire
record, including paired IDs, ancestry, refusals, charges and submission.
Only the [Engine reading tolerance](curriculum.md#conjugates-and-sampling)
applies to RMS. Bind a specific record with a trusted `expected_sha256`
of its canonical JSON. These IDs check consistency and decision order.
The harness assumes cooperating in-process clients. Keep session metadata,
private authoring records and future replies away from the policy.
