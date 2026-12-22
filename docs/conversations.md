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

## Search from the public brief

Use the same JSON interface as the four-call example. This client has
no access to the lesson generator during decision making. Save a new
private dialogue and reissue its commands offline.

```sh
mkdir -p runs
run_scripted_client() {
    uv run --offline --no-project --python 3.12 --with-requirements tools/agent-requirements.txt python -m optics_gym.dialogue "$@"
}
run_scripted_client --save runs/relay-dialogue.json
run_scripted_client --replay runs/relay-dialogue.json
run_scripted_client --source objective --level coupled
```

The [controller](../optics_gym/dialogue/scripted.py) keeps the original
on b0 and enters b1. A deliberate zero **radius** attempt costs one
work unit and changes nothing. A flat face would require zero
**curvature**. The recovery instead probes 90% and 110% of the
original signed curvature. The second setting is absolute, so the
two factors do not compound. Fit a quadratic to the three squared
worst-field radii with the same bounds as the G3 search.

If a fit is available, fork b2 from the probes, roll it back to the
root, and measure the fitted curvature there. Use the measured branch
comparisons and retained probes to prefer complete satisfaction, then
the smallest valid worst-field RMS. A selected earlier probe can be
restored on b1. Submit the selected Project for a fresh measurement.

| Relay choice | Branch | Worst RMS (µm) | Meets brief |
| --- | --- | --- | --- |
| Starting lens | b0 | 59.41536 | No |
| 90% front curvature | b1 | 113.92139 | No |
| 110% front curvature | b1 | 5.28534 | Yes |
| Fitted +0.0112511 mm⁻¹ | b2 | 3.04651 | Yes |

The relay uses 14 of 16 calls and all nine work units. The same script
on the coupled objective gives 1.74719 µm but keeps a 7 mm spacer,
outside the allowed 4.75–5.25 mm range. The script cannot insert a
missing element. Both failures remain available for analysis.

### Connect another client

Pass a controller to `dialogue.client.run` with your policy identifier
and limits. The controller gets a `Client` with `view()` and
`call(name, **arguments)`. A transport can construct the same client
from a public view callback and a function exchanging one request for
one reply. Every call ID and name must match. The callbacks are for
cooperating clients. Only the harness owns the private record.

The CLI replays recorded commands without invoking the policy, then
checks the declared deterministic client separately. It presents each
previous prefix to the client and compares the predicted next request
with the one saved. A physically valid trajectory can fail that second
check. A fresh independent trace checks the selected Project, Kit node,
field readings and full design decision. These replay and diagnostic
operations are outside the original policy budget.
