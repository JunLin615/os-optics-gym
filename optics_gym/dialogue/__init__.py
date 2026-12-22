"""Model-neutral, one-call-at-a-time conversations and offline optical replay."""

from copy import deepcopy
import json

from ..imaging.agent import CALL
from ..imaging.transcript import compare
from ..records import canonical, digest, require, unique_fields
from .session import LessonAgent
from .tools import tools


def request(view, name, **arguments):
    """Attach the host's call ID and parent cursor to a proposed function call."""
    return {"role": "assistant", "call_id": view["next_id"], "cursor": view["state"]["cursor"],
            "name": name, "arguments": arguments}


class Conversation:
    """Only the detached view and tool replies cross the policy boundary."""

    def __init__(self, spec, split, *, first_order=False, **options):
        self._agent = LessonAgent(spec, split, first_order=first_order, **options)
        brief = self._agent.brief
        self._tools = tools(brief, first_order=first_order)
        self._messages = [{"role": "user", "content": {
            "task": "Meet all goals at both fields on the fixed detector and submit a native design. "
                    "The axial field is 0 degrees. RMS is geometric radius in micrometres. "
                    "Use signed radii in mm, curvature in 1/mm and wavelength in nm. "
                    "Each call costs one call slot. Reserve a call and one work unit for submission.",
            "brief": brief, "state": self._agent.observe(),
        }}]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._agent.close()

    def _next_id(self):
        return f"call_{len(self._messages) // 2 + 1}"

    def view(self):
        state = self._agent.observe()
        return {"schema": "gym.conversation.v1", "messages": deepcopy(self._messages),
                "tools": deepcopy(self._tools), "state": state,
                "next_id": None if state["terminal"] else self._next_id()}

    def step(self, message):
        """Reject stale transport messages. Record each dispatched decision, including refusals."""
        try:
            message = json.loads(canonical(message), object_pairs_hook=unique_fields)
        except (ValueError, TypeError, RecursionError) as exc:
            raise ValueError("Invalid call JSON") from exc
        require(type(message) is dict and set(message) == {"role", "call_id", "cursor", "name", "arguments"}
                and message["role"] == "assistant" and message["call_id"] == self._next_id(),
                "Unexpected tool call")
        response = self._agent.dispatch({"schema": CALL, "cursor": message["cursor"],
                                         "tool": message["name"], "args": message["arguments"]})
        require(response["cost"]["calls"] == 1, response["error"])
        reply = {"role": "tool", "call_id": message["call_id"], "name": message["name"],
                 "content": response}
        self._messages.extend((message, reply))
        return deepcopy(reply)

    def finish(self):
        """Keep the private selection and submission with one copy of each complete exchange."""
        session = self._agent.finish()
        del session["steps"]  # The user and tool messages already include every observation.
        return {"schema": "gym.dialogue-record.v1", "session": session, "conversation": self.view()}


def replay(saved, spec, split, *, expected_sha256=None, **options):
    """Reissue calls against the trusted selection and check the full record without a policy."""
    require(type(saved) is dict and type(saved.get("conversation")) is dict, "Invalid conversation")
    require(expected_sha256 is None or digest(saved) == expected_sha256, "Unexpected dialogue")
    messages = saved["conversation"].get("messages")
    require(type(messages) is list and len(messages) % 2 == 1, "Incomplete exchange")
    checked = list(messages)
    with Conversation(spec, split, **options) as session:
        for i in range(1, len(messages), 2):
            reply = session.step(messages[i])
            # Only a tool can issue imaging evidence. A refused argument may
            # itself contain a schema label and must remain ordinary input.
            compare(messages[i + 1], reply)
            checked[i + 1] = reply
        fresh = session.finish()
    record = saved | {"conversation": saved["conversation"] | {"messages": checked}}
    require(canonical(record) == canonical(fresh), "Conversation or submission changed")
    return fresh
