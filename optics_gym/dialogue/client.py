"""Small synchronous client for a transport that accepts and returns JSON messages."""

from copy import deepcopy

from ..curriculum.tasks import satisfied
from ..imaging.engine import check_measurement, measure
from ..records import canonical, digest, integer, require
from . import Conversation, request


class Client:
    """An external process can supply the same view and exchange callbacks over JSON."""

    def __init__(self, view, exchange):
        self.view = view
        self._exchange = exchange

    def call(self, name, **args):
        message = request(self.view(), name, **args)
        reply = self._exchange(message)
        require(reply["role"] == "tool" and reply["call_id"] == message["call_id"]
                and reply["name"] == name, "Mismatched tool reply")
        return reply["content"]


def run(spec, split, controller, **options):
    """Give a controller the same two callbacks regardless of its implementation."""
    with Conversation(spec, split, **options) as session:
        controller(Client(session.view, session.step))
        return session.finish()


def prefix(conversation, turns):
    """Recover the detached policy view after a whole number of exchanges."""
    messages = conversation["messages"]
    require(integer(turns, minimum=0) and 2 * turns < len(messages), "Incomplete prefix")
    past = messages[:1 + 2 * turns]
    state = past[-1]["content"]["observation"] if turns else past[0]["content"]["state"]
    return deepcopy({"schema": conversation["schema"], "messages": past, "state": state,
                     "tools": conversation["tools"], "next_id": None if state["terminal"] else f"call_{turns + 1}"})


def check_decisions(record, controller):
    """Check a deterministic controller's choices separately from optical replay."""
    conversation = record["conversation"]
    messages = conversation["messages"]
    turns = 0

    def exchange(command):
        nonlocal turns
        index = 1 + 2 * turns
        require(index + 1 < len(messages) and canonical(command) == canonical(messages[index]),
                "Controller decision changed")
        turns += 1
        return deepcopy(messages[index + 1])

    controller(Client(lambda: prefix(conversation, turns), exchange))
    require(1 + 2 * turns == len(messages), "Extra decisions")


def retrace(record):
    """Independently measure the final Project of a fresh or replayed session."""
    session, conversation = record["session"], record["conversation"]
    project = session["submitted"]
    final = conversation["messages"][-1]
    require(session["terminal"] == "submission" and final["name"] == "submit", "No submission")
    reading = final["content"]["result"]
    require(reading["project_sha256"] == digest(project) == conversation["state"]["project_sha256"]
            and reading["kit_node"] == conversation["state"]["kit_node"], "Wrong submitted design")
    brief = conversation["messages"][0]["content"]["brief"]
    actual = measure(project)
    check_measurement(reading["evidence"], actual)
    require(satisfied(brief, project, actual) == reading["meets"], "Changed design decision")
    return actual
