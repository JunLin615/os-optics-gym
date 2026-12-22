"""Replay charged tool calls against a caller-selected task, policy identity and limits."""

from ..records import canonical, digest, require
from .agent import Agent
from .engine import check_measurement


def compare(saved, fresh):
    """Allow only the documented aperture RMS tolerance inside a regenerated result."""
    if type(fresh) is dict:
        if fresh.get("schema") == "gym.imaging.v1":
            check_measurement(saved, fresh)
            return
        require(type(saved) is dict and saved.keys() == fresh.keys(), "Record fields changed")
        for key, value in fresh.items():
            compare(saved[key], value)
    elif type(fresh) is list:
        require(type(saved) is list and len(saved) == len(fresh), "Record length changed")
        for old, new in zip(saved, fresh, strict=True):
            compare(old, new)
    else:
        require(canonical(saved) == canonical(fresh), "Recorded value changed")


def replay(saved, spec, *, expected_sha256=None, **options):
    """Regenerate the session from recorded commands alone, without a policy."""
    require(type(saved) is dict and type(saved.get("steps")) is list, "Missing tool decisions")
    require(expected_sha256 is None or digest(saved) == expected_sha256, "Unexpected session")
    with Agent(spec, **options) as agent:
        for step in saved["steps"]:
            require(type(step) is dict and step.keys() == {"before", "command", "response"},
                    "Invalid tool decision")
            require(canonical(step["before"]) == canonical(agent.observe()), "Observation changed")
            actual = agent.dispatch(step["command"])
            require(actual["cost"]["calls"] == 1, "Unrecordable command")
            compare(step["response"], actual)
        fresh = agent.finish()
    # The decisions have already been checked above. Everything else is exact.
    require(canonical(saved | {"steps": fresh["steps"]}) == canonical(fresh),
            "Session inputs or submission changed")
    return fresh
