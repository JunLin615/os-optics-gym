"""Local call timings for complete CPU runs on Python 3.12. Never modify the workload."""

from collections import Counter
from contextlib import contextmanager
from inspect import unwrap
from sys import monitoring
from time import perf_counter_ns, process_time_ns

from os_optics.local import paraxial_analysis
from os_optics_kit import optimize

from ..groups import train
from ..imaging.engine import measure
from ..language.decode import Decoder
from ..records import require
from . import _verify


# Only the coordinator times the verification barrier and SGD. With one
# worker the per-slot timer nests inside that barrier on the same thread.
PHASES = {"generate": unwrap(Decoder.sample), "aperture": measure, "paraxial": paraxial_analysis,
          "kit": optimize.run, "verify": _verify, "learn": train.learn}


@contextmanager
def observe(coordinator=False):
    """Observe only these nonrecursive call sites in this dedicated process."""
    names = {method.__code__: name for name, method in PHASES.items()
             if (name in ("verify", "learn")) == coordinator}
    durations, calls, starts = Counter(), Counter(), {}

    def enter(code, *_):
        starts[code] = perf_counter_ns()

    def leave(code, *_):
        # Python 3.12 exposes unwinds only as a global event. A tool
        # failure may be caught by the agent and still incur full cost.
        if code in starts:
            durations[names[code]] += perf_counter_ns() - starts.pop(code)
            calls[names[code]] += 1

    tool = next((i for i in range(5, -1, -1) if monitoring.get_tool(i) is None), None)
    require(tool is not None, "No monitoring slot available")
    monitoring.use_tool_id(tool, "gym timing")
    start, end = monitoring.events.PY_START, monitoring.events.PY_RETURN
    unwind = monitoring.events.PY_UNWIND
    try:
        monitoring.register_callback(tool, start, enter)
        monitoring.register_callback(tool, end, leave)
        monitoring.register_callback(tool, unwind, leave)
        monitoring.set_events(tool, unwind)
        for code in names:
            monitoring.set_local_events(tool, code, start | end)
        yield durations, calls
        require(not starts, "Incomplete timed call")
    finally:
        monitoring.set_events(tool, 0)
        monitoring.register_callback(tool, unwind, None)
        for code in names:
            monitoring.set_local_events(tool, code, 0)
        monitoring.register_callback(tool, start, None)
        monitoring.register_callback(tool, end, None)
        monitoring.free_tool_id(tool)


def timed(function, *args, coordinator=False):
    with observe(coordinator) as (durations, calls):
        start = perf_counter_ns()
        cpu = process_time_ns()
        result = function(*args)
        cpu = process_time_ns() - cpu
        elapsed = perf_counter_ns() - start
    return result, {"service_s": elapsed / 1e9, "cpu_s": cpu / 1e9,
                    "phases_s": {k: v / 1e9 for k, v in durations.items()}, "calls": dict(calls)}
