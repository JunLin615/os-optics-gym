"""Run a Gym module with development sources, past the checks for the recorded versions.

    .venv/dev/bin/python -m tools.dev_run optics_gym.imaging.session --save runs/dev-session.json

The recorded runs hash the modules that hold those checks, so the checks stay as
they are and only this process skips them. Every other check still applies.

Sessions name their environment by the digests of the recorded requirements,
which is untrue here. In this process those digests also cover the development
sources, so no saved session passes for a recorded one.
"""

import json
from pathlib import Path
import runpy
import sys

from optics_gym import records
from optics_gym.development import ROOT, sources

VERSION_CHECKS = {"Use the pinned OS Engine", "Use the pinned Kit wheel", "Use the pinned Lens wheel"}
PINS = {ROOT / f"tools/{layer}-requirements.txt" for layer in ("native", "imaging", "agent")}


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Name a module to run")
    found = sources()
    if not found:
        raise SystemExit("This is a recorded environment. Run the module directly")
    print("Development run, not evidence. OS sources:", json.dumps(found), file=sys.stderr)
    strict = records.require

    def require(condition, message):
        if message == "Lens index changed" and not condition:
            message += ". Rebuild the development environment with --source os-optics-lens=recorded"
        if message not in VERSION_CHECKS:
            strict(condition, message)

    recorded, note = Path.read_bytes, records.canonical({"development": found}).encode("ascii")

    def read_bytes(path):
        return recorded(path) + (note if path in PINS else b"")

    Path.read_bytes = read_bytes
    records.require = require  # Before any module that holds a version check is imported.
    sys.argv = sys.argv[1:]
    runpy.run_module(sys.argv[0], run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
