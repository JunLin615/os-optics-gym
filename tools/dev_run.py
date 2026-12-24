"""Run a Gym module with development sources, past the checks for the recorded versions.

    .venv/dev/bin/python -m tools.dev_run optics_gym.imaging.session --save runs/dev-session.json

The recorded runs hash the modules that hold those checks, so the checks stay as
they are and only this process skips them. Every other check still applies.
"""

import json
import runpy
import sys

from optics_gym import records
from optics_gym.development import sources

VERSION_CHECKS = {"Use the pinned OS Engine", "Use the pinned Kit wheel", "Use the pinned Lens wheel"}


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Name a module to run")
    found = sources()
    if not found:
        raise SystemExit("This is a recorded environment. Run the module directly")
    print("Development run, not evidence. OS sources:", json.dumps(found), file=sys.stderr)
    strict = records.require

    def require(condition, message):
        if message not in VERSION_CHECKS:
            strict(condition, message)

    records.require = require  # Before any module that holds a version check is imported.
    sys.argv = sys.argv[1:]
    runpy.run_module(sys.argv[0], run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
