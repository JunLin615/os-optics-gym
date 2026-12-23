"""Run whole suites, or single modules as suite/module, side by side on one machine.

Every test module gets its own process, as many at a time as there are CPUs.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

try:
    from tools.ci_plan import EVERYTHING, ROOT, publish
except ModuleNotFoundError:  # Run as a script.
    from ci_plan import EVERYTHING, ROOT, publish


def modules(names, tests=ROOT / "tests"):
    """Refuse an empty, unknown or repeated selection instead of passing without tests."""
    found = []
    for name in names:
        suite, _, module = name.partition("/")
        files = sorted((tests / suite).glob(f"{module or 'test_*'}.py")) if suite in EVERYTHING else ()
        if not files:
            raise SystemExit(f"No tests for {name!r}")
        found.extend(files)
    if not found or len(set(found)) != len(found):
        raise SystemExit("Expected at least one suite and no repeats")
    return found


def run(path):
    start = monotonic()
    result = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", str(path.parent), "-p", path.name, "-v"],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    return result, monotonic() - start


def main(names):
    files = modules(names)
    failed = []
    print("Running", *(f"{f.parent.name}/{f.stem}" for f in files), flush=True)
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        started = {pool.submit(run, path): path for path in files}
        for job in as_completed(started):
            path, (result, seconds) = started[job], job.result()
            name = f"{path.parent.name}/{path.stem}"
            state = "failed" if result.returncode else "passed"
            if result.returncode:
                failed.append(name)
            print(f"::group::{name} {state} in {seconds:.0f} s\n{result.stdout}\n::endgroup::", flush=True)
            publish("GITHUB_STEP_SUMMARY", f"- {name}: {state} in {seconds:.0f} s\n")
    print("Failed:" if failed else "All passed", *failed)
    return bool(failed)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
