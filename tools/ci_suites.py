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
        folder = tests / suite
        files = []
        if suite in EVERYTHING and (not module or all(p.isidentifier() for p in module.split("/"))):
            for path in sorted(folder.rglob("test*.py")):
                parts = path.relative_to(folder).with_suffix("").parts
                if not all(p.isidentifier() for p in parts):
                    continue
                if not all((folder.joinpath(*parts[:i]) / "__init__.py").is_file()
                           for i in range(1, len(parts))):
                    continue
                if not module or module == "/".join(parts):
                    files.append(path)
        if not files:
            raise SystemExit(f"No tests for {name!r}")
        found.extend(files)
    if not found or len(set(found)) != len(found):
        raise SystemExit("Expected at least one suite and no repeats")
    return found


def run(path):
    start = monotonic()
    tests = ROOT / "tests"
    if path.is_relative_to(tests):
        suite, *parts = path.relative_to(tests).with_suffix("").parts
        folder, module = tests / suite, ".".join(parts)
    else:
        folder, module = path.parent, path.stem
    # Run exactly one module, even if a nested package has another with the same name.
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(folder), env.get("PYTHONPATH"))))
    result = subprocess.run(
        [sys.executable, "-m", "unittest", "-v", module],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    return result, monotonic() - start


def label(path):
    tests = ROOT / "tests"
    return (path.relative_to(tests) if path.is_relative_to(tests) else path).with_suffix("").as_posix()


def main(names):
    files = modules(names)
    failed = []
    print("Running", *map(label, files), flush=True)
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        started = {pool.submit(run, path): path for path in files}
        for job in as_completed(started):
            path, (result, seconds) = started[job], job.result()
            name = label(path)
            state = "failed" if result.returncode else "passed"
            if result.returncode:
                failed.append(name)
            print(f"::group::{name} {state} in {seconds:.0f} s\n{result.stdout}\n::endgroup::", flush=True)
            publish("GITHUB_STEP_SUMMARY", f"- {name}: {state} in {seconds:.0f} s\n")
    print("Failed:" if failed else "All passed", *failed)
    return bool(failed)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
