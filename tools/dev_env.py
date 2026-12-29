"""Make a development environment from current OS sources and the recorded third-party versions.

    python -m tools.dev_env --stack native --venv .venv/dev
    python -m tools.dev_env --stack agent --venv .venv/dev --source os-optics=../os-optics
    python -m tools.dev_env --stack imaging --venv .venv/dev --source os-optics-lens=recorded
    python -m tools.dev_env --stack rl --sources sources.json --print

Engine and Kit default to current main. Lens defaults to the recorded wheel
because the imaging tasks require that index. Use --source or --sources to
select other inputs. The recorded requirements files are only read.
See docs/development.md.
"""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from optics_gym.development import RECORD, ROOT

STACKS = ("native", "imaging", "agent", "rl", "lm")
OWNER = "https://github.com/JunLin615"
INSTALLED = """
import json
from importlib.metadata import distributions
from optics_gym.development import sources
names = {d.metadata["Name"].lower().replace("_", "-") for d in distributions()}
print(json.dumps([sorted(n for n in names if n.startswith("os-optics")), sources()]))
"""


def is_commit(value):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{40}", value) is not None


def requirements(path):
    """Split a recorded requirements file and its -r chain into OS packages and third parties."""
    first, third = {}, []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("-r "):
            inner, others = requirements(Path(path).with_name(line[3:].strip()))
            first, third = first | inner, third + others
        elif line and not line.startswith("#"):
            name = re.match(r"[A-Za-z0-9._-]+", line)[0]
            if name.startswith("os-optics"):
                first[name] = line
            else:
                third.append(line)
    return first, third


def git(path, *args, env=None):
    base = {k: v for k, v in os.environ.items() if k not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE")}
    run = subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True, env=base | (env or {}))
    if run.returncode:
        raise SystemExit(f"git {args[0]} failed in {path}: {run.stderr.strip()}")
    return run.stdout.strip()


def resolve(name):
    """Name the current main commit of a sibling repository."""
    commit = git(ROOT, "ls-remote", f"{OWNER}/{name}", "refs/heads/main").partition("\t")[0]
    if not is_commit(commit):
        raise SystemExit(f"Cannot resolve main of {OWNER}/{name}")
    return {"commit": commit}


def checkout(path, export=None):
    """Describe a local checkout by its commit and local edits. Ignored files do not count.

    A temporary index and object folder leave the checkout itself untouched.
    export receives exactly the files that tree identifies.
    """
    path = git(Path(path).expanduser(), "rev-parse", "--show-toplevel")
    entry = {"commit": git(path, "rev-parse", "HEAD"), "from": "checkout", "path": path}
    with TemporaryDirectory(prefix="gym-index-") as temp:
        (Path(temp) / "objects").mkdir()
        objects = git(path, "rev-parse", "--path-format=absolute", "--git-path", "objects")
        env = {"GIT_INDEX_FILE": f"{temp}/index", "GIT_OBJECT_DIRECTORY": f"{temp}/objects",
               "GIT_ALTERNATE_OBJECT_DIRECTORIES": objects}
        git(path, "read-tree", "HEAD", env=env)
        git(path, "add", "--all", env=env)
        tree = git(path, "write-tree", env=env)
        edits = git(path, "diff", "--name-only", "--no-renames", "-z", "HEAD", tree, env=env)
        if edits:
            entry |= {"tree": tree, "local_edits": edits.strip("\0").split("\0")}
        if export:
            git(path, "checkout-index", "--all", f"--prefix={export}/", env=env)
    return entry


def read_sources(file, names):
    """Read the commit, checkout or built wheel that a file selects for each package."""
    try:
        data = json.loads(Path(file).read_text(encoding="utf-8"))
        commits, builds = data.get("commits") or {}, data.get("builds") or {}
        selected = {}
        for name in names:
            entry, build = commits.get(name) or {}, builds.get(name) or {}
            entry = {"commit": entry} if type(entry) is str else dict(entry)
            if build.get("path"):
                if entry and entry.get("commit") != build["commit"]:
                    raise SystemExit(f"{file}: the {name} wheel was built from {build['commit']}, "
                                     f"but the selected commit is {entry.get('commit')}")
                keys = ("commit", "version", "wheel", "sha256", "path", "requirement")
                build = {k: build[k] for k in keys if k in build}
                build["path"] = str(Path(file).parent.resolve() / build["path"])
                edits = {k: entry[k] for k in ("path", "tree", "local_edits") if entry.get("local_edits")}
                entry = {"commit": build["commit"], "build": build} | edits
            if not entry:
                raise SystemExit(f"{file} names no source for {name}")
            if not is_commit(entry.get("commit")):
                raise SystemExit(f"{file} gives no full commit for {name}")
            selected[name] = entry
        return selected
    except (OSError, ValueError, TypeError, AttributeError, KeyError) as error:
        raise SystemExit(f"Cannot read the sources file {file}: {type(error).__name__}: {error}") from None


def verify(name, entry, export=None):
    """Refuse a local input that is not what the selection says."""
    if "build" in entry:
        build = entry["build"]
        try:
            found = sha256(Path(build["path"]).read_bytes()).hexdigest()
        except OSError as error:
            raise SystemExit(f"Cannot read the {name} wheel {build['path']}: {error.strerror}") from None
        if found != build.get("sha256"):
            raise SystemExit(f"The {name} wheel {build['path']} has SHA-256 {found}, "
                             f"not the recorded {build.get('sha256')}")
    elif entry.get("local_edits"):
        if not entry.get("path"):
            raise SystemExit(f"{name} has local edits but no checkout path to read them from")
        now = checkout(entry["path"], export)
        if (now["commit"], now.get("tree")) != (entry["commit"], entry.get("tree")):
            raise SystemExit(f"The {name} checkout {entry['path']} changed since it was selected")
    elif entry.get("path"):
        git(entry["path"], "cat-file", "-e", entry["commit"] + "^{commit}")


def build_edited(name, entry, python, work):
    """Turn the files of an edited checkout into a wheel, so the environment holds one exact digest."""
    files, wheels = work / name / "files", work / name / "wheel"
    verify(name, entry, files)
    subprocess.run([python, "-m", "pip", "wheel", "--no-deps", "-w", str(wheels), str(files)], check=True)
    wheel, = wheels.glob("*.whl")
    entry["build"] = {"commit": entry["commit"], "wheel": wheel.name, "path": str(wheel),
                      "sha256": sha256(wheel.read_bytes()).hexdigest()}


def line(name, entry):
    """Write one OS package as a pip requirement."""
    if "recorded" in entry:
        return entry["recorded"]
    if "build" in entry:
        return f"{name} @ {Path(entry['build']['path']).as_uri()}#sha256={entry['build']['sha256']}"
    if entry.get("local_edits"):
        raise SystemExit(f"{name} has local edits, which need a build. Use --venv, or commit them")
    repo = Path(entry["path"]).as_uri() if entry.get("path") else entry.get("repo") or f"{OWNER}/{name}"
    return f"{name} @ git+{repo}@{entry['commit']}"


def describe(stack, selected):
    """Record the selection in the form --sources reads. Recorded wheels are listed apart."""
    commits = {n: {k: v for k, v in e.items() if k != "build"} for n, e in selected.items() if "recorded" not in e}
    builds = {n: e["build"] for n, e in selected.items() if "build" in e}
    kept = [n for n, e in selected.items() if "recorded" in e]
    return {"stack": stack, "commits": commits, "builds": builds, "recorded": kept}


def new_environment(path):
    """Create an environment, replacing only one that this tool made."""
    if path.exists() and any(path.iterdir()) and not (path / RECORD).is_file():
        raise SystemExit(f"{path} exists and is not a development environment of this tool. Choose another --venv")
    if path.resolve() == Path(sys.prefix).resolve():
        raise SystemExit(f"{path} is the running environment. Start this tool from another Python")
    subprocess.run([sys.executable, "-m", "venv", "--clear", str(path)], check=True)
    (path / RECORD).write_text("{}\n", encoding="utf-8")
    executable = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    return str(path.absolute() / executable)


def install(path, stack, selected, third):
    python = new_environment(path)
    with TemporaryDirectory(prefix="gym-dev-") as temp:
        edited = [n for n, e in selected.items() if e.get("local_edits") and "build" not in e]
        for name in edited:
            build_edited(name, selected[name], python, Path(temp))
        wanted = Path(temp) / "requirements.txt"
        wanted.write_text("\n".join([line(n, e) for n, e in selected.items()] + third) + "\n", encoding="utf-8")
        # Dependencies are resolved, so a source that needs another version of anything fails here.
        if subprocess.run([python, "-m", "pip", "install", "-r", str(wanted)]).returncode:
            raise SystemExit("The selected sources do not install with each other and the recorded third-party "
                             "versions. If one OS package excludes another, select wheels built to agree under "
                             "`builds` in a --sources file")
    for name in edited:
        del selected[name]["build"]["path"]  # That wheel was temporary.
    record = describe(stack, selected)
    (path / RECORD).write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    probe = subprocess.run([python, "-c", INSTALLED], cwd=ROOT, check=True, capture_output=True, text=True)
    names, found = json.loads(probe.stdout)
    wrong = [f"{name} is needed but was not selected" for name in names if name not in selected]
    for name, entry in selected.items():
        key, value = ("sha256", entry["build"]["sha256"]) if "build" in entry else ("commit", entry.get("commit"))
        if found.get(name, {}).get(key) != value:
            wrong.append(f"{name} was not installed from the selected {key} {value}: {found.get(name)}")
    if wrong:
        (path / RECORD).write_text("{}\n", encoding="utf-8")
        raise SystemExit("\n".join(wrong))
    print(json.dumps(found, indent=1))
    print(f"Development environment ready: {python}")
    return python


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stack", choices=STACKS, required=True)
    parser.add_argument("--source", action="append", default=[], metavar="NAME=PATH|COMMIT|recorded",
                        help="A local checkout with its edits, a full commit, or the recorded wheel")
    parser.add_argument("--sources", type=Path, metavar="FILE",
                        help="Take the other packages from this JSON file instead of the current main")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--venv", type=Path, metavar="DIR", help="Environment to create or replace")
    target.add_argument("--print", action="store_true", help="Print the requirements without installing")
    args = parser.parse_args(argv)
    first, third = requirements(ROOT / f"tools/{args.stack}-requirements.txt")
    chosen = {}
    for item in args.source:
        name, _, value = item.partition("=")
        if name not in first or not value or name in chosen:
            parser.error(f"Expected NAME=PATH, NAME=COMMIT or NAME=recorded once for {', '.join(first)}: {item}")
        chosen[name] = ({"recorded": first[name]} if value == "recorded"
                        else {"commit": value} if is_commit(value) else checkout(value))
    if not args.sources and "os-optics-lens" in first:
        chosen.setdefault("os-optics-lens", {"recorded": first["os-optics-lens"]})
    rest = [name for name in first if name not in chosen]
    chosen |= read_sources(args.sources, rest) if args.sources else {name: resolve(name) for name in rest}
    selected = {name: chosen[name] for name in first}
    for name, entry in selected.items():
        verify(name, entry)
    if args.print:
        lines = [line(name, entry) for name, entry in selected.items()]
        print(f"# Development sources for the {args.stack} stack. This is not a recorded environment.")
        print("\n".join(lines + third))
    else:
        install(args.venv, args.stack, selected, third)


if __name__ == "__main__":
    main()
