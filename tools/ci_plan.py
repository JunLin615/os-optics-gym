"""Name the CI suites for a selection or a change, then judge their results.

The manual workflow passes its choice to `jobs` and its results to `gate`.
To list the suites that the commits on a branch affect, run
`EVENT=push BEFORE=origin/main python tools/ci_plan.py plan`.
Anything the table does not name, or a base that cannot be read, selects everything.
"""

import json
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import quote
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]

# One hosted job per requirements file. Longest suites first.
JOBS = {
    "optics": ("hybrid", "native", "curriculum"),               # tools/agent-requirements.txt
    "rl": ("rl",),                                              # tools/rl-requirements.txt
    "language": ("scaling", "groups", "language", "evaluation"),  # tools/lm-requirements.txt
}
EVERYTHING = frozenset(suite for suites in JOBS.values() for suite in suites)

# Every code change keeps a real native trace and a real RL episode.
SMOKE = {"native": "native/test_radius", "rl": "rl/test_environment"}

# Entries ending in / or _ are prefixes, the others are exact paths. Each names
# every suite that imports or hashes the path. tests/test_ci_plan.py compares
# the table with the actual imports.
# An empty entry needs only the smoke, since the plan job always runs tests/*.py.
# Records, checkpoints, imaging, lessons, fixtures, pins and CI are left out on
# purpose: a path without an entry runs everything.
DOCS = ("docs/", "README.md", "ROADMAP.md", "CONTRIBUTING.md", "AGENTS.md", "CONSTITUTION.md",
        ".github/pull_request_template.md")
CODE = {
    "optics_gym/evaluation/": {"evaluation"},
    "optics_gym/scaling/": {"scaling", "evaluation"},
    "optics_gym/groups/": {"groups", "scaling", "evaluation"},
    "optics_gym/language/": {"language", "groups", "scaling", "evaluation"},
    "optics_gym/hybrid/": {"hybrid", "language", "groups", "scaling", "evaluation"},
    "optics_gym/dialogue/": {"curriculum", "hybrid", "language", "groups", "scaling", "evaluation"},
    "optics_gym/rl/": {"rl"},
    "optics_gym/simulation.py": {"native", "scaling", "evaluation"},
    "optics_gym/result_cache.py": {"native", "scaling", "evaluation"},
    "optics_gym/benchmark.py": {"native", "scaling"},
    "optics_gym/batch.py": set(),
    "optics_gym/training.py": set(),
    "optics_gym/__main__.py": set(),
    "tools/check.py": set(),
    "tools/dev_env.py": set(),
    "tools/dev_run.py": set(),
    "tools/verify_native.py": {"native"},
    **{f"tests/{suite}/": {suite} for suite in EVERYTHING},
    "tests/test_": set(),
}


def matches(path, entry):
    return path.startswith(entry) if entry[-1] in "/_" else path == entry


def select(paths):
    """Return the scope and the full suites for a complete list of changed paths."""
    if not paths:
        return "everything", EVERYTHING, "the change lists no files"
    suites, code = set(), False
    for path in paths:
        if any(matches(path, entry) for entry in DOCS):
            continue
        entry = next((e for e in CODE if matches(path, e)), None)
        if entry is None:
            return "everything", EVERYTHING, f"{ascii(path)} is shared or not in the table"
        code = True
        suites |= CODE[entry]
    if not code:
        return "docs", set(), "only documentation changed"
    return "affected", suites, "every changed path has an entry"


def jobs(scope, suites):
    """Name what each job runs. An empty string skips the job."""
    names = {job: [s for s in order if s in suites] for job, order in JOBS.items()}
    if scope != "docs":
        names["rl"] += [test for suite, test in SMOKE.items() if suite not in suites]
    return {job: " ".join(tests) for job, tests in names.items()}


def git(*args):
    run = subprocess.run(["git", *args], cwd=ROOT, capture_output=True)
    return run.stdout if run.returncode == 0 else None


def commit(name):
    found = git("rev-parse", "--verify", "--quiet", f"{name}^{{commit}}")
    return found.decode().strip() if found else None


def changed(event, before, head):
    """List both sides of every change against the base, or explain why it is unknown."""
    if event == "pull_request":
        # GitHub checks out a test merge. Its first parent is the current base.
        base = commit("HEAD^1")
        if not base or not head or commit("HEAD^2") != head:
            return None, "the checkout is not a merge of this pull request"
    elif event == "push":
        if not before.strip("0"):
            return None, "the push has no previous commit"
        if not commit(before):
            git("fetch", "--quiet", "--no-tags", "--depth=1", "origin", before)
        base = commit(before)
        if not base:
            return None, "the previous commit is unavailable"
    else:
        return None, f"{event or 'an unknown event'} has no base to compare"
    names = git("diff", "--name-only", "--no-renames", "-z", base, "HEAD")
    if names is None:
        return None, "the comparison with the base failed"
    return [os.fsdecode(n) for n in names.split(b"\0") if n], base


def api(path):
    """Read one GitHub REST resource of this repository, or None on any failure."""
    url = os.environ.get("GITHUB_API_URL", "https://api.github.com")
    repository, token = os.environ.get("GITHUB_REPOSITORY"), os.environ.get("GH_TOKEN")
    if not repository or not token:
        return None
    request = Request(f"{url}/repos/{repository}/{path}", headers={
        "Accept": "application/vnd.github+json", "Authorization": f"Bearer {token}",
        "X-GitHub-Api-Version": "2022-11-28"})
    try:
        with urlopen(request, timeout=20) as response:
            return json.load(response)
    except (OSError, ValueError):
        return None


def passed_foundation(head, number, read):
    """Check the latest completed foundation result and the triggering PR."""
    path = f"commits/{quote(head)}/check-runs?check_name=foundation&filter=all&per_page=100"
    runs = []
    page = 1
    while True:
        data = read(f"{path}&page={page}")
        items = data.get("check_runs") if isinstance(data, dict) else None
        if not isinstance(items, list):
            return False
        runs.extend(run for run in items if isinstance(run, dict)
                    and (run.get("app") or {}).get("slug") == "github-actions"
                    and run.get("status") == "completed")
        if len(items) < 100:
            break
        page += 1
    latest = max(runs, key=lambda r: (r.get("completed_at") or "", r.get("id", 0)), default={})
    if latest.get("conclusion") != "success":
        return False
    link = re.search(r"/actions/runs/(\d+)/job/\d+$", str(latest.get("details_url")))
    workflow = read(f"actions/runs/{link[1]}") if link else None
    return (isinstance(workflow, dict) and workflow.get("event") == "pull_request"
            and workflow.get("head_sha") == head
            and any(p.get("number") == number and (p.get("base") or {}).get("ref") == "main"
                    for p in workflow.get("pull_requests") or [] if isinstance(p, dict)))


def tested(before, sha, read=api):
    """Name the merged pull request whose passing foundation check covered this tree.

    The pull request run tests a merge of its head into the base. When the head
    already contains the previous main commit, that merge is the head itself, so
    a landed tree equal to the head tree is the tree that passed. Anything else,
    or any doubt, returns None. This local report never triggers a workflow.
    """
    tree = git("rev-parse", "--verify", "--quiet", "HEAD^{tree}")
    if not tree or not sha or commit("HEAD") != sha:
        return None
    pulls = read(f"commits/{sha}/pulls")
    if not isinstance(pulls, list):
        return None
    for pull in pulls:
        if not isinstance(pull, dict) or not pull.get("merged_at") or pull.get("merge_commit_sha") != sha:
            continue
        head = str((pull.get("head") or {}).get("sha", ""))
        if len(head) != 40:
            return None
        tip, compare = read(f"commits/{quote(head)}"), read(f"compare/{before}...{quote(head)}")
        if not all(isinstance(data, dict) for data in (tip, compare)):
            return None
        if ((tip.get("commit") or {}).get("tree") or {}).get("sha") != tree.decode().strip():
            return None
        if compare.get("behind_by") != 0:
            return None
        if passed_foundation(head, pull.get("number"), read):
            return f"#{pull.get('number')}"
    return None


def plan(event, before="", head="", read=api):
    paths, base = changed(event, before, head)
    if paths is None:
        return "everything", jobs("everything", EVERYTHING), base
    scope, suites, reason = select(paths)
    if event == "push" and scope != "docs":
        pull = tested(base, head, read)
        if pull:
            # That pull request ran the selected suites on this same tree.
            scope, suites, reason = "landing", set(), f"foundation passed on this tree for pull_request {pull} into main"
        else:
            reason += "; no verified foundation pass for a pull_request into main on this tree"
    return scope, jobs(scope, suites), f"{reason} ({len(paths)} paths since {base[:12]})"


def problems(needs):
    """List every reason the run must fail. An empty list is a pass."""
    planned = needs.get("plan", {})
    if planned.get("result") != "success":
        return [f"plan: {planned.get('result', 'missing')}"]
    outputs = planned.get("outputs", {})
    scope = outputs.get("scope")
    if scope not in ("docs", "affected", "everything", "landing"):
        return ["plan: no scope"]
    if (scope == "docs") == bool(outputs.get("rl")):
        return [f"plan: {scope} disagrees with the selected jobs"]
    found = []
    for job in JOBS:
        expected = "success" if outputs.get(job) else "skipped"
        result = needs.get(job, {}).get("result", "missing")
        if result != expected:
            found.append(f"{job}: {result}, expected {expected}")
    return found


def publish(variable, text):
    if os.environ.get(variable):
        with open(os.environ[variable], "a", encoding="utf-8") as stream:
            stream.write(text)


def main(command):
    if command == "plan":
        scope, names, reason = plan(*(os.environ.get(k, "") for k in ("EVENT", "BEFORE", "HEAD_SHA")))
        publish("GITHUB_OUTPUT", "".join(f"{k}={v}\n" for k, v in {"scope": scope, **names}.items()))
        text = f"**{scope}**: {reason}\n\n" + "".join(
            f"- {job}: {tests or 'skipped'}\n" for job, tests in names.items())
        found = []
    elif command == "gate":
        found = problems(json.loads(os.environ["NEEDS"]))
        text = "".join(f"- {item}\n" for item in found) or "Every selected job passed.\n"
    else:
        raise SystemExit("Expected plan or gate")
    print(text)
    publish("GITHUB_STEP_SUMMARY", text)
    return bool(found)


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
