"""Tell development sources of the OS packages from the recorded wheels."""

from importlib.metadata import PackageNotFoundError, distribution
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
RECORD = "gym-dev-env.json"  # Left in an environment by tools/dev_env.py.
PIN = re.compile(r"(os-optics[a-z-]*) @ (\S+/[a-z_]+-([0-9.]+)-\S+\.whl)#sha256=([0-9a-f]{64})")


def recorded():
    """Read the exact wheels of the recorded environments. Each layer adds one OS package."""
    pins = {}
    for layer in ("native", "imaging", "agent"):
        text = (ROOT / f"tools/{layer}-requirements.txt").read_text(encoding="utf-8")
        for name, url, version, sha256 in PIN.findall(text):
            pins[name] = {"url": url, "version": version, "sha256": sha256}
    return pins


def sources():
    """Identify every installed OS package that is not its recorded wheel.

    An empty result means a recorded environment. main keeps the version of the
    last release, so the version alone cannot tell the two apart.
    """
    record = Path(sys.prefix) / RECORD
    known = json.loads(record.read_text(encoding="utf-8")) if record.is_file() else {}
    found = {}
    for name, pin in recorded().items():
        try:
            installed = distribution(name)
        except PackageNotFoundError:
            continue
        direct = json.loads(installed.read_text("direct_url.json") or "{}")
        url, _, fragment = direct.get("url", pin["url"]).partition("#")
        digest = (direct.get("archive_info", {}).get("hashes", {}).get("sha256")
                  or fragment.partition("sha256=")[2] or None)
        if installed.version == pin["version"] and (digest == pin["sha256"]
                                                    or digest is None and url == pin["url"]):
            continue
        entry = {"version": installed.version, "sha256": digest,
                 "commit": direct.get("vcs_info", {}).get("commit_id")}
        build = known.get("builds", {}).get(name, {})
        if digest and digest == build.get("sha256"):
            entry["commit"] = build["commit"]
            commit = known["commits"][name]
            if isinstance(commit, dict) and commit.get("local_edits"):
                entry |= {"tree": commit["tree"], "local_edits": commit["local_edits"]}
        found[name] = {key: value for key, value in entry.items() if value is not None}
    return found
