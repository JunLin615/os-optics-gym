"""Verify the bootstrap contracts without downloading dependencies."""
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


for name in ("README.md", "CONSTITUTION.md", "ROADMAP.md", "AGENTS.md", "CONTRIBUTING.md"):
    document = (ROOT / name).read_text(encoding="utf-8")
    for target in re.findall(r"\]\(([^)# ]+)(?:#[^)]*)?\)", document):
        if not target.startswith("https://"):
            require((ROOT / target).is_file(), f"{name} has a broken link to {target}")

require((ROOT / "LICENSE").read_text().startswith("MIT License\n"), "Expected MIT")

lock = load("integration.lock.json")
require(lock["schema"] == "os-optics-gym.integration.v1", "Integration schema")
require(lock["repository"] == "https://github.com/JunLin615/os-optics-arena", "Arena source")
revision = lock["planning_revision"]
require(re.fullmatch(r"[0-9a-f]{40}", revision), "Pin the planning reference")
plan = (ROOT / "ROADMAP.md").read_text(encoding="utf-8")
require(f"{lock['repository']}/blob/{revision}/ROADMAP.md" in plan, "Planning revision drift")
require(lock["prerequisite"] == "A3", "Arena handoff milestone")
require(lock["status"] == "pending", "Add release verification before activating Gym")
for key in ("release_revision", "bundle_sha256", "runtime_lock_sha256"):
    require(lock[key] is None, f"Pending integration must leave {key} unset")
require(lock["fixtures"] == [], "No released fixtures have been adopted")
print("Gym foundation OK. Waiting for the Arena A3 handoff.")
