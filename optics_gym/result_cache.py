"""Trusted local cache of complete, deterministic optical episodes."""

from contextlib import contextmanager
from dataclasses import asdict
from importlib.metadata import distribution
from pathlib import Path
import platform

from . import checkpoint
from .records import canonical, digest, require


def _wheel(name):
    """Identify the installed wheel payload using its recorded distribution hashes."""
    dist = distribution(name)
    payload = sorted((str(f), f.hash.mode, f.hash.value) for f in dist.files
                     if f.hash and not f.parts[0].endswith(".dist-info") and ".." not in f.parts)
    require(payload, "Missing wheel manifest")
    return {"version": dist.version, "payload_sha256": digest(payload)}


def _runtime():
    from .imaging.benches import LAYOUTS
    from .imaging.sources import SOURCES
    from .imaging.tasks import ACTIONS, PROFILES

    packages = {}
    for layer in ("native", "imaging", "agent"):
        pins = checkpoint.ROOT / f"tools/{layer}-requirements.txt"
        for line in pins.read_text(encoding="utf-8").splitlines():
            if line and not line.startswith(("#", "-r ")):
                name = line.split(" @ ")[0].split("==")[0]
                packages[name] = _wheel(name)
    return {"decimal": str(checkpoint.prescription_context()),
            "wheels": packages, "libc": platform.libc_ver(), "python": platform.python_implementation(),
            "profiles": PROFILES, "actions": ACTIONS, "sources": [asdict(s) for s in SOURCES],
            "layouts": {name: asdict(layout) for name, layout in LAYOUTS.items()}}


class Results:
    def __init__(self, root, inputs):
        self.root = root
        self.context = digest({"recipe": "gym.optical-cache.v1", "inputs": inputs, "runtime": _runtime()})

    def key(self, job):
        return digest({"context": self.context, "job": job.key})

    def get(self, job):
        key = self.key(job)
        path = self.root / (key + ".json")
        if not path.exists():
            return None
        return checkpoint.load(path, key)

    def put(self, job, result):
        key = self.key(job)
        checkpoint.store(self.root / (key + ".json"), key, result)


@contextmanager
def open_cache(directory, plan):
    if directory is None:
        yield None
        return
    Path(directory).mkdir(exist_ok=True, parents=True)
    with checkpoint.workspace(directory, create=False) as root:
        metadata = root / "cache.json"
        expected = {"schema": "gym.optical-cache.v1", "license": plan["license"]}
        if metadata.exists():
            require(canonical(checkpoint.read(metadata)) == canonical(expected), "Cache identity changed")
        else:
            require(not any(root.iterdir()), "Use a dedicated cache directory")
            checkpoint.save(metadata, expected)
        yield Results(root, plan["inputs"])
