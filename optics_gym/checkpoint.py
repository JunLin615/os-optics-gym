"""Local, single-writer checkpoints for private optical workloads on Linux."""

from contextlib import contextmanager
from decimal import Context, DivisionByZero, InvalidOperation, Overflow, ROUND_HALF_EVEN
import fcntl
from hashlib import file_digest
from importlib.metadata import distribution, version
import json
import os
from pathlib import Path
import platform
from tempfile import NamedTemporaryFile

from .development import sources
from .records import canonical, digest, require, unique_fields

ROOT = Path(__file__).resolve().parents[1]


def prescription_context():
    """Reproduce standard decimal arithmetic regardless of the client or process."""
    return Context(prec=28, rounding=ROUND_HALF_EVEN, Emin=-999999, Emax=999999,
                   capitals=1, clamp=0, traps=[InvalidOperation, DivisionByZero, Overflow])


def _hash(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def inputs():
    """Bind the generator, measurements, native fixtures and development runtime to a run.

    Development sources of the OS packages are named, because main keeps the
    version of the last release. A recorded environment adds nothing here.
    """
    from .imaging.sources import INDEX_SHA256

    index = distribution("os-optics-lens").locate_file("os_optics_lens/_data/index.sqlite")
    require(_hash(index) == INDEX_SHA256, "Lens index changed")
    # Scheduling and unrelated clients may change without changing the
    # physical workload. Bind the two optical recipes and their shared records.
    paths = list((ROOT / "optics_gym/imaging").glob("*.py"))
    paths.extend((ROOT / "optics_gym/records.py", ROOT / "LICENSE"))
    paths.extend((ROOT / "fixtures/singlet").glob("*.json"))
    paths.extend(ROOT / f"tools/{name}-requirements.txt" for name in ("native", "imaging", "agent"))
    development = {"development": found} if (found := sources()) else {}
    return {"python": platform.python_version(), "machine": platform.machine(),
            "packages": {p: version(p) for p in ("os-optics", "os-optics-kit", "os-optics-lens",
                                                 "numpy", "scipy")},
            "lens_index_sha256": INDEX_SHA256,
            "files": {p.relative_to(ROOT).as_posix(): _hash(p) for p in paths}, **development}


@contextmanager
def workspace(path, *, create):
    directory = Path(path)
    if create:
        directory.mkdir(parents=True)
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield directory
    finally:
        os.close(fd)


def save(path, data):
    """Publish a full JSON document atomically. Ignore orphan partials on restart."""
    with NamedTemporaryFile("w", dir=path.parent, suffix=".partial", encoding="utf-8") as f:
        f.write(canonical(data) + "\n")
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name, path)  # Never replace a completed episode.


def read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique_fields)


def store(path, key, result):
    entry = {"key": key, "result": result}
    save(path, entry | {"sha256": digest(entry)})


def load(path, key):
    entry = read(path)
    require(type(entry) is dict and entry.keys() == {"key", "result", "sha256"}
            and entry["key"] == key and type(entry["result"]) is dict
            and entry["sha256"] == digest({"key": key, "result": entry["result"]}),
            "Corrupt or misplaced episode")
    return entry["result"]
