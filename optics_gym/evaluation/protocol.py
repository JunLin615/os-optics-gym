"""Check the G13 comparison protocol and load its two fixed local CPU checkpoints."""

import argparse
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from ..checkpoint import ROOT, _hash, read
from ..curriculum.families import FAMILIES, check_partition
from ..curriculum.study import SEEDS
from ..curriculum.tasks import LEVELS, WAVES, Lesson
from ..groups import frozen, train
from ..hybrid import LIMITS
from ..hybrid.benchmark import POLICIES
from ..language.validation import REPLICAS, stream
from ..records import canonical, digest, require

SFT = "106989a3cfd9b63a7906a78991657f087b64f606c39f0fb907f4edf03a804573"
GRPO = "6e6a7dfbe8e7165886258a6ac468fa9831ab8791e17fde7daf9a3a3905fb1f4e"
EXPERIMENT = "a34003a0142118da98a9e5108e9538962676e391908901d83e63768d98e2013f"
TRAINING = "d149ef1584137d377fac51b925f9ffc1a8b5584b1c2d74f42bbe53e17d5f46a0"
PROTOCOL = "973bad8df386ab1d0b6775028052a5c847cf5a68ae87c9005817fb64ce6f88b6"

CONTROLS = {"scripted": "scripted", "numerical": "numerical", "hybrid": "polished"}
CONTRASTS = (("grpo", "sft"), ("grpo", "hybrid"), ("sft", "hybrid"))
SOURCES = tuple(f.name for f in FAMILIES if f.split == "final")
CANDIDATES = tuple(Lesson(source, level, seed)
                   for source in SOURCES for level in LEVELS for seed in SEEDS)


def _recipe():
    """Bind the inputs without constructing a final Project or contacting an upstream."""
    check_partition(FAMILIES)
    files = [ROOT / "optics_gym/curriculum/tasks.py", ROOT / "optics_gym/records.py",
             ROOT / "optics_gym/evaluation/statistics.py"]
    for module in ("dialogue", "hybrid", "imaging", "language"):
        files.extend((ROOT / "optics_gym" / module).glob("*.py"))
    files.extend((ROOT / "fixtures/singlet").glob("*.json"))
    files.extend(ROOT / f"tools/{name}-requirements.txt"
                 for name in ("native", "imaging", "agent", "rl", "lm"))
    roots = {f.name: digest(asdict(f)) for f in FAMILIES if f.split == "final"}
    identities = {name: POLICIES[key][0] for name, key in CONTROLS.items()}
    return {"schema": "gym.final-protocol.v1", "roots": roots,
            "policies": identities | {"sft": SFT, "grpo": GRPO},
            "experiment_sha256": EXPERIMENT, "training_sha256": TRAINING,
            "limits": dict(LIMITS), "contrasts": [list(pair) for pair in CONTRASTS],
            "admission": "first verified occurrence of each brief digest",
            "primary": "grpo minus sft, fraction meeting all goals",
            "candidates": [{"spec": asdict(s), "wavelength_nm": WAVES[s.seed % len(WAVES)],
                            "streams": [{"replica": r, "seed": stream(s, r)} for r in REPLICAS]}
                           for s in CANDIDATES],
            "implementations_sha256": digest({p.relative_to(ROOT).as_posix(): _hash(p)
                                              for p in files})}


def recipe():
    data = _recipe()
    require(digest(data) == PROTOCOL, "Frozen protocol changed")
    return data


def models(experiment, training):
    """Require the two audited identities before loading tensors or admitting a lesson."""
    recipe()
    experiment, training = Path(experiment), Path(training)
    report = read(training / "training.json")
    require(digest(read(experiment / "experiment.json")) == EXPERIMENT
            and digest(report) == TRAINING, "Expected the frozen training reports")
    start, key = train.starting_point(experiment)
    require(key == SFT == report["sft"] and report["groups"][-1]["policy"] == GRPO,
            "Wrong endpoints")
    end = training / f"policy-{len(report['groups']) - 1}"
    for directory, expected in ((start, SFT), (end, GRPO)):
        manifest = read(directory / "manifest.json")
        require(digest(manifest) == expected, "Wrong frozen checkpoint")
        require(all(version(k) == v for k, v in manifest["packages"].items()),
                "Reproduce the training stack")
    return {"sft": frozen(start, SFT), "grpo": frozen(end, GRPO)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("training", type=Path)
    args = parser.parse_args()
    checked = models(args.experiment, args.training)
    print("protocol", PROTOCOL)
    print("verified", canonical({name: model.identity for name, model in checked.items()}))


if __name__ == "__main__":
    main()
