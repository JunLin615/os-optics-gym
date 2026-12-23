"""Verified training histories. Neither source identity nor selection labels are prompt text."""

from dataclasses import asdict, dataclass

from ..curriculum.families import select
from ..curriculum.tasks import Lesson
from ..dialogue import export as scripted
from ..hybrid import demonstrations
from ..records import canonical, digest, require


@dataclass(frozen=True)
class Source:
    lesson: Lesson
    method: str

    def __post_init__(self):
        require(type(self.lesson) is Lesson and self.method in ("scripted", "polished"),
                "Unknown training source")
        select(self.lesson.source, "train")


SOURCES = (Source(Lesson("relay", "focus", 0), "scripted"),
           Source(Lesson("objective", "coupled", 1), "polished"),
           Source(Lesson("relay", "repair", 0), "polished"))


def collect(sources=SOURCES, *, documents=None):
    """Reconstruct every source from a trusted training selection before tokenization."""
    require(type(sources) is tuple and sources and all(type(s) is Source for s in sources)
            and len(set(sources)) == len(sources), "Select distinct training sources")
    if documents is not None:
        require(type(documents) is list and len(documents) == len(sources)
                and all(type(d) is dict and d.get("split") == "train" for d in documents),
                "Expected one training record per selection")
    turns, manifest = [], []
    for index, source in enumerate(sources):
        if source.method == "scripted":
            fresh = scripted.export(source.lesson)
        else:
            fresh = demonstrations.export(source.lesson, strategy=source.method)
        if documents is not None:
            require(canonical(documents[index]) == canonical(fresh), "Training source changed")
        labels = fresh["decisions"] + fresh.get("recovery", [])
        turns.extend(sorted(labels, key=lambda row: len(row["context"]["messages"])))
        manifest.append({"selection": asdict(source), "export_sha256": digest(fresh),
                         "record_sha256": fresh["record_sha256"], "policy": fresh["policy"],
                         "source": fresh["source"], "turns": len(labels)})
    return turns, manifest
