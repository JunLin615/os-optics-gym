"""Search and import a fixed MIT subset of the local OS Lens corpus."""

import argparse
from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
from pathlib import Path

from os_optics import __version__ as engine_version
from os_optics.local import EvaluationSession, load_project
import os_optics_lens as lens
from os_optics_lens import query
from os_optics_lens.store import open_index

from ..records import canonical, digest, require, unique_fields

ROOT = Path(__file__).resolve().parents[2]
INDEX_SHA256 = "9047c273bf2e4eae3b74d77c1f675560dd2246553bdd124d2483edb2ce5e8d5f"
GRANTS_SHA256 = "962be1ad8aaa57e0158f732e5aace1b6c90159a2fe2b09d5cfb3297bccff1345"
EFL = "first_order.effective_focal_length_mm"


@dataclass(frozen=True)
class Source:
    name: str
    record_id: str
    family: str
    reference: str
    split: str


HANDBOOK = "U.S. Department of Defense, Optical Design (MIL-HDBK-141, 1962)"
SOURCES = (
    Source("ramsden", "lens-1876620c3706", "fam-7168141fae2d", HANDBOOK, "train"),
    Source("huygens", "lens-23948afff1ba", "fam-4665fb17620d", HANDBOOK, "train"),
    Source("triplet", "lens-0bac46cb8be8", "fam-712dff3f4c0b", "DE2706498", "evaluation"),
    Source("four", "lens-48adfbafc0ae", "fam-c7b18298ab66", "JP1955009472", "evaluation"),
)


def check_partition(sources):
    """Check source and optical family assignment before any split is selected."""
    owners = {}
    require(len({s.name for s in sources}) == len(sources), "Duplicate source name")
    require(len({s.record_id for s in sources}) == len(sources), "Duplicate Lens record")
    for source in sources:
        require(source.split in ("train", "evaluation"), "Invalid split")
        for group in (source.reference, source.family):
            require(owners.setdefault(group, source.split) == source.split, "Cross-split source or family")


def _index():
    require(lens.__version__ == "0.3.0", "Use the pinned Lens wheel")
    path = Path(lens.__file__).parent / "_data" / "index.sqlite"
    with path.open("rb") as stream:
        require(file_digest(stream, "sha256").hexdigest() == INDEX_SHA256, "Lens index changed")
    return open_index(path)  # Never consult a machine-local OS_OPTICS_LENS_INDEX override.


def _request(split, focal_mm):
    check_partition(SOURCES)
    ids = [s.record_id for s in SOURCES if s.split == split]
    require(ids, "Select train or evaluation")
    filters = {"record_ids": ids}
    if focal_mm is not None:
        require(isinstance(focal_mm, (list, tuple)) and len(focal_mm) == 2
                and all(type(x) in (int, float) and 0 < x <= 1000 for x in focal_mm)
                and focal_mm[0] <= focal_mm[1], "Expected a positive ordered focal range up to 1000 mm")
        filters["ranges"] = [{"fact": EFL, "min": focal_mm[0], "max": focal_mm[1]}]
    return {"mode": "starting_point", "filters": filters, "fields": [EFL], "limit": len(ids)}


def _search(index, split, focal_mm):
    request = _request(split, focal_mm)
    response = query.run_request(index, request)
    require(response["ok"], "Lens search failed")
    licenses = index.licenses()
    notice = licenses["LICENSE"].encode("utf-8")
    require(notice == (ROOT / "LICENSE").read_bytes(), "Unexpected Lens license text")
    permissions = json.loads(licenses["licenses/attributions.json"], object_pairs_hook=unique_fields)
    grants = {s.record_id: permissions.get(s.record_id) for s in SOURCES}
    require(digest(grants) == GRANTS_SHA256, "Unexpected redistribution terms or attribution")
    allowed = {s.record_id: s for s in SOURCES if s.split == split}
    matches = []
    for hit in response["result"]["candidates"]:
        key = hit["record_id"]
        source = allowed.get(key)
        require(source is not None and hit["revision"] == 1 and hit["configuration_id"] is None
                and hit["family"] == source.family
                and hit["original_reference"]["reference"] == source.reference, "Unexpected Lens result")
        grant = grants[key]
        raw = index.get_record(key, 1)
        matches.append({
            "name": source.name, "record_id": key, "revision": 1, "title": hit["title"],
            "configuration_id": None, "family": hit["family"], "source": hit["original_reference"],
            "record_hash": raw["record_hash"], "project_sha256": raw["project_sha256"],
            "source_engine": raw["engine_version"], "source_efl": hit["facts"][EFL],
            "permissions": grant, "license_sha256": sha256(notice).hexdigest(),
        })
    return {"schema": "gym.lens-search.v1", "split": split, "request": request, "matches": matches,
            "lens_version": lens.__version__, "snapshot_id": index.snapshot_id,
            "index_sha256": INDEX_SHA256}


def search(split, *, focal_mm=None):
    """Select starting points by their published nominal effective focal length."""
    with _index() as index:
        return _search(index, split, focal_mm)


def import_lens(split, record_id, *, focal_mm=None):
    """Return the exact Project bytes and import provenance after a local solid check."""
    require(engine_version == "0.18.0", "Use the pinned OS Engine")
    with _index() as index:
        result = _search(index, split, focal_mm)
        result.pop("schema")
        matches = [r for r in result.pop("matches") if r["record_id"] == record_id]
        require(len(matches) == 1, "Record outside the selected Lens search")
        selected, = matches
        data = query.project_bytes(index, record_id, revision=selected["revision"])
    require(sha256(data).hexdigest() == selected["project_sha256"], "Lens Project changed")
    document = load_project(json.loads(data, object_pairs_hook=unique_fields))
    check = EvaluationSession().evaluate(document, outputs=["solid_check"])
    require(check.optical_solids.valid, "Source solids rejected")
    return data, {"schema": "gym.lens-import.v1", "search": result, "selected": selected,
                  "transformations": [], "os_project_hash": document.content_hash(),
                  "engine_build": check.identity["engine_build_id"], "engine_input_hash": check.engine_input_hash}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "evaluation"), required=True)
    parser.add_argument("--focal-mm", nargs=2, type=float, metavar=("MIN", "MAX"))
    parser.add_argument("--record")
    parser.add_argument("--output", type=Path, help="New directory for an import with notices")
    args = parser.parse_args()
    if (args.record is None) != (args.output is None):
        parser.error("Use --record and --output together")
    try:
        if args.output is None:
            result = search(args.split, focal_mm=args.focal_mm)
        else:
            data, result = import_lens(args.split, args.record, focal_mm=args.focal_mm)
            args.output.mkdir()
            (args.output / "LICENSE").write_bytes((ROOT / "LICENSE").read_bytes())
            (args.output / "provenance.json").write_text(canonical(result) + "\n", encoding="utf-8")
            (args.output / "project.json").write_bytes(data)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(canonical(result))


if __name__ == "__main__":
    main()
