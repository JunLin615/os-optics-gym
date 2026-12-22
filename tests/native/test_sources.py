from dataclasses import replace
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from os_optics.local import load_project
from os_optics_lens.store import Index

from optics_gym.imaging import sources
from optics_gym.imaging.sources import SOURCES, check_partition, import_lens, search


class LensTests(unittest.TestCase):
    def test_real_focal_search_filters_the_selected_split(self):
        with patch.dict(os.environ, {"OS_OPTICS_LENS_INDEX": "/no/local/index"}):
            train = search("train", focal_mm=(25, 26))
        self.assertEqual(train["snapshot_id"], "d32b80cb713d6440")
        self.assertEqual([r["name"] for r in train["matches"]], ["ramsden", "huygens"])
        self.assertEqual(train["request"]["filters"]["record_ids"], [s.record_id for s in SOURCES[:2]])
        self.assertEqual(search("evaluation", focal_mm=(25, 26))["matches"], [])
        match, = search("evaluation", focal_mm=(49, 51))["matches"]
        self.assertEqual(match["name"], "triplet")
        self.assertEqual(match["source_efl"]["unit"], "mm")
        self.assertAlmostEqual(match["source_efl"]["value"], 50.01577473)
        self.assertEqual(match["source"]["reference"], "DE2706498")

    def test_import_all_revisions_through_native_engine(self):
        for source in SOURCES:
            with self.subTest(source=source.name):
                data, record = import_lens(source.split, source.record_id)
                meta = record["selected"]
                self.assertEqual(sha256(data).hexdigest(), meta["project_sha256"])
                self.assertEqual(load_project(json.loads(data)).content_hash(), record["os_project_hash"])
                self.assertEqual(meta["family"], source.family)
                self.assertEqual(meta["source"]["reference"], source.reference)
                self.assertEqual(meta["permissions"]["notice_paths"], ["LICENSE"])
                self.assertIn("MIT", meta["permissions"]["redistribution"])
                self.assertTrue(meta["permissions"]["attribution"])
                self.assertEqual(meta["revision"], 1)
                self.assertIsNone(meta["configuration_id"])
                self.assertEqual(meta["source_engine"], "0.14.0")
                self.assertTrue(record["engine_build"].startswith("0.18.0+"))
                self.assertEqual(record["transformations"], [])

    def test_refuse_wrong_split_range_record_and_family(self):
        for split, key, bounds in (("train", SOURCES[-1].record_id, None),
                                   ("evaluation", SOURCES[0].record_id, None),
                                   ("train", SOURCES[0].record_id, (45, 55)),
                                   ("train", "lens-unknown", None)):
            with self.assertRaises(ValueError):
                import_lens(split, key, focal_mm=bounds)
        for bounds in ((10, 1), (10, True), (1, float("nan")), [1], "mm"):
            with self.assertRaises(ValueError):
                search("train", focal_mm=bounds)
        with self.assertRaises(ValueError):
            search("both")
        for leak in (replace(SOURCES[0], split="evaluation"),
                     replace(SOURCES[0], family=SOURCES[2].family)):
            with self.assertRaisesRegex(ValueError, "Cross-split"):
                check_partition((leak, *SOURCES[1:]))

    def test_reject_changed_index_project_and_terms(self):
        with patch.object(sources, "INDEX_SHA256", "0" * 64), self.assertRaisesRegex(ValueError, "index"):
            search("train")
        with patch.object(sources.query, "project_bytes", return_value=b"{}"), self.assertRaisesRegex(
                ValueError, "Project changed"):
            import_lens("train", SOURCES[0].record_id)
        with sources._index() as index:
            licenses = index.licenses()
        path = "licenses/attributions.json"
        for field, changed in (("notice_paths", ["LICENSE", "extra.txt"]),
                               ("redistribution", "This record is not MIT."), ("attribution", "")):
            grants = json.loads(licenses[path])
            grants[SOURCES[0].record_id][field] = changed
            altered = licenses | {path: json.dumps(grants)}
            with self.subTest(field=field), patch.object(Index, "licenses", return_value=altered), \
                    self.assertRaisesRegex(ValueError, "terms"):
                search("train")

    def test_export_includes_exact_project_notice_and_lineage(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "import"
            args = ["sources", "--split", "train", "--record", SOURCES[0].record_id, "--output", str(target)]
            with patch("sys.argv", args), patch("sys.stdout", io.StringIO()), patch("sys.stderr", io.StringIO()):
                sources.main()
                with self.assertRaises(SystemExit) as error:
                    sources.main()
                self.assertEqual(error.exception.code, 2)
            project = (target / "project.json").read_bytes()
            self.assertEqual(sha256(project).hexdigest(),
                             "77d18bd652ad675a0494a8bcc89ef6e8643ff7eac537e8d557e0553bf981f83e")
            self.assertEqual((target / "LICENSE").read_bytes(), (sources.ROOT / "LICENSE").read_bytes())
            record = json.loads((target / "provenance.json").read_bytes())
            self.assertEqual((project, record), import_lens("train", SOURCES[0].record_id))
