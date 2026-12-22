from copy import deepcopy
import json
import unittest

from optics_gym.imaging.design import lens_model, optical_order
from optics_gym.imaging.engine import check_measurement, measure
from optics_gym.imaging.tasks import Spec, generate, meets, task_edit, verify
from optics_gym.records import canonical, digest


class TaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.specs = [Spec("ramsden", "redesign", 2), Spec("huygens", "refine", 0),
                     Spec("triplet", "repair", 1), Spec("four", "refine", 0)]
        cls.records = [generate(s) for s in cls.specs]

    def test_seeded_multi_field_cases_have_reachable_native_witnesses(self):
        for spec, record in zip(self.specs, self.records, strict=True):
            with self.subTest(spec=spec):
                self.assertEqual(record["status"], "verified")
                origin = record["origin"]
                self.assertEqual(origin["import"]["selected"]["family"], spec.parent.family)
                self.assertEqual(record["split"], spec.parent.split)
                self.assertEqual(record["brief"]["kind"], spec.kind)
                brief = record["brief"]
                start = brief["initial"]
                self.assertEqual(origin["transformations"][-1]["result_sha256"], digest(start))
                self.assertFalse(meets(brief, start, measure(start)))
                result = start
                for action in record["witness"]["actions"]:
                    result = task_edit(brief, result, action)
                self.assertEqual(result, record["witness"]["project"])
                self.assertEqual(start["observations"], result["observations"])
                evidence = measure(result)
                check_measurement(record["witness"]["evidence"], evidence)
                self.assertEqual({s["source"] for s in evidence["spots"]}, {"axis", "edge"})
                self.assertEqual({s["wavelength_nm"] for s in evidence["spots"]},
                                 {brief["field"]["wavelength_nm"]})
                self.assertTrue(meets(brief, result, evidence))
                with self.assertRaisesRegex(ValueError, "another Project"):
                    meets(brief, start, evidence)

    def test_structural_repair_requires_insertion(self):
        task = self.records[2]
        brief = task["brief"]
        self.assertEqual(brief["goals"]["lens_count"], 3)
        self.assertEqual(optical_order(brief["initial"]), ["stop", "L1", "L2"])
        self.assertEqual(task["witness"]["actions"][0]["op"], "insert")
        self.assertEqual(optical_order(task["witness"]["project"]), ["stop", "L1", "L2", "L3"])
        self.assertLess(max(s["rms_um"] for s in task["witness"]["evidence"]["spots"]), 12)
        with self.assertRaisesRegex(ValueError, "outside"):
            task_edit(brief, brief["initial"], {"op": "glass", "element": "L1", "value": "N-BK7"})

    def test_glass_order_and_planar_repair(self):
        redesign = self.records[0]
        self.assertEqual(lens_model(redesign["brief"]["initial"], "L1")["media"], ["FUSED-SILICA"])
        self.assertEqual([m["material_id"] for m in redesign["witness"]["project"]["model_materials"]],
                         ["FUSED-SILICA", "N-BK7"])
        spec = Spec("ramsden", "repair", 0)
        task = generate(spec)
        self.assertEqual([a["op"] for a in task["witness"]["actions"]], ["insert", "curvature"])
        self.assertNotIn("radius_mm", lens_model(task["witness"]["project"], "L2")["surfaces"][1])
        self.assertEqual(verify(json.loads(canonical(task)), spec), task["brief"])

    def test_private_lineage_and_broken_witness(self):
        spec = self.specs[0]
        task = self.records[0]
        brief = verify(task, spec)
        self.assertEqual(set(brief), {"schema", "kind", "initial", "field", "allowed_ops", "goals"})
        self.assertNotIn(spec.parent.record_id, canonical(brief))
        brief["initial"].clear()
        self.assertTrue(task["brief"]["initial"])
        for path, key, value in [(("witness", "project"), "observations", []),
                                 (("witness", "actions", 1), "value", 40),
                                 (("origin", "import", "selected"), "family", "unrelated"),
                                 ((), "split", "evaluation")]:
            broken = deepcopy(task)
            row = broken
            for field in path:
                row = row[field]
            row[key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                verify(broken, spec)

    def test_loss_of_one_field_or_fine_grid_coverage_fails(self):
        record = self.records[2]
        witness = record["witness"]
        for change in ("field", "rays"):
            evidence = deepcopy(witness["evidence"])
            if change == "field":
                evidence["spots"].pop()
            else:
                evidence["spots"][-1]["rays_arrived"][-1] = 4689
            self.assertFalse(meets(record["brief"], witness["project"], evidence))

    def test_nonconvergence_never_certifies_a_task(self):
        spec = Spec("ramsden", "refine", 0, "probe")
        task = generate(spec)
        self.assertEqual(task["status"], "unresolved")
        self.assertTrue(any(s["rms_um"] is None for s in task["witness"]["evidence"]["spots"]))
        with self.assertRaisesRegex(ValueError, "Unresolved"):
            verify(task, spec)

    def test_different_seeds_and_invalid_specs(self):
        first = self.records[1]
        alternate = generate(Spec("huygens", "refine", 1))
        self.assertNotEqual(first["brief"]["initial"], alternate["brief"]["initial"])
        self.assertNotEqual(first["brief"]["goals"], alternate["brief"]["goals"])
        self.assertEqual(first["split"], alternate["split"])
        for args in [("other", "refine", 0), ("huygens", "call", 1), ("four", "refine", -1),
                     ("ramsden", "repair", True), ("triplet", "redesign", 0, "free")]:
            with self.assertRaises(ValueError):
                Spec(*args)
