from copy import deepcopy
import json
import unittest

from optics_gym.imaging.baseline import bend, estimate, first_curve, peak
from optics_gym.imaging.study import case, check_case, replay, selection
from optics_gym.imaging.tasks import Spec, task_edit
from optics_gym.records import canonical, digest


class StudyTests(unittest.TestCase):
    def test_selection_precedes_generation(self):
        train = selection("train", 0)
        held = selection("evaluation", 0)
        self.assertEqual(len(train), 6)
        self.assertEqual(len(held), 6)
        for key in ("family", "reference", "record_id"):
            self.assertTrue({getattr(s.parent, key) for s in train}.isdisjoint(
                getattr(s.parent, key) for s in held))
        self.assertEqual([s.seed for s in train], [0, 1, 2] * 2)
        self.assertEqual(selection("evaluation", 2**63 - 3)[-1].seed, 2**63 - 1)
        for split, seed in (("all", 0), ("train", -1), ("evaluation", True), ("train", 2**63 - 2)):
            with self.assertRaises(ValueError):
                selection(split, seed)
        with self.assertRaisesRegex(ValueError, "size"):
            replay({"cases": []}, "train")
        with self.assertRaisesRegex(ValueError, "inputs"):
            replay({"split": "evaluation", "cases": [{}] * 6}, "train")

    def test_probe_curvatures_and_refine_without_a_witness(self):
        spec = Spec("ramsden", "refine", 0)
        saved = json.loads(canonical(case(spec)))
        brief = saved["task"]["brief"]
        self.assertEqual(check_case(saved, spec), digest(brief))
        run = saved["baseline"]
        self.assertTrue(run["success"])
        self.assertEqual(run["measurements"], 4)
        self.assertEqual(run["chosen"], 3)
        self.assertEqual([t["parent"] for t in run["trials"]], [None, 0, 0, 0])
        for t, scale in zip(run["trials"][1:3], (0.9, 1.1), strict=True):
            initial = brief["initial"]
            self.assertEqual(t["action"], bend(first_curve(initial), scale))
            self.assertEqual(digest(task_edit(brief, initial, t["action"])), t["evidence"]["project_sha256"])
        self.assertGreater(peak(run["trials"][0]["evidence"]), 300)
        self.assertLess(peak(run["trials"][3]["evidence"]), 6)
        self.assertNotEqual(run["trials"][3]["evidence"]["project_sha256"],
                            digest(saved["task"]["witness"]["project"]))

    def test_material_change_precedes_power_trials(self):
        run = case(Spec("four", "redesign", 2))["baseline"]
        self.assertEqual(run["trials"][1]["action"], {"op": "glass", "element": "L1", "value": "N-BK7"})
        self.assertEqual([t["parent"] for t in run["trials"]], [None, 0, 1, 1, 1])
        self.assertEqual(run["measurements"], 5)
        self.assertTrue(run["success"])

    def test_baseline_can_fail_a_verified_structural_task(self):
        spec = Spec("triplet", "repair", 1)
        saved = case(spec)
        self.assertEqual(saved["task"]["status"], "verified")
        self.assertEqual(saved["baseline"]["measurements"], 1)
        self.assertFalse(saved["baseline"]["success"])
        for field, value in (("success", True), ("chosen", 1), ("measurements", 0)):
            changed = deepcopy(saved)
            changed["baseline"][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Baseline"):
                check_case(changed, spec)
        changed = deepcopy(saved)
        changed["baseline"]["trials"][0]["evidence"]["spots"][0]["rms_um"] = 0
        with self.assertRaisesRegex(ValueError, "spot"):
            check_case(changed, spec)
        with self.assertRaises(ValueError):
            check_case(saved, Spec("ramsden", "repair", 1))

    def test_quadratic_boundaries(self):
        self.assertEqual(estimate(1, 2, 2), 1)
        self.assertAlmostEqual(estimate(11, 12, 10), 1.25)
        self.assertAlmostEqual(estimate(11, 10, 12), 0.75)
        self.assertIsNone(estimate(1, 1, 1))
        self.assertIsNone(estimate(2, 1, 1))
        self.assertIsNone(estimate(None, 1, 1))
