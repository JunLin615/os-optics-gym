from copy import deepcopy
import json
import unittest
from unittest.mock import patch

from optics_gym.curriculum.study import panel, replay, search, study, summary, worst
from optics_gym.curriculum.tasks import Lesson, generate, satisfied, spacer_mm
from optics_gym.imaging.baseline import baseline
from optics_gym.imaging.engine import check_measurement, measure
from optics_gym.records import canonical


class CurriculumStudyTests(unittest.TestCase):
    def test_training_advances_then_repeats_without_any_evaluation_family(self):
        with (patch("optics_gym.curriculum.study.generate", wraps=generate) as author,
              patch("optics_gym.curriculum.study.baseline", wraps=baseline) as client):
            report = study("train", train_from="focus")
        self.assertEqual(len(author.call_args_list), 16)
        self.assertEqual({(c.args[0].source, c.args[1]) for c in author.call_args_list},
                         {("relay", "train"), ("objective", "train")})
        self.assertEqual(client.call_count, 15)
        for call in client.call_args_list:
            brief, = call.args
            self.assertEqual(brief["schema"], "gym.lesson-brief.v1")
            for private in ("origin", "split", "witness", "spec", "seed", "changes"):
                self.assertNotIn(private, brief)
        focus, coupled = report["sections"]
        self.assertEqual(focus["progression"], {"decision": "advance", "next": "coupled"})
        self.assertEqual(coupled["progression"], {"decision": "repeat", "next": "coupled"})
        for section, count, missed, top in ((focus, 8, 0, 3.04651083), (coupled, 7, 7, 3.02612924)):
            totals = summary(section)
            self.assertEqual(totals["met"], count - missed)
            self.assertEqual(totals["admitted"], count)
            self.assertEqual(totals["unresolved"], 8 - count)
            self.assertEqual(totals["attempts"], 3 * count)
            self.assertEqual(totals["measurements"], 4 * count)
            self.assertEqual(totals["work"], 7 * count)
            self.assertAlmostEqual(totals["max_worst_um"], top, delta=1e-5)
        case = coupled["cases"][0]
        result = case["result"]
        self.assertTrue(result["legacy_search"]["success"])
        self.assertFalse(result["met"])
        self.assertEqual(spacer_mm(result["project"]), 10)
        actual = measure(result["project"])
        check_measurement(result["legacy_search"]["trials"][-1]["evidence"], actual)
        self.assertFalse(satisfied(case["lesson"]["brief"], result["project"], actual))
        self.assertIsNone(coupled["cases"][3]["result"])

    def test_validation_has_no_progression_and_cannot_select_training_cases(self):
        self.assertEqual({s.source for s in panel("validation", "focus")}, {"telephoto"})
        with self.assertRaises(ValueError):
            study("validation", train_from="focus")
        with self.assertRaises(ValueError):
            study("final")
        # A shorter seed panel exercises the same physical validation and replay paths.
        with patch("optics_gym.curriculum.study.SEEDS", (0,)):
            report = study("validation")
            self.assertTrue(all(s["progression"] is None for s in report["sections"]))
            with self.assertRaisesRegex(ValueError, "selection"):
                replay(report, "train")
            substitute = deepcopy(report)
            substitute["split"] = "train"
            with self.assertRaises(ValueError):
                replay(substitute, "train")

    def test_missing_structure_cannot_be_solved_by_legacy_search(self):
        with patch("optics_gym.curriculum.study.SEEDS", (0,)):
            report = study("train", train_from="repair")
            fresh = replay(json.loads(canonical(report)), "train", train_from="repair")
            repairs, = fresh["sections"]
            totals = summary(repairs)
            self.assertEqual(totals["met"], 0)
            self.assertEqual((totals["attempts"], totals["measurements"], totals["work"]), (0, 2, 2))
            self.assertAlmostEqual(totals["mean_worst_um"], (1271.29402 + 1536.65634) / 2, delta=1e-5)
            self.assertEqual(repairs["progression"]["decision"], "repeat")
            repairs["cases"][0]["result"]["work"]["measurements"] = 0
            with self.assertRaises(ValueError):
                replay(fresh, "train", train_from="repair")

    def test_no_valid_spot_keeps_the_cost_and_has_no_selected_rms(self):
        brief = generate(Lesson("relay", "focus", 0), "train")["brief"]

        def unavailable(project):
            reading = measure(project)
            reading["spots"][1]["rms_um"] = None
            return reading

        with patch("optics_gym.imaging.baseline.measure", side_effect=unavailable):
            result = search(brief)
        self.assertEqual(result["work"], {"measurements": 3, "edits": 2})
        self.assertIsNone(result["project"])
        self.assertFalse(result["met"])
        self.assertIsNone(worst(result))
        totals = summary({"level": "focus", "cases": [{"result": result}]})
        self.assertIsNone(totals["mean_worst_um"])
        self.assertIsNone(totals["max_worst_um"])
        self.assertEqual(totals["unavailable"], 1)
