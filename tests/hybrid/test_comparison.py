from copy import deepcopy
import unittest
from unittest.mock import patch

from optics_gym.curriculum.tasks import Lesson
from optics_gym.dialogue import Conversation, replay
from optics_gym.dialogue.client import Client, retrace
from optics_gym.hybrid import LIMITS, bounds
from optics_gym.hybrid.benchmark import POLICIES, compare, study, summary, verify
from optics_gym.hybrid.report import usage


class ComparisonTests(unittest.TestCase):
    def test_matched_starts_constraints_and_charges(self):
        spec = Lesson("relay", "coupled", 0)
        case = compare(spec, "train")
        self.assertEqual(set(case["runs"]), {"scripted", "numerical", "hybrid", "polished"})
        for name, row in case["runs"].items():
            session = row["record"]["session"]
            self.assertEqual(session["brief_sha256"], case["brief_sha256"])
            self.assertEqual(session["limits"], {"calls": 20, "work": 26})
            self.assertEqual(session["terminal"], "submission")
            self.assertEqual(row["outcome"]["failed"],
                             ["spacer"] if name in ("numerical", "scripted") else [])
            cost = row["usage"]
            self.assertEqual(cost["work"], {"scripted": 9, "numerical": 16, "hybrid": 19,
                                            "polished": 25}[name])
            self.assertEqual(cost["work"], sum(cost[k] for k in (
                "aperture", "edits", "kit_trials", "kit_verify", "kit_geometry",
                "paraxial", "failed_reservations")))
            if name == "scripted":
                self.assertEqual((cost["edits"], cost["failed_calls"], cost["failed_work"]), (4, 1, 1))
            else:
                self.assertEqual((cost["kit_trials"], cost["kit_verify"], cost["kit_geometry"]), (12, 1, 1))
                self.assertEqual(cost["aperture"], {"numerical": 2, "hybrid": 4, "polished": 7}[name])
        record = case["runs"]["polished"]["record"]
        fresh = replay(record, spec, "train", policy=POLICIES["polished"][0], **LIMITS)
        self.assertEqual(usage(fresh), case["runs"]["polished"]["usage"])
        self.assertTrue(retrace(fresh)["complete"])
        damaged = deepcopy(record)
        step, = (t for t in damaged["conversation"]["messages"][2::2] if t["name"] == "optimize")
        step["content"]["result"]["study"]["proxy"]["trials"].pop()
        with self.assertRaisesRegex(ValueError, "Missing Kit"):
            usage(damaged)

    def test_failed_fit_and_repeated_refusals_remain_charged(self):
        spec = Lesson("relay", "focus", 0)
        with Conversation(spec, "train", policy="failed-study-v1", **LIMITS) as session:
            client = Client(session.view, session.step)
            brief = client.view()["messages"][0]["content"]["brief"]
            for _ in range(2):
                self.assertFalse(client.call("edit", action={})["ok"])
            with patch("optics_gym.imaging.studies.run", side_effect=ValueError):
                self.assertEqual(client.call("optimize", **bounds(brief))["error"], "study_failed")
            client.call("submit")
            cost = usage(session.finish())
        self.assertEqual(cost["failed_reservations"], 15)
        self.assertEqual((cost["failed_calls"], cost["failed_work"]), (3, 17))
        self.assertEqual((cost["calls"], cost["work"]), (4, 18))
        self.assertEqual((cost["aperture"], cost["kit_trials"]), (1, 0))

    def test_unresolved_starts_and_missing_records(self):
        spec = Lesson("telephoto", "coupled", 3)
        with patch("optics_gym.hybrid.benchmark.panel",
                   side_effect=lambda split, level: [spec] if level == "coupled" else []):
            saved = study("validation", seed=3)
            self.assertEqual(saved["cases"][0]["runs"], {})
            for strategy in POLICIES:
                result = summary(saved["cases"], strategy)
                self.assertEqual((result["admitted"], result["unresolved"]), (0, 1))
                self.assertIsNone(result["mean_worst_um"])
            saved["cases"].clear()
            with self.assertRaisesRegex(ValueError, "Search study changed"):
                verify(saved, "validation", seed=3)
        with self.assertRaises(ValueError):
            study("final")
        with self.assertRaises(ValueError):
            study("train", seed=True)
        with self.assertRaises(ValueError):
            verify(saved, "train")
