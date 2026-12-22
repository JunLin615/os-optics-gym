from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from optics_gym.imaging.engine import check_measurement, measure
from optics_gym.imaging.tasks import Spec
from optics_gym.records import digest
from optics_gym.rl import evaluate as comparison
from optics_gym.rl.environment import PERCENT, SUBMIT
from optics_gym.rl.rollout import TRAIN, checked_batch, rollout
from optics_gym.rl.update import update


class PolicyComparisonTests(unittest.TestCase):
    def test_held_out_retrace_and_accounting(self):
        training = rollout()
        tasks = comparison.TASKS
        self.assertEqual({task.parent.split for task in tasks}, {"evaluation"})
        self.assertTrue({t.parent.family for t in TRAIN}.isdisjoint(t.parent.family for t in tasks))
        self.assertEqual(len({(t.source, t.seed) for t in tasks}), 6)
        # Exercise the complete pipeline on one held-out case in CI.
        with TemporaryDirectory() as directory, patch.object(comparison, "TASKS", tasks[:1]):
            path = Path(directory) / "policy.json"
            _, receipt = update(training, path, create=True)
            saved = path.read_bytes()
            report = comparison.evaluate(training, path)
            self.assertEqual(path.read_bytes(), saved)
        self.assertEqual(report["policy_sha256"], receipt["artifact_sha256"])
        self.assertNotEqual(report["initial_sha256"], report["trained_sha256"])
        with self.assertRaises(ValueError), checked_batch(report):
            self.fail("Evaluation reached training")
        case, = report["cases"]
        self.assertEqual(case["task"]["source"], "triplet")
        self.assertEqual(set(case["runs"]), {"initial", "updated", "scripted"})
        for label, run in case["runs"].items():
            session, decisions = run["session"], run["decisions"]
            self.assertEqual(session["split"], "evaluation")
            self.assertEqual(session["limits"], {"calls": 10, "work": 9})
            self.assertEqual(session["terminal"], "submission")
            self.assertLessEqual(len(decisions), 4)
            self.assertEqual(decisions[-1]["action"], SUBMIT)
            self.assertEqual(decisions[-1]["by"], "client" if len(decisions) == 4 else label)
            n = len(decisions) - 1
            outcome = run["outcome"]
            self.assertEqual(outcome["calls"], 3 + 2 * n)
            self.assertEqual(outcome["work"], 2 + 2 * n)
            self.assertEqual(outcome["measurements"], 2 + n)
            initial = session["steps"][0]["response"]["result"]["project"]
            self.assertEqual(initial["observations"], session["submitted"]["observations"])
            result = session["steps"][-1]["response"]["result"]
            self.assertEqual(result["project_sha256"], digest(session["submitted"]))
            actual = measure(session["submitted"])
            check_measurement(result["evidence"], actual)
            self.assertEqual(outcome["success"], result["meets"])
            self.assertEqual(report["summary"][label]["successes"], int(result["meets"]))
        scripted = case["runs"]["scripted"]
        self.assertEqual([PERCENT[d["action"] - 1] for d in scripted["decisions"][:2]], [90, 110])
        self.assertLess(scripted["outcome"]["worst_um"], scripted["outcome"]["initial_um"])

    def test_invalid_probe_and_early_submission_stay_in_the_denominator(self):
        class Force:
            def __init__(self, index):
                self.index = index

            def predict(self, obs, deterministic):
                assert deterministic and "witness" not in obs
                return np.array(self.index), None

        with self.assertRaises(ValueError):
            comparison._case(TRAIN[0], None, None)
        early = Force(SUBMIT)
        strong = Force(1 + PERCENT.index(200))
        case = comparison._case(Spec("triplet", "refine", 0), early, strong)
        misses = [case["runs"][k] for k in ("initial", "updated")]
        stats = comparison._summary(misses)
        self.assertEqual((stats["successes"], stats["submitted"], stats["available"]), (0, 2, 2))
        self.assertEqual((stats["calls"], stats["work"], stats["measurements"]), (12, 10, 7))
        self.assertEqual((stats["invalid"], stats["decisions"], stats["client_submissions"]), (3, 5, 1))
        self.assertEqual(stats["mean_worst_um"], misses[0]["outcome"]["initial_um"])

    def test_vertex_from_observed_ratios(self):
        # Squared normalized RMS at curvature x is 1 + 100 (x - 1.06)^2.
        obs = {"history": np.full(len(PERCENT) + 1, -1.), "mask": np.ones(len(PERCENT) + 1)}
        for i, x in ((0, 1.), (PERCENT.index(90) + 1, 0.9), (PERCENT.index(110) + 1, 1.1)):
            obs["history"][i] = 1 / (1 + (1 + 100 * (x - 1.06) ** 2) ** 0.5)
        self.assertEqual(comparison._scripted(obs, 2), PERCENT.index(106) + 1)
        obs["history"][PERCENT.index(90) + 1] = 0
        self.assertEqual(comparison._scripted(obs, 2), PERCENT.index(110) + 1)
