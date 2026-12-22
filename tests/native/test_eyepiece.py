from copy import deepcopy
import json
import unittest
from unittest.mock import patch

from os_optics.local import EvaluationSession, load_project

from optics_gym.imaging.agent import Agent, request
from optics_gym.imaging.engine import measure, check_measurement
from optics_gym.imaging.eyepiece import LIMITS, POLICY, example, verify
from optics_gym.imaging.tasks import Spec
from optics_gym.imaging.transcript import compare, replay
from optics_gym.records import canonical, digest


GREEN = Spec("ramsden", "refine", 0)


class EyepieceTests(unittest.TestCase):
    def test_paired_search_recovery_and_replay(self):
        session = json.loads(canonical(example(GREEN)))
        steps = session["steps"]
        self.assertNotIn("witness", canonical(session))
        imports = [s["response"]["result"] for s in steps if "record_id" in s["command"]["args"]]
        self.assertEqual(len(imports), 2)
        self.assertTrue(all("MIT License" in item["license"] for item in imports))
        self.assertEqual([item["provenance"]["search"]["split"] for item in imports], ["train"] * 2)
        rejected, = [s for s in steps if not s["response"]["ok"]]
        self.assertEqual(rejected["response"]["error"], "invalid_edit")
        self.assertEqual(rejected["response"]["cost"], {"calls": 1, "work": 1})
        self.assertEqual(rejected["before"]["kit_node"], rejected["response"]["observation"]["kit_node"])

        branches = [s["response"]["result"] for s in steps if s["command"]["tool"] == "tolerance"]
        a, b = (entry["study"] for entry in branches)
        self.assertEqual([s["offset_mm"] for s in a["samples"]], [s["offset_mm"] for s in b["samples"]])
        self.assertEqual((a["met"], b["met"]), (2, 3))
        altered = deepcopy(a)
        altered["samples"][0]["offset_mm"] *= -1
        with self.assertRaises(ValueError):
            compare(altered, a)
        self.assertEqual(len(steps), 16)
        self.assertEqual(sum(s["response"]["cost"]["work"] for s in steps), 41)
        chosen = steps[-1]["response"]
        self.assertEqual(chosen["observation"]["branch"], "b2")
        self.assertEqual(chosen["result"], branches[1]["reading"])
        self.assertTrue(chosen["result"]["meets"])
        self.assertEqual(chosen["observation"]["terminal"], "submission")
        self.assertEqual(len(set(chosen["observation"]["branches"].values())), 3)
        fresh = verify(session, GREEN, expected_sha256=digest(session))
        self.assertEqual(fresh["submitted"], session["submitted"])
        self.assertEqual(fresh["submitted"]["observations"],
                         steps[0]["response"]["result"]["project"]["observations"])
        evidence = chosen["result"]["evidence"]
        ev = EvaluationSession().evaluate(load_project(fresh["submitted"]), outputs=["readings"])
        self.assertEqual(ev.engine_input_hash, evidence["engine_input_hash"])
        report = ev.results().imaging("image", evidence["request"])
        spots = {q.scope.source_id: q.value for q in report.quantities
                 if q.quantity_id.endswith(".geometric_spot_rms_radius")}
        self.assertEqual(set(spots), {"axis", "edge"})
        for sample in evidence["spots"]:
            self.assertAlmostEqual(sample["rms_um"], spots[sample["source"]], delta=1e-5)
        with self.assertRaises(ValueError):
            verify(session, GREEN, expected_sha256="0" * 64)
        changed = deepcopy(session)
        changed["steps"][0]["response"]["result"]["brief"]["goals"]["max_rms_um"] = 20
        with self.assertRaises(ValueError):
            verify(changed, GREEN)

    def test_blue_search_wins_the_tie_on_nominal_quality(self):
        session = example(Spec("huygens", "refine", 1))
        compared = [s["response"]["result"] for s in session["steps"] if s["command"]["tool"] == "compare"]
        self.assertEqual(session["steps"][-1]["before"]["branch"], "b1")
        self.assertEqual(session["steps"][-1]["response"]["result"], compared[0]["other"])
        self.assertEqual(session["steps"][-1]["response"]["observation"]["remaining"], {"calls": 0, "work": 0})
        with self.assertRaises(ValueError):
            example(Spec("triplet", "refine", 1))

    def test_replay_without_policy_rejects_cost_lineage_and_submission_changes(self):
        with Agent(GREEN, calls=3) as agent:
            agent.call("fork")
            agent.call("edit", action={"op": "radius", "element": "L1", "surface": "S2",
                                       "unit": "mm", "value": -35})
            agent.call("submit")
            saved = agent.finish()
        with patch("optics_gym.imaging.eyepiece.choose", side_effect=AssertionError):
            replay(saved, GREEN, calls=3)
        for key in ("cost", "cursor", "branch", "submitted"):
            changed = deepcopy(saved)
            match key:
                case "cost":
                    changed["steps"][0]["response"]["cost"]["work"] = 1
                case "cursor":
                    changed["steps"][1]["command"]["cursor"] = saved["steps"][0]["before"]["cursor"]
                case "branch":
                    changed["steps"][1]["before"]["branch"] = "b0"
                case "submitted":
                    changed["submitted"]["targets"] = [{"forged": True}]
            with self.subTest(key=key), self.assertRaises(ValueError):
                replay(changed, GREEN, calls=3)
        evidence = saved["steps"][-1]["response"]["result"]["evidence"]
        check_measurement(evidence, measure(saved["submitted"]))
        near = deepcopy(evidence)
        near["spots"][0]["rms_um"] += 9e-6
        compare({"trial": [near]}, {"trial": [evidence]})
        near["spots"][0]["rms_um"] += 2e-6
        with self.assertRaises(ValueError):
            compare({"trial": [near]}, {"trial": [evidence]})

    def test_valid_trajectory_alone_does_not_prove_scripted_decisions(self):
        with Agent(GREEN, **LIMITS, policy=POLICY, seed=24) as agent:
            agent.call("submit")
            direct = agent.finish()
        replay(direct, GREEN, **LIMITS, policy=POLICY, seed=24)
        with self.assertRaisesRegex(ValueError, "Scripted decision changed"):
            verify(direct, GREEN)

    def test_exhaustion_records_only_charged_failures(self):
        with Agent(GREEN, calls=2) as agent:
            stale = request(agent.observe(), "optimize")
            agent.call("edit", action={"op": "change_task"})
            self.assertEqual(agent.dispatch(stale)["error"], "stale_parent")
            agent.call("edit", action={"op": "remove", "element": "L2"})
            saved = agent.finish()
        self.assertEqual(len(saved["steps"]), 2)
        self.assertIsNone(replay(saved, GREEN, calls=2)["submitted"])
        with self.assertRaises(ValueError):
            replay(saved, GREEN, calls=3)
