import json
import unittest
from unittest.mock import patch

from os_optics.local import load_project
from os_optics_kit import optimize

from optics_gym.imaging.agent import Agent
from optics_gym.imaging.engine import check_measurement, measure
from optics_gym.imaging.tasks import Spec, meets, task_edit
from optics_gym.records import canonical, digest


RAMSDEN = Spec("ramsden", "refine", 0)
FACE = {"element": "L1", "surface": "S2"}
SEARCH = FACE | {"lower_mm": -45, "upper_mm": -20, "evaluations": 10}
SAMPLE = FACE | {"half_range_mm": 0.08, "samples": 3, "seed": 24}


class KitStudies(unittest.TestCase):
    def test_optimize_and_recheck_the_full_pupil_before_deciding(self):
        with Agent(RAMSDEN, work=25) as agent:
            initial = agent.observe()
            brief = agent.call("inspect")["result"]["brief"]
            agent.call("fork")
            reply = agent.call("optimize", **SEARCH)
            self.assertTrue(reply["ok"])
            self.assertEqual(reply["cost"], {"calls": 1, "work": 13})
            result = reply["result"]
            study, reading = result["study"], result["reading"]
            self.assertEqual(study["project_sha256"], initial["project_sha256"])
            self.assertEqual(study["work"], {"kit": 11, "geometry": 1, "imaging": 1})
            proxy = study["proxy"]
            self.assertEqual(len(proxy["trials"]), 10)
            self.assertEqual(proxy["termination"], "BUDGET_EXHAUSTED")
            self.assertEqual(proxy["verification"]["status"], "REPRODUCED")
            self.assertEqual(proxy["counts"]["verification_evaluations"], 1)
            self.assertTrue(all(o["value"] < 0.001 for o in proxy["best"]["objectives"]))
            self.assertEqual(result["edit"]["parent"], initial["kit_node"])
            radius = proxy["best"]["candidate"]["R"]
            self.assertAlmostEqual(radius, -34.80684, delta=1e-4)
            candidate = task_edit(brief, brief["initial"], study["action"] | {"value": radius})
            self.assertEqual(candidate["observations"], brief["initial"]["observations"])
            self.assertEqual(digest(candidate), reading["project_sha256"])
            check_measurement(reading["evidence"], measure(candidate))
            self.assertAlmostEqual(reading["evidence"]["spots"][1]["rms_um"], 10.033, delta=0.01)
            self.assertFalse(reading["meets"])
            parent = agent.observe()

            tolerance = agent.call("tolerance", **SAMPLE)
            self.assertEqual(tolerance["cost"], {"calls": 1, "work": 11})
            self.assertEqual(tolerance["result"]["reading"], reading)
            self.assertEqual(agent.observe()["branches"], parent["branches"])
            t = tolerance["result"]["study"]
            self.assertEqual(t["compensators"], [])
            self.assertEqual(t["proxy"]["redrawn_sha256"], t["proxy"]["sampling"]["samples_csv_sha256"])
            self.assertEqual(t["proxy"]["counts"]["by_outcome"]["PASS"], 3)
            self.assertEqual(t["met"], 2)
            self.assertEqual([s["meets"] for s in t["samples"]], [True, True, False])
            for s in t["samples"]:
                self.assertEqual(s["radius_mm"], radius + s["offset_mm"])
                trial = task_edit(brief, candidate, t["action"] | {"value": s["radius_mm"]})
                self.assertEqual(load_project(trial | t["overlay"]).content_hash(), s["proxy"]["project_hash"])
                fresh = measure(trial)
                check_measurement(s["evidence"], fresh)
                self.assertEqual(meets(brief, trial, fresh), s["meets"])
            self.assertEqual(agent.call("submit")["result"], reading)
            session = json.loads(canonical(agent.finish()))
            self.assertEqual(session["submitted"], candidate)
            self.assertNotIn("gym-study-", canonical(session))

    def test_seeded_perturbations_preserve_invalid_geometry_in_denominator(self):
        with Agent(RAMSDEN, work=38) as agent:
            self.assertTrue(agent.call("edit", action={"op": "thickness", "element": "L1",
                                                        "value": 0.634, "unit": "mm"})["ok"])
            nominal = agent.observe()
            args = SAMPLE | {"samples": 6, "half_range_mm": 0.5}
            a = agent.call("tolerance", **args)
            b = agent.call("tolerance", **args)
            self.assertEqual(a["result"], b["result"])
            self.assertEqual(a["observation"]["kit_node"], nominal["kit_node"])
            self.assertEqual(a["cost"]["work"], 16)
            study = a["result"]["study"]
            self.assertEqual(study["work_ceiling"], 20)
            self.assertEqual(len(study["samples"]), 6)
            self.assertEqual(study["met"], 0)
            invalid = [s for s in study["samples"] if s["evidence"] is None]
            self.assertEqual(len(invalid), 4)
            self.assertTrue(all(s["proxy"]["target:spot_axis"] is None for s in invalid))
            self.assertTrue(all(s["proxy"]["error_code"] == "PROJECT_REFUSED" for s in invalid))
            self.assertEqual(agent.call("submit")["result"]["project_sha256"], nominal["project_sha256"])

    def test_minimum_search_width_is_inclusive_at_either_end(self):
        with Agent(RAMSDEN) as agent:
            face = {"element": "L2", "surface": "S1", "evaluations": 1}
            for lower, upper in ((39.393341, 39.393342), (39.393342, 39.393343)):
                reply = agent.call("optimize", **face, lower_mm=lower, upper_mm=upper)
                self.assertTrue(reply["ok"])
                self.assertEqual(reply["cost"]["work"], 4)
                self.assertEqual(reply["result"]["study"]["nominal_mm"], 39.393342)
            refused = agent.call("optimize", **face, lower_mm=39.3933411, upper_mm=39.393342)
            self.assertEqual(refused["error"], "invalid_args")
            self.assertEqual(refused["cost"], {"calls": 1, "work": 0})
            agent.call("submit")

    def test_invalid_args_and_insufficient_work_never_start_a_study(self):
        with Agent(RAMSDEN, work=10) as agent, patch.object(optimize, "run") as solver:
            start = agent.observe()
            for tool, args in (
                ("optimize", SEARCH | {"evaluations": 17}),
                ("optimize", SEARCH | {"upper_mm": 25}),
                ("optimize", SEARCH | {"upper_mm": -30}),
                ("optimize", SEARCH | {"surface": "S1"}),
                ("optimize", SEARCH | {"targets": []}),
                ("tolerance", SAMPLE | {"seed": False}),
                ("tolerance", SAMPLE | {"samples": 0}),
                ("tolerance", SAMPLE | {"half_range_mm": 1}),
                ("tolerance", SAMPLE | {"compensators": ["image"]}),
            ):
                self.assertEqual(agent.call(tool, **args)["error"], "invalid_args")
            for tool, args in (("optimize", SEARCH), ("tolerance", SAMPLE)):
                self.assertEqual(agent.call(tool, **args)["error"], "insufficient_work")
            solver.assert_not_called()
            self.assertEqual(agent.observe()["remaining"]["work"], 10)
            self.assertEqual(agent.observe()["kit_node"], start["kit_node"])
            agent.call("submit")

    def test_charge_bad_probes_and_require_reproduction(self):
        original = optimize.run

        def mismatch(*args):
            result = original(*args)
            result["verification"]["reproduction"]["status"] = "MISMATCH"
            return result

        with Agent(RAMSDEN, work=13) as agent:
            agent.call("edit", action={"op": "thickness", "element": "L1", "value": 0.634, "unit": "mm"})
            before = agent.observe()
            self.assertEqual(agent.call("optimize", **SEARCH)["error"], "insufficient_work")
            with patch.object(optimize, "run", side_effect=mismatch):
                reply = agent.call("optimize", **(SEARCH | {"evaluations": 8}))
            self.assertEqual(reply["error"], "no_verified_candidate")
            self.assertEqual(reply["cost"]["work"], 9)
            proxy = reply["result"]["study"]["proxy"]
            self.assertTrue(any(r["reason"] == "PROJECT_REFUSED" for r in proxy["trials"]))
            self.assertEqual(agent.call("submit")["result"]["kit_node"], before["kit_node"])

    def test_interrupted_probe_cannot_publish_a_partial_best(self):
        original = optimize.run

        def interrupt(spec, out):
            short = spec | {"solver": spec["solver"] | {"max_evaluations": 1}}
            result = original(short, out)
            result.update(status="INTERRUPTED", verification=None)
            return result

        with Agent(RAMSDEN, work=13) as agent, patch.object(optimize, "run", side_effect=interrupt):
            start = agent.observe()
            reply = agent.call("optimize", **SEARCH)
            self.assertEqual(reply["error"], "study_failed")
            self.assertEqual(reply["cost"]["work"], 13)
            self.assertEqual(reply["observation"]["kit_node"], start["kit_node"])
            self.assertEqual(agent.finish()["terminal"], "exhaustion")

    def test_partial_failure_charges_the_ceiling_and_can_recover(self):
        with Agent(RAMSDEN, work=14) as agent, patch.object(optimize, "run", side_effect=OSError("private")):
            start = agent.observe()
            reply = agent.call("optimize", **SEARCH)
            self.assertEqual(reply["error"], "study_failed")
            self.assertEqual(reply["cost"], {"calls": 1, "work": 13})
            self.assertTrue(reply["result"]["study"]["charged_ceiling"])
            self.assertEqual(agent.call("submit")["result"]["kit_node"], start["kit_node"])
            self.assertNotIn("private", canonical(agent.finish()))
