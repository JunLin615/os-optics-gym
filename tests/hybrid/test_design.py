import json
import unittest
from unittest.mock import patch

from optics_gym.curriculum.tasks import Lesson, spacer_mm
from optics_gym.dialogue import Conversation, replay
from optics_gym.dialogue.client import Client, check_decisions, retrace
from optics_gym.hybrid import OPTIONS, bounds, choose, example
from optics_gym.hybrid.repair import replacement
from optics_gym.imaging.baseline import peak
from optics_gym.imaging.design import optical_order
from optics_gym.records import canonical, digest


def transfer(matrix, ray):
    height, angle = ray
    return tuple(a * height + b * angle for a, b in matrix)


def cross_lens(brief, system, action):
    # Independent forward matrix check of the approximate proposal at n = 1.52.
    obj = brief["object"]
    slope = (1 / (system["input_z_mm"] - obj["points_mm"]["axis"][2])
             if obj["conjugate"] == "finite" else 0.0)
    rear = system["output_z_mm"] + action["gap_mm"] + action["thickness_mm"]
    ray = (1, slope)
    for matrix in (system["abcd"], ((1, action["gap_mm"]), (0, 1)),
                   ((1, 0), (-0.52 / action["front_mm"], 1)),
                   ((1, action["thickness_mm"] / 1.52), (0, 1)),
                   ((1, 0), (0.52 / action["back_mm"], 1)),
                   ((1, brief["image_z_mm"] - rear), (0, 1))):
        ray = transfer(matrix, ray)
    return ray[0]


class HybridTests(unittest.TestCase):
    def test_negative_power_proposal_and_clearance(self):
        brief = {"object": {"conjugate": "infinite"}, "image_z_mm": 60}
        system = {"output_z_mm": 0, "abcd": [[1, 0], [-0.03, 1]]}
        action = replacement(brief, {}, system)
        self.assertLess(action["front_mm"], 0)
        self.assertGreater(action["back_mm"], 0)
        self.assertAlmostEqual(cross_lens(brief, system, action), 0, delta=1e-7)
        self.assertIsNone(replacement(brief | {"image_z_mm": 6.9}, {}, system))

    def test_repair_rejects_a_fit_with_worse_aperture(self):
        spec = Lesson("relay", "repair", 0)
        saved = json.loads(canonical(example(spec, "train")))
        data = saved["conversation"]
        self.assertEqual([m["name"] for m in data["messages"][1::2]],
                         ["measure", "fork", "paraxial", "edit", "measure", "optimize",
                          "rollback", "compare", "submit"])
        user, *steps = data["messages"]
        brief = user["content"]["brief"]
        system = steps[5]["content"]["result"]
        action = steps[6]["arguments"]["action"]
        self.assertEqual(steps[5]["content"]["cost"], {"calls": 1, "work": 1})
        self.assertEqual(system["project_sha256"], digest(brief["initial"]))
        self.assertEqual(system["components"], ["L1"])
        self.assertEqual(system["wavelength_nm"], 550)
        self.assertAlmostEqual(cross_lens(brief, system, action), 0, delta=1e-7)
        original = steps[9]["content"]["result"]
        result = steps[11]["content"]["result"]
        proxy = result["study"]["proxy"]
        self.assertEqual(proxy["counts"]["evaluations"], 12)
        self.assertEqual(result["study"]["work"], {"kit": 13, "geometry": 1, "imaging": 1})
        initial_norm2 = sum(v**2 for v in proxy["trials"][0]["objectives"].values())
        fitted_norm2 = sum(s["value"]**2 for s in proxy["best"]["objectives"])
        self.assertLess(fitted_norm2, initial_norm2)
        fitted = result["reading"]
        self.assertTrue(original["meets"] and fitted["meets"])
        self.assertLess(peak(original["evidence"]), peak(fitted["evidence"]))
        self.assertNotEqual(fitted["kit_node"], original["kit_node"])
        self.assertEqual(data["state"]["kit_node"], original["kit_node"])
        self.assertEqual(data["state"]["remaining"], {"calls": 11, "work": 6})
        submitted = saved["session"]["submitted"]
        self.assertEqual(submitted["observations"], brief["initial"]["observations"])
        self.assertEqual(optical_order(submitted), ["stop", "L1", "L2"])
        self.assertEqual(original["project_sha256"], digest(submitted))
        fresh = replay(saved, spec, "train", **OPTIONS)
        check_decisions(fresh, choose)
        self.assertAlmostEqual(peak(retrace(fresh)), 6.3686, delta=0.0001)
        steps[5]["content"]["result"]["abcd"][0][0] += 1e-12
        with self.assertRaises(ValueError):
            replay(saved, spec, "train", **OPTIONS)

    def test_choose_spacer_over_a_narrower_invalid_spot(self):
        spec = Lesson("relay", "coupled", 0)
        with Conversation(spec, "train", **OPTIONS) as session:
            client = Client(session.view, session.step)
            brief = client.view()["messages"][0]["content"]["brief"]
            alone = client.call("optimize", **bounds(brief))["result"]["reading"]
            client.call("submit")
            numerical = session.finish()
        saved = example(spec, "train")
        messages = saved["conversation"]["messages"]
        self.assertEqual(brief, messages[0]["content"]["brief"])
        self.assertEqual(spacer_mm(numerical["session"]["submitted"]), 10)
        self.assertEqual(spacer_mm(saved["session"]["submitted"]), 8)
        self.assertFalse(alone["meets"])
        self.assertTrue(messages[-1]["content"]["result"]["meets"])
        self.assertLess(peak(retrace(numerical)), peak(retrace(saved)))
        self.assertEqual(saved["conversation"]["state"]["remaining"]["work"], 7)
        check_decisions(saved, choose)
        self.assertEqual(brief["initial"]["observations"], saved["session"]["submitted"]["observations"])

    def test_budget_includes_failed_study_and_all_rescue_probes(self):
        spec = Lesson("objective", "repair", 0)
        with patch("optics_gym.imaging.studies.run", side_effect=ValueError):
            with Conversation(spec, "train", **OPTIONS) as session:
                choose(Client(session.view, session.step), polish=True)
                saved = session.finish()
        messages = saved["conversation"]["messages"]
        fit, = (t["content"] for t in messages[2::2] if t["name"] == "optimize")
        self.assertEqual(fit["error"], "study_failed")
        self.assertEqual(fit["cost"], {"calls": 1, "work": 15})
        self.assertEqual([m["name"] for m in messages[1::2]].count("edit"), 4)
        self.assertEqual(saved["conversation"]["state"]["remaining"]["work"], 0)
        self.assertEqual(saved["session"]["terminal"], "submission")
        self.assertTrue(messages[-1]["content"]["result"]["meets"])
        self.assertLessEqual(peak(retrace(saved)), 15)

    def test_first_order_opt_in_current_lens_and_signed_limits(self):
        spec = Lesson("relay", "focus", 0)
        with Conversation(spec, "train", policy="test") as session:
            client = Client(session.view, session.step)
            self.assertNotIn("paraxial", [t["name"] for t in client.view()["tools"]])
            cursor = client.view()["state"]["cursor"]
            self.assertEqual(client.call("paraxial")["error"], "unknown_tool")
        with Conversation(spec, "train", policy="test", first_order=True) as session:
            client = Client(session.view, session.step)
            self.assertNotEqual(cursor, client.view()["state"]["cursor"])
            bad = client.call("paraxial", wavelength_nm=620)
            self.assertEqual((bad["error"], bad["cost"]["work"]), ("invalid_args", 0))
            before = client.call("paraxial")["result"]
            edit = client.call("edit", action={"op": "radius", "element": "L1",
                                               "surface": "S1", "unit": "mm", "value": -18})
            self.assertTrue(edit["ok"])
            after = client.call("paraxial")["result"]
            self.assertEqual(after["project_sha256"], edit["observation"]["project_sha256"])
            self.assertNotEqual(after["abcd"], before["abcd"])
            project = client.call("inspect")["result"]["project"]
            fit = bounds({"initial": project})
            self.assertEqual(fit["upper_mm"], -15)
            self.assertAlmostEqual(fit["lower_mm"], -28.8)
