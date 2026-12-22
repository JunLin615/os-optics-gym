from copy import deepcopy
import json
import unittest

from optics_gym.curriculum.tasks import Lesson, generate, satisfied
from optics_gym.dialogue import Conversation, replay, request
from optics_gym.imaging.baseline import peak
from optics_gym.imaging.engine import check_measurement, measure
from optics_gym.records import canonical, digest


RELAY = Lesson("relay", "focus", 0)
RADIUS = {"op": "radius", "element": "L1", "surface": "S1", "unit": "mm", "value": 88}
BOUNDS = {"element": "L1", "surface": "S1", "lower_mm": 30, "upper_mm": 130, "evaluations": 12}


def call(session, name, **args):
    view = json.loads(canonical(session.view()))
    reply = session.step(request(view, name, **args))
    assert reply["call_id"] == view["next_id"] and reply["name"] == name
    return reply["content"]


class ConversationTests(unittest.TestCase):
    def test_public_view_fork_refusal_comparison_rollback_and_submission(self):
        options = dict(policy="fixture", seed=11, calls=11, work=5)
        with Conversation(RELAY, "train", **options) as session:
            view = session.view()
            self.assertEqual(view["next_id"], "call_1")
            self.assertEqual({f["name"] for f in view["tools"]},
                             {"inspect", "edit", "retrieve", "measure", "fork", "switch", "compare",
                              "rollback", "optimize", "tolerance", "submit"})
            brief = view["messages"][0]["content"]["brief"]
            self.assertEqual(brief["image_z_mm"], 62.300414)
            self.assertEqual(brief["field"]["wavelength_nm"], 550)
            for hidden in ("spec", "seed", "witness", "changes", "origin", "split", "policy"):
                self.assertNotIn(hidden, canonical(view["messages"]).split('"'))
            root = view["state"]
            command = request(view, "inspect")
            initial = session.step(command)["content"]["result"]["project"]
            self.assertEqual(initial, brief["initial"])
            with self.assertRaises(ValueError):
                session.step(command)
            with self.assertRaisesRegex(ValueError, "stale_parent"):
                session.step(command | {"call_id": "call_2"})
            self.assertEqual(session.view()["state"]["remaining"], {"calls": 10, "work": 5})
            brief.clear()
            call(session, "measure")
            branch = call(session, "fork")["result"]["branch"]
            bad = call(session, "edit", action=RADIUS | {"surface": "S2"})
            self.assertEqual(bad["error"], "invalid_edit")
            self.assertEqual(bad["cost"], {"calls": 1, "work": 1})
            for key in ("kit_node", "project_sha256"):
                self.assertEqual(root[key], bad["observation"][key])
            bad["cost"].clear()
            child = call(session, "edit", action=RADIUS)["result"]
            self.assertEqual(child["parent"], root["kit_node"])
            reading = call(session, "measure")["result"]
            pair = call(session, "compare", branch="b0")["result"]
            self.assertTrue(pair["current"]["meets"])
            self.assertFalse(pair["other"]["meets"])
            call(session, "fork")
            restored = call(session, "rollback", kit_node=root["kit_node"])
            self.assertEqual(restored["result"]["project_sha256"], digest(initial))
            call(session, "switch", branch=branch)
            last = call(session, "submit")
            self.assertEqual(last["observation"]["remaining"], {"calls": 0, "work": 0})
            self.assertEqual(last["observation"]["terminal"], "submission")
            self.assertIsNone(session.view()["next_id"])
            saved = json.loads(canonical(session.finish()))
        fresh = replay(saved, RELAY, "train", expected_sha256=digest(saved), **options)
        self.assertIn("MIT License", fresh["session"]["source"]["license"])
        submitted = fresh["session"]["submitted"]
        self.assertEqual(child["project_sha256"], digest(submitted))
        self.assertEqual(initial["observations"], submitted["observations"])
        actual = measure(submitted)
        check_measurement(reading["evidence"], actual)
        self.assertAlmostEqual(peak(actual), 8.10629331, delta=1e-5)
        self.assertTrue(satisfied(fresh["conversation"]["messages"][0]["content"]["brief"], submitted, actual))

    def test_rejected_schema_label_is_an_action_not_an_engine_reading(self):
        options = dict(policy="recovery", calls=3, work=3)
        with Conversation(RELAY, "train", **options) as session:
            bad = call(session, "edit", action={"schema": "gym.imaging.v1"})
            self.assertEqual(bad["error"], "invalid_edit")
            self.assertEqual(bad["cost"], {"calls": 1, "work": 1})
            self.assertTrue(call(session, "edit", action=RADIUS)["ok"])
            self.assertTrue(call(session, "submit")["result"]["meets"])
            saved = json.loads(canonical(session.finish()))
        self.assertEqual(replay(saved, RELAY, "train", **options), saved)
        # Keep the Engine tolerance in the actual tool reply.
        spot = saved["conversation"]["messages"][-1]["content"]["result"]["evidence"]["spots"][0]
        original = spot["rms_um"]
        spot["rms_um"] = original + 0.9e-5
        fresh = replay(saved, RELAY, "train", **options)
        result = fresh["conversation"]["messages"][-1]["content"]["result"]
        self.assertEqual(result["evidence"]["spots"][0]["rms_um"], original)
        spot["rms_um"] = original + 1.1e-5
        with self.assertRaisesRegex(ValueError, "Measured spot changed"):
            replay(saved, RELAY, "train", **options)

    def test_tool_ids_replies_costs_and_terminal_design_are_bound(self):
        options = dict(policy="fault-check", calls=2, work=2)
        with Conversation(RELAY, "train", **options) as session:
            call(session, "edit", action=RADIUS | {"value": 1})
            call(session, "submit")
            saved = session.finish()
        for field in ("call_id", "name", "cost", "design", "missing"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                altered = deepcopy(saved)
                messages = altered["conversation"]["messages"]
                if field == "cost":
                    messages[2]["content"]["cost"]["work"] = 0
                elif field == "design":
                    altered["session"]["submitted"] = None
                elif field == "missing":
                    messages.pop()
                else:
                    messages[2][field] = messages[4][field]
                replay(altered, RELAY, "train", **options)

    def test_bounded_kit_results_and_tolerance_respect_the_spacer(self):
        spec = Lesson("relay", "coupled", 0)
        options = dict(policy="probe", calls=4, work=21)
        with Conversation(spec, "train", **options) as session:
            wrong = call(session, "optimize", **(BOUNDS | {"surface": "S2"}))
            self.assertEqual((wrong["error"], wrong["cost"]["work"]), ("invalid_args", 0))
            opt = call(session, "optimize", **BOUNDS)
            self.assertTrue(opt["ok"])
            study = opt["result"]["study"]
            self.assertEqual(study["work"], {"kit": 13, "geometry": 1, "imaging": 1})
            self.assertEqual(opt["cost"]["work"], 15)
            self.assertEqual(len(study["proxy"]["trials"]), 12)
            self.assertTrue(study["proxy"]["verification"]["feasible"])
            reading = opt["result"]["reading"]
            self.assertAlmostEqual(peak(reading["evidence"]), 6.68241269, delta=1e-5)
            self.assertFalse(reading["meets"])
            tolerance = call(session, "tolerance", element="L1", surface="S1",
                             half_range_mm=0.0001, samples=1, seed=0)
            self.assertEqual(tolerance["cost"]["work"], 5)
            data = tolerance["result"]["study"]
            sample, = data["samples"]
            self.assertLess(peak(sample["evidence"]), 15)
            self.assertFalse(sample["meets"])
            self.assertEqual(data["met"], 0)
            self.assertFalse(call(session, "submit")["result"]["meets"])
            saved = session.finish()
        replay(saved, spec, "train", **options)

    def test_reservation_exhaustion_and_admission(self):
        with Conversation(RELAY, "train", policy="short", calls=2, work=1) as session:
            failure = call(session, "optimize", **BOUNDS)
            self.assertEqual(failure["error"], "insufficient_work")
            self.assertEqual(failure["cost"], {"calls": 1, "work": 0})
            self.assertEqual(call(session, "measure")["observation"]["terminal"], "exhaustion")
            self.assertIsNone(session.finish()["session"]["submitted"])
        for spec, split in ((Lesson("relay", "coupled", 3), "train"), (RELAY, "validation"),
                            (Lesson("telephoto", "focus", 0), "train")):
            with self.assertRaises(ValueError):
                Conversation(spec, split, policy="refused")

    def test_repair_and_training_reference_retrieval(self):
        spec = Lesson("objective", "repair", 1)
        insert, focus = generate(spec, "train")["witness"]["actions"]
        with Conversation(spec, "train", policy="repair", calls=4, work=3) as session:
            before = session.view()["state"]
            search = call(session, "retrieve")
            self.assertEqual(search["observation"]["kit_node"], before["kit_node"])
            self.assertEqual({m["name"] for m in search["result"]["matches"]}, {"huygens", "ramsden"})
            self.assertTrue(call(session, "edit", action=insert)["ok"])
            self.assertTrue(call(session, "edit", action=focus)["ok"])
            self.assertTrue(call(session, "submit")["result"]["meets"])
