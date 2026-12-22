from copy import deepcopy
import json
import unittest

from optics_gym.curriculum.tasks import Lesson, spacer_mm
from optics_gym.dialogue import Conversation, replay, request
from optics_gym.dialogue.client import Client, check_decisions, prefix, retrace
from optics_gym.dialogue.scripted import OPTIONS, choose, example
from optics_gym.imaging.baseline import peak
from optics_gym.records import canonical, digest


def wire(value):
    return json.loads(canonical(value))


class ScriptedTests(unittest.TestCase):
    def test_json_transport_rejection_fit_and_kit_branches(self):
        spec = Lesson("relay", "focus", 0)
        observed = {}
        with Conversation(spec, "train", **OPTIONS) as conversation:
            def view():
                public = wire(conversation.view())
                observed[len(public["messages"]) // 2] = public
                return public

            def exchange(command):
                return wire(conversation.step(wire(command)))

            choose(Client(view, exchange))
            saved = wire(conversation.finish())
        data = saved["conversation"]
        messages = data["messages"]
        replies = messages[2::2]
        self.assertEqual(len(replies), 14)
        self.assertEqual(set(observed), set(range(14)))
        for i, actual in observed.items():
            self.assertEqual(prefix(data, i), actual)
        self.assertEqual(prefix(data, 14), data)
        with self.assertRaises(ValueError):
            prefix(data, 15)
        self.assertEqual(sum(r["content"]["cost"]["work"] for r in replies), 9)
        self.assertEqual(data["state"]["remaining"], {"calls": 2, "work": 0})
        self.assertEqual([r["call_id"] for r in replies], [f"call_{i}" for i in range(1, 15)])
        failed = replies[2]["content"]
        self.assertEqual(failed["error"], "invalid_edit")
        self.assertEqual(failed["cost"], {"calls": 1, "work": 1})
        root = observed[0]["state"]["kit_node"]
        self.assertEqual(failed["observation"]["kit_node"], root)
        self.assertEqual(replies[3]["content"]["result"]["parent"], root)
        self.assertEqual(replies[8]["name"], "rollback")
        self.assertEqual(replies[8]["content"]["result"]["kit_node"], root)
        self.assertEqual(replies[9]["content"]["result"]["parent"], root)
        self.assertEqual(messages[19]["arguments"]["action"]["value"], 0.0112511)
        pair = replies[11]["content"]["result"]
        self.assertAlmostEqual(peak(pair["other"]["evidence"]), 5.28534465, delta=1e-5)
        self.assertAlmostEqual(peak(pair["current"]["evidence"]), 3.04651083, delta=1e-5)
        self.assertEqual(data["state"]["branches"]["b0"], root)
        self.assertEqual(data["state"]["branches"]["b1"], pair["other"]["kit_node"])
        self.assertEqual(data["state"]["branches"]["b2"], pair["current"]["kit_node"])
        self.assertTrue(replies[-1]["content"]["result"]["meets"])
        fresh = replay(saved, spec, "train", expected_sha256=digest(saved), **OPTIONS)
        check_decisions(fresh, choose)
        self.assertAlmostEqual(peak(retrace(fresh)), 3.04651083, delta=1e-5)

    def test_real_failure_despite_the_sharper_spot(self):
        spec = Lesson("objective", "coupled", 0)
        record = example(spec, "train")
        check_decisions(record, choose)
        self.assertEqual(spacer_mm(record["session"]["submitted"]), 7)
        self.assertAlmostEqual(peak(retrace(record)), 1.74718561, delta=1e-5)
        self.assertFalse(record["conversation"]["messages"][-1]["content"]["result"]["meets"])
        wrong = deepcopy(record)
        wrong["session"]["submitted"] = record["conversation"]["messages"][0]["content"]["brief"]["initial"]
        with self.assertRaisesRegex(ValueError, "Wrong submitted"):
            retrace(wrong)

    def test_distinguish_script_identity_from_valid_physics_and_reject_mispaired_reply(self):
        spec = Lesson("relay", "focus", 0)
        with Conversation(spec, "train", **OPTIONS) as session:
            before = session.view()
            reply = session.step(request(before, "submit"))
            saved = session.finish()
        actual = replay(saved, spec, "train", **OPTIONS)
        self.assertAlmostEqual(peak(retrace(actual)), 59.4153621, delta=1e-5)
        with self.assertRaisesRegex(ValueError, "Controller decision"):
            check_decisions(actual, choose)
        with self.assertRaisesRegex(ValueError, "Mismatched tool reply"):
            Client(lambda: before, lambda _: reply).call("measure")
