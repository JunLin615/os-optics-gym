from copy import deepcopy
import json
import unittest
from unittest.mock import patch

from optics_gym.curriculum.tasks import Lesson
from optics_gym.dialogue.client import prefix
from optics_gym.dialogue.qwen import assistant, completion, parse
from optics_gym.hybrid.benchmark import play
from optics_gym.hybrid.demonstrations import DEFAULT, _rank, export, selection, verify
from optics_gym.records import canonical, digest


class DemonstrationTests(unittest.TestCase):
    def test_repair_credit_and_rollback_are_separate(self):
        spec = Lesson("relay", "repair", 0)
        record = play(spec, "train", DEFAULT)
        data = export(spec, recorded=json.loads(canonical(record)))
        self.assertEqual(data["record_sha256"], digest(record))
        self.assertEqual(data["omitted"], [
            {"call_id": "call_6", "reason": "discarded_branch"},
            {"call_id": "call_9", "reason": "superseded_probe"},
            {"call_id": "call_11", "reason": "superseded_probe"},
        ])
        recovery, = data["recovery"]
        self.assertEqual(recovery["target"]["name"], "rollback")
        self.assertEqual(recovery["target"]["call_id"], "call_7")
        fit = recovery["context"]["messages"][-1]
        self.assertEqual(fit["name"], "optimize")
        self.assertTrue(fit["content"]["result"]["reading"]["meets"])
        kept = [d["target"] for d in data["decisions"] if d["target"]["name"] == "edit"]
        self.assertEqual([x["call_id"] for x in kept], ["call_4", "call_13"])
        turns = data["decisions"] + data["recovery"]
        self.assertEqual(len(turns), 13)
        dialogue = record["conversation"]
        for turn in turns:
            ctx, target = turn["context"], turn["target"]
            i = int(target["call_id"].split("_")[1]) - 1
            self.assertEqual(ctx, prefix(dialogue, i))
            self.assertEqual(target, dialogue["messages"][2 * i + 1])
            self.assertEqual(parse(completion(assistant(target)), ctx), target)
        self.assertEqual(verify(data, spec), data)

    def test_training_only_regeneration_binds_every_target(self):
        spec = Lesson("objective", "coupled", 1)
        data = export(spec, strategy="hybrid")
        edit, = [d for d in data["decisions"] if d["target"]["name"] == "edit"]
        self.assertEqual(edit["target"]["arguments"]["action"]["op"], "gap")
        self.assertFalse(data["omitted"])
        self.assertFalse(data["recovery"])
        with self.assertRaises(ValueError):
            verify(data, spec)  # Different policy, same start.
        altered = deepcopy(data)
        altered["decisions"][0]["context"]["messages"].append(edit["target"])
        with self.assertRaisesRegex(ValueError, "demonstration changed"):
            verify(altered, spec, strategy="hybrid")
        with self.assertRaisesRegex(ValueError, "Unexpected hybrid dialogue"):
            export(spec, recorded=play(Lesson("telephoto", "focus", 0), "validation", DEFAULT))
        with patch("optics_gym.curriculum.tasks.reference", side_effect=AssertionError):
            with self.assertRaises(ValueError):
                export(Lesson("telephoto", "focus", 0))
            with self.assertRaises(ValueError):
                export(spec, strategy="scripted")

    def test_validation_default_and_order(self):
        output = selection()
        self.assertEqual(output["choice"], DEFAULT)
        a, b = (output["settings"][k] for k in ("hybrid", "polished"))
        for setting in (a, b):
            self.assertEqual((setting["met"], setting["admitted"], setting["unresolved"]), (11, 11, 1))
        self.assertLess(b["mean_worst_um"], a["mean_worst_um"])
        self.assertEqual(b["usage"]["work"] - a["usage"]["work"], 66)
        self.assertLess(_rank(a), _rank(b | {"met": 10}))
        self.assertLess(_rank(a), _rank(b | {"unavailable": 1}))
        self.assertLess(_rank(a), _rank(a | {"usage": b["usage"]}))
