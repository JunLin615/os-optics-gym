from copy import deepcopy
from hashlib import sha256
import json
import unittest
from unittest.mock import patch

from optics_gym.curriculum.tasks import Lesson
from optics_gym.dialogue.client import prefix
from optics_gym.dialogue.export import export, verify
from optics_gym.dialogue.qwen import END, assistant, completion, messages, parse, render
from optics_gym.dialogue.scripted import example
from optics_gym.records import canonical, digest


class ExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = Lesson("relay", "focus", 0)
        cls.record = example(cls.spec, "train")
        cls.data = export(cls.spec, recorded=json.loads(canonical(cls.record)))

    def test_only_causal_decisions_and_no_rejected_targets(self):
        fresh = verify(json.loads(canonical(self.data)), self.spec)
        self.assertEqual(fresh["record_sha256"], digest(self.record))
        self.assertIn("MIT License", fresh["source"]["license"])
        conversation = self.record["conversation"]
        decisions = fresh["decisions"]
        self.assertEqual(len(decisions), 13)
        ids = [d["target"]["call_id"] for d in decisions]
        self.assertNotIn("call_3", ids)
        self.assertEqual(ids[-1], "call_14")
        for sample in decisions:
            view = sample["context"]
            target = sample["target"]
            i = int(target["call_id"][5:]) - 1
            self.assertEqual(view, prefix(conversation, i))
            self.assertEqual(target, conversation["messages"][2 * i + 1])
            self.assertEqual(view["next_id"], target["call_id"])
            self.assertEqual(target["cursor"], view["state"]["cursor"])
            for private in ("origin", "witness", "session", "submitted", "changes", "reasoning", "split"):
                self.assertNotIn(private, canonical(sample).split('"'))
            token_text = completion(assistant(target))
            self.assertEqual(parse(token_text, view), target)
            prompt = render(messages(view))
            self.assertTrue(prompt.endswith("<|im_start|>assistant\n"))
            self.assertEqual(prompt, render(messages(json.loads(canonical(view)))))
        recovery = decisions[2]["context"]
        self.assertEqual(recovery["next_id"], "call_4")
        self.assertEqual(recovery["messages"][-1]["content"]["error"], "invalid_edit")
        self.assertNotIn("113.921385", render(messages(recovery)))
        self.assertNotIn("3.04651083", render(messages(recovery)))

    def test_training_source_and_complete_content_are_checked(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            export(Lesson("telephoto", "focus", 0))
        with self.assertRaisesRegex(ValueError, "analysis"):
            export(Lesson("objective", "coupled", 0))
        held = example(Lesson("telephoto", "focus", 0), "validation")
        held["session"].update(split="train", spec=self.record["session"]["spec"])
        with self.assertRaisesRegex(ValueError, "source"):
            export(self.spec, recorded=held)
        with self.assertRaises(ValueError):
            verify(self.data | {"split": "validation"}, self.spec)
        # Use the real fresh training record again for each isolated corruption.
        with patch("optics_gym.dialogue.export.example", return_value=self.record):
            for fault in ("future", "private", "action", "identity", "charge"):
                data = deepcopy(self.data)
                first = data["decisions"][0]
                if fault == "future":
                    first["context"]["messages"].append(self.record["conversation"]["messages"][-1])
                elif fault == "private":
                    first["target"]["reasoning"] = "extra text"
                elif fault == "action":
                    first["target"]["name"] = "submit"
                elif fault == "identity":
                    data["source"]["license"] = ""
                else:
                    data["decisions"][1]["context"]["messages"][-1]["content"]["cost"]["work"] = 0
                with self.subTest(fault=fault), self.assertRaisesRegex(ValueError, "Changed training"):
                    verify(data, self.spec)

    def test_template_matches_pinned_offline_example(self):
        chat = [{"role": "system", "content": "Issue one optical command."},
                {"role": "user", "content": "Edge spot 24 µm."},
                assistant({"name": "edit", "arguments": {"action": {
                    "op": "curvature", "unit": "1/mm", "element": "L1", "surface": "S1", "value": 0.01}}}),
                {"role": "tool", "content": '{"id":"call_1","ok":true}'}]
        target = assistant({"name": "measure", "arguments": {}})
        text = render(chat) + completion(target) + "\n"
        self.assertEqual(sha256(text.encode("utf-8")).hexdigest(),
                         "90e9c906ae18f8c04d8ad296a3f6142be03cf1a428d8690d0c2491276a630dc2")
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            render(chat[:-1])

    def test_one_complete_call_and_matching_replies(self):
        decision = self.data["decisions"][2]
        text = completion(assistant(decision["target"]))
        view = decision["context"]
        self.assertEqual(parse(text.removesuffix(END), view), decision["target"])
        for invalid in ("", "rationale" + text, text + text, text[:-3],
                        text.replace('"edit"', '"unknown"'), text.replace('"name":', '"name":"edit","name":'),
                        text.replace("0.0091315", "NaN")):
            with self.assertRaises(ValueError):
                parse(invalid, view)
        wrong = deepcopy(view)
        wrong["messages"][-1]["call_id"] = "foreign"
        with self.assertRaisesRegex(ValueError, "Wrong tool reply"):
            messages(wrong)
