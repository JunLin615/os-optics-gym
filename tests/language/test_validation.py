from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from optics_gym.curriculum.tasks import LEVELS, Lesson
from optics_gym.dialogue import qwen
from optics_gym.dialogue.client import prefix
from optics_gym.hybrid import LIMITS
from optics_gym.language import decode, rollout, sft, validation
from optics_gym.language.batches import prompt
from optics_gym.records import digest


class GeneratedCalls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.directory = Path(temp.name) / "experiment"
        sft.fit(cls.directory)
        cls.models = decode.pair(cls.directory)
        cls.lessons = tuple(Lesson("telephoto", level, 0) for level in LEVELS)
        cls.panel = validation.compare(cls.models, cls.lessons)

    def test_reloaded_generation_native_replay_and_fixed_caps(self):
        fresh = decode.pair(self.directory)
        self.assertEqual(validation.compare(fresh, self.lessons, saved=self.panel), self.panel)
        self.assertEqual(len({c["seed"] for c in self.panel["cases"]}), 6)
        for name, stats in self.panel["summary"].items():
            self.assertEqual(stats["greedy"], 3)
            self.assertEqual(stats["submissions"], 6)
            self.assertEqual(stats["generated_calls"] + stats["host_calls"], stats["charges"]["calls"])
            self.assertGreater(stats["sampled"], 0)
            self.assertLess(stats["sampled"], stats["tokens"])
        for case in self.panel["cases"]:
            starts = set()
            for name, item in case["runs"].items():
                record = item["record"]
                session = record["session"]
                self.assertEqual(session["split"], "validation")
                self.assertEqual(session["seed"], case["seed"])
                self.assertEqual(session["limits"], {"calls": 20, "work": 26})
                self.assertEqual(session["policy"], "qwen-menu-v1:" + fresh[name].identity)
                starts.add((session["brief_sha256"], digest(item["decisions"][0]["prompt"])))
                state = record["conversation"]["state"]
                self.assertEqual(state["project_sha256"], digest(session["submitted"]))
                for key in ("calls", "work"):
                    self.assertEqual(state["remaining"][key] + item["result"]["usage"][key], LIMITS[key])
                if case["greedy"]:
                    free = case["greedy"][name]
                    self.assertEqual(free["prompt_sha256"], digest(item["decisions"][0]["prompt"]))
                    self.assertLessEqual(len(free["tokens"]), fresh[name].window.action)
                    self.assertEqual(free["text"], fresh[name].codec.decode(free["tokens"]))
                    if free["parsed"] is None:
                        with self.assertRaises(ValueError):
                            qwen.parse(free["text"], validation.first_view(item))
            self.assertEqual(len(starts), 1)

    @torch.no_grad()
    def test_public_prefix_and_independent_token_probabilities(self):
        edits, fits = 0, 0
        for case in self.panel["cases"]:
            for name, item in case["runs"].items():
                decoder = self.models[name]
                dialog = item["record"]["conversation"]
                events = {d["call_id"]: d for d in item["decisions"]}
                for i, command in enumerate(dialog["messages"][1::2]):
                    if command["call_id"] not in events:
                        self.assertIn(command["name"], ("measure", "paraxial", "submit"))
                        continue
                    edits += command["name"] == "edit"
                    fits += command["name"] == "optimize"
                    trace = events[command["call_id"]]
                    view = prefix(dialog, i)
                    ids, dropped = prompt(view, decoder.codec, decoder.window)
                    self.assertEqual((ids, dropped), (trace["prompt"], trace["dropped"]))
                    tokens = trace["tokens"]
                    self.assertEqual(qwen.parse(decoder.codec.decode(tokens), view), command)
                    allowed = [decoder.codec.encode(qwen.completion(qwen.assistant(a)))
                               for a in rollout.menu(view)]
                    self.assertIn(tokens, allowed)
                    logits = decoder.model(torch.tensor([ids + tokens]), use_cache=False).logits[0]
                    branches = {c["position"]: c for c in trace["choices"]}
                    for j, token in enumerate(tokens):
                        legal = sorted({a[j] for a in allowed if a[:j] == tokens[:j]})
                        if len(legal) == 1:
                            self.assertNotIn(j, branches)
                        else:
                            self.assertEqual(branches[j]["allowed"], legal)
                            scores = logits[len(ids) + j - 1].double()
                            score = scores[token] - torch.logsumexp(scores[legal], 0)
                            self.assertAlmostEqual(branches[j]["logp"], score.item(), delta=2e-6)
        self.assertGreater(edits, 0)
        self.assertGreater(fits, 0)

    def test_reject_wrong_policy_changed_measurements_and_altered_choices(self):
        case = self.panel["cases"][0]
        saved, seed = case["runs"]["trained"], case["seed"]
        lesson = Lesson(**case["lesson"])
        trained = self.models["trained"]
        with self.assertRaisesRegex(ValueError, "Wrong policy"):
            rollout.check(saved, self.models["initial"], lesson, "validation", seed)
        changed = deepcopy(saved)
        changed["record"]["conversation"]["messages"][-1]["content"]["result"]["meets"] = None
        with self.assertRaisesRegex(ValueError, "Unexpected dialogue"):
            rollout.check(changed, trained, lesson, "validation", seed)
        changed = deepcopy(saved)
        changed["decisions"][0]["choices"][0]["logp"] = 0.
        with self.assertRaisesRegex(ValueError, "Changed generated"):
            rollout.check(changed, trained, lesson, "validation", seed)
