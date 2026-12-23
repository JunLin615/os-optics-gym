from copy import deepcopy
from dataclasses import replace
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from optics_gym.curriculum.tasks import Lesson
from optics_gym.dialogue import replay
from optics_gym.groups import Plan, assemble, frozen, member, sample, verify
from optics_gym.groups.objective import objective, prepare, reward
from optics_gym.imaging.history import History
from optics_gym.language import policy, rollout, sft
from optics_gym.records import canonical, digest


class OpticalGroups(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        root = Path(temp.name) / "experiment"
        cls.report = sft.fit(root)
        cls.directory = root / "trained"
        cls.policy = cls.report["trained"]
        cls.plan = Plan(Lesson("relay", "focus", 0), 31, 4)
        cls.group = sample(cls.plan, cls.directory, cls.policy)

    def test_regenerate_all_members_and_check_charges(self):
        saved = json.loads(canonical(self.group))
        same = verify(saved, self.plan, self.directory, self.policy)
        self.assertEqual(same, self.group)
        self.assertIsNot(same["attempts"][0]["record"], saved["attempts"][0]["record"])
        self.assertEqual(self.plan.streams, (2535788813, 2025812515, 3129987203, 4210634337))
        self.assertEqual(self.plan.streams, replace(self.plan, size=6).streams[:4])
        starts, terminals, ends = set(), [], []
        for seed, item in zip(self.plan.streams, same["attempts"], strict=True):
            data = item["record"]
            session = data["session"]
            self.assertEqual(item["record_sha256"], digest(data))
            self.assertEqual(session["seed"], seed)
            self.assertEqual(session["terminal"], "submission")
            self.assertEqual(session["limits"], {"calls": 20, "work": 26})
            starts.add(digest(data["conversation"]["messages"][0]["content"]["brief"]))
            terminals.append(digest(session["submitted"]))
            readings = data["conversation"]["messages"][-1]["content"]["result"]
            self.assertEqual(readings["project_sha256"], terminals[-1])
            self.assertEqual(readings["meets"], item["result"]["outcome"]["meets"])
            ends.append(readings["meets"])
            remain = dict(session["limits"])
            for message in data["conversation"]["messages"][2::2]:
                reply = message["content"]
                for key, cost in reply["cost"].items():
                    remain[key] -= cost
                    self.assertEqual(remain[key], reply["observation"]["remaining"][key])
            for d in item["decisions"]:
                self.assertTrue(d["choices"])
                for choice in d["choices"]:
                    self.assertTrue(0 < math.exp(choice["logp"]) < 1)
                    self.assertIn(d["tokens"][choice["position"]], choice["allowed"])
        self.assertEqual(len(starts), 1)
        self.assertIn(True, ends)
        self.assertIn(False, ends)
        self.assertGreater(len(set(terminals)), 1)
        self.assertNotIn("reward", self.group)

    def test_causal_training_choices_and_repricing(self):
        original = canonical(self.group)
        torch.manual_seed(572)
        saved_state = torch.get_rng_state()
        batch = prepare(self.group, self.plan, self.directory, self.policy)
        other = prepare(self.group, self.plan, self.directory, self.policy, work_price=0.)
        self.assertTrue(torch.equal(torch.get_rng_state(), saved_state))
        self.assertEqual(batch.group_sha256, digest(self.group))
        self.assertEqual(other.paths, batch.paths)
        self.assertNotEqual(batch.rewards, other.rewards)
        # Slots 1 and 3 obtained the same good Kit fit. Only one submitted it.
        self.assertLess(batch.rewards[1], batch.rewards[3])
        self.assertAlmostEqual(batch.rewards[0], 1.5 + 7.5 / (15 + 5.28534465) - 0.4 / 26)
        for attempt, path in zip(self.group["attempts"], batch.paths, strict=True):
            self.assertEqual(len(path), attempt["result"]["sampled"])
            observed = iter(path)
            for event in attempt["decisions"]:
                for branch in event["choices"]:
                    choice = next(observed)
                    j = branch["position"]
                    self.assertEqual(list(choice.prefix), event["prompt"] + event["tokens"][:j])
                    self.assertEqual(choice.target, event["tokens"][j])
        model, _, _, _ = policy.restore(self.directory, self.policy)
        loss, stats = objective(model, batch)
        for path in stats["ratios"]:
            for ratio in path:
                self.assertAlmostEqual(ratio, 1., delta=2e-6)
        self.assertAlmostEqual(loss.item(), 0., delta=2e-6)
        loss.backward()
        self.assertGreater(model.lm_head.weight.grad.norm().item(), 0.)
        self.assertEqual(canonical(self.group), original)

    def test_paid_fit_without_a_saved_candidate(self):
        commit = History.commit

        def fail_after_root(tree, project):
            if tree.branches:
                raise OSError("Cannot save candidate")
            return commit(tree, project)

        plan = replace(self.plan, size=2)
        with patch.object(History, "commit", fail_after_root):
            saved = sample(plan, self.directory, self.policy)
            item = saved["attempts"][1]
            record = item["record"]
            self.assertEqual(record["session"]["terminal"], "unrecoverable_error")
            self.assertIsNone(record["session"]["submitted"])
            last = record["conversation"]["messages"][-1]
            self.assertEqual(last["name"], "optimize")
            self.assertIsNone(last["content"]["result"])
            cost = item["result"]["usage"]
            self.assertEqual((cost["calls"], cost["work"], cost["failed_calls"]), (2, 16, 1))
            self.assertEqual((cost["aperture"], cost["failed_reservations"], cost["kit_trials"]),
                             (1, 15, 0))
            self.assertAlmostEqual(reward(record), -1. - 0.1 * 16 / 26 - 0.1 / 20)
            batch = prepare(saved, plan, self.directory, self.policy)
            self.assertEqual(batch.rewards[1], reward(record))
            self.assertEqual(len(batch.paths[1]), 1)
        # A transient failure that cannot be regenerated must not train.
        with self.assertRaisesRegex(ValueError, "Regenerated"):
            prepare(saved, plan, self.directory, self.policy)

    def test_independent_slot_and_model_free_rollback(self):
        decoder = frozen(self.directory, self.policy)
        torch.manual_seed(92)
        for slot in (1, 0, 1):
            item = member(decoder, self.plan, slot)
            self.assertEqual(item, self.group["attempts"][slot])
        record = item["record"]
        self.assertIn("rollback", [x["name"] for x in record["conversation"]["messages"][1::2]])
        original = record["conversation"]["messages"][0]["content"]["brief"]["initial"]
        self.assertEqual(record["session"]["submitted"], original)
        with patch("optics_gym.language.decode.Decoder.sample", side_effect=AssertionError):
            checked = replay(record, self.plan.lesson, "train", **rollout.options(
                self.policy, self.plan.streams[1]))
        self.assertEqual(checked, record)
        item["record"]["session"]["submitted"]["observations"].clear()
        self.assertTrue(self.group["attempts"][1]["record"]["session"]["submitted"]["observations"])
        decoder.model.train()
        with self.assertRaisesRegex(ValueError, "Freeze"):
            member(decoder, self.plan, 2)
        with self.assertRaisesRegex(ValueError, "slot"):
            member(decoder, self.plan, -1)

    def test_training_boundary_and_mixed_attempts(self):
        with patch("optics_gym.curriculum.tasks.reference", side_effect=AssertionError):
            for name in ("telephoto", "retrofocus", "symmetric"):
                with self.assertRaises(ValueError):
                    Plan(Lesson(name, "repair", 0), 31, 4)
        for size in (1, True, 9):
            with self.assertRaises(ValueError):
                replace(self.plan, size=size)
        attempts = self.group["attempts"]
        for changed in (attempts[:-1], attempts[::-1], [attempts[0]] * 4,
                        [attempts[0] | {"policy": self.report["initial"]}] + attempts[1:]):
            with self.assertRaises(ValueError):
                assemble(self.plan, self.policy, changed)
        with self.assertRaises(ValueError):
            verify(self.group, self.plan, self.directory, self.report["initial"])
        with self.assertRaises(ValueError):
            sample(self.plan, self.directory, self.report["initial"])

    def test_reject_altered_action_probability_and_rehashed_optics(self):
        for field in ("logp", "optics"):
            changed = deepcopy(self.group)
            first = changed["attempts"][0]
            if field == "logp":
                first["decisions"][0]["choices"][0]["logp"] = -99.
            else:
                result = first["record"]["conversation"]["messages"][-1]["content"]["result"]
                result["evidence"]["spots"][0]["rms_um"] = 0.
                first["record_sha256"] = digest(first["record"])
            with self.assertRaisesRegex(ValueError, "Regenerated"):
                verify(changed, self.plan, self.directory, self.policy)
