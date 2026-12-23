from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from optics_gym.checkpoint import read
from optics_gym.groups import train
from optics_gym.groups.objective import objective, prepare
from optics_gym.language import policy, sft, validation
from optics_gym.records import digest


class OpticalLearning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        root = Path(temp.name)
        cls.start = root / "sft"
        cls.output = root / "fit"
        cls.sft = sft.fit(cls.start)
        cls.plans = tuple(replace(p, size=2) for p in train.PLANS[:2])
        with patch.object(validation, "compare", side_effect=AssertionError):
            cls.report = train.fit(cls.start, cls.output, cls.plans)

    def test_repeat_and_empty_plans_refused_before_sampling(self):
        for plans in ((), self.plans * 2):
            with self.assertRaises(ValueError):
                train.fit(self.start, self.output / "invalid", plans)
            self.assertFalse((self.output / "invalid").exists())

    def test_chained_checkpoints_and_exact_charge(self):
        self.assertEqual(self.report, read(self.output / "training.json"))
        self.assertEqual(self.report["sft"], self.sft["trained"])
        previous = self.sft["trained"]
        for i, row in enumerate(self.report["groups"]):
            group = read(self.output / f"group-{i}.json")
            self.assertEqual(digest(group), row["group_sha256"])
            self.assertEqual(group["policy"], previous)
            self.assertEqual(row["parent"], previous)
            self.assertEqual(group["plan"], row["plan"])
            self.assertNotIn("rewards", group)
            charges = row["charges"]
            for k in ("work", "calls"):
                spent = sum(a["record"]["session"]["limits"][k]
                            - a["record"]["conversation"]["state"]["remaining"][k]
                            for a in group["attempts"])
                self.assertEqual(charges[k], spent)
            _, _, _, recipe = policy.restore(self.output / f"policy-{i}", row["policy"])
            self.assertEqual(recipe["group_sha256"], digest(group))
            self.assertEqual(recipe["parent"], previous)
            self.assertEqual(row["updates"], len(recipe["steps"]))
            previous = row["policy"]
        self.assertEqual(self.report["groups"][0]["updates"], 2)
        self.assertEqual(self.report["groups"][0]["charges"]["work"], 21)
        self.assertEqual(len(self.report["groups"]), 2)

    def test_two_gradient_passes_ties_and_stale_policy(self):
        root, key = train.starting_point(self.start)
        group = read(self.output / "group-0.json")
        batch = prepare(group, self.plans[0], root, key)
        model, _, _, _ = policy.restore(root, key)
        final = self.report["groups"][0]["policy"]
        updated, _, _, recipe = policy.restore(self.output / "policy-0", final)
        self.assertEqual(recipe["rewards"], list(batch.rewards))
        self.assertEqual(len(recipe["steps"]), 2)
        for item in recipe["steps"]:
            loss, stats = objective(model, batch)
            self.assertEqual(item["ratios"], stats["ratios"])
            self.assertGreater(item["gradient_l2"], 0.)
            gradients = torch.autograd.grad(loss, tuple(model.parameters()))
            with torch.no_grad():
                for parameter, g in zip(model.parameters(), gradients, strict=True):
                    parameter.add_(g, alpha=-0.03)
        for expected, actual in zip(model.parameters(), updated.parameters(), strict=True):
            self.assertTrue(torch.equal(actual, expected))
        tied = replace(batch, rewards=(1., 1.))
        path = self.output / "tied"
        with self.assertRaisesRegex(ValueError, "Stale"):
            train.learn(root, self.sft["initial"], tied, path)
        first, second = batch.paths
        wrong = (replace(first[0], old_logp=first[0].old_logp - 0.1),) + first[1:]
        with self.assertRaisesRegex(ValueError, "behavior probabilities"):
            train.learn(root, key, replace(batch, paths=(wrong, second)), path)
        with patch.object(torch.optim.SGD, "step", side_effect=AssertionError):
            new = train.learn(root, key, tied, path)
        self.assertEqual(read(path / "manifest.json")["files"], read(root / "manifest.json")["files"])
        self.assertEqual(policy.restore(path, new)[3]["steps"], [])

    def test_repriced_verified_attempts_bind_the_actual_work_price(self):
        root, key = train.starting_point(self.start)
        original = read(self.output / "policy-0/manifest.json")["provenance"]
        group = read(self.output / "group-0.json")
        batch = prepare(group, self.plans[0], root, key, work_price=0.)
        path = self.output / "unpriced"
        identity = train.learn(root, key, batch, path)
        _, _, _, recipe = policy.restore(path, identity)
        self.assertEqual(original["work_price"], 0.1)
        self.assertEqual(recipe["work_price"], 0.)
        self.assertEqual(recipe["group_sha256"], original["group_sha256"])
        self.assertEqual(recipe["group_sha256"], digest(group))
        for i, units in enumerate((4, 17)):
            self.assertAlmostEqual(recipe["rewards"][i] - original["rewards"][i], 0.1 * units / 26)

    def test_validation_after_training_with_frozen_endpoints(self):
        before = digest(read(self.output / "training.json"))
        with patch.object(torch.optim.SGD, "step", side_effect=AssertionError):
            panel = train.validate(self.start, self.output, validation.LESSONS[:1])
        self.assertEqual(digest(read(self.output / "training.json")), before)
        self.assertEqual(panel, read(self.output / "validation.json"))
        self.assertEqual(len(panel["cases"]), 2)
        for case in panel["cases"]:
            self.assertEqual(case["runs"]["sft"]["policy"], self.sft["trained"])
            self.assertEqual(case["runs"]["grpo"]["policy"], self.report["groups"][-1]["policy"])
            for item in case["runs"].values():
                self.assertEqual(item["record"]["session"]["split"], "validation")
                self.assertEqual(item["record"]["session"]["seed"], case["seed"])
                self.assertNotIn("rewards", item)
        with self.assertRaises(FileExistsError):
            train.fit(self.start, self.output, self.plans)
