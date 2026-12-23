from copy import deepcopy
from dataclasses import replace
import math
from types import SimpleNamespace
import unittest

import torch

from optics_gym.curriculum.tasks import Lesson
from optics_gym.dialogue import Conversation, request
from optics_gym.groups.objective import Batch, Choice, advantages, objective, reward, surrogate
from optics_gym.records import canonical


class BinaryModel(torch.nn.Module):
    """Log odds of option one. The third logit tests the mask."""

    def __init__(self, log_odds):
        super().__init__()
        self.scores = torch.nn.Parameter(torch.tensor([0., log_odds, 100.], dtype=torch.float64))

    def forward(self, tokens, **options):
        return SimpleNamespace(logits=self.scores[None, None, :])


class ClippedLoss(unittest.TestCase):
    zero = Choice((2,), (0, 1), 0, math.log(0.5))
    one = replace(zero, target=1)
    pair = Batch("toy", "binary", ((zero,), (one, one)), (0., 2.))

    def test_equal_trajectory_weights_and_first_update(self):
        model = BinaryModel(0.)
        opt = torch.optim.SGD(model.parameters(), lr=0.2)
        loss, stats = objective(model, self.pair)
        self.assertEqual(stats["advantages"], [-1., 1.])
        self.assertEqual(stats["ratios"], [[1.], [1., 1.]])
        self.assertEqual(stats["loss"], 0.)
        loss.backward()
        self.assertEqual(model.scores.grad.tolist(), [0.5, -0.5, 0.])
        opt.step()
        self.assertEqual(model.scores.detach().tolist(), [-0.1, 0.1, 100.])

    def test_both_clipping_directions_and_detrimental_changes(self):
        for x, expected, gradient in ((math.log(9), -0.2, 0.), (-math.log(9), 0.8, -0.18)):
            model = BinaryModel(x)
            loss, stats = objective(model, self.pair)
            self.assertAlmostEqual(loss.item(), expected)
            self.assertEqual(stats["outside"], 3)
            self.assertAlmostEqual(stats["ratios"][0][0], 0.2 if x > 0 else 1.8)
            self.assertAlmostEqual(stats["ratios"][1][0], 1.8 if x > 0 else 0.2)
            loss.backward()
            self.assertAlmostEqual(model.scores.grad[1].item(), gradient)
            self.assertEqual(model.scores.grad[2].item(), 0.)
        previous = torch.tensor([-0.5], requires_grad=True)
        loss, _ = surrogate(torch.tensor([-0.5], requires_grad=True), previous, 1.)
        loss.backward()
        self.assertIsNone(previous.grad)

    def test_ties_and_unusable_inputs(self):
        self.assertEqual(advantages([1., 1. + 1e-10]), [0., 0.])
        model = BinaryModel(0.3)
        loss, stats = objective(model, replace(self.pair, rewards=(-1., -1.)))
        loss.backward()
        self.assertEqual(stats["loss"], 0.)
        self.assertTrue(torch.equal(model.scores.grad, torch.zeros(3)))
        for rewards in ([0.], [1., math.inf]):
            with self.assertRaises(ValueError):
                advantages(rewards)
        for xs in ([], [0., 1.], [math.nan]):
            with self.assertRaises(ValueError):
                surrogate(torch.tensor(xs), torch.tensor([0.]), 1.)


class SubmissionCredit(unittest.TestCase):
    def play(self, first, *, work=3):
        with Conversation(Lesson("relay", "focus", 0), "train", policy="reward-control",
                          calls=2, work=work) as agent:
            if first == "edit":
                cmd = request(agent.view(), "edit", action={"op": "radius", "element": "L1",
                              "surface": "S1", "value": 0, "unit": "mm"})
                body = agent.step(cmd)["content"]
                self.assertEqual(body["error"], "invalid_edit")
                self.assertEqual(body["cost"], {"calls": 1, "work": 1})
            else:
                agent.step(request(agent.view(), first))
            if agent.view()["next_id"]:
                agent.step(request(agent.view(), "submit"))
            return agent.finish()

    def test_refusal_spends_work_and_last_unit_still_earns_submission(self):
        failed = self.play("edit", work=2)
        base = self.play("submit", work=2)
        self.assertEqual(failed["session"]["terminal"], "submission")
        self.assertEqual(failed["session"]["submitted"], base["session"]["submitted"])
        self.assertAlmostEqual(reward(base) - reward(failed), 0.1)
        ended = self.play("measure", work=1)
        self.assertEqual(ended["session"]["terminal"], "exhaustion")
        self.assertAlmostEqual(reward(ended), -1.1)

    def test_missing_or_thin_aperture_has_no_spot_credit(self):
        record = self.play("submit")
        original = canonical(record)
        for kind in ("missing", "thin"):
            test = deepcopy(record)
            reading = test["conversation"]["messages"][-1]["content"]["result"]
            if kind == "missing":
                reading["available"] = False
                reading["evidence"]["spots"][0]["rms_um"] = None
            else:
                reading["evidence"]["spots"][0]["rays_arrived"][-1] = 4689
            self.assertAlmostEqual(reward(test), -0.5 - 0.1 / 3)
        with self.assertRaises(ValueError):
            reward(record, work_price=-1)
        self.assertEqual(canonical(record), original)
        record["session"]["split"] = "validation"
        with self.assertRaisesRegex(ValueError, "training"):
            reward(record)
