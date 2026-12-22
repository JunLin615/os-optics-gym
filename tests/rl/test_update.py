from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from stable_baselines3 import A2C
import torch

from optics_gym import checkpoint
from optics_gym.records import digest
from optics_gym.rl.rollout import rollout
from optics_gym.rl.update import load_policy, update


class OneUpdateTests(unittest.TestCase):
    def test_checked_step_and_numeric_reload(self):
        training = rollout()
        identity = digest(training)
        calls = []
        rms_step = torch.optim.RMSprop.step

        def verify_rmsprop(optimizer, *args, **kwargs):
            calls.append(optimizer)
            self.assertEqual(torch.get_num_threads(), 1)
            self.assertFalse(optimizer.state)
            group, = optimizer.param_groups
            self.assertEqual((group["momentum"], group["centered"], group["weight_decay"]), (0, False, 0))
            grads = [p.grad.detach() for p in group["params"]]
            norm = torch.linalg.vector_norm(torch.cat([g.flatten() for g in grads])).item()
            self.assertTrue(0 < norm <= 0.500001)
            # First RMSprop update, using the gradients after SB3 clipping.
            expected = []
            for p, g in zip(group["params"], grads, strict=True):
                rms = ((1. - group["alpha"]) * g.square()).sqrt()
                expected.append(p.detach() - group["lr"] * g / (rms + group["eps"]))
            result = rms_step(optimizer, *args, **kwargs)
            for p, ref in zip(group["params"], expected, strict=True):
                torch.testing.assert_close(p, ref, rtol=1e-5, atol=1e-7)
            return result

        with TemporaryDirectory() as directory:
            path = Path(directory) / "actor.json"
            with patch.object(torch.optim.RMSprop, "step", verify_rmsprop):
                actor, receipt = update(training, path, create=True)
            self.assertEqual(len(calls), 1)
            self.assertEqual((receipt["decisions"], receipt["updates"]), (8, 1))
            self.assertEqual(digest(training), identity)
            self.assertEqual(receipt["training_sha256"], identity)
            self.assertNotEqual(receipt["trained_sha256"], training["header"]["policy"]["initial_sha256"])
            self.assertGreater(receipt["mean_total_variation"], 0)
            self.assertFalse(actor.training)
            data = checkpoint.read(path)
            self.assertEqual(digest(data["tensors"]), receipt["trained_sha256"])
            self.assertEqual(digest(data), receipt["artifact_sha256"])
            loaded = load_policy(path, expected_sha256=receipt["artifact_sha256"])
            for k, value in actor.state_dict().items():
                self.assertTrue(torch.equal(loaded.state_dict()[k], value))
            data["tensors"]["action_net.bias"][0] += 0.1
            other = path.with_name("changed.json")
            checkpoint.save(other, data)
            with self.assertRaisesRegex(ValueError, "Unexpected policy identity"):
                load_policy(other, expected_sha256=receipt["artifact_sha256"])

            bad = deepcopy(training)
            bad["header"]["split"] = "evaluation"
            with patch.object(A2C, "train", side_effect=AssertionError), self.assertRaises(ValueError):
                update(bad, other, create=True)
            self.assertEqual(checkpoint.read(other), data)
