from copy import deepcopy
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from optics_gym import checkpoint
from optics_gym.imaging.sources import search
from optics_gym.imaging.tasks import Spec
from optics_gym.records import canonical, digest
from optics_gym.rl.environment import PERCENT, Refinement, Weights
from optics_gym.rl.rollout import STEPS, TRAIN, checked_batch, parameters, rollout


class OpticalRolloutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = rollout()

    def test_replay_cpu_batch_and_trainer_math(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "training.json"
            checkpoint.save(path, self.record)
            saved = checkpoint.read(path)
            with self.assertRaises(FileExistsError):
                checkpoint.save(path, {})
            self.assertEqual(saved, checkpoint.read(path))
        self.assertIn("MIT License", saved["header"]["license"])
        self.assertNotIn("witness", canonical(saved))
        self.assertEqual(len(saved["steps"]), STEPS)
        with checked_batch(saved) as model, torch.no_grad():
            self.assertEqual(digest(parameters(model)), saved["header"]["policy"]["initial_sha256"])
            self.assertEqual(model.num_timesteps, len(TRAIN) * STEPS)
            self.assertTrue(model.rollout_buffer.full)
            self.assertEqual(model.device.type, "cpu")
            terminals, cutoffs = 0, 0
            for t, batch in enumerate(saved["steps"]):
                for lane, row in enumerate(batch):
                    obs = row["input"]
                    self.assertEqual(set(obs), {"lens", "spots", "mask", "budget", "history"})
                    tensors, _ = model.policy.obs_to_tensor({k: np.asarray(v, np.float32)
                                                             for k, v in obs.items()})
                    prob = model.policy.get_distribution(tensors).distribution.probs[0, row["action"]]
                    self.assertAlmostEqual(row["log_prob"], math.log(float(prob)), places=5)
                    self.assertAlmostEqual(row["value"], model.policy.predict_values(tensors).item(), places=5)
                    self.assertAlmostEqual(row["target_return"], row["advantage"] + row["value"], places=5)
                    self.assertAlmostEqual(row["reward"], sum(row["info"]["reward_terms"].values()), places=6)
                    done = row["terminated"] or row["truncated"]
                    self.assertEqual(done, row["reset"] is not None)
                    self.assertEqual(row["terminated"], row["action"] == 0)
                    prior = (saved["initial"][lane] if row["episode_start"]
                             else saved["steps"][t - 1][lane]["info"])
                    expected = {k: prior["reading"][k] for k in ("kit_node", "project_sha256")}
                    self.assertEqual(row["parent"], expected)
                    terminals += row["terminated"]
                    cutoffs += row["truncated"]
                    if row["action"]:
                        k = obs["lens"][0] / 15 * PERCENT[row["action"] - 1] / 100
                        self.assertAlmostEqual(row["info"]["control"]["value"], k, delta=1e-7)
                    else:
                        self.assertEqual(row["info"]["control"], {"op": "submit"})
                    adjusted = row["reward"]
                    after, _ = model.policy.obs_to_tensor({k: np.asarray(v, np.float32)
                                                           for k, v in row["after"].items()})
                    continuation = model.gamma * model.policy.predict_values(after).item()
                    if row["truncated"]:
                        adjusted += continuation
                    self.assertAlmostEqual(row["buffer_reward"], adjusted, places=5)
                    # With lambda=1 only a genuine submission omits the continuation.
                    if done or t == STEPS - 1:
                        target = row["reward"] + (0 if row["terminated"] else continuation)
                    else:
                        target = row["reward"] + model.gamma * saved["steps"][t + 1][lane]["target_return"]
                    self.assertAlmostEqual(row["target_return"], target, places=5)
                    if t == 0:
                        self.assertTrue(row["episode_start"])
                    if t < STEPS - 1:
                        following = saved["steps"][t + 1][lane]
                        self.assertEqual(following["episode_start"], done)
                        expected = saved["steps"][0][lane]["input"] if done else row["after"]
                        self.assertEqual(following["input"], expected)
            self.assertGreater(terminals, 0)
            self.assertGreater(cutoffs, 0)

    def test_reward_change_preserves_sampling_and_measurements(self):
        alternate = rollout(weights=Weights(0, 0, 0, 0))
        self.assertEqual(alternate["briefs"], self.record["briefs"])
        self.assertEqual(alternate["initial"], self.record["initial"])
        for old, new in zip(self.record["steps"], alternate["steps"], strict=True):
            for a, b in zip(old, new, strict=True):
                for key in ("input", "parent", "action", "log_prob", "value", "after", "reset"):
                    self.assertEqual(a[key], b[key])
                self.assertEqual(a["info"] | {"reward_terms": {}}, b["info"] | {"reward_terms": {}})
                self.assertEqual(b["reward"], 0)
        self.assertNotEqual(alternate["steps"][0][0]["reward"], self.record["steps"][0][0]["reward"])

    def test_evaluation_and_relabeling_fail_before_a_batch_is_exposed(self):
        header = self.record["header"]
        for changed in ({"split": "evaluation"}, {"sources": search("evaluation")["matches"]},
                        {"tasks": header["tasks"][::-1]}):
            other = self.record | {"header": header | changed}
            with patch("optics_gym.rl.rollout._capture", side_effect=AssertionError), \
                    self.assertRaisesRegex(ValueError, "training tasks"), checked_batch(other):
                self.fail("A different selection reached training")

        with Refinement(Spec("triplet", "refine", 0)) as held_out:
            obs, info = held_out.reset()
            bad = deepcopy(self.record)
            bad["briefs"][0] = held_out.brief()
            bad["initial"][0] = info
            bad["steps"][0][0]["input"] = {k: v.tolist() for k, v in obs.items()}
        with self.assertRaisesRegex(ValueError, "Rollout changed"), checked_batch(bad):
            self.fail("Relabeled evaluation data reached training")
