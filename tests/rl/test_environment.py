from decimal import localcontext
import unittest
from unittest.mock import patch

import gymnasium as gym
import numpy as np

from optics_gym.imaging.baseline import peak
from optics_gym.imaging.engine import check_measurement, measure
from optics_gym.imaging.tasks import Spec
from optics_gym.imaging.transcript import replay
from optics_gym.rl.adapter import training_batch
from optics_gym.rl.environment import CALLS, PERCENT, SUBMIT, VERSION, WORK, Refinement, Weights

GREEN = Spec("ramsden", "refine", 0)
BLUE = Spec("huygens", "refine", 1)
PROBE = PERCENT.index(82) + 1
STRONG = PERCENT.index(200) + 1


class RefinementTests(unittest.TestCase):
    def test_real_refusal_recovery_and_fixed_plane_submission(self):
        with Refinement(GREEN) as env:
            obs, info = env.reset(seed=7)
            self.assertTrue(env.observation_space.contains(obs))
            self.assertEqual(set(obs), {"lens", "spots", "budget", "mask", "history"})
            self.assertTrue(np.all(obs["history"][1:] == -1))
            self.assertEqual((obs["mask"][SUBMIT], obs["mask"][STRONG]), (1, 0))
            self.assertEqual(info["cost"], {"calls": 2, "work": 1})
            start = info["reading"]["project_sha256"]
            self.assertAlmostEqual(peak(info["reading"]["evidence"]), 301.081453, delta=1e-5)
            # Feedback and policy input are detached from the instrument.
            obs["history"][:] = 1
            info["reading"]["evidence"]["spots"].clear()
            obs, reward, done, cut, info = env.step(STRONG)
            self.assertFalse(done or cut or info["valid_action"])
            self.assertEqual(info["error"], "invalid_edit")
            self.assertEqual(info["cost"], {"calls": 2, "work": 2})
            self.assertEqual(info["reading"]["project_sha256"], start)
            self.assertEqual(obs["history"][PROBE], -1)
            self.assertAlmostEqual(reward, -0.27)
            obs, reward, done, cut, trial = env.step(np.int64(PROBE))
            self.assertFalse(done or cut)
            self.assertTrue(trial["valid_action"] and trial["reading"]["meets"])
            self.assertNotEqual(trial["reading"]["project_sha256"], start)
            self.assertAlmostEqual(peak(trial["reading"]["evidence"]), 4.72505253, delta=1e-5)
            self.assertAlmostEqual(reward, sum(trial["reward_terms"].values()))
            self.assertAlmostEqual(reward, obs["history"][PROBE] - obs["history"][0] - 0.02, places=6)
            final, reward, done, cut, submit = env.step(SUBMIT)
            self.assertTrue(done and not cut)
            self.assertFalse(final["mask"].any())
            self.assertEqual(submit["cost"], {"calls": 1, "work": 1})
            self.assertEqual(submit["remaining"], {"calls": 3, "work": 3})
            self.assertEqual(submit["reading"], trial["reading"])
            self.assertAlmostEqual(reward, 0.99)
            with self.assertRaises(gym.error.ResetNeeded):
                env.step(SUBMIT)
            saved = env.transcript()

        first = saved["steps"][0]["response"]["result"]["project"]
        self.assertEqual(saved["submitted"]["observations"], first["observations"])
        check_measurement(submit["reading"]["evidence"], measure(saved["submitted"]))
        replay(saved, GREEN, policy=VERSION, seed=GREEN.seed, calls=CALLS, work=WORK)

        with localcontext(prec=12), Refinement(GREEN, weights=Weights(0, 0, 0, 0)) as env:
            env.reset(seed=7)
            for action in (STRONG, PROBE, SUBMIT):
                self.assertEqual(env.step(action)[1], 0)
            self.assertEqual(env.transcript(), saved)

    def test_cutoff_is_not_a_submission_and_bad_indices_cannot_consume_work(self):
        with Refinement(GREEN) as env:
            with self.assertRaises(gym.error.ResetNeeded):
                env.step(SUBMIT)
            initial, _ = env.reset()
            for invalid in (True, -1, len(PERCENT) + 1, 1.0):
                with self.assertRaises(ValueError):
                    env.step(invalid)
            for i, action in enumerate((STRONG, 1, 3, PROBE)):
                obs, _, done, cut, info = env.step(action)
                self.assertFalse(done)
                self.assertEqual(cut, i == 3)
                self.assertEqual(info["remaining"], dict(calls=6 - 2 * i, work=6 - 2 * i))
            self.assertTrue(info["reading"]["meets"])
            self.assertEqual(info["terminal"], "exhaustion")
            self.assertEqual(info["reward_terms"]["success"], 0)
            self.assertFalse(obs["mask"].any())
            self.assertIsNone(env.transcript()["submitted"])
            again, _ = env.reset()
            for key in initial:
                np.testing.assert_array_equal(again[key], initial[key])

    def test_missing_or_clipped_spots_do_not_earn_credit(self):
        def bad_trace(project):
            evidence = measure(project)
            evidence["spots"][0]["rms_um"] = None
            return evidence

        with Refinement(GREEN) as env:
            env.reset()
            with patch("optics_gym.imaging.agent.measure", side_effect=bad_trace):
                obs, _, _, _, info = env.step(PROBE)
                self.assertEqual(obs["spots"].tolist(), [0] * 5)
                self.assertFalse(info["reading"]["meets"])
                self.assertLess(info["reward_terms"]["improvement"], 0)
            def clipped(project):
                evidence = measure(project)
                evidence["spots"][1]["rays_arrived"][-1] = 4689
                return evidence

            with patch("optics_gym.imaging.agent.measure", side_effect=clipped):
                obs, reward, done, cut, info = env.step(SUBMIT)
            self.assertTrue(done and not cut and info["reading"]["available"])
            self.assertEqual(obs["spots"][:3].tolist(), [1, 0, 0])
            self.assertAlmostEqual(reward, -0.01)

    def test_sb3_batch_resets_only_finished_lane(self):
        vec = training_batch([GREEN, BLUE])
        self.addCleanup(vec.close)
        obs = vec.reset()
        self.assertEqual(obs["lens"].shape, (2, 7))
        result, _, done, infos = vec.step(np.array([SUBMIT, PROBE]))
        self.assertEqual(done.tolist(), [True, False])
        self.assertFalse(infos[0]["TimeLimit.truncated"])
        self.assertFalse(infos[0]["terminal_observation"]["mask"].any())
        self.assertTrue(result["mask"][0, SUBMIT])
        self.assertEqual(infos[1]["remaining"], {"calls": 6, "work": 6})
        self.assertEqual(result["history"][0, PROBE], -1)
        self.assertGreater(result["history"][1, PROBE], 0)
        for _ in range(3):
            result, _, done, infos = vec.step(np.array([1, 2]))
        self.assertEqual(done.tolist(), [False, True])
        self.assertTrue(infos[1]["TimeLimit.truncated"])
        self.assertFalse(infos[1]["terminal_observation"]["budget"].any())
        np.testing.assert_array_equal(obs["budget"][1], result["budget"][1])

    def test_trusted_configuration(self):
        for task in (Spec("ramsden", "repair", 1), Spec("ramsden", "refine", 1, "probe")):
            with self.assertRaises(ValueError):
                Refinement(task)
        for bad in (float("nan"), -1, True, float("inf")):
            with self.assertRaises(ValueError):
                Weights(success=bad)
        for bad in ([], [GREEN] * 5, [GREEN, Spec("four", "refine", 0)]):
            with self.assertRaises(ValueError):
                training_batch(bad)
        with Refinement(GREEN) as env, self.assertRaises(ValueError):
            env.reset(options={"source": "triplet"})
