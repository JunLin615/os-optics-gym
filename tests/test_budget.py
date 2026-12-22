from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from optics_gym import Action, Episode, Transition


class BudgetTests(unittest.TestCase):
    def assert_stopped(self, env, reason):
        self.assertEqual(env.terminal_reason, reason)
        final = env.observe()
        for attempt in (lambda: env.move_lens(105), env.submit):
            with self.assertRaises(RuntimeError):
                attempt()
        self.assertEqual(env.observe(), final)

    def test_exact_submission_limit_and_reset(self):
        env = Episode(attempt_limit=3)
        initial = env.observe()
        for cycle in range(3):
            self.assertEqual(env.observe().project_sha256, initial.project_sha256)
            self.assertEqual(env.observe().remaining_attempts, 3)
            self.assertEqual(env.observe().run.reset_index, cycle)
            self.assertIsNone(env.terminal_reason)
            results = [env.move_lens(120), env.move_lens(105), env.submit()]
            self.assertEqual([r.accepted for r in results], [False, True, True])
            self.assertEqual([r.observation.remaining_attempts for r in results], [2, 1, 0])
            for result in results:
                self.assertEqual(Transition.from_json(result.to_json()), result)
            self.assert_stopped(env, "submission")
            env.reset()

    def test_exhaustion_including_failed_and_no_op_edits(self):
        for z in (105, 100, 120):
            with self.subTest(position=z):
                env = Episode(attempt_limit=1)
                result = env.move_lens(z)
                self.assertEqual(result.accepted, z != 120)
                self.assertEqual(result.observation.remaining_attempts, 0)
                self.assertEqual(result.observation.lens_z_mm, 105 if z == 105 else 100)
                self.assert_stopped(env, "exhaustion")
                self.assertEqual(env.reset().remaining_attempts, 1)

    def test_unrecoverable_export_failure_costs_one_and_does_not_replace(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "private-path.json"
            path.write_text("keep", encoding="utf-8")
            for limit in (1, 3):
                env = Episode(attempt_limit=limit)
                original = env.project
                failure = env.submit(project_path=path)
                self.assertFalse(failure.accepted)
                self.assertEqual(failure.diagnostic, "project_write_failed")
                self.assertEqual(failure.observation.remaining_attempts, limit - 1)
                self.assertEqual(Transition.from_json(failure.to_json()), failure)
                self.assertNotIn(path.name, failure.to_json())
                self.assertEqual(path.read_text(encoding="utf-8"), "keep")
                self.assertEqual(env.project, original)
                self.assert_stopped(env, "unrecoverable_error")
                env.reset()
                self.assertTrue(env.submit().accepted)

    def test_budget_and_episode_isolation(self):
        a = Episode(attempt_limit=2)
        b = Episode(attempt_limit=4)
        start = b.observe()
        attempt = Action("move_lens", a.observe().identity, 105)
        with self.assertRaises(ValueError):
            b.step(attempt)
        with self.assertRaises(ValueError):
            b.move_lens(104.5)
        a.step(attempt)
        with self.assertRaises(ValueError):
            a.step(attempt)
        self.assertEqual(a.observe().remaining_attempts, 1)
        self.assertEqual(b.observe(), start)
        b.submit()
        self.assertEqual(b.observe().remaining_attempts, 3)
        a.reset()
        self.assert_stopped(b, "submission")

    def test_invalid_limits_and_forged_costs(self):
        for limit in (0, -1, 1.5, True, None, 2**63):
            with self.assertRaises(ValueError):
                Episode(attempt_limit=limit)
        step = Episode(attempt_limit=2).move_lens(105)
        for remaining in (0, 2, -1, True):
            with self.assertRaises(ValueError):
                replace(step, observation=replace(step.observation, remaining_attempts=remaining))
        with self.assertRaises(ValueError):
            replace(step, terminal_reason="exhaustion")

    def test_cli_never_exports_an_unsubmitted_project(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "submission.json"
            command = [sys.executable, "-m", "optics_gym", "--project", str(path), "--attempts"]
            failed = subprocess.run(command + ["2"], capture_output=True, text=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("exhaustion", failed.stdout)
            self.assertFalse(path.exists())
            subprocess.run(command + ["3"], check=True, capture_output=True)
            saved = json.loads(path.read_bytes())
            self.assertEqual(saved["components"][1]["nominal_pose"]["position_mm"][2], 105)
