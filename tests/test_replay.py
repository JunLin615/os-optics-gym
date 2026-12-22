import json
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from optics_gym import Episode, Trajectory
from optics_gym.records import digest


def run_focus(*, direct=False, limit=4):
    env = Episode(seed=109, attempt_limit=limit, kit_node="start")
    if not direct:
        env.move_lens(120)
    env.move_lens(105, result_kit_node="focus")
    if not env.terminal_reason:
        env.submit()
    return env


def rehash(document):
    document["sha256"] = digest({k: v for k, v in document.items() if k != "sha256"})
    return document


class ReplayTests(unittest.TestCase):
    def test_same_native_design_different_histories(self):
        direct = run_focus(direct=True)
        recovery = run_focus()
        self.assertEqual(direct.project, recovery.project)
        self.assertEqual(direct.observe().remaining_attempts, 2)
        self.assertEqual(recovery.observe().remaining_attempts, 1)
        a, b = Trajectory(direct.history), Trajectory(recovery.history)
        self.assertNotEqual(a.identity, b.identity)
        for trace in (a, b):
            replayed = Trajectory.from_json(trace.to_json()).replay(expected_sha256=trace.identity)
            self.assertEqual(replayed.history, trace.steps)
            self.assertEqual(replayed.project, direct.project)
            self.assertEqual(Trajectory(replayed.history).to_json(), trace.to_json())
        with self.assertRaisesRegex(ValueError, "identity"):
            a.replay(expected_sha256=b.identity)

    def test_replay_after_reset_and_exhaustion(self):
        env = run_focus(limit=2)
        saved = Trajectory(env.history)
        self.assertEqual(saved.replay().terminal_reason, "exhaustion")
        env.reset()
        self.assertEqual(env.history, ())
        with self.assertRaises(ValueError):
            Trajectory(env.history)
        env.move_lens(99)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            Trajectory(env.history)
        env.submit()
        self.assertEqual(Trajectory(env.history).replay().history, env.history)
        self.assertEqual(saved.replay().observe().lens_z_mm, 105)

    def test_error_replay_is_side_effect_free(self):
        with TemporaryDirectory() as directory:
            target = Path(directory) / "existing.json"
            target.write_text("keep")
            env = Episode(attempt_limit=1)
            env.submit(project_path=target)
            saved = Trajectory(env.history)
            self.assertNotIn(str(target), saved.to_json())
        # The original directory no longer exists and is not needed.
        replayed = Trajectory.from_json(saved.to_json()).replay()
        self.assertEqual(replayed.terminal_reason, "unrecoverable_error")
        self.assertEqual(replayed.history, env.history)
        self.assertEqual(replayed.observe().remaining_attempts, 0)

    def test_reject_unknown_tool_even_when_the_action_binds_the_new_context(self):
        env = Episode()
        step = env.submit()
        run = replace(step.before.run, tool_version="gym-rail@100")
        before = replace(step.before, run=run)
        changed = replace(step, before=before, observation=replace(step.observation, run=run),
                          action=replace(step.action, expected_observation=before.identity))
        with self.assertRaisesRegex(ValueError, "Starting observation"):
            Trajectory.from_json(Trajectory((changed,)).to_json()).replay()

    def test_reject_reordered_missing_and_extra_steps_even_with_new_checksum(self):
        trace = Trajectory(run_focus().history)
        for indices in ([], [1, 2], [0, 2], [0, 1], [0, 0, 1, 2], [1, 0, 2], [0, 1, 2, 2]):
            with self.subTest(order=indices):
                data = trace.to_dict()
                data["steps"] = [data["steps"][i] for i in indices]
                with self.assertRaises(ValueError):
                    Trajectory.from_dict(rehash(data)).replay()

    def test_reject_changed_action_budget_diagnostic_and_schema(self):
        trace = Trajectory(run_focus().history)
        for key, value in [("remaining_attempts", 1), ("index", 42), ("schema", "v99")]:
            data = trace.to_dict()
            data["steps"][0]["observation"][key] = value
            with self.assertRaises(ValueError):
                Trajectory.from_dict(rehash(data)).replay()
        data = trace.to_dict()
        data["steps"][0]["diagnostic"] = "submitted"
        with self.assertRaises(ValueError):
            Trajectory.from_dict(rehash(data))
        data = trace.to_dict()
        data["steps"][0]["action"]["z_mm"] = 121  # A different, still-rejected edit.
        with self.assertRaisesRegex(ValueError, "checksum"):
            Trajectory.from_dict(data)
        with self.assertRaisesRegex(ValueError, "identity"):
            Trajectory.from_dict(rehash(data)).replay(expected_sha256=trace.identity)
        with self.assertRaises(ValueError):
            Trajectory.from_json('{"steps":[],' + trace.to_json()[1:])
        for patch in ({"schema": "gym.trajectory.v2"}, {"extra": 1}, {"steps": None}):
            with self.assertRaises(ValueError):
                Trajectory.from_dict(rehash(trace.to_dict() | patch))

    def test_recompute_native_project_instead_of_trusting_a_valid_chain(self):
        # Even a coherent new digest cannot make a fabricated Project the edit's result.
        first, last = run_focus(direct=True).history
        forged = replace(first.observation, project_sha256="a" * 64)
        altered = Trajectory((
            replace(first, observation=forged),
            replace(last, before=forged, action=replace(last.action, expected_observation=forged.identity),
                    observation=replace(last.observation, project_sha256=forged.project_sha256)),
        ))
        with self.assertRaisesRegex(ValueError, "Replay mismatch at decision 1"):
            Trajectory.from_json(altered.to_json()).replay()

    def test_cli_save_replay_and_tamper(self):
        with TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.json"
            args = [sys.executable, "-m", "optics_gym"]
            subprocess.run(args + ["--trajectory", str(trace)], check=True, capture_output=True)
            data = json.loads(trace.read_bytes())
            existing = subprocess.run(args + ["--trajectory", str(trace)], capture_output=True)
            self.assertNotEqual(existing.returncode, 0)
            self.assertEqual(json.loads(trace.read_bytes()), data)
            run = subprocess.run(args + ["--replay", str(trace), "--expected-sha256", data["sha256"]],
                                 check=True, capture_output=True, text=True)
            self.assertIn("Verified 3 decisions", run.stdout)
            data["steps"].pop(0)
            trace.write_text(json.dumps(data), encoding="utf-8")
            run = subprocess.run(args + ["--replay", str(trace)], capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0)
            self.assertNotIn("Verified", run.stdout)
