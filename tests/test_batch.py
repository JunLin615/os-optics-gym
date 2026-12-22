from itertools import permutations
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from optics_gym import Batch, Episode, Rollout, Trajectory, Variant, recorded, run_batch
from optics_gym.batch import example_requests
from optics_gym.project import FAMILIES
from optics_gym.records import digest
from optics_gym.rollouts import POLICY


class BatchTests(unittest.TestCase):
    def test_order_independent_and_equal_to_isolated_execution(self):
        requests = example_requests()
        batch = run_batch(requests)
        self.assertEqual(batch.to_json(), run_batch(reversed(requests)).to_json())
        subset = [requests[0], requests[1], requests[-1]]
        expected = run_batch(subset).to_json()
        for order in permutations(subset):
            self.assertEqual(run_batch(order).to_json(), expected)
        by_request = {Rollout.from_trace(t): t for t in batch.traces}
        self.assertEqual(set(by_request), set(requests))
        for request in requests:
            self.assertEqual(Rollout.from_json(request.to_json()), request)
            self.assertEqual(by_request[request], request.execute())
        restored = Batch.from_json(batch.to_json())
        episodes = restored.replay(expected_sha256=batch.identity)
        self.assertEqual([env.history for env in episodes], [trace.steps for trace in batch.traces])
        second = episodes[1].observe()
        episodes[0].reset()
        self.assertEqual(episodes[1].observe(), second)
        self.assertEqual(restored.to_json(), batch.to_json())

    def test_seed_drives_actions_and_each_budget_is_local(self):
        variant = Variant.create("green-focus", 0)
        requests = [Rollout(variant, seed, limit) for seed, limit in [(0, 1), (0, 3), (0, 8), (1, 8)]]
        short, recovery, first, second = (r.execute() for r in requests)
        self.assertEqual(len(short.steps), 1)
        self.assertEqual(short.steps[0].action.kind, "submit")
        self.assertEqual([s.before.lens_z_mm for s in recovery.steps], [103, 107, 103])
        self.assertEqual(recovery.steps[-1].observation.remaining_attempts, 0)
        self.assertNotEqual(first.steps[0].action.z_mm, second.steps[0].action.z_mm)
        self.assertEqual(first.steps[-1].observation.remaining_attempts, 3)
        self.assertEqual(set(run_batch(requests).traces), {short, recovery, first, second})

    def test_search_submits_best_measured_spot_without_overspending(self):
        for family in FAMILIES:
            for seed in range(15):
                for limit in (2, 3, 8):
                    variant = Variant.create(family.name, seed)
                    trace = Rollout(variant, 0, limit).execute()
                    end = trace.steps[-1].observation
                    self.assertEqual(trace.steps[-1].terminal_reason, "submission")
                    self.assertEqual(end.remaining_attempts, limit - len(trace.steps))
                    self.assertEqual(recorded(end).beam_radius_mm,
                                     min(recorded(s.before).beam_radius_mm for s in trace.steps))
                    if limit == 8:
                        self.assertEqual(recorded(end).assessment, "MET")

    def test_reject_duplicate_invalid_and_unsupported_requests(self):
        request = example_requests()[0]
        for values in ([], [request, request], [request.to_dict()]):
            with self.assertRaises(ValueError):
                run_batch(values)
        for field, value in (("seed", True), ("seed", -1), ("attempt_limit", 0), ("attempt_limit", 1.2)):
            with self.assertRaises(ValueError):
                Rollout.from_dict(request.to_dict() | {field: value})
        with self.assertRaises(ValueError):
            Batch((Trajectory((Episode().submit(),)),))

    def test_reject_altered_request_recording_or_order_even_after_rehashing(self):
        batch = run_batch(example_requests())
        for change in ("seed", "budget", "recording", "order", "duplicate", "extra"):
            data = json.loads(batch.to_json())
            entries = data["episodes"]
            first = entries[0]
            if change == "seed":
                first["request"]["seed"] += 1
            elif change == "budget":
                first["request"]["attempt_limit"] = 99
            elif change == "recording":
                first["recording_sha256"] = "0" * 64
            elif change == "order":
                entries.reverse()
            elif change == "duplicate":
                entries.append(first)
            else:
                first["extra"] = "untrusted"
            data["sha256"] = digest({k: v for k, v in data.items() if k != "sha256"})
            with self.subTest(change=change), self.assertRaises(ValueError):
                Batch.from_json(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "Duplicate field"):
            Batch.from_json('{"episodes":[],' + batch.to_json()[1:])
        subset = run_batch(example_requests()[:-1])
        with self.assertRaisesRegex(ValueError, "identity"):
            subset.replay(expected_sha256=batch.identity)

    def test_valid_episode_is_not_enough_to_prove_policy_behavior(self):
        env = Episode(variant=Variant.create("green-focus", 0), attempt_limit=8, agent_version=POLICY)
        env.move_lens(105)
        env.submit()
        shortcut = Trajectory(env.history)
        self.assertEqual(shortcut.replay().project, env.project)
        forged = Batch((shortcut,))
        with self.assertRaisesRegex(ValueError, "policy"):
            Batch.from_json(forged.to_json()).replay()

    def test_command_round_trip_and_no_overwrite(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "batch.json"
            args = [sys.executable, "-m", "optics_gym.batch"]
            run = subprocess.run(args + ["--save", str(path)], check=True, capture_output=True, text=True)
            data = path.read_bytes()
            reverse = subprocess.run(args + ["--reverse"], check=True, capture_output=True, text=True)
            self.assertEqual(run.stdout, reverse.stdout)
            replay = subprocess.run(args + ["--replay", str(path), "--expected-sha256", json.loads(data)["sha256"]],
                                    check=True, capture_output=True, text=True)
            self.assertIn("Verified 6 episodes", replay.stdout)
            for options in (["--save", str(path)], ["--seed", "-1"], ["--replay", str(path), "--reverse"],
                            ["--replay", str(path), "--expected-sha256", "0" * 64]):
                result = subprocess.run(args + options, capture_output=True, text=True)
                self.assertEqual(result.returncode, 2)
                self.assertNotIn("Verified", result.stdout)
            self.assertEqual(path.read_bytes(), data)
