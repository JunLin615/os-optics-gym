from concurrent.futures.process import BrokenProcessPool
import json
import multiprocessing
import os
from pathlib import Path
import select
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

from optics_gym import checkpoint, simulation
from optics_gym.records import digest
from optics_gym.simulation import Job, mix, replay, simulate


def hold_slot(_):
    os.write(1, b"1")
    # Fail safely even if the parent-death guard regresses.
    Event().wait(20)
    os._exit(24)


def fail_in_worker(job):
    if multiprocessing.parent_process() is None:
        raise AssertionError("Expected a disposable child")
    os._exit(23)


class OpticalPoolTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.jobs = mix()[:2]

    def test_parallel_matches_serial_and_replays_both_workloads(self):
        serial = simulate(self.jobs, self.root / "serial")
        parallel = simulate(self.jobs[::-1], self.root / "parallel", workers=2)
        self.assertTrue(serial["complete"])
        self.assertEqual(digest(serial), digest(parallel))
        self.assertEqual(replay(self.jobs, self.root / "parallel"), serial)
        example, repair = self.jobs
        session = parallel["episodes"][example.key]
        self.assertEqual(session["seed"], 24)
        self.assertTrue(session["steps"][-1]["response"]["result"]["meets"])
        self.assertEqual(sum(step["response"]["cost"]["work"] for step in session["steps"]), 41)
        case = parallel["episodes"][repair.key]
        self.assertEqual(case["task"]["split"], "evaluation")
        self.assertFalse(case["baseline"]["success"])

    def test_cancel_crash_and_resume_keep_the_first_completion(self):
        root = self.root / "recover"
        jobs = (self.jobs[1], Job("baseline", "ramsden", "repair", 1))
        stopped = Event()
        execute = simulation._execute

        def stop_after_first(job):
            result = execute(job)
            stopped.set()
            return result

        with patch.object(simulation, "_execute", stop_after_first):
            partial = simulate(jobs, root, cancel=stopped)
        self.assertFalse(partial["complete"])
        self.assertEqual(list(partial["episodes"]), [jobs[0].key])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            replay(jobs, root)
        prior = root / (jobs[0].key + ".json")
        contents = prior.read_bytes()
        with patch.object(simulation, "_execute", fail_in_worker), self.assertRaises(BrokenProcessPool):
            simulate(jobs, root, resume=True, workers=2)
        self.assertEqual(partial, simulate(jobs, root, resume=True, stop_after=0))
        (root / "abandoned.partial").write_text("{")
        finished = simulate(jobs[::-1], root, workers=2, resume=True)
        self.assertTrue(finished["complete"])
        self.assertEqual(contents, prior.read_bytes())
        self.assertEqual(finished, simulate(jobs, self.root / "clean"))
        self.assertEqual(len(list(root.glob("*.json"))), 3)

    def test_refuse_changed_plans_damaged_results_and_concurrent_writers(self):
        root = self.root / "changes"
        jobs = self.jobs[::-1]
        run = simulate(jobs, root, stop_after=1)
        self.assertFalse(run["complete"])
        with self.assertRaises(FileExistsError):
            simulate(jobs, root)
        with self.assertRaisesRegex(ValueError, "plan changed"):
            simulate(mix(1)[:2], root, resume=True)
        with checkpoint.workspace(root, create=False), self.assertRaises(BlockingIOError):
            simulate(jobs, root, resume=True)
        path = root / (jobs[0].key + ".json")
        data = json.loads(path.read_bytes())
        data["result"]["baseline"]["success"] = True
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "Corrupt"):
            simulate(jobs, root, resume=True)

    def test_busy_workers_exit_on_abrupt_parent_death(self):
        # Each busy worker signals readiness and holds stdout. The tracker
        # may report semaphore cleanup on stderr after this deliberate kill.
        script = """
import sys
sys.path.insert(0, sys.argv[1])
from test_simulation import hold_slot
from optics_gym.simulation import scheduler
with scheduler(2, hold_slot) as dispatch:
    dispatch(range(2), lambda *_: None)
"""
        cmd = [sys.executable, "-c", script, str(Path(__file__).resolve().parent)]
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              bufsize=0) as owner:
            try:
                for _ in range(2):
                    self.assertTrue(select.select([owner.stdout], [], [], 15)[0])
                    self.assertEqual(owner.stdout.read(1), b"1")
            finally:
                owner.kill()
            # EOF within five seconds requires both workers to exit.
            owner.communicate(timeout=5)

    def test_bounded_admission_and_seed_assignment(self):
        for workers in (0, True, 5, 1.5):
            with self.assertRaises(ValueError):
                simulate(self.jobs, self.root / "bad", workers=workers)
        for jobs in ((), self.jobs * 2, [None]):
            with self.assertRaises(ValueError):
                simulate(jobs, self.root / "bad")
        for args in (("eyepiece", "triplet", "refine", 0, 24),
                     ("baseline", "four", "repair", 1, 5),
                     ("eyepiece", "huygens", "refine", 0, -1)):
            with self.assertRaises(ValueError):
                Job(*args)
        self.assertEqual([j.seed for j in mix(9)], [9, 10, 10, 11])
        with self.assertRaises(ValueError):
            mix(2**63 - 24)
