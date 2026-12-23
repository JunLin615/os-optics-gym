from concurrent.futures.process import BrokenProcessPool
from dataclasses import replace
import multiprocessing
import os
from pathlib import Path
import resource
from sys import monitoring
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from os_optics.local import EvaluationSession

from optics_gym import checkpoint, scaling
from optics_gym.checkpoint import read
from optics_gym.dialogue.session import LessonAgent
from optics_gym.groups import train
from optics_gym.imaging import studies
from optics_gym.imaging.engine import measure
from optics_gym.language import sft
from optics_gym.records import digest
from optics_gym.scaling import benchmark
from optics_gym.scaling.timing import timed


def crash(job):
    if multiprocessing.parent_process() is None:
        raise AssertionError("Expected disposable worker")
    os._exit(23)


def crash_on_replay(job):
    if job.replay:
        crash(job)
    return scaling._execute(job)


class ScheduledTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.start = cls.root / "start"
        sft.fit(cls.start)
        cls.plans = (replace(train.PLANS[0], size=3), replace(train.PLANS[1], size=2))
        cls.reference = cls.root / "reference"
        cls.training = train.fit(cls.start, cls.reference, cls.plans)

    def test_bounded_parallel_restart_in_second_group(self):
        path = self.root / "parallel"
        limits = resource.getrlimit(resource.RLIMIT_AS)
        events, active = [], set()

        def observe(event, group, slot):
            events.append((event, group, slot))
            self.assertLessEqual(resource.getrlimit(resource.RLIMIT_AS)[0], 4 * 1024**3)
            if event == "admitted":
                if group == 1:
                    self.assertTrue(("committed", 0, None) in events
                                    or ("restored", 0, None) in events)
                active.add((group, slot))
                self.assertLessEqual(len(active), 2)
            elif event == "completed":
                active.remove((group, slot))
            else:
                self.assertFalse(active)

        status = scaling.run(self.start, path, plans=self.plans, workers=2,
                             stop_after=4, on_event=observe)
        self.assertIn(("committed", 0, None), events)
        self.assertEqual(limits, resource.getrlimit(resource.RLIMIT_AS))
        self.assertEqual(events[:2], [("admitted", 0, 0), ("admitted", 0, 1)])
        self.assertFalse(status["complete"])
        self.assertEqual(status["updates"], 2)
        self.assertEqual(status["policy"], self.training["groups"][0]["policy"])
        self.assertEqual(status["counts"]["outstanding"], 1)
        self.assertFalse((path / "training.json").exists())
        self.assertFalse((path / "policy-1").exists())
        saved = path / "slots/1-0.json"
        slot = saved.read_bytes()
        self.assertEqual(read(saved)["result"]["policy"], status["policy"])

        events.clear()
        with patch.object(train, "learn", wraps=train.learn) as learn:
            done = scaling.run(self.start, path, plans=self.plans, resume=True, on_event=observe)
        self.assertEqual(learn.call_count, 1)
        self.assertEqual(events, [("restored", 0, None), ("admitted", 1, 1),
                                  ("completed", 1, 1), ("committed", 1, None)])
        self.assertEqual(slot, saved.read_bytes())
        self.assertTrue(done["complete"])
        self.assertEqual(done["training_sha256"], digest(self.training))
        self.assertEqual(done["counts"]["admissions"], 5)
        for unit in ("calls", "work"):
            actual = sum(row["charges"][unit] for row in self.training["groups"])
            self.assertEqual(done["counts"]["upper_bound"][unit], actual)
        for file in self.reference.rglob("*"):
            if file.is_file():
                self.assertEqual((path / file.relative_to(self.reference)).read_bytes(),
                                 file.read_bytes())
        with patch.object(train, "learn", side_effect=AssertionError), \
                patch.object(scaling, "_execute", side_effect=AssertionError):
            self.assertEqual(scaling.run(self.start, path, plans=self.plans, resume=True), done)

    def test_worker_death_then_interruption_after_atomic_publication(self):
        path = self.root / "recover"
        plans = (replace(self.plans[0], size=2),)
        first = scaling.run(self.start, path, plans=plans, stop_after=1)
        self.assertEqual(first["counts"]["work"], 4)
        with patch.object(scaling, "_execute", crash), self.assertRaises(BrokenProcessPool):
            scaling.run(self.start, path, plans=plans, workers=2, resume=True)
        state = scaling.run(self.start, path, plans=plans, resume=True, stop_after=0)
        self.assertEqual(state["counts"]["completed"], 1)
        self.assertEqual(state["counts"]["reserved"], {"calls": 20, "work": 26})
        self.assertEqual(state["updates"], 0)

        with patch.object(train, "entry", side_effect=OSError), self.assertRaises(OSError):
            scaling.run(self.start, path, plans=plans, resume=True)
        self.assertTrue((path / "policy-0/manifest.json").is_file())
        self.assertFalse((path / "step-0.json").exists())
        with patch.object(train, "learn", side_effect=AssertionError):
            done = scaling.run(self.start, path, plans=plans, resume=True)
        self.assertEqual(done["updates"], 2)
        self.assertTrue(done["complete"])
        self.assertEqual(done["counts"], {
            "admissions": 3, "completed": 2, "outstanding": 0, "unreported": 1, "retries": 1,
            "calls": 8, "work": 21, "reserved": {"calls": 20, "work": 26},
            "upper_bound": {"calls": 28, "work": 47}})
        for n in (0, 1):
            self.assertEqual(read(path / f"slots/0-1-try-{n}.json")["seed"], 2025812515)

    def test_replay_worker_loss_and_disagreement_block_learning(self):
        path = self.root / "lost-verifier"
        plans = self.plans[:1]
        with patch.object(scaling, "_execute", crash_on_replay), self.assertRaises(BrokenProcessPool):
            scaling.run(self.start, path, plans=plans, workers=2)
        self.assertFalse((path / "policy-0").exists())
        saved = {p: p.read_bytes() for p in (path / "slots").iterdir()}
        self.assertEqual(len(saved), 6)
        self.assertEqual((path / "group-0.json").read_bytes(),
                         (self.reference / "group-0.json").read_bytes())

        execute = scaling._execute

        def disagree(job):
            self.assertTrue(job.replay)
            item = execute(job)
            if job.index == 0:
                item["decisions"][0]["choices"][0]["logp"] += 0.25
            return item

        with (patch.object(scaling, "_execute", disagree),
              patch.object(train, "learn", side_effect=AssertionError),
              self.assertRaisesRegex(ValueError, "Regenerated")):
            scaling.run(self.start, path, plans=plans, resume=True)
        self.assertFalse((path / "policy-0").exists())
        self.assertFalse((path / "training.json").exists())
        done = scaling.run(self.start, path, plans=plans, workers=2, resume=True, stop_after=0)
        self.assertEqual(done["updates"], 2)
        self.assertEqual(done["policy"], self.training["groups"][0]["policy"])
        self.assertEqual(done["counts"]["admissions"], 3)
        self.assertEqual(done["counts"]["unreported"], 0)
        for unit in ("calls", "work"):
            self.assertEqual(done["counts"]["upper_bound"][unit],
                             self.training["groups"][0]["charges"][unit])
        self.assertEqual(saved, {p: p.read_bytes() for p in (path / "slots").iterdir()})

    def test_live_timings_keep_training_deterministic(self):
        reports = []
        manifests = []
        for workers in (1, 2):
            root = self.root / f"measured-{workers}"
            trial = benchmark.measure(self.start, root, workers, self.plans[:1])
            reports.append(trial)
            manifests.append(read(root / "schedule.json"))
            self.assertEqual((root / "group-0.json").read_bytes(),
                             (self.reference / "group-0.json").read_bytes())
            self.assertEqual(read(root / "training.json")["groups"], self.training["groups"][:1])
            for path in (self.reference / "policy-0").iterdir():
                self.assertEqual(path.read_bytes(), (root / "policy-0" / path.name).read_bytes())

            work = self.training["groups"][0]["charges"]
            attempts = read(root / "group-0.json")["attempts"]
            *slots, step = trial["timings"]
            self.assertEqual(len(slots), 3)
            for row in slots:
                attempt = attempts[row["slot"]]
                self.assertEqual(row["calls"]["generate"], len(attempt["decisions"]))
                self.assertLessEqual(row["service_s"], row["latency_s"])
            # One task-construction trace per slot plus an independent retrace on verification.
            self.assertEqual(sum(r["calls"]["aperture"] for r in slots), work["aperture"] + 3)
            replays = step["replays"]
            self.assertEqual(sum(r["calls"]["aperture"] for r in replays), work["aperture"] + 6)
            self.assertEqual(step["calls"], {"verify": 1, "learn": 1})
            for key in ("aperture", "kit", "generate"):
                self.assertGreater(sum(r["phases_s"].get(key, 0) for r in replays), 0)
            self.assertGreater(step["phases_s"]["learn"], 0)
            self.assertGreater(step["phases_s"]["verify"], 0)
        self.assertEqual(manifests[0], manifests[1])

        rows = benchmark.summarize(reports)["rows"]
        for report, summary in zip(reports, rows, strict=True):
            self.assertEqual(summary["slots_per_s"], 3 / report["wall_s"])
            self.assertEqual(summary["steps_per_s"], 2 / report["wall_s"])
            self.assertGreater(summary["busy_fraction"], 0)
            self.assertLess(summary["busy_fraction"], summary["collection_busy_fraction"])
            self.assertLessEqual(summary["collection_busy_fraction"], 1)
            self.assertGreater(summary["replay_busy_fraction"], 0)
            self.assertLessEqual(summary["replay_busy_fraction"], 1)
            self.assertGreater(summary["combined_busy_fraction"], summary["busy_fraction"])
            self.assertLessEqual(summary["combined_busy_fraction"], 1)
            self.assertEqual(summary["latency_s"]["p95"],
                             max(r["latency_s"] for r in report["timings"][:-1]))
            self.assertGreater(summary["peak_parent_mib"], 0)
        self.assertGreater(rows[1]["largest_child_mib"], 0)
        # Adding idle time to a second measurement must weight the pooled
        # throughput by duration, even when both jobs complete three attempts.
        first = reports[0]
        slower = first | {"wall_s": first["wall_s"] * 2}
        pooled, = benchmark.summarize([first, slower])["rows"]
        self.assertEqual(pooled["slots_per_s"], 6 / (first["wall_s"] + slower["wall_s"]))
        self.assertEqual(pooled["latency_s"], rows[0]["latency_s"])
        with self.assertRaisesRegex(ValueError, "Incomparable"):
            benchmark.summarize([reports[0], reports[1] | {"schedule_sha256": "changed"}])
        with self.assertRaisesRegex(ValueError, "complete trial"):
            benchmark.summarize([reports[0] | {"timings": reports[0]["timings"][:-1]}])

        self.assertEqual(benchmark.summarize(reports)["schema"],
                         "gym.training-benchmark-summary.v2")
        with self.assertRaisesRegex(ValueError, "Incomparable"):
            benchmark.summarize([first, first | {"schema": "gym.training-benchmark.v1"}])
        reports[1]["timings"][-1]["replays"].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete replay"):
            benchmark.summarize([reports[1]])

    def test_handled_submit_fault_preserves_charge_and_learning(self):
        invoke = LessonAgent._invoke

        def fail_submission(agent, tool, args):
            if tool == "submit":
                with patch.object(EvaluationSession, "evaluate", side_effect=ValueError("trace failed")):
                    return invoke(agent, tool, args)
            return invoke(agent, tool, args)

        plans = (replace(self.plans[0], size=2),)
        plain, measured = self.root / "fault", self.root / "timed-fault"
        with patch.object(LessonAgent, "_invoke", fail_submission):
            reference = scaling.run(self.start, plain, plans=plans)
            trial = benchmark.measure(self.start, measured, 1, plans)
        self.assertEqual(trial["result"], reference)
        self.assertEqual(reference["updates"], 2)
        self.assertEqual(reference["counts"]["upper_bound"], {"calls": 8, "work": 21})
        self.assertEqual((plain / "group-0.json").read_bytes(), (measured / "group-0.json").read_bytes())
        group = read(measured / "group-0.json")
        for row, attempt in zip(trial["timings"][:-1], group["attempts"], strict=True):
            self.assertEqual(attempt["record"]["session"]["terminal"], "unrecoverable_error")
            self.assertEqual(attempt["result"]["usage"]["failed_work"], 1)
            self.assertEqual(row["calls"]["aperture"], 1 + attempt["result"]["usage"]["aperture"])
        replays = trial["timings"][-1]["replays"]
        # No Project was submitted, so no extra final retrace is possible.
        self.assertEqual([r["calls"] for r in replays],
                         [r["calls"] for r in trial["timings"][:-1]])

    def test_failed_post_fit_trace_and_following_submission_both_count(self):
        def fail_trace(project):
            with patch.object(EvaluationSession, "evaluate", side_effect=ValueError("post-fit trace")):
                return measure(project)

        directory, key = train.starting_point(self.start)
        slot = scaling.Slot(0, 1, self.plans[0], directory, key)
        self.addCleanup(scaling._sampler.cache_clear)
        with patch.object(studies, "measure", fail_trace):
            attempt, metrics = timed(scaling._execute, slot)
        self.assertEqual(attempt["record"]["session"]["terminal"], "submission")
        self.assertEqual(attempt["result"]["usage"]["failed_reservations"], 15)
        # Task construction, initial measurement, failed fit check and submission.
        self.assertEqual(metrics["calls"]["aperture"], 4)

    def test_monitor_cleanup_after_failure(self):
        def state():
            return [(monitoring.get_tool(i), monitoring.get_events(i),
                     monitoring.get_local_events(i, measure.__code__)) for i in range(6)]

        before = state()
        attempt = read(self.reference / "group-0.json")["attempts"][0]
        with patch.object(EvaluationSession, "evaluate", side_effect=ValueError("unhandled")):
            with self.assertRaisesRegex(ValueError, "unhandled"):
                timed(measure, attempt["record"]["session"]["submitted"])
        self.assertEqual(state(), before)

    def test_limits_plan_and_exclusive_ownership(self):
        path = self.root / "bounds"
        for args in ({"workers": 0}, {"workers": 3}, {"workers": True},
                     {"stop_after": -1}, {"plans": self.plans * 2}):
            with self.assertRaises(ValueError):
                scaling.run(self.start, path, **args)
        self.assertFalse(path.exists())
        scaling.run(self.start, path, plans=self.plans, stop_after=0)
        with checkpoint.workspace(path, create=False), self.assertRaises(BlockingIOError):
            scaling.run(self.start, path, plans=self.plans, resume=True)
        with self.assertRaisesRegex(ValueError, "schedule changed"):
            scaling.run(self.start, path, plans=self.plans[::-1], resume=True)
        with patch.object(scaling, "_execute", side_effect=OSError):
            for _ in range(2):
                with self.assertRaises(OSError):
                    scaling.run(self.start, path, plans=self.plans, resume=True)
            with self.assertRaisesRegex(ValueError, "Retry limit"):
                scaling.run(self.start, path, plans=self.plans, resume=True)
        state = scaling.run(self.start, path, plans=self.plans, resume=True, stop_after=0)
        self.assertEqual(state["counts"]["reserved"]["work"], 52)
        self.assertEqual(state["counts"]["outstanding"], 5)
