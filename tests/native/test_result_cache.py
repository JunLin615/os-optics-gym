from copy import deepcopy
from dataclasses import replace
from decimal import ROUND_DOWN, getcontext, localcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

from optics_gym import checkpoint, result_cache, simulation
from optics_gym.imaging.tasks import PROFILES
from optics_gym.records import digest
from optics_gym.simulation import Job, mix, simulate


class OpticalCacheTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cache = self.root / "cache"
        self.jobs = mix()[:2]
        self.events = []

    def capture(self, job, event):
        if event != "admitted":
            self.events.append((job.key, event))

    def test_warm_parallel_reuse_preserves_costs_and_optical_failure(self):
        cold = simulate(self.jobs, self.root / "cold", cache=self.cache, on_event=self.capture)
        self.assertEqual(self.events, [(job.key, "executed") for job in self.jobs])
        self.events.clear()
        with patch.object(simulation, "_execute", side_effect=AssertionError("unexpected simulation")):
            warm = simulate(self.jobs[::-1], self.root / "warm", workers=2, cache=self.cache,
                            on_event=self.capture)
        self.assertEqual(self.events, [(job.key, "cache") for job in self.jobs[::-1]])
        self.assertEqual(digest(warm), digest(cold))
        agent, failed_repair = self.jobs
        episode = warm["episodes"][agent.key]
        self.assertEqual(sum(s["response"]["cost"]["work"] for s in episode["steps"]), 41)
        self.assertFalse(warm["episodes"][failed_repair.key]["baseline"]["success"])
        self.assertIn("MIT License", (self.cache / "cache.json").read_text())

        # Neither a different task seed nor a new field on the same seed may reuse this reading.
        self.events.clear()
        changed = replace(failed_repair, seed=2)
        partial = simulate([failed_repair, changed], self.root / "mixed",
                           cache=self.cache, on_event=self.capture)
        self.assertEqual(self.events, [(failed_repair.key, "cache"), (changed.key, "executed")])
        self.events.clear()
        with patch.dict(PROFILES, blue=PROFILES["green"]):
            other = simulate([failed_repair], self.root / "other", cache=self.cache, on_event=self.capture)
        self.assertEqual(self.events, [(failed_repair.key, "executed")])
        original = partial["episodes"][failed_repair.key]["task"]["brief"]
        altered = other["episodes"][failed_repair.key]["task"]["brief"]
        self.assertNotEqual(original["field"], altered["field"])
        self.assertNotEqual(digest(original["initial"]), digest(altered["initial"]))

    def test_decimal_precision_in_callers_cannot_change_cached_prescriptions(self):
        jobs = mix()[-1:]
        with localcontext(prec=12) as caller:
            cold = simulate(jobs, self.root / "low", cache=self.cache)
            self.assertIs(getcontext(), caller)
            self.assertEqual(caller.prec, 12)
        warm = simulate(jobs, self.root / "normal", cache=self.cache, on_event=self.capture)
        self.assertEqual(self.events, [(jobs[0].key, "cache")])
        self.assertEqual(cold, warm)
        self.assertEqual(simulation.replay(jobs, self.root / "normal"), warm)
        with localcontext(prec=9, rounding=ROUND_DOWN) as caller:
            self.assertEqual(simulate(jobs, self.root / "spawn", workers=2), cold)
            self.assertEqual(simulation.replay(jobs, self.root / "low"), cold)
            self.assertIs(getcontext(), caller)
            self.assertEqual(caller.rounding, ROUND_DOWN)

    def test_identity_covers_native_inputs_sampling_and_installed_wheels(self):
        job = self.jobs[0]
        manifest = checkpoint.inputs()
        cache = result_cache.Results(self.cache, manifest)
        key = cache.key(job)
        for other in (replace(job, sampling_seed=25), replace(job, seed=1), replace(job, source="huygens"),
                      Job("baseline", job.source, job.kind, job.seed)):
            self.assertNotEqual(key, cache.key(other))
        for path in ("fixtures/singlet/initial.json", "optics_gym/imaging/engine.py",
                     "tools/agent-requirements.txt"):
            changed = deepcopy(manifest)
            changed["files"][path] = "0" * 64
            self.assertNotEqual(key, result_cache.Results(self.cache, changed).key(job))
        wheel = result_cache._wheel

        def other_build(name):
            info = wheel(name)
            if name == "os-optics":
                info["payload_sha256"] = "1" * 64
            return info

        with patch.object(result_cache, "_wheel", other_build):
            self.assertNotEqual(key, result_cache.Results(self.cache, manifest).key(job))

    def test_reject_a_swapped_entry_and_bypass_cache_when_replaying(self):
        jobs = [self.jobs[1], Job("baseline", "huygens", "repair", 1)]
        cold = simulate(jobs, self.root / "cold", cache=self.cache)
        cache = result_cache.Results(self.cache, cold["plan"]["inputs"])
        first, second = [self.cache / (cache.key(job) + ".json") for job in jobs]
        first.write_bytes(second.read_bytes())
        with self.assertRaisesRegex(ValueError, "Corrupt"):
            simulate(jobs, self.root / "warm", cache=self.cache)
        self.assertEqual(list((self.root / "warm").iterdir()), [self.root / "warm/plan.json"])
        self.assertEqual(simulation.replay(jobs, self.root / "cold"), cold)
        self.assertEqual(simulate(jobs, self.root / "warm", resume=True), cold)

    def test_cancellation_after_admission_drains_a_cold_miss(self):
        stop = Event()

        def cancel(job, event):
            self.events.append(event)
            if event == "admitted":
                stop.set()

        jobs = self.jobs[::-1]
        run = simulate(jobs, self.root / "drain", cache=self.cache, cancel=stop, on_event=cancel)
        self.assertEqual(self.events, ["admitted", "executed"])
        self.assertEqual(list(run["episodes"]), [jobs[0].key])
        self.assertFalse(run["complete"])

    def test_cancellation_and_restart_limit_applies_to_hits(self):
        jobs = [self.jobs[1], Job("baseline", "huygens", "repair", 1)]
        cold = simulate(jobs, self.root / "cold", cache=self.cache)
        stop = Event()

        def cancel(job, event):
            self.capture(job, event)
            if event == "cache":
                stop.set()

        first = simulate(jobs, self.root / "warm", cache=self.cache, cancel=stop, on_event=cancel)
        self.assertFalse(first["complete"])
        self.assertEqual(self.events, [(jobs[0].key, "cache")])
        self.events.clear()
        resumed = simulate(jobs, self.root / "warm", cache=self.cache, resume=True, stop_after=1,
                           on_event=self.capture)
        self.assertEqual(self.events, [(jobs[0].key, "checkpoint"), (jobs[1].key, "cache")])
        self.assertEqual(resumed, cold)
