from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from optics_gym import benchmark, simulation
from optics_gym.records import canonical


class BenchmarkTests(unittest.TestCase):
    def test_nearest_rank_and_no_completions(self):
        self.assertEqual(benchmark.latency([]), {"p50": None, "p95": None})
        self.assertEqual(benchmark.latency([4, 1, 2, 3]), {"p50": 2, "p95": 4})
        self.assertEqual(benchmark.latency(range(1, 21)), {"p50": 10, "p95": 19})

    def test_profile_physical_miss_and_cache_hit_in_separate_records(self):
        repair = simulation.mix()[1]
        with TemporaryDirectory() as directory, patch.object(benchmark, "mix", return_value=[repair]):
            root = Path(directory)
            cold = benchmark.measure(root / "a", cache=root / "cache", workers=1)
            warm = benchmark.measure(root / "b", cache=root / "cache", workers=1)
            self.assertEqual((cold["mode"], warm["mode"]), ("cold", "warm"))
            self.assertEqual(cold["run_sha256"], warm["run_sha256"])
            self.assertEqual(cold["episodes"][0]["via"], "executed")
            self.assertEqual(warm["episodes"][0]["via"], "cache")
            for row in (cold, warm):
                self.assertEqual(row["failure_rate"], 0)
                self.assertEqual(row["published"], 1)
                self.assertGreater(row["peak_parent_mib"], 0)
                self.assertGreater(row["wall_s"], row["setup_s"])
                self.assertGreater(row["latency_s"]["p50"], 0)
                self.assertAlmostEqual(row["episodes_s"] * row["wall_s"], 1)
            data = (root / "a" / (repair.key + ".json")).read_text()
            self.assertNotIn("latency_s", data)
            self.assertNotIn("wall_s", data)
            self.assertEqual(data, (root / "b" / (repair.key + ".json")).read_text())

        longer = deepcopy(cold)
        longer["wall_s"] *= 2
        longer["episodes"][0]["latency_s"] *= 2
        summary = benchmark.summarize([cold, longer, warm])
        a, b = summary["rows"]
        self.assertAlmostEqual(a["episodes_s"], 2 / (3 * cold["wall_s"]))
        self.assertEqual(a["latency_s"]["p95"], longer["episodes"][0]["latency_s"])
        self.assertEqual((a["trials"], b["trials"]), (2, 1))
        with self.assertRaises(ValueError):
            benchmark.summarize([cold, warm | {"run_sha256": "0" * 64}])

    def test_failed_attempt_is_visible_and_cannot_be_summarized_as_complete(self):
        with TemporaryDirectory() as directory, patch.object(simulation, "_execute",
                                                             side_effect=OSError("sensitive-path")):
            root = Path(directory)
            row = benchmark.measure(root / "a", cache=root / "cache", workers=1)
        self.assertEqual(row["mode"], "incomplete")
        self.assertEqual((row["unpublished"], row["skipped"], row["failure_rate"]), (1, 3, 1.0))
        self.assertEqual(row["episodes_s"], 0)
        self.assertEqual(row["error"], "OSError")
        self.assertNotIn("sensitive-path", canonical(row))
        with self.assertRaises(ValueError):
            benchmark.summarize([row])
