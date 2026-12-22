from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from os_optics.local import load_project

from optics_gym.imaging.design import SINGLET, edit, lens_model, singlet
from optics_gym.imaging.engine import ABS_TOL_UM, check_measurement, measure


class RadiusTests(unittest.TestCase):
    def setUp(self):
        self.record = json.loads((SINGLET / "radius.json").read_bytes())
        self.original = singlet()

    def test_only_front_radius_changes(self):
        initial = deepcopy(self.original)
        output = edit(self.original, self.record["action"])
        expected = json.loads((SINGLET / "edited.json").read_bytes())
        self.assertEqual(output, expected)
        self.assertEqual(lens_model(output, "L1")["media"], ["N-BK7"])
        self.assertEqual(output["observations"][0]["pose"]["position_mm"], [0, 0, 56])
        surface = lens_model(output, "L1")["surfaces"][0]
        self.assertEqual((surface["surface_id"], surface["radius_mm"]), ("S1", "52"))
        surface["radius_mm"] = "60"
        self.assertEqual(output, initial)
        self.assertEqual(self.original, initial)

    def test_invalid_actions_leave_project_untouched(self):
        for patch in ({"op": "replace"}, {"unit": "cm"}, {"surface": "back"}, {"element": "stop"},
                      {"element": "axis"}, {"element": "missing"}, {"value": 0}, {"value": True},
                      {"detector": 50}, {"value": float("nan")}, {"value": -501}, {"value": "52"}):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                edit(self.original, self.record["action"] | patch)
            self.assertEqual(self.original, singlet())

    def test_signed_bounds_and_shared_model(self):
        for value in (-15, 500, 52.75):
            after = edit(self.original, self.record["action"] | {"value": value})
            surface = lens_model(after, "L1")["surfaces"][0]
            self.assertEqual(float(surface["radius_mm"]), value)
            load_project(after)
        self.original["components"].append(self.original["components"][-1] | {"instance_id": "L2"})
        with self.assertRaisesRegex(ValueError, "Shared"):
            edit(self.original, self.record["action"])

    def test_engine_retrace_and_measurement_integrity(self):
        fresh = measure(self.original)
        saved = self.record["before"]
        check_measurement(saved, fresh)
        self.assertEqual(fresh["os_project_hash"], load_project(self.original).content_hash())
        self.assertTrue(fresh["spots"][0]["converged"])
        self.assertGreater(fresh["spots"][0]["rms_um"], 150)
        altered = deepcopy(saved)
        altered["spots"][0]["rms_um"] += ABS_TOL_UM / 2
        check_measurement(altered, fresh)
        altered["spots"][0]["rms_um"] += 2 * ABS_TOL_UM
        for bad in (altered, saved | {"engine_input_hash": "0" * 64}, saved | {"spots": []},
                    saved | {"request": {}}, saved | {"complete": False}):
            with self.assertRaises(ValueError):
                check_measurement(bad, fresh)

    def test_replay_and_export_in_a_fresh_process(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "project.json"
            args = [sys.executable, "-m", "optics_gym.imaging", "--output", str(path)]
            run = subprocess.run(args, check=True, capture_output=True, text=True)
            self.assertIn("L1/S1 radius 60 -> 52 mm", run.stdout)
            after = json.loads(path.read_bytes())
            fresh = measure(after)
            check_measurement(self.record["after"], fresh)
            self.assertLess(fresh["spots"][0]["rms_um"], 15)
            path.write_text("preserve")
            self.assertEqual(subprocess.run(args, capture_output=True).returncode, 2)
            self.assertEqual(path.read_text(), "preserve")
