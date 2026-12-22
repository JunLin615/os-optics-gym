import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from optics_gym import Episode
from optics_gym.project import FOCUS


class EpisodeTests(unittest.TestCase):
    def test_rejection_recovery_and_native_submission(self):
        episode = Episode()
        initial = episode.reset()
        expected = json.loads(FOCUS.fixture.read_bytes())
        self.assertEqual(episode.project, expected)
        self.assertEqual(expected["schema"], "opensci.project")
        self.assertEqual(expected["project_schema_version"], "2.0")
        self.assertEqual(initial.lens_z_mm, 100)
        self.assertEqual(initial.screen_z_mm, 155)
        self.assertEqual(initial.max_beam_radius_mm, 0.020)

        rejected = episode.move_lens(120)
        self.assertFalse(rejected.accepted)
        self.assertEqual(rejected.diagnostic, "outside_rail")
        self.assertEqual(rejected.before, initial)
        self.assertEqual(rejected.observation.project_sha256, initial.project_sha256)
        self.assertEqual(rejected.observation.index, 1)
        self.assertEqual(episode.project, expected)

        accepted = episode.move_lens(105)
        self.assertTrue(accepted.accepted)
        self.assertEqual(accepted.observation.lens_z_mm, 105)
        self.assertIsNone(accepted.terminal_reason)
        expected["components"][1]["nominal_pose"]["position_mm"][2] = 105
        self.assertEqual(episode.project, expected)
        self.assertEqual(episode.submit().terminal_reason, "submission")
        self.assertEqual(episode.project, expected)
        with self.assertRaises(RuntimeError):
            episode.move_lens(100)
        with self.assertRaises(RuntimeError):
            episode.submit()
        reset = episode.reset()
        self.assertEqual(reset.project_sha256, initial.project_sha256)
        self.assertEqual(reset.run.reset_index, initial.run.reset_index + 1)

    def test_bounds_and_detached_snapshots(self):
        for z, accepted in [(94, False), (95, True), (110, True), (111, False)]:
            with self.subTest(z=z):
                episode = Episode()
                snapshot = episode.project
                snapshot.clear()
                self.assertEqual(episode.move_lens(z).accepted, accepted)
                self.assertEqual(episode.observe().lens_z_mm, z if accepted else 100)

    def test_only_integer_detents(self):
        for value in (True, 105.0, 105.5, "105", None, float("nan")):
            with self.subTest(value=value):
                episode = Episode()
                original = episode.project
                with self.assertRaises(ValueError):
                    episode.move_lens(value)
                self.assertEqual(episode.project, original)

    def test_documented_command_writes_a_project_and_never_replaces_it(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "submitted.json"
            args = [sys.executable, "-m", "optics_gym", "--project", str(output)]
            run = subprocess.run(args, check=True, capture_output=True, text=True)
            self.assertIn("outside_rail", run.stdout)
            self.assertIn("submission", run.stdout)
            expected = Episode()
            expected.move_lens(105)
            self.assertEqual(json.loads(output.read_bytes()), expected.project)
            output.write_text("keep", encoding="utf-8")
            self.assertNotEqual(subprocess.run(args, capture_output=True).returncode, 0)
            self.assertEqual(output.read_text(encoding="utf-8"), "keep")
