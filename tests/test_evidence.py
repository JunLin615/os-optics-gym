from contextlib import redirect_stderr, redirect_stdout
from dataclasses import FrozenInstanceError, replace
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import PropertyMock, patch

from optics_gym import Episode, Evidence, Trajectory, recorded, training_feedback
from optics_gym.__main__ import main
from optics_gym.project import FOCUS, Family


def focus(*, recovery=False, attempts=4):
    env = Episode(attempt_limit=attempts)
    if recovery:
        env.move_lens(120)
    env.move_lens(105)
    if not env.terminal_reason:
        env.submit()
    return Trajectory(env.history), recorded(env.observe())


class EvidenceTests(unittest.TestCase):
    def test_all_detents_match_the_local_os_recording(self):
        data = json.loads(FOCUS.readings.read_bytes())
        self.assertEqual(data["fixture_sha256"], FOCUS.fixture_sha256)
        pins = Path(__file__).resolve().parents[1] / "tools" / "native-requirements.txt"
        self.assertEqual(data["requirements_sha256"], sha256(pins.read_bytes()).hexdigest())
        self.assertEqual([s["lens_z_mm"] for s in data["samples"]], list(range(95, 111)))
        for sample in data["samples"]:
            env = Episode()
            position = sample["lens_z_mm"]
            observation = env.move_lens(position).observation
            evidence = recorded(observation)
            self.assertEqual(evidence.source, "local_os")
            self.assertEqual(evidence.recording_sha256, FOCUS.recording_sha256)
            self.assertEqual(evidence.project_sha256, sample["project_sha256"])
            self.assertEqual(evidence.beam_radius_mm, sample["beam_radius_mm"])
            self.assertEqual(evidence.assessment, "MET" if 104 <= position <= 106 else "UNMET")
            self.assertIsNone(evidence.arena_evidence)
            self.assertEqual(Evidence.from_json(evidence.to_json()), evidence)

    def test_measurement_is_bound_to_design_and_setup(self):
        env = Episode()
        initial = recorded(env.observe())
        self.assertEqual(initial, recorded(env.move_lens(120).observation))
        moved = env.move_lens(105).observation
        self.assertLess(recorded(moved).beam_radius_mm, initial.beam_radius_mm)
        with self.assertRaisesRegex(ValueError, "setup"):
            recorded(replace(moved, lens_z_mm=100))
        with self.assertRaisesRegex(ValueError, "setup"):
            recorded(replace(moved, max_beam_radius_mm=1.0))
        env.submit()
        with self.assertRaisesRegex(ValueError, "different Project"):
            training_feedback(Trajectory(env.history), initial)

    def test_tampered_file_and_untrusted_claims_are_rejected(self):
        observation = Episode().observe()
        initial = recorded(observation)
        for key, value in (
            ("source", "official"), ("arena_evidence", {"total": 1}),
            ("beam_radius_mm", 0.0), ("beam_radius_mm", float("nan")), ("beam_radius_mm", False),
            ("assessment", "MET"), ("recording_sha256", "0" * 64), ("reward", 99),
            ("project_sha256", "0" * 64), ("source", "unavailable"),
        ):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                Evidence.from_dict(initial.to_dict() | {key: value})
        with TemporaryDirectory() as directory:
            altered = Path(directory) / "readings.json"
            altered.write_bytes(FOCUS.readings.read_bytes().replace(b"UNMET", b"MET"))
            with patch.object(Family, "readings", new_callable=PropertyMock, return_value=altered):
                with self.assertRaisesRegex(ValueError, "recording changed"):
                    recorded(observation)

    def test_cli_reports_invalid_recording_without_a_reward_or_traceback(self):
        with TemporaryDirectory() as directory:
            broken = Path(directory) / "invalid.json"
            broken.write_bytes(b"{}")
            trace = Path(directory) / "episode.json"
            trace.write_text(focus()[0].to_json(), encoding="utf-8")
            for options in ([], ["--replay", str(trace)]):
                out, err = StringIO(), StringIO()
                with (patch.object(Family, "readings", new_callable=PropertyMock, return_value=broken),
                      patch("sys.argv", ["optics_gym", *options]),
                      redirect_stderr(err), redirect_stdout(out),
                      self.assertRaises(SystemExit) as exit_status):
                    main()
                self.assertEqual(exit_status.exception.code, 2)
                self.assertIn("recording changed", err.getvalue())
                self.assertNotIn("Traceback", err.getvalue())
                self.assertNotIn("Training reward", out.getvalue())
                self.assertNotIn("Verified", out.getvalue())

    def test_missing_evidence_has_no_value_or_reward(self):
        env = Episode()
        observation = env.move_lens(105).observation
        unknown = recorded(replace(observation, project_sha256="0" * 64))
        self.assertEqual(unknown.source, "unavailable")
        self.assertIsNone(unknown.beam_radius_mm)
        self.assertIsNone(unknown.assessment)
        env.submit()
        missing = Evidence.from_json(replace(unknown, project_sha256=observation.project_sha256).to_json())
        result = training_feedback(Trajectory(env.history), missing)
        self.assertIsNone(result.reward)
        self.assertEqual(result.attempt_cost, 2)

    def test_rewards_and_penalties_cannot_change_measurements_or_history(self):
        direct, first = focus()
        recovered, second = focus(recovery=True)
        self.assertEqual(first, second)
        self.assertEqual(first.identity, second.identity)
        snapshot = (first.to_json(), second.to_json(), direct.to_json(), recovered.to_json())
        self.assertEqual(training_feedback(direct, first).reward, 8)
        self.assertEqual(training_feedback(recovered, second).reward, 7)
        for bonus, cost in [(30, 2), (0, 5), (1, 0)]:
            result = training_feedback(recovered, second, target_bonus=bonus, cost_per_attempt=cost)
            self.assertEqual(result.reward, bonus - 3 * cost)
            self.assertEqual(result.evidence_sha256, first.identity)
            self.assertEqual(result.trajectory_sha256, recovered.identity)
            self.assertEqual(snapshot, (first.to_json(), second.to_json(), direct.to_json(), recovered.to_json()))
        with self.assertRaises(FrozenInstanceError):
            first.assessment = "UNMET"
        for bad in [True, -1, 0.5, 2**62]:
            with self.assertRaises(ValueError):
                training_feedback(direct, first, cost_per_attempt=bad)

    def test_only_a_submitted_local_success_earns_the_bonus(self):
        trace, evidence = focus(attempts=1)
        self.assertEqual(evidence.assessment, "MET")
        self.assertEqual(training_feedback(trace, evidence).reward, -1)
        env = Episode()
        env.submit()
        self.assertEqual(training_feedback(Trajectory(env.history), recorded(env.observe())).reward, -1)
        env.reset()
        env.move_lens(105)
        with TemporaryDirectory() as directory:
            env.submit(project_path=Path(directory))
        self.assertEqual(training_feedback(Trajectory(env.history), evidence).reward, -2)
