import json
import unittest
from collections import UserString
from dataclasses import FrozenInstanceError, replace

from optics_gym import Action, Episode, Transition
from optics_gym.records import digest


class DecisionTests(unittest.TestCase):
    def test_reject_mutable_string_lookalikes_before_acting(self):
        env = Episode()
        initial = env.observe()
        action = Action("move_lens", initial.identity, 105)
        kind = UserString(action.kind)
        with self.assertRaises(ValueError):
            env.step(Action(kind, initial.identity, 105))
        self.assertEqual(env.observe(), initial)
        for field, value in (("kind", kind), ("schema", UserString(action.schema))):
            with self.assertRaises(ValueError):
                Action.from_dict({**action.to_dict(), field: value})
        with self.assertRaises(ValueError):
            replace(initial.task, unit=UserString("mm"))
        step = env.submit()
        for field in ("terminal_reason", "diagnostic"):
            with self.assertRaises(ValueError):
                replace(step, **{field: UserString(getattr(step, field))})

    def test_record_integers_have_portable_limits(self):
        initial = Episode().observe()
        for record, key in [(initial, "index"), (initial, "screen_z_mm"),
                            (initial.run, "reset_index"), (initial.task, "max_z_mm")]:
            for value in (2**63, 10**4300):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    type(record).from_dict({**record.to_dict(), key: value})
        for z in (-(2**63), 2**63 - 1):
            action = Action("move_lens", initial.identity, z)
            self.assertEqual(Action.from_json(action.to_json()), action)

    def test_native_decisions_round_trip(self):
        env = Episode(seed=37, agent_version="bench@2", model_version="local@1", kit_node="root")
        before = env.observe()
        self.assertEqual(before.project_sha256, digest(env.project))
        self.assertEqual(before.task.unit, "mm")
        self.assertEqual(before.run.seed, 37)
        self.assertEqual(before.run.tool_version, "gym-rail@1")
        self.assertEqual(before.run.model_version, "local@1")
        self.assertEqual(before.run.agent_version, "bench@2")
        rejected = env.move_lens(120)
        self.assertEqual(rejected.observation.kit_node, "root")
        self.assertEqual(rejected.observation.project_sha256, before.project_sha256)
        action = Action("move_lens", rejected.observation.identity, 105, "child")
        moved = env.step(Action.from_json(action.to_json()))
        self.assertEqual(moved.before, rejected.observation)
        self.assertEqual(moved.observation.kit_node, "child")
        self.assertEqual(moved.observation.project_sha256, digest(env.project))
        self.assertNotEqual(moved.observation.project_sha256, before.project_sha256)
        submitted = env.submit()
        self.assertEqual(submitted.observation.kit_node, "child")
        for record in (before.task, before.run, before, action, rejected, moved, submitted):
            data = record.to_json()
            self.assertIn("schema", json.loads(data))
            self.assertEqual(type(record).from_json(data), record)
            self.assertEqual(type(record).from_dict(record.to_dict()).to_json(), data)

    def test_stale_actions_are_not_decisions(self):
        env = Episode()
        old = Action("move_lens", env.observe().identity, 105)
        for change in (lambda: env.move_lens(120), lambda: env.move_lens(103), env.reset):
            change()
            current = env.observe()
            with self.assertRaisesRegex(ValueError, "Stale"):
                env.step(old)
            self.assertEqual(env.observe(), current)
        with self.assertRaisesRegex(ValueError, "Stale"):
            Episode(seed=1).step(old)

    def test_closed_records_and_nested_validation(self):
        step = Episode().move_lens(105)
        mutations = [
            ("", "schema", "gym.transition.v2"),
            ("", "accepted", 1),
            ("", "diagnostic", "outside_rail"),
            ("", "terminal_reason", "submission"),
            ("before.task", "unit", "inch"),
            ("before.task", "schema", "gym.task.v0"),
            ("before.run", "seed", True),
            ("before.run", "reset_index", -1),
            ("before", "kit_node", {}),
            ("action", "kind", "erase"),
            ("action", "expected_observation", "0" * 64),
            ("action", "z_mm", False),
            ("observation", "index", 3),
            ("observation", "project_sha256", step.before.project_sha256),
            ("observation", "max_beam_radius_mm", float("nan")),
            ("observation", "screen_z_mm", 156),
            ("observation", "extra", True),
        ]
        for path, key, value in mutations:
            with self.subTest(path=path, key=key):
                payload = step.to_dict()
                target = payload
                for name in path.split(".") if path else ():
                    target = target[name]
                target[key] = value
                with self.assertRaises(ValueError):
                    Transition.from_json(json.dumps(payload))
        payload = step.to_dict()
        del payload["action"]["z_mm"]
        with self.assertRaises(ValueError):
            Transition.from_dict(payload)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            Transition.from_json('{"accepted":false,' + step.to_json()[1:])

    def test_no_silent_coercion_or_mutable_aliases(self):
        env = Episode()
        with self.assertRaises(FrozenInstanceError):
            env.observe().lens_z_mm = 105
        with self.assertRaises(ValueError):
            env.step({"kind": "submit"})
        with self.assertRaises(ValueError):
            Action("submit", env.observe().identity, 105)
        for bad in (-1, 2**63, 1.5, True):
            with self.assertRaises(ValueError):
                Episode(seed=bad)
        with self.assertRaises(ValueError):
            replace(env.move_lens(120), accepted=True, diagnostic="lens_position_set")
        self.assertIsNone(env.move_lens(105).observation.kit_node)
