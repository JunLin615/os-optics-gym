from dataclasses import replace
import json
import unittest

from optics_gym import (
    Episode, Evidence, Trajectory, Variant, recorded, validate_split, variant_for_task,
)
from optics_gym.project import FAMILIES, FOCUS, RELAY, lens_position, load_project
from optics_gym.records import digest


class VariantTests(unittest.TestCase):
    def test_permutation_covers_every_nonparent_design_and_only_moves_the_lens(self):
        for family in FAMILIES:
            parent = load_project(family.name)
            original = lens_position(parent)[2]
            starts = set()
            for seed in reversed(range(15)):
                variant = Variant.create(family.name, seed)
                self.assertEqual(Variant.from_json(variant.to_json()), variant)
                self.assertEqual(variant.parent_project_sha256, digest(parent))
                self.assertEqual(variant.split, family.split)
                env = Episode(variant=variant, seed=822)
                observation = env.observe()
                self.assertEqual(observation.run.seed, 822)
                self.assertEqual(variant_for_task(observation.task), variant)
                self.assertEqual(observation.task.initial_project_sha256, digest(env.project))
                self.assertEqual(variant.project(), env.project)
                starts.add(observation.lens_z_mm)
                restored = env.project
                lens_position(restored)[2] = original
                self.assertEqual(restored, parent)
            self.assertEqual(starts, set(range(95, 111)) - {original})
        self.assertEqual(Episode(variant=Variant.create(FOCUS.name, 0)).observe().lens_z_mm, 103)
        self.assertEqual(Episode(variant=Variant.create(RELAY.name, 0)).observe().lens_z_mm, 95)

    def test_seed_aliases_keep_lineage_and_cannot_share_actions(self):
        a = Variant.create(FOCUS.name, 0)
        b = Variant.create(FOCUS.name, 15)
        self.assertEqual(a.project(), b.project())
        self.assertNotEqual(a.identity, b.identity)
        self.assertEqual(a.parent_project_sha256, b.parent_project_sha256)
        old = Episode(variant=a).move_lens(105).action
        with self.assertRaisesRegex(ValueError, "Stale"):
            Episode(variant=b).step(old)
        with self.assertRaisesRegex(ValueError, "leakage"):
            validate_split(training=[a], evaluation=[b])

    def test_only_the_registered_family_split_is_valid(self):
        train = Variant.create(FOCUS.name, 1)
        held = Variant.create(RELAY.name, 1)
        validate_split(training=[train], evaluation=[held])
        for left, right in (([held], []), ([], [train]), ([held], [train]), ([train, held], [held])):
            with self.assertRaisesRegex(ValueError, "leakage"):
                validate_split(training=left, evaluation=right)
        for patch in ({"family": "alias"}, {"family": FOCUS.name, "split": "train"},
                      {"split": "train"}, {"parent_project_sha256": "a" * 64},
                      {"seed": True}, {"seed": -1}, {"seed": 2**63}):
            with self.assertRaises(ValueError):
                Variant.from_dict(held.to_dict() | patch)
        with self.assertRaises(ValueError):
            Episode(variant=held.to_dict())

    def test_second_family_has_its_own_recording_and_optimum(self):
        env = Episode(variant=Variant.create(RELAY.name, 3), attempt_limit=17)
        data = json.loads(RELAY.readings.read_bytes())
        self.assertEqual(data["fixture_sha256"], RELAY.fixture_sha256)
        self.assertEqual(len(data["samples"]), 16)
        self.assertEqual(env.observe().screen_z_mm, 163)
        self.assertEqual(env.observe().max_beam_radius_mm, 0.017)
        for position in range(95, 111):
            observation = env.move_lens(position).observation
            result = recorded(observation)
            self.assertEqual(result.source, "local_os")
            self.assertEqual(result.recording_sha256, RELAY.recording_sha256)
            self.assertEqual(result.assessment, "MET" if position in (100, 101) else "UNMET")
            self.assertEqual(Evidence.from_json(result.to_json()), result)
            with self.assertRaises(ValueError):
                replace(result, recording_sha256=FOCUS.recording_sha256)
        env.submit()
        self.assertEqual(Trajectory(env.history).replay().project, env.project)

    def test_reset_and_replay_recover_the_variant_from_task_identity(self):
        for family in FAMILIES:
            variant = Variant.create(family.name, 2**63 - 1)
            env = Episode(variant=variant)
            initial = env.observe()
            env.move_lens(120)
            env.move_lens(103)
            env.submit()
            saved = Trajectory(env.history).to_json()
            self.assertEqual(env.reset().task, initial.task)
            self.assertEqual(env.project, variant.project())
            restored = Trajectory.from_json(saved).replay()
            self.assertEqual(variant_for_task(restored.observe().task), variant)
            self.assertEqual(Trajectory(restored.history).to_json(), saved)
        self.assertIsNone(variant_for_task(Episode().observe().task))

    def test_cannot_relabel_an_existing_trajectory_as_another_family_or_derivation(self):
        env = Episode(variant=Variant.create(RELAY.name, 0))
        step = env.submit()
        for name in ("green-focus", "green-focus/rail-v1/0", "red-relay/rail-v1/00",
                     "red-relay/rail-v1/1", "red-relay/rail-v2/0", "unknown/rail-v1/0"):
            task = replace(step.before.task, name=name)
            before = replace(step.before, task=task)
            forged = replace(step, before=before, observation=replace(step.observation, task=task),
                             action=replace(step.action, expected_observation=before.identity))
            with self.subTest(name=name), self.assertRaises(ValueError):
                Trajectory.from_json(Trajectory((forged,)).to_json()).replay()

    def test_g0_recovery_hash_has_not_changed(self):
        env = Episode()
        env.move_lens(120)
        env.move_lens(105)
        env.submit()
        trace = Trajectory(env.history)
        expected = "8ee3e23ee10a36ea99749f49dc08648abc307e74f1a7033d9c1d9601de3a4a68"
        self.assertEqual(trace.replay(expected_sha256=expected).project, env.project)
