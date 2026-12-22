from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from optics_gym import (
    Batch, Episode, Evidence, TrainingSet, Trajectory, recorded, run_batch, training_feedback,
)
from optics_gym.batch import example_requests
from optics_gym.project import FOCUS, RELAY
from optics_gym.records import canonical, digest
from optics_gym.rollouts import POLICY


def rehash(data):
    data["sha256"] = digest({k: v for k, v in data.items() if k != "sha256"})
    return canonical(data)


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.requests = example_requests(split="train")
        cls.batch = run_batch(cls.requests)
        cls.dataset = TrainingSet(cls.batch)
        cls.data = json.loads(cls.dataset.to_json())

    def test_exact_round_trip_and_public_provenance(self):
        text = self.dataset.to_json()
        restored = TrainingSet.from_json(text, expected_sha256=self.dataset.identity)
        self.assertEqual(restored.batch, self.batch)
        self.assertEqual(restored.to_json(), text)
        self.assertEqual(TrainingSet(run_batch(reversed(self.requests))).to_json(), text)
        self.assertNotIn(RELAY.name, text)
        self.assertNotIn(RELAY.recording_sha256, text)
        self.assertNotIn(str(Path.cwd()), text)
        source, = self.data["recordings"].values()
        self.assertEqual(source["notice"], FOCUS.fixture.with_name("LICENSE").read_text())
        self.assertEqual(source["family"], FOCUS.name)
        raw = json.loads(FOCUS.readings.read_bytes())
        samples = {s["project_sha256"]: s for s in raw.pop("samples")}
        self.assertEqual(raw, source["metadata"])
        visited = {s.before.project_sha256 for trace in self.batch.traces for s in trace.steps}
        self.assertEqual(set(self.data["measurements"]), visited)
        self.assertEqual(len(visited), 9)
        for project, row in self.data["measurements"].items():
            evidence = Evidence.from_dict(row["evidence"])
            self.assertEqual(evidence.project_sha256, project)
            self.assertEqual(evidence.recording_sha256, FOCUS.recording_sha256)
            self.assertIsNone(evidence.arena_evidence)
            self.assertEqual(row["os_project_hash"], samples[project]["os_project_hash"])
            self.assertEqual(row["engine_input_hash"], samples[project]["engine_input_hash"])

    def test_examples_expose_only_observations_available_before_each_action(self):
        examples = list(self.dataset.examples())
        self.assertEqual(len(examples), 12)
        by_id = {trace.identity: trace for trace in self.batch.traces}
        for example in examples:
            trace = by_id[example.trajectory_sha256]
            current, reading = example.history[-1]
            self.assertEqual(example.target, trace.steps[current.index].action)
            self.assertEqual(example.target.expected_observation, current.identity)
            self.assertEqual(reading, recorded(current))
            prefix = trace.steps[:current.index + 1]
            self.assertEqual(example.history, tuple((step.before, recorded(step.before)) for step in prefix))
            final = recorded(trace.steps[-1].observation)
            self.assertEqual(example.episode_reward, training_feedback(trace, final).reward)

    def test_weight_changes_only_affect_the_training_section_and_hash(self):
        changed = TrainingSet(self.batch, target_bonus=50, cost_per_attempt=3)
        self.assertNotEqual(changed.identity, self.dataset.identity)
        other = json.loads(changed.to_json())
        for key in ("batch", "measurements", "recordings"):
            self.assertEqual(other[key], self.data[key])
        self.assertNotEqual(other["training"], self.data["training"])
        self.assertEqual(TrainingSet.from_json(changed.to_json()), changed)
        with self.assertRaisesRegex(ValueError, "identity"):
            TrainingSet.from_json(changed.to_json(), expected_sha256=self.dataset.identity)
        for bad in (True, -1, 1.0, 2**63):
            with self.assertRaises(ValueError):
                TrainingSet(self.batch, cost_per_attempt=bad)

    def test_reject_evaluation_even_with_rehashed_export(self):
        for split in (None, "evaluation"):
            batch = run_batch(example_requests(split=split))
            with self.assertRaisesRegex(ValueError, "leakage"):
                TrainingSet(batch)
            data = deepcopy(self.data)
            data["batch"] = batch.to_dict()
            with self.assertRaisesRegex(ValueError, "leakage"):
                TrainingSet.from_json(rehash(data))

    def test_exclude_unverified_client_metadata(self):
        request = self.requests[0]
        trace = request.execute()
        for extra in ({"kit_node": "client-node"}, {"model_version": "client-model"}):
            env = Episode(variant=request.variant, seed=request.seed, agent_version=POLICY,
                          attempt_limit=request.attempt_limit, **extra)
            for step in trace.steps:
                if step.action.kind == "submit":
                    env.submit()
                else:
                    env.move_lens(step.action.z_mm)
            with self.assertRaisesRegex(ValueError, "policy"):
                TrainingSet(Batch((Trajectory(env.history),)))

    def test_reimport_recomputes_measurements_sources_and_labels(self):
        project = next(iter(self.data["measurements"]))
        trajectory = self.batch.traces[0].identity
        for path, value in [
            (["measurements", project, "evidence", "beam_radius_mm"], 0.0),
            (["measurements", project, "evidence", "arena_evidence"], {"total": 1}),
            (["measurements", project, "engine_input_hash"], "0" * 64),
            (["recordings", FOCUS.recording_sha256, "notice"], ""),
            (["recordings", FOCUS.recording_sha256, "metadata", "engine_build_id"], "other"),
            (["training", "outcomes", trajectory, "reward"], 99),
            (["training", "outcomes", trajectory, "attempt_cost"], False),
            (["training", "cost_per_attempt"], 0), (["extra"], {}), (["measurements"], {}),
        ]:
            data = deepcopy(self.data)
            target = data
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                TrainingSet.from_json(rehash(data))
        with self.assertRaisesRegex(ValueError, "Duplicate field"):
            TrainingSet.from_json('{"training":{},' + self.dataset.to_json()[1:])

    def test_cli_reimport_non_overwrite_and_split_failure_before_output(self):
        args = [sys.executable, "-m", "optics_gym.training"]
        with TemporaryDirectory() as directory:
            source = Path(directory) / "input.json"
            target = Path(directory) / "output.json"
            export = args + ["--export", str(source), "--output", str(target)]
            source.write_text(run_batch(example_requests()).to_json())
            failure = subprocess.run(export, capture_output=True, text=True)
            self.assertEqual(failure.returncode, 2)
            self.assertIn("leakage", failure.stderr)
            self.assertFalse(target.exists())
            source.write_text(self.batch.to_json())
            subprocess.run(export + ["--expected-sha256", self.batch.identity], check=True, capture_output=True)
            verify = args + ["--verify", str(target)]
            check = subprocess.run(verify + ["--expected-sha256", self.dataset.identity],
                                   capture_output=True, check=True, text=True)
            self.assertIn("Verified 12 training decisions", check.stdout)
            for command in (export, verify + ["--target-bonus", "2"], verify + ["--expected-sha256", "x"]):
                self.assertEqual(subprocess.run(command, capture_output=True).returncode, 2)
            self.assertEqual(target.read_text().strip(), self.dataset.to_json())
            target.write_text("{}")
            result = subprocess.run(verify, capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertNotIn("Verified", result.stdout)
