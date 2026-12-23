"""Run the five-way comparison machinery on a validation lens, without final-family training."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from optics_gym.checkpoint import read
from optics_gym.curriculum import families
from optics_gym.curriculum.tasks import Lesson, generate
from optics_gym.evaluation import optics, protocol, report, runner
from optics_gym.groups import Plan, frozen, train
from optics_gym.language import sft, validation
from optics_gym.records import canonical, digest


class FinalComparison(unittest.TestCase):
    def test_exclude_unresolved_and_repeated_briefs_before_dispatch(self):
        recipe = protocol.recipe()
        first, second = protocol.CANDIDATES[:2]
        root = recipe["roots"][first.source]

        def fake(status):
            return {"status": status, "origin": {"root_sha256": root},
                    "brief": {"field": {"wavelength_nm": 550}},
                    "witness": {"evidence": {"spots": []}}}

        row = recipe["candidates"][0]
        rows = [row, recipe["candidates"][3], row]
        examples = [fake("unresolved"), fake("verified"), fake("verified")]
        with patch.object(runner, "generate", side_effect=examples):
            selected, jobs = runner._select(recipe | {"candidates": rows})
        self.assertEqual([c["status"] for c in selected], ["unresolved", "verified", "duplicate"])
        self.assertEqual([(j.spec.seed, j.replica) for j in jobs], [(3, 21), (3, 22)])
        with patch.object(runner, "generate", side_effect=RuntimeError), self.assertRaises(RuntimeError):
            runner._select(recipe)
        for spec in (first, second):
            with self.assertRaisesRegex(ValueError, "reserved"):
                generate(spec, "final")

    def test_access_is_local_and_never_grants_training(self):
        first = protocol.CANDIDATES[0]
        other = protocol.CANDIDATES[-1]
        with runner._access(first):
            self.assertEqual(families.select(first.source, "final").split, "final")
            with self.assertRaisesRegex(ValueError, "reserved"):
                families.select(other.source, "final")
            with self.assertRaisesRegex(ValueError, "outside"):
                Plan(first, 0, 2)
            with self.assertRaisesRegex(ValueError, "outside"):
                families.select(first.source, "validation")
        with self.assertRaisesRegex(ValueError, "reserved"):
            families.select(first.source, "final")

    def test_keep_empty_families_and_charge_misses(self):
        # Synthetic stream accounting. An unresolved family supplies
        # no observations. A missing submission still spends its budget.
        family, other = protocol.SOURCES
        missed = {"terminal": "exhaustion", "outcome": None,
                  "usage": {"calls": 4, "work": 26, "failed_calls": 1}, "inference": {}}
        sharp = {"terminal": "submission",
                 "outcome": {"meets": False, "worst_um": 8., "failed": ["count"]},
                 "usage": {"calls": 3, "work": 3}, "inference": {}}
        case = {"spec": {"source": family, "level": "repair"}, "wavelength_nm": 550,
                "brief_sha256": "synthetic", "runs": dict.fromkeys(report.NAMES, sharp)}
        case["runs"]["grpo"] = missed
        result = report.summarize([case])
        self.assertEqual(result["all"], result["families"][family])
        self.assertEqual(result["all"], result["levels"]["repair"])
        empty = result["families"][other]
        self.assertEqual((empty["briefs"], empty["streams"]), (0, 0))
        self.assertIsNone(empty["paired"][0]["success"]["delta"])
        policies = result["all"]["policies"]
        self.assertEqual(policies["sft"]["failed"], {"count": 1})
        self.assertEqual(policies["sft"]["mean_worst_um"], 8.)
        self.assertEqual(policies["grpo"]["terminal"], {"exhaustion": 1})
        self.assertEqual(policies["grpo"]["usage"], missed["usage"])
        self.assertEqual((policies["grpo"]["attempts"], policies["grpo"]["submitted"]), (1, 0))
        self.assertIsNone(policies["grpo"]["mean_worst_um"])
        primary = result["all"]["paired"][0]
        self.assertEqual(primary["success"]["delta"], 0.)
        self.assertEqual(primary["worst_um"]["pairs"], 0)

    def test_preflight_before_selection(self):
        with TemporaryDirectory() as tmp, patch.object(runner, "_select", side_effect=AssertionError):
            path = Path(tmp) / "runs"
            for workers in (0, True, 3):
                with self.assertRaises(ValueError):
                    runner.evaluate(tmp, tmp, path, workers=workers)
            self.assertFalse(path.exists())
            with self.assertRaises(FileNotFoundError):
                runner.evaluate(tmp, tmp, path)
            self.assertEqual(list(path.iterdir()), [])

    def test_live_validation_lens_and_actual_decoder_inputs(self):
        # The CI host builds its own small SFT and one two-member
        # GRPO group. Exercise the panel only on the open telephoto.
        with TemporaryDirectory() as tmp:
            s, g, root = (Path(tmp) / name for name in ("sft", "group", "results"))
            experiment = sft.fit(s)
            training = train.fit(s, g, (replace(train.PLANS[0], size=2),))
            pair = {"sft": frozen(s / "trained", experiment["trained"]),
                    "grpo": frozen(g / "policy-0", training["groups"][0]["policy"])}
            spec = Lesson("telephoto", "focus", 0)
            brief = generate(spec, "validation")["brief"]
            seed = validation.stream(spec, 21)
            job = runner.Episode(spec, 550, digest(brief), 21, seed, "validation")
            live = {name: [] for name in pair}

            def capture(name):
                def hook(module, args):
                    self.assertFalse(torch.is_grad_enabled())
                    self.assertFalse(module.training)
                    live[name].append(args[0].shape[1])
                return hook

            for name, decoder in pair.items():
                self.addCleanup(decoder.model.register_forward_pre_hook(capture(name)).remove)
            with (patch.object(runner, "_models", return_value=pair),
                  patch.object(runner, "_select", return_value=([{"status": "verified"}], [job])),
                  patch.object(train, "learn", side_effect=AssertionError),
                  patch.object(sft, "fit", side_effect=AssertionError)):
                compared = runner.evaluate(s, g, root)
                self.assertEqual(compared, runner.evaluate(s, g, root, replay=True))
                case = read(root / job.file)
                section = compared["summary"]["all"]
                self.assertEqual(set(section["policies"]), set(report.NAMES))
                self.assertEqual(section["streams"], 1)
                self.assertEqual(len(section["paired"]), 3)
                for name, raw in case["runs"].items():
                    session = raw["record"]["session"]
                    self.assertEqual(session["brief_sha256"], digest(brief))
                    self.assertEqual(session["split"], "validation")
                    self.assertEqual(session["seed"], seed)
                    self.assertEqual(session["limits"], {"calls": 20, "work": 26})
                    stats = section["policies"][name]
                    self.assertEqual(stats["submitted"], 1)
                    costs = stats["inference"]
                    if name in pair:
                        self.assertGreater(costs["forward_passes"], 0)
                        # One live episode plus two complete replays.
                        self.assertEqual(3 * costs["input_tokens"], sum(live[name]))
                        self.assertEqual(3 * costs["forward_passes"], len(live[name]))
                    else:
                        self.assertEqual(sum(costs.values()), 0)

                # Only the exact archived panel may open a saved stream
                # for model-free replay. This fixture uses its own receipt.
                stream = root / job.file
                with self.assertRaisesRegex(ValueError, "published"):
                    optics.replay(stream, "sft")
                with (patch.object(optics, "COMPARISON", digest(compared)),
                      patch.object(runner, "_models", side_effect=AssertionError)):
                    self.assertEqual(optics.replay(stream, "sft"), case["runs"]["sft"]["record"])
                    self.assertIsNone(families._final_source.get())
                    with self.assertRaisesRegex(ValueError, "policy"):
                        optics.replay(stream, "unknown")

                # Rehash a changed reading. Regeneration must still catch it.
                item = case["runs"]["scripted"]
                result = item["record"]["conversation"]["messages"][-1]["content"]["result"]
                result["evidence"]["spots"][0]["rms_um"] += .01
                item["record_sha256"] = digest(item["record"])
                (root / job.file).write_text(canonical(case))
                with (patch.object(optics, "COMPARISON", digest(compared)),
                      patch.object(optics.dialogue, "replay", side_effect=AssertionError),
                      self.assertRaisesRegex(ValueError, "stream")):
                    optics.replay(stream, "scripted")
                with self.assertRaisesRegex(ValueError, "spot"):
                    runner.evaluate(s, g, root, replay=True)
