"""Keep endpoint selection fixed before constructing a held-out optical task."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from optics_gym.curriculum.tasks import generate
from optics_gym.evaluation import protocol
from optics_gym.groups import train
from optics_gym.language import policy, sft, validation
from optics_gym.records import digest


class FrozenComparison(unittest.TestCase):
    def test_candidates_and_controls(self):
        data = protocol.recipe()
        self.assertEqual(digest(data), protocol.PROTOCOL)
        self.assertEqual(set(data["roots"]), {"symmetric", "retrofocus"})
        self.assertEqual(data["limits"], {"calls": 20, "work": 26, "first_order": True})
        self.assertEqual(data["policies"], {
            "scripted": "curvature-client-v1", "numerical": "kit-only-v1",
            "hybrid": "polished-v1", "sft": protocol.SFT, "grpo": protocol.GRPO})
        self.assertEqual(len(data["candidates"]), 24)
        seeds = set()
        for row, spec in zip(data["candidates"], protocol.CANDIDATES, strict=True):
            self.assertEqual(row["wavelength_nm"], (550, 500, 620)[spec.seed % 3])
            self.assertEqual([r["replica"] for r in row["streams"]], [21, 22])
            seeds.update(r["seed"] for r in row["streams"])
            with self.assertRaisesRegex(ValueError, "reserved"):
                generate(spec, "final")
        self.assertEqual(len(seeds), 48)
        self.assertTrue(seeds.isdisjoint(seed for p in train.PLANS for seed in p.streams))
        self.assertTrue(seeds.isdisjoint(validation.stream(s, r) for s in validation.LESSONS
                                         for r in validation.REPLICAS))

    def test_no_reselection(self):
        for name, replacement in (("REPLICAS", (1, 2)), ("GRPO", protocol.SFT),
                                  ("CANDIDATES", protocol.CANDIDATES[::-1]),
                                  ("LIMITS", protocol.LIMITS | {"work": 25}),
                                  ("CONTROLS", protocol.CONTROLS | {"hybrid": "hybrid"})):
            with patch.object(protocol, name, replacement), self.assertRaisesRegex(
                    ValueError, "Frozen protocol"):
                protocol.recipe()

    def test_preflight_and_immutable_weights(self):
        # Generate a separate short training fixture on the CI host. Its
        # identities can never pass the actual held-out selection.
        with TemporaryDirectory() as tmp:
            experiment, groups = Path(tmp) / "sft", Path(tmp) / "groups"
            s = sft.fit(experiment)
            t = train.fit(experiment, groups, (replace(train.PLANS[0], size=2),))
            with (patch.object(policy, "restore", side_effect=AssertionError),
                  self.assertRaisesRegex(ValueError, "frozen training reports")):
                protocol.models(experiment, groups)

            # Exercise the loading path against independently held test
            # identities. No final cases are constructed in this test.
            identities = {"SFT": s["trained"], "GRPO": t["groups"][0]["policy"],
                          "EXPERIMENT": digest(s), "TRAINING": digest(t)}
            with (patch.multiple(protocol, **identities),
                  patch.object(protocol, "PROTOCOL", digest(protocol._recipe()))):
                pair = protocol.models(experiment, groups)
                self.assertEqual(pair["sft"].identity, identities["SFT"])
                self.assertEqual(pair["grpo"].identity, identities["GRPO"])
                for decoder in pair.values():
                    self.assertFalse(decoder.model.training)
                    self.assertFalse(any(p.requires_grad for p in decoder.model.parameters()))
                path = groups / "policy-0/model.safetensors"
                path.write_bytes((experiment / "trained/model.safetensors").read_bytes())
                with self.assertRaisesRegex(ValueError, "Policy checkpoint changed"):
                    protocol.models(experiment, groups)
