import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from safetensors.torch import load_file, save_file
import torch

from optics_gym.checkpoint import read
from optics_gym.dialogue import qwen
from optics_gym.language import policy, sft
from optics_gym.language.batches import IGNORE, Window, batch, example
from optics_gym.language.turns import SOURCES, collect
from optics_gym.records import digest


class Supervision(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.folder = cls.root / "training"
        cls.report = sft.fit(cls.folder)
        cls.relay = collect((SOURCES[0],))

    def restore(self, name):
        return policy.restore(self.folder / name, self.report[name])

    def test_real_epoch_and_snapshot_lineage(self):
        before, tok, window, start = self.restore("initial")
        after, saved, same, recipe = self.restore("trained")
        self.assertEqual(read(self.folder / "experiment.json"), self.report)
        self.assertEqual((tok.identity, window), (saved.identity, same))
        self.assertEqual(start["sources_sha256"], digest(start["sources"]))
        self.assertEqual(start["sources"][0], self.relay[1][0])
        self.assertEqual(start["parameters"], 58528)
        self.assertEqual(recipe["initial"], self.report["initial"])
        self.assertEqual(sorted(recipe["order"]), list(range(38)))
        self.assertEqual(len(recipe["steps"]), 19)
        self.assertEqual(sum(s["tokens"] for s in recipe["steps"]), 1338)
        self.assertTrue(all(s["gradient_l2"] > 0 for s in recipe["steps"]))
        for key in ("before", "after"):
            self.assertEqual(recipe[key], self.report[key])
            self.assertEqual(recipe[key]["tokens"], 1338)
        self.assertLess(recipe["after"]["nats_per_token"], recipe["before"]["nats_per_token"])
        self.assertFalse(torch.equal(before.lm_head.weight, after.lm_head.weight))
        self.assertFalse(torch.equal(before.model.embed_tokens.weight, after.model.embed_tokens.weight))
        again = self.restore("trained")[0]
        for x, y in zip(after.parameters(), again.parameters(), strict=True):
            self.assertTrue(torch.equal(x, y))
        with self.assertRaises(FileExistsError):
            sft.fit(self.folder)

    def test_loss_and_first_adam_step_against_full_causal_model(self):
        model, tok, window, _ = self.restore("initial")
        rows = [example(self.relay[0][i], tok, window) for i in (2, 7)]
        inputs = batch(rows, tok.pad)
        self.assertTrue((inputs["attention_mask"] == 0).any())
        # Directly index preceding logits from row boundaries, independently of labels.
        logits = model(**inputs, use_cache=False)
        terms = []
        for i, row in enumerate(rows):
            scores = logits.logits[i, row.prompt_size - 1:len(row.ids) - 1].double()
            targets = torch.tensor(row.ids[row.prompt_size:])
            terms.extend(torch.logsumexp(scores, dim=1) - scores[torch.arange(len(scores)), targets])
        manual = torch.stack(terms).mean()
        loss, count = sft.action_loss(model, inputs)
        self.assertEqual(count, len(terms))
        self.assertAlmostEqual(loss.item(), manual.item(), delta=2e-6)
        self.assertAlmostEqual(loss.item(), logits.loss.item(), delta=2e-6)
        weight = model.lm_head.weight
        gradient, = torch.autograd.grad(logits.loss, weight)
        start = weight.detach().clone()
        settings = self.restore("trained")[3]["settings"]
        stats = sft.update(model, inputs, torch.optim.AdamW(model.parameters(), **settings))
        self.assertEqual(stats["tokens"], count)
        self.assertGreater(gradient.abs().max().item(), 0.001)
        # At t=1 both moments reduce to the raw gradient and its square after correction.
        expected = start - 0.003 * gradient / (gradient.abs() + 1e-8)
        torch.testing.assert_close(weight, expected, atol=2e-6, rtol=0)
        with self.assertRaisesRegex(ValueError, "Missing action"):
            sft.action_loss(model, inputs | {"labels": torch.full_like(inputs["labels"], IGNORE)})

    def test_trusted_local_weights_and_bad_inputs(self):
        model, tok, window, _ = self.restore("initial")
        local = self.root / "user"
        model.save_pretrained(local)
        tok.save(local / "tokenizer.json")
        template = "test-only template"
        (local / "tokenizer_config.json").write_text(json.dumps({"chat_template": template}))
        with self.assertRaisesRegex(ValueError, "pinned"):
            sft.codec.local(local)
        # Exercise the local directory path with an offline stand-in for the external template.
        with patch.object(qwen, "TEMPLATE_SHA256", hashlib.sha256(template.encode()).hexdigest()), \
                patch.object(sft, "collect", return_value=self.relay):
            out = self.root / "local-output"
            report = sft.fit(out, weights=local)
            copied, _, _, source = policy.restore(out / "initial", report["initial"])
            self.assertEqual(source["kind"], "local")
            self.assertTrue(torch.equal(copied.lm_head.weight, model.lm_head.weight))
            _, _, _, recipe = policy.restore(out / "trained", report["trained"])
            self.assertEqual(recipe["settings"]["lr"], 0.00001)
            self.assertEqual(len(recipe["steps"]), 7)
        with self.assertRaisesRegex(ValueError, "context"):
            policy.local(local, tok, Window(window.context + 1))
        weights = local / "model.safetensors"
        params = {name: value.clone() for name, value in load_file(weights).items()}
        del params["model.norm.weight"]
        save_file(params, weights)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            policy.local(local, tok, window)

    def test_identity_and_file_checks(self):
        source = self.folder / "trained"
        with self.assertRaisesRegex(ValueError, "checkpoint changed"):
            policy.restore(source, self.report["initial"])
        for name in ("manifest.json", "model.safetensors", "config.json", "tokenizer.json"):
            with self.subTest(name=name):
                altered = self.root / ("bad-" + name)
                shutil.copytree(source, altered)
                (altered / name).write_bytes(b"{}")
                with self.assertRaisesRegex(ValueError, "checkpoint changed"):
                    policy.restore(altered, self.report["trained"])
