from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from optics_gym.curriculum.tasks import Lesson
from optics_gym.dialogue import qwen
from optics_gym.dialogue.export import export
from optics_gym.language import codec
from optics_gym.language.batches import IGNORE, Window, batch, example, prompt
from optics_gym.language.turns import SOURCES, Source, collect
from optics_gym.records import digest


class ActionBatches(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.turns, cls.manifest = collect()
        cls.codec = codec.fixture(cls.turns)
        cls.rows = [example(t, cls.codec, Window()) for t in cls.turns]

    def test_public_exchanges_exact_answer_padding_and_shift(self):
        self.assertEqual([r["turns"] for r in self.manifest], [13, 12, 13])
        self.assertEqual([t["target"]["name"] for t in self.turns].count("rollback"), 2)
        self.assertEqual(self.codec.size, 768)
        pack = batch(self.rows, self.codec.pad)
        inputs, mask, labels = (pack[k] for k in ("input_ids", "attention_mask", "labels"))
        self.assertTrue((mask == 0).any())
        self.assertTrue(any(row.dropped for row in self.rows))
        for i, (turn, row) in enumerate(zip(self.turns, self.rows, strict=True)):
            ctx, target = turn["context"], turn["target"]
            chat = qwen.messages(ctx)
            # Enumerate complete histories from the shortest suffix upwards.
            tails = [chat[:2] + chat[n:] for n in range(max(2, len(chat) - 2), 1, -2)]
            fits = [qwen.render(t) for t in tails
                    if len(self.codec.encode(qwen.render(t))) + 192 <= 2048]
            text = self.codec.decode(inputs[i, :row.prompt_size].tolist())
            self.assertEqual(text, fits[-1])
            self.assertEqual(row.dropped, (len(chat) - len(tails[len(fits) - 1])) // 2)
            answer = qwen.completion(qwen.assistant(target))
            self.assertEqual(self.codec.decode(row.ids), text + answer)
            self.assertEqual(inputs[i, :len(row.ids)].tolist(), list(row.ids))
            self.assertTrue(torch.all(mask[i, :len(row.ids)] == 1))
            self.assertTrue(torch.all(mask[i, len(row.ids):] == 0))
            self.assertTrue(torch.all(inputs[i, len(row.ids):] == self.codec.pad))
            self.assertTrue(torch.all(labels[i, :row.prompt_size] == IGNORE))
            self.assertTrue(torch.all(labels[i, len(row.ids):] == IGNORE))
            self.assertEqual(labels[i, row.prompt_size:len(row.ids)].tolist(), self.codec.encode(answer))
            # The last prompt token predicts the first answer token, up to im_end.
            shifted = labels[i, 1:]
            active = torch.where(shifted != IGNORE)[0]
            self.assertEqual(active.tolist(), list(range(row.prompt_size - 1, len(row.ids) - 1)))
            self.assertEqual(shifted[active[-1]].item(), self.codec.end)
            self.assertEqual(qwen.parse(self.codec.decode(shifted[active].tolist()), ctx), target)

    def test_failure_history_retained_and_windows_never_split_an_exchange(self):
        correction = self.turns[2]
        self.assertEqual(correction["target"]["call_id"], "call_4")
        ctx = correction["context"]
        ids, dropped = prompt(ctx, self.codec, Window())
        self.assertEqual(dropped, 0)
        self.assertIn("invalid_edit", self.codec.decode(ids))
        chat = qwen.messages(ctx)
        latest = self.codec.encode(qwen.render(chat[:2] + chat[-2:]))
        self.assertEqual(prompt(ctx, self.codec, Window(len(latest) + 192)), (latest, 2))
        with self.assertRaisesRegex(ValueError, "latest complete"):
            prompt(ctx, self.codec, Window(len(latest) + 191))
        with self.assertRaisesRegex(ValueError, "complete action"):
            example(correction, self.codec, Window(action=5))
        with self.assertRaises(ValueError):
            Window(action=True)
        with self.assertRaises(ValueError):
            batch([], self.codec.pad)

    def test_reload_fixture_and_refuse_another_template(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "tokenizer.json"
            self.codec.save(path)
            copied = codec.Codec.read(path)
            self.assertEqual(copied.identity, self.codec.identity)
            self.assertEqual(example(self.turns[-1], copied, Window()), self.rows[-1])
            sample = "Unknown グラス +2.13 µm" + qwen.END
            self.assertEqual(copied.decode(copied.encode(sample)), sample)
            config = path.with_name("tokenizer_config.json")
            config.write_text(json.dumps({"chat_template": "different"}))
            with self.assertRaisesRegex(ValueError, "pinned"):
                codec.local(tmp)

    def test_strict_training_ingest(self):
        with patch("optics_gym.curriculum.tasks.reference", side_effect=AssertionError):
            with self.assertRaises(ValueError):
                Source(Lesson("telephoto", "focus", 0), "scripted")
            with self.assertRaises(ValueError):
                collect((SOURCES[0],), documents=[{"split": "validation"}])
        source = SOURCES[0]
        data = export(source.lesson)
        turns, manifest = collect((source,), documents=[data])
        self.assertEqual(turns, self.turns[:13])
        self.assertEqual(manifest[0]["export_sha256"], digest(data))
        changed = deepcopy(data)
        changed["decisions"][0]["context"]["messages"].append(turns[-1]["target"])
        with self.assertRaisesRegex(ValueError, "source changed"):
            collect((source,), documents=[changed])
        with self.assertRaises(ValueError):
            collect((source, source))
        with self.assertRaisesRegex(ValueError, "failed designs"):
            collect((Source(Lesson("relay", "coupled", 0), "scripted"),))
