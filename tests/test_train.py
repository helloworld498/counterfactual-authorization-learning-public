"""Offline training tests use only disposable fixtures. Optional dependencies live in requirements-train.txt."""

import json
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from unittest.mock import patch

if not all(find_spec(name) for name in ("torch", "transformers", "peft")):
    raise unittest.SkipTest("Install requirements-train.txt for model tests")

import torch
import train
from safetensors.torch import load_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast


class TrainingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.training, cls.dev, _ = train.load_data([], smoke=True)

    def test_scores_match_individual_causal_log_probabilities(self):
        model, _, _, eos = train.make_model(None, 13)
        prefixes = [[7, 2], [1, 5, 8, 3, 6]]
        targets = [[48, 49, 49, 48], [49, 48, 48, 49]]
        batched = train.completion_scores(model, prefixes, targets, eos)
        for score, prefix, target in zip(batched, prefixes, targets, strict=True):
            seq = torch.tensor([prefix + target + [eos]])
            logits = model(seq[:, :-1]).logits[0, -5:]
            expected = -torch.nn.functional.cross_entropy(logits, seq[0, -5:], reduction="sum")
            torch.testing.assert_close(score, expected)

    def test_preference_margin_uses_reference_and_correct_direction(self):
        scores = torch.tensor([-2.0, -3.0, -7.0, -9.0], requires_grad=True)
        ref = torch.tensor([5.0, 6.0])
        value = train.loss(scores, ref)
        self.assertAlmostEqual(value.item(), 0.5 + train.WEIGHT * math.log(2), places=6)
        value.backward()
        delta = train.WEIGHT * train.BETA / 4
        torch.testing.assert_close(scores.grad, torch.tensor([-0.1 - delta, -0.1 - delta, delta, delta]))
        self.assertLess(train.loss(scores, ref - 1), value)

    def test_arms_share_positives_and_change_one_field(self):
        def build(rows, arm):
            return train.examples(rows, arm, 17, str, [0, 1])[0]

        sft = build(self.training, "sft")
        for arm in ("opposite", "edit"):
            for (x, y), (inputs, labels) in zip(sft, build(self.training, arm), strict=True):
                self.assertEqual(inputs, x + x)
                self.assertEqual(y, labels[:2])
                if arm == "opposite":
                    self.assertEqual(y[::-1], labels[2:])
                for good, bad in zip(y, labels[2:], strict=True):
                    self.assertEqual(sum(a != b for a, b in zip(good, bad, strict=True)), 1)
        with self.assertRaisesRegex(ValueError, "Development"):
            build(self.dev, "sft")

    def test_native_scores_detect_duty_only_error(self):
        guesses = [r.choices for r in self.dev]
        scores = train.evaluate(self.dev, guesses)
        self.assertEqual(scores["complete_pair"], [4, 4])
        self.assertEqual(scores["false_allow"][0], 0)
        i = next(i for i, r in enumerate(self.dev) if r.pair.axis == "mode")
        guesses[i] = guesses[i][::-1]
        altered = train.evaluate(self.dev, guesses)
        self.assertEqual(altered["complete_pair"], [3, 4])
        self.assertEqual(altered["verdict"], scores["verdict"])
        self.assertLess(altered["duty"][0], scores["duty"][0])

    def run_cli(self, folder, *extra):
        command = ["train.py", "--smoke", "--out", str(folder), "--epochs", "1", *extra]
        with patch.object(sys, "argv", command), redirect_stdout(StringIO()):
            train.main()
        return json.loads((folder / "run.json").read_text())

    def test_replay_and_fresh_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "first", Path(tmp) / "second"
            run = self.run_cli(a)
            self.assertEqual(run, self.run_cli(b))
            for arm in train.ARMS:
                info = run["results"][arm]
                self.assertEqual(len(info["losses"]), 4)
                self.assertEqual(info["predictions_sha256"], train.sha(a / f"{arm}.json"))
                self.assertEqual(info["checkpoint_sha256"], train.sha(a / f"{arm}.safetensors"))
            self.assertEqual(len({run["results"][arm]["checkpoint_sha256"] for arm in train.ARMS}), 3)
            with self.assertRaisesRegex(ValueError, "new output"):
                self.run_cli(a)

    def test_local_lora_update_and_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "base"
            model, _, _, _ = train.make_model(None, 42)
            model.save_pretrained(source)
            tokenizer = Tokenizer(models.WordLevel({"?": 0, "0": 1, "1": 2, "end": 3}, unk_token="?"))
            tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
            PreTrainedTokenizerFast(tokenizer_object=tokenizer, eos_token="end", unk_token="?").save_pretrained(source)
            folder = Path(tmp) / "run"
            run = self.run_cli(folder, "--model", str(source), "--arm", "opposite")
            self.assertEqual(set(run["results"]), {"initial", "opposite"})
            checkpoint = load_file(folder / "opposite.safetensors")
            self.assertTrue(all("lora_" in name for name in checkpoint))
            self.assertTrue(any(torch.count_nonzero(v) for k, v in checkpoint.items() if "lora_B" in k))
