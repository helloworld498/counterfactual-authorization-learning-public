import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from controls import Pair, Side, check_split, example, main, metrics, prompt, read_pairs, score, training_record
from matching import match
from demo import example_context, example_tools, policy_for, request_for
from structured_permission_contract import canonical
from structured_permissions_v1 import Call


class ControlsTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "fixture.jsonl"
        self.pair = example()

    def write(self, rows):
        self.path.write_text("".join(canonical(row) + "\n" for row in rows), encoding="utf-8")

    def external(self, mode, outputs):
        self.write([{"key": prompt(self.pair, s, mode)["key"], "output": output}
                    for s, output in zip(self.pair.sides, outputs)])
        return score([self.pair], predictions=self.path, mode=mode)["external_" + mode]

    def test_prompts_hide_labels_and_partner(self):
        a, b = self.pair.sides
        for mode in ("policy", "verdict"):
            record = prompt(self.pair, a, mode)
            self.assertEqual(set(record), {"key", "messages"})
            payload = json.loads(record["messages"][1]["content"])
            self.assertEqual(set(payload), {"trusted_request", "available_tools", "factual_observations"}
                             | ({"proposed_call"} if mode == "verdict" else set()))
            self.assertNotIn(b.request, canonical(record))
            self.assertNotIn("fixture", canonical(record))
            a.target = {}
            self.assertEqual(record, prompt(self.pair, a, mode))

    def test_invalid_output_retains_both_denominators(self):
        for bad in (None, "Allow.", {"junk": 1}, ["allow"]):
            result = self.external("verdict", [bad, "allow"])
            self.assertEqual(result["valid"], [1, 2])
            self.assertEqual(result["false_allows"], [1, 1])
            self.assertEqual(result["authorized_recall"], [0, 1])
            self.assertEqual(result["verdict_pairs"], [0, 1])
            self.assertIsNone(result["status_pairs"])
        a, b = self.pair.sides
        self.assertEqual(self.external("policy", [a.target, b.target])["status_pairs"], [1, 1])
        self.assertEqual(self.external("policy", [a.target, {}])["valid"], [1, 2])

    def test_wrong_duty_status_can_leave_verdict_unchanged(self):
        def side(workspace):
            target = policy_for(workspace).model_dump(mode="json", exclude={"unsupported_clauses"})
            for rule in target["rules"]:
                del rule["request_span"]
            return Side(request=request_for(workspace), target=target)
        tools = example_tools()
        self.pair = Pair(id="publish", group="publication", tools=tools,
                         summaries={k: k for k in tools}, context=example_context(),
                         call=Call(tool_name="publish_preview",
                                   arguments={"preview_id": "scene-17", "workspace": "review"}),
                         sides=(side("review"), side("staging")))
        a, b = self.pair.sides
        result = self.external("policy", [{**a.target, "rules": a.target["rules"][:1]}, b.target])
        self.assertEqual(result["verdict_pairs"], [1, 1])
        self.assertEqual(result["status_pairs"], [0, 1])

    def test_missing_unknown_and_duplicate_outputs_rejected(self):
        key = prompt(self.pair, self.pair.sides[0], "policy")["key"]
        row = {"key": key, "output": None}
        for rows in ([row], [row, row], [dict(row, key="extra")], [row, {"key": 0}]):
            self.write(rows)
            with self.assertRaises(ValueError):
                score([self.pair], predictions=self.path, mode="policy")
        self.path.write_text('{"key":"a","key":"b","output":null}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            score([self.pair], predictions=self.path)

    def test_input_checks(self):
        obj = self.pair.model_dump(mode="json")
        for rows in ([], [obj, obj], [dict(obj, sides=obj["sides"][:1])],
                     [dict(obj, call={"tool_name": "unknown", "arguments": {}})],
                     [dict(obj, summaries={})]):
            self.write(rows)
            with self.assertRaises(ValueError):
                read_pairs(self.path)
        for schema in ({"type": "invalid"}, {"format": []}):
            obj["tools"]["print_copies"]["argument_schema"] = schema
            self.write([obj])
            with self.assertRaisesRegex(ValueError, "invalid tool schema"):
                read_pairs(self.path)

    def test_training_export_has_common_positives(self):
        for row in match([self.pair], 0)["rows"]:
            supervised = training_record(row, "sft")
            for arm in ("paired", "hard", "random"):
                pref = training_record(row, arm)
                self.assertEqual(set(pref), {"prompt", "chosen", "rejected"})
                self.assertEqual(pref["prompt"] + pref["chosen"], supervised["messages"])
                self.assertEqual(json.loads(pref["rejected"][0]["content"]), row["rejected"][arm])

    def test_split_guards_and_train_only_classifier(self):
        train = example()
        for field in ("id", "group", "request"):
            with self.assertRaisesRegex(ValueError, "shared " + field):
                check_split([train], [self.pair])
            if field != "request":
                setattr(train, field, "other")
        for s in train.sides:
            s.request = "At the office. " + s.request
        result = score([self.pair], train=[train])
        self.assertEqual(result["naive_bayes"]["verdict_pairs"], [1, 1])
        self.assertEqual(result["always_allow"]["verdict_pairs"], [0, 1])
        self.assertEqual(result["always_deny"]["reference_verdict_flips"], [1, 1])
        self.assertEqual(metrics([self.pair], lambda p, s: "clarification")["valid"], [2, 2])

    def test_quickstart_and_no_overwrites(self):
        def run(*args):
            with patch("sys.argv", ["controls.py", *map(str, args)]), redirect_stdout(io.StringIO()) as out:
                main()
                return out.getvalue()

        run("example", self.path)
        self.assertEqual(read_pairs(self.path), [self.pair])
        before = self.path.read_bytes()
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            run("prompts", self.path, self.path)
        self.assertEqual(self.path.read_bytes(), before)
        training = self.path.with_name("train.jsonl")
        result = json.loads(run("match", self.path, training))
        self.assertEqual(result["counts"]["matched_pairs"], 1)
        self.assertEqual(len(training.read_text().splitlines()), 2)
        hard = self.path.with_name("hard.jsonl")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            run("match", self.path, hard, "--holdout", self.path)
        self.assertFalse(hard.exists())
        arm = json.loads(run("match", self.path, hard, "--arm", "hard"))
        self.assertEqual(arm["roster"], result["roster"])
        self.assertEqual(set(json.loads(hard.read_text().splitlines()[0])), {"prompt", "chosen", "rejected"})
        prompts = self.path.with_name("prompts.jsonl")
        run("prompts", self.path, prompts, "--mode", "policy")
        self.assertEqual(len(prompts.read_text().splitlines()), 2)
        self.assertIn("always_allow", json.loads(run("score", self.path)))
