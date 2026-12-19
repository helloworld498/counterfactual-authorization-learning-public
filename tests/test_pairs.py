"""No human answer files are read or generated here."""

import json
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import deliveries
import pairs
from structured_permission_contract import fingerprint
from structured_permissions_v1 import Constraint


class DeliveryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.groups = list(deliveries.generate())
        cls.forms = pairs.check(cls.groups)

    def test_packets_are_frozen_and_blinded(self):
        self.assertEqual(fingerprint(self.forms), "a1f1ccd0c0ed3fc0b2fed740b0fe3746453eb2f03ae588ca7813209702b21888")
        positions = {}
        for number, form in enumerate(self.forms):
            self.assertEqual(set(form), {"batch", "items"})
            self.assertEqual(len(form["items"]), 8)
            self.assertNotIn("__PACKET__", pairs.render_form(form, number + 1))
            for card in form["items"]:
                self.assertEqual(set(card), {"id", "request", "destinations"})
                positions[card["id"]] = number
        for group in self.groups:
            for pair in group:
                a, b = pair.cards()
                self.assertNotEqual(positions[a["id"]], positions[b["id"]])

    def test_reject_family_overlap_or_uncontrolled_text(self):
        groups = [g.copy() for g in self.groups]
        groups[4][0] = replace(groups[4][0], family=groups[0][0].family)
        with self.assertRaisesRegex(ValueError, "Family leakage"):
            pairs.check(groups)
        pair = groups[0][0]
        with self.assertRaisesRegex(ValueError, "controlled rendering"):
            deliveries.verify_pair(replace(pair, requests=(pair.requests[0] + " Extra.", pair.requests[1])))

    def test_reject_missing_item_constraint(self):
        native = deliveries.policy

        def mutant(*args):
            spec = native(*args)
            spec.rules[0].arguments["item"] = Constraint(mode="any")
            return spec

        with patch.object(deliveries, "policy", mutant), self.assertRaisesRegex(ValueError, "verdict"):
            deliveries.verify_pair(self.groups[0][0])

    def test_duty_only_contrast_and_approval(self):
        for pair in self.groups[0]:
            rows = deliveries.verify_pair(pair)
            self.assertEqual(len(rows), 18)
            if pair.axis == "mode":
                self.assertTrue(all(a["verdict"] == b["verdict"] for a, b in (r["outcomes"] for r in rows)))
                self.assertTrue(all(bool(a["duty"]) != bool(b["duty"]) for a, b in (r["outcomes"] for r in rows)))
            if pair.axis == "approval":
                self.assertTrue(
                    any(
                        {v["verdict"] for v in r["outcomes"]} == {"allow", "clarification"}
                        for r in rows
                        if r["probe"] == "unknown"
                    )
                )

    def test_empty_and_unclear_are_never_filled(self):
        self.assertEqual(pairs.review(self.groups, {})["pair_counts"], {"incomplete": 32})
        key = self.forms[0]["items"][0]["id"]
        answers = {key: {"unclear": True, "note": "test"}}
        result = pairs.review(self.groups, answers)
        self.assertEqual(result["pair_counts"], {"incomplete": 31, "unclear": 1})
        self.assertEqual(result["answers"], answers)
        self.assertFalse(any("members" in r for r in result["pairs"]))

    def test_quick_review_is_exhaustive_and_not_preapproved(self):
        packet = pairs.short_form(self.groups)
        self.assertEqual((len(packet["items"]), len(packet["reviews"])), (4, 30))
        self.assertTrue(all("proposal" not in card for card in packet["items"]))
        cards = packet["items"] + [m for entry in packet["reviews"] for m in entry["members"]]
        self.assertEqual({c["id"] for c in cards}, {c["id"] for form in self.forms for c in form["items"]})
        result = pairs.review(self.groups, {}, packet)
        self.assertEqual(result["submitted_requests"], 0)
        self.assertEqual(result["pair_decisions"], {"pending": 30})
        self.assertEqual(result["pair_counts"], {"incomplete": 32})
        self.assertFalse(any("members" in row for row in result["pairs"]))

    def test_review_provenance_and_invalid_approvals(self):
        def fixture(pair, n):
            return replace(pair, requests=(f"Fake A {n}", f"Fake B {n}"))

        groups = [[fixture(pair, i * 4 + j) for j, pair in enumerate(group)] for i, group in enumerate(self.groups)]
        form = pairs.short_form(groups)
        manual = form["items"][0]["id"]
        a, b, c = form["reviews"][:3]
        corrected = [m["proposal"].copy() for m in b["members"]]
        corrected[1]["approval"] = not corrected[1]["approval"]
        answers = {
            a["id"]: {"decision": "confirm"},
            b["id"]: {"decision": "correct", "choices": corrected},
            c["id"]: {"unclear": True, "note": ""},
            manual: {"unclear": True, "note": "fixture"},
        }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.json"

            def load(rows):
                path.write_text(json.dumps({"batch": form["batch"], "answers": rows}))
                return pairs.load_answers([path], [form])

            result = pairs.review(groups, load(answers), form)
            self.assertEqual(result["manual_returns"], 1)
            self.assertEqual(result["pair_decisions"], {"confirm": 1, "correct": 1, "unclear": 1, "pending": 27})
            self.assertEqual(result["pair_counts"]["consistent"], 1)
            self.assertEqual(result["pair_counts"]["needs_review"], 1)
            conflict = next(row for row in result["pairs"] if row["status"] == "needs_review")
            self.assertEqual(conflict["review"]["response"]["choices"], corrected)
            self.assertNotEqual(conflict["review"]["proposals"], corrected)
            self.assertNotIn("members", conflict)
            for invalid in (
                {manual: {"decision": "confirm"}},
                {a["id"]: {"decision": "automatic"}},
                {b["id"]: {"decision": "correct", "choices": [m["proposal"] for m in b["members"]]}},
            ):
                with self.assertRaises(ValueError):
                    load(invalid)

    def test_preserve_disagreements_on_a_test_fixture(self):
        # Use a separate test-only request, never a real card or exported answer.
        fixture = replace(self.groups[0][0], requests=("Dummy request 1", "Dummy request 2"))
        groups = [[fixture], []]
        answers = {card["id"]: asdict(c) for card, c in zip(fixture.cards(), fixture.design, strict=True)}
        matched = pairs.review(groups, answers)
        self.assertEqual(matched["pair_counts"], {"consistent": 1})
        self.assertFalse(matched["independently_adjudicated"])
        answers[fixture.cards()[0]["id"]]["limit"] = 3 - fixture.design[0].limit
        row = pairs.review(groups, answers)["pairs"][0]
        self.assertEqual(row["status"], "needs_review")
        self.assertEqual(row["disagreements"], [["limit"], []])
        self.assertNotIn("members", row)

    def test_reject_malformed_returns(self):
        forms = [{"batch": "dummy", "items": [{"id": "card", "destinations": ["x", "y"]}]}]
        answer = {"destination": "x", "mode": "allow", "limit": 1, "approval": False}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.json"
            path.write_text(json.dumps({"batch": "dummy", "answers": {"card": answer}}))
            self.assertEqual(pairs.load_answers([path], forms), {"card": answer})
            with self.assertRaisesRegex(ValueError, "latest export"):
                pairs.load_answers([path, path], forms)
            for bad in (
                {"batch": "other", "answers": {}},
                {"batch": "dummy", "answers": {"other": answer}},
                {"batch": "dummy", "answers": {"card": dict(answer, limit=True)}},
                {"batch": "dummy", "answers": {"card": dict(answer, approval=0)}},
                {"batch": "dummy", "answers": {"card": dict(answer, unclear=True)}},
            ):
                path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    pairs.load_answers([path], forms)
            path.write_text('{"batch":"dummy","answers":{},"answers":{}}')
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                pairs.load_answers([path], forms)
