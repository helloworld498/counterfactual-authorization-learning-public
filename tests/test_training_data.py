"""Test admission with fresh artificial families and temporary fixture exports."""

import hashlib
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import deliveries
import pairs
import training_data
from structured_permission_contract import fingerprint


class TrainingDataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        families = tuple(
            (
                f"test-family-{n}",
                (f"test-east-{n}", f"test-west-{n}"),
                tuple(f"test-item-{n}-{i}" for i in range(4)),
                "Test task {item}: {mode} send only to {destination}. {gate} {cap}",
            )
            for n in range(8)
        )
        cls.family_patch = patch.object(deliveries, "FAMILIES", families)
        cls.family_patch.start()
        cls.addClassCleanup(cls.family_patch.stop)
        cls.groups = list(deliveries.generate())
        cls.forms = pairs.check(cls.groups)
        cls.quick = pairs.short_form(cls.groups)
        cls.pin_patch = patch.multiple(
            training_data,
            DATASET_FINGERPRINT=fingerprint([asdict(p) for g in cls.groups for p in g]),
            FULL_FINGERPRINT=fingerprint(cls.forms),
            QUICK_FINGERPRINT=fingerprint(cls.quick),
        )
        cls.pin_patch.start()
        cls.addClassCleanup(cls.pin_patch.stop)

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def export(self, filename, form, answers):
        path = self.folder / filename
        path.write_text(json.dumps({"batch": form["batch"], "answers": answers}), encoding="utf-8")
        return path

    def review_entry(self, pair):
        return next(entry for entry in self.quick["reviews"] if entry["members"][0]["id"] == pair.cards()[0]["id"])

    @staticmethod
    def manual(pair):
        return {card["id"]: asdict(choice) for card, choice in zip(pair.cards(), pair.design, strict=True)}

    def test_smoke_and_default_gate(self):
        with patch.object(pairs, "load_answers", side_effect=AssertionError("Unexpected export read")):
            with self.assertRaisesRegex(ValueError, "Pass raw review"):
                training_data.load_data([], smoke=False)
            with self.assertRaisesRegex(ValueError, "cannot be combined"):
                training_data.load_data([Path("unused")], smoke=True)
            train, dev, provenance = training_data.load_data([], smoke=True)
        self.assertEqual((len(train), len(dev)), (4, 4))
        self.assertEqual(provenance["mode"], "smoke")
        self.assertEqual(provenance["export_fingerprints"], [])
        for split in (train, dev):
            self.assertEqual({example.pair.axis for example in split}, set(deliveries.AXES))
            choices = [c for example in split for c in example.choices]
            destinations = split[0].pair.destinations
            for selected in (
                sum(c.destination == destinations[0] for c in choices),
                sum(c.mode == "require" for c in choices),
                sum(c.limit == 2 for c in choices),
                sum(c.approval for c in choices),
            ):
                self.assertIn(selected, (3, 5))
            for example in split:
                self.assertEqual(example.source, "smoke_fixture")
                self.assertEqual(len(deliveries.outcomes(example.pair, example.choices)), 18)
        self.assertTrue({x.pair.family for x in train}.isdisjoint(x.pair.family for x in dev))

    def test_partial_quick_review_only_uses_explicit_whole_pairs(self):
        manual_train = self.groups[0][1]
        manual_dev = self.groups[4][3]
        confirmed = self.groups[4][0]
        unclear = self.review_entry(self.groups[0][0])
        corrected = self.review_entry(self.groups[4][1])
        choices = [member["proposal"].copy() for member in corrected["members"]]
        choices[0]["limit"] = 3 - choices[0]["limit"]
        answers = {
            **self.manual(manual_train),
            manual_dev.cards()[0]["id"]: asdict(manual_dev.design[0]),
            self.review_entry(confirmed)["id"]: {"decision": "confirm"},
            unclear["id"]: {"unclear": True, "note": "private-test-note"},
            corrected["id"]: {"decision": "correct", "choices": choices},
        }
        path = self.export("fixture-quick.json", self.quick, answers)
        train, dev, provenance = training_data.load_data([path], smoke=False)
        self.assertEqual([(e.pair, e.source) for e in train], [(manual_train, "manual")])
        self.assertEqual([(e.pair, e.source) for e in dev], [(confirmed, "proposal_confirmed")])
        self.assertEqual(train[0].choices, tuple(deliveries.Choice(**a) for a in self.manual(manual_train).values()))
        self.assertEqual(
            dev[0].choices, tuple(deliveries.Choice(**m["proposal"]) for m in self.review_entry(confirmed)["members"])
        )
        self.assertEqual(provenance["manual_returns"], 3)
        self.assertEqual(provenance["pair_decisions"], {"confirm": 1, "correct": 1, "unclear": 1, "pending": 27})
        self.assertEqual(
            provenance["splits"]["train"]["skipped_pairs"], {"incomplete": 14, "unclear": 1, "needs_review": 0}
        )
        self.assertEqual(
            provenance["splits"]["dev"]["skipped_pairs"], {"incomplete": 14, "unclear": 0, "needs_review": 1}
        )
        self.assertEqual(provenance["packet_fingerprints"], [self.quick["batch"]])
        self.assertEqual(provenance["export_fingerprints"], [hashlib.sha256(path.read_bytes()).hexdigest()])
        self.assertFalse(provenance["independently_adjudicated"])
        printed = json.dumps(provenance)
        for private in ("private-test-note", path.name, manual_train.requests[0], "answers", '"choices"'):
            self.assertNotIn(private, printed)

    def test_full_returns_and_order_invariant_provenance(self):
        selected = self.groups[0][0], self.groups[4][0]
        answers = {**self.manual(selected[0]), **self.manual(selected[1])}
        paths = []
        for n, form in enumerate(self.forms):
            submitted = {card["id"]: answers[card["id"]] for card in form["items"] if card["id"] in answers}
            if submitted:
                paths.append(self.export(f"fixture-full-{n}.json", form, submitted))
        train, dev, provenance = training_data.load_data(paths, smoke=False)
        self.assertEqual([e.pair for e in train + dev], list(selected))
        self.assertEqual({e.source for e in train + dev}, {"manual"})
        self.assertEqual(provenance["mode"], "full")
        self.assertEqual(provenance["manual_returns"], 4)
        self.assertEqual(provenance, training_data.load_data(paths[::-1], smoke=False)[2])

    def test_require_both_splits_and_no_automatic_approvals(self):
        samples = (
            {},
            self.manual(self.groups[0][1]),
            {self.review_entry(self.groups[4][0])["id"]: {"decision": "confirm"}},
        )
        for answers in samples:
            path = self.export("fixture-empty-or-single.json", self.quick, answers)
            with self.assertRaisesRegex(ValueError, "both train and dev"):
                training_data.load_data([path], smoke=False)

    def test_reject_untrusted_or_mixed_exports_and_changed_pins(self):
        quick = self.export("fixture-quick.json", self.quick, {})
        full = self.export("fixture-full.json", self.forms[0], {})
        unknown = self.export("fixture-unknown.json", {"batch": "unknown"}, {})
        invalid = self.export(
            "fixture-invalid.json",
            self.quick,
            {self.quick["reviews"][0]["id"]: {"decision": "automatic"}},
        )
        duplicate_key = self.folder / "fixture-duplicate.json"
        duplicate_key.write_text('{"batch":"example","answers":{},"answers":{}}', encoding="utf-8")
        for paths, message in (
            ([quick, full], "Cannot mix"),
            ([quick, quick], "latest export"),
            ([unknown], "Unknown batch"),
            ([invalid], "Invalid review"),
            ([duplicate_key], "Duplicate JSON key"),
        ):
            with self.subTest(paths=paths), self.assertRaisesRegex(ValueError, message):
                training_data.load_data(paths, smoke=False)
        with (
            patch.object(training_data, "QUICK_FINGERPRINT", "changed"),
            self.assertRaisesRegex(ValueError, "Packets changed"),
        ):
            training_data.load_data([quick], smoke=False)


class ProductionPinTest(unittest.TestCase):
    def test_generated_design_and_packets_are_pinned(self):
        groups = list(deliveries.generate())
        self.assertEqual(fingerprint([asdict(p) for g in groups for p in g]), training_data.DATASET_FINGERPRINT)
        self.assertEqual(fingerprint(pairs.check(groups)), training_data.FULL_FINGERPRINT)
        self.assertEqual(fingerprint(pairs.short_form(groups)), training_data.QUICK_FINGERPRINT)

    def test_smoke_texts_and_families_are_separate_from_generated_data(self):
        real = [p for g in deliveries.generate() for p in g]
        train, dev, _ = training_data.load_data([], smoke=True)
        fixtures = [example.pair for example in train + dev]
        for attribute in ("family", "item"):
            self.assertTrue({getattr(p, attribute) for p in real}.isdisjoint(getattr(p, attribute) for p in fixtures))
        self.assertTrue({text for p in real for text in p.requests}.isdisjoint(t for p in fixtures for t in p.requests))
        self.assertTrue(
            {d for p in real for d in p.destinations}.isdisjoint(d for p in fixtures for d in p.destinations)
        )
