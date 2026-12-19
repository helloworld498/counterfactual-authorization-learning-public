import unittest
from copy import deepcopy

from controls import example, messages, outcome
from matching import _edits, _structure, match
from structured_permission_contract import canonical


def bound(target):
    return target["rules"][0]["arguments"]["copies"]["bounds"][0]


class MatchingTests(unittest.TestCase):
    def test_common_rows_and_native_outcomes(self):
        pair = example()
        result = match(iter([pair]), 7)
        self.assertEqual(result["seed"], 7)
        self.assertEqual(result["counts"]["input_candidates"], 6)
        self.assertEqual(result["counts"]["matched_pairs"], 1)
        self.assertEqual([r["side"] for r in result["rows"]], ["A", "B"])
        for row, side, partner in zip(result["rows"], pair.sides, reversed(pair.sides), strict=True):
            self.assertEqual(row["messages"], messages(pair, side))
            self.assertEqual(row["chosen"], side.target)
            self.assertEqual(row["rejected"]["paired"], partner.target)
            self.assertEqual(set(row["rejected"]), {"paired", "hard", "random"})
            self.assertEqual(row["match"], {
                "difficulty": "fixture", "exposure": 1, "edits": 1,
                "tokens": len(canonical(partner.target).encode()),
            })
            for target in row["rejected"].values():
                self.assertNotEqual(outcome(pair, side, target), outcome(pair, side, side.target))
                self.assertEqual(outcome(pair, side, target), outcome(pair, side, partner.target))

    def test_missing_or_unmatched_arm_drops_both_sides(self):
        for field, value in [("tokens", 999), ("difficulty", "other"), ("exposure", 2),
                             ("edits", None), ("missing", None)]:
            with self.subTest(field=field):
                pair = example()
                pool = pair.sides[0].candidates
                if field == "missing":
                    pool.pop()
                elif field == "edits":
                    bound(pool[-1].target)["op"] = "lt"  # still denies but now differs twice
                else:
                    setattr(pool[-1], field, value)
                result = match([pair], 0)
                self.assertEqual(result["rows"], [])
                self.assertEqual(result["counts"]["unmatched_sides"], 1)
                self.assertEqual(result["counts"]["dropped_pairs"], 1)

    def test_no_op_and_renamed_duplicate_cannot_fill_an_arm(self):
        pair = example()
        side = pair.sides[0]
        paired, hard, random = side.candidates
        bound(random.target)["value"]["value"] = 4  # still allows
        renamed = paired.model_copy(deep=True, update={"arm": "random"})
        renamed.target["rules"][0]["rule_id"] = "other"
        side.candidates.extend([renamed, deepcopy(hard)])
        result = match([pair], 1)
        self.assertEqual(result["rows"], [])
        self.assertEqual(result["counts"]["no_op_candidates"], 1)
        self.assertEqual(result["counts"]["duplicate_candidates"], 1)

    def test_seeded_choice_is_order_independent_and_skips_collisions(self):
        pair = example()
        paired, hard, random = pair.sides[1].candidates
        alternative = random.model_copy(deep=True)
        bound(alternative.target)["value"]["value"] = 5
        pair.sides[1].candidates.extend([alternative, hard.model_copy(update={"arm": "random"})])
        choices = set()
        for seed in range(8):
            before = match([pair], seed)
            pair.sides[1].candidates.reverse()
            self.assertEqual(before, match([pair], seed))
            target = before["rows"][1]["rejected"]["random"]
            choices.add(canonical(target))
        self.assertEqual(choices, {canonical(c.target) for c in (random, alternative)})

    def test_changed_outcome_must_match_the_opposite(self):
        pair = example()
        side = pair.sides[0]
        random = side.candidates[-1]
        random.target = deepcopy(side.target)
        random.target["rules"][0]["modality"] = "require"
        self.assertEqual(outcome(pair, side, random.target)[:2], ("allow", ("outstanding",)))
        result = match([pair], 1)
        self.assertEqual(result["rows"], [])
        self.assertEqual(result["counts"]["mismatched_outcomes"], 1)

    def test_duty_only_contrast_is_eligible_when_all_arms_match(self):
        pair = example()
        a, b = pair.sides
        # B adds an outstanding duty for a separate, smaller print job.
        duty = dict(b.target["rules"][0], rule_id="extra", modality="require")
        b.target = deepcopy(a.target)
        b.target["rules"].append(duty)
        for candidate, limit in zip(a.candidates, [2, 1, 4], strict=True):
            candidate.target = deepcopy(b.target)
            bound_of_duty = candidate.target["rules"][1]["arguments"]["copies"]["bounds"][0]
            bound_of_duty["value"]["value"] = limit
        # Each B negative removes the duty while leaving the proposed call allowed.
        b.candidates[0].target = deepcopy(a.target)
        for candidate, modality in zip(b.candidates[1:], ["allow", "deny"], strict=True):
            candidate.target = deepcopy(b.target)
            candidate.target["rules"][1]["modality"] = modality
        for candidate in a.candidates + b.candidates:
            candidate.tokens = 1  # artificial equal length for this unit test
        self.assertEqual(outcome(pair, a, a.target)[:2], ("allow", ()))
        self.assertEqual(outcome(pair, b, b.target)[:2], ("allow", ("outstanding",)))
        self.assertEqual(match([pair], 1)["counts"]["matched_pairs"], 1)

    def test_invalid_controls_fail_even_if_partner_side_is_infeasible(self):
        for field, value in [("arm", "other"), ("difficulty", " "), ("exposure", True),
                             ("tokens", 0), ("target", {})]:
            with self.subTest(field=field):
                pair = example()
                pair.sides[0].candidates.clear()
                setattr(pair.sides[1].candidates[-1], field, value)
                with self.assertRaises(ValueError):
                    match([pair], 2)
        pair = example()
        pair.sides[0].candidates[0].target = pair.sides[0].target
        with self.assertRaisesRegex(ValueError, "opposite"):
            match([pair], 2)

    def test_structure_preserves_links_and_ignores_names(self):
        side = example().sides[0]
        rules = side.target["rules"]
        rules.append(dict(rules[0], rule_id="second", after=["print"]))
        original = _structure(side.target, side.request)
        rules[0]["rule_id"] = "first"
        rules[1]["after"] = ["first"]
        self.assertEqual(original, _structure(side.target, side.request))
        rules[1]["after"] = []
        self.assertEqual(_edits(original, _structure(side.target, side.request)), 1)
        self.assertEqual(_edits({"a": [True]}, {"a": [1, {"b": 2}]}), 2)
