"""Admission of explicitly reviewed delivery pairs, with local-only provenance."""

import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import deliveries
import pairs
from deliveries import Choice, Pair
from structured_permission_contract import fingerprint, require

DATASET_FINGERPRINT = "e3c08b1876de8911a9e1e366f651bd9f9114a34ce5f6de807f7d78cc630a0e8e"
FULL_FINGERPRINT = "a1f1ccd0c0ed3fc0b2fed740b0fe3746453eb2f03ae588ca7813209702b21888"
QUICK_FINGERPRINT = "1408dfec6cf46d0ac0e7a5eae21c2fe7b0cf92980d7d23a15facf88ec900f785"


@dataclass(frozen=True)
class ExamplePair:
    pair: Pair
    choices: tuple[Choice, Choice]
    source: str


@dataclass(frozen=True)
class _Export:
    """Give the validator the exact bytes covered by the provenance hash."""

    raw: bytes

    def read_text(self, encoding):
        return self.raw.decode(encoding)


def _smoke_examples():
    examples = []
    domains = (
        (
            "train",
            "smoke-weaving",
            ("Aster", "Cobalt"),
            ("spool label", "loom chart", "cloth sample", "warp record"),
            "{gate} For the {item}, you {mode} send it to {destination} exclusively. {cap}",
        ),
        (
            "dev",
            "smoke-pottery",
            ("Agate", "Flint"),
            ("kiln log", "glaze card", "vessel sketch", "clay sample"),
            "You {mode} forward the {item} to {destination} exclusively. {cap} {gate}",
        ),
    )
    profiles = ("0011", "1100", "0110", "1001")
    for split, family, destinations, items, template in domains:
        options = (destinations, ("allow", "require"), (1, 2), (False, True))
        for change, (item, profile) in enumerate(zip(items, profiles, strict=True)):
            axis = deliveries.AXES[change]
            bits = tuple(map(int, profile))
            first = Choice(*(values[bit] for values, bit in zip(options, bits, strict=True)))
            choices = (first, replace(first, **{axis: options[change][1 - bits[change]]}))
            texts = tuple(deliveries.render(template, item, choice) for choice in choices)
            pair = Pair(family, split, item, destinations, axis, texts, choices)
            examples.append(ExamplePair(pair, choices, "smoke_fixture"))
    return examples


def load_data(paths: list[Path], *, smoke: bool) -> tuple[list[ExamplePair], list[ExamplePair], dict]:
    """Load a family-separated development split from exports or test-only fixtures."""
    packet_ids, export_hashes, review_counts = [], [], {}
    if smoke:
        require(not paths, "Smoke fixtures cannot be combined with review exports")
        mode = "smoke"
        admitted = _smoke_examples()
        roster = [example.pair for example in admitted]
        skipped = Counter()
    else:
        require(bool(paths), "Pass raw review export files or explicitly enable smoke mode")
        groups = list(deliveries.generate())
        roster = [pair for group in groups for pair in group]
        forms = pairs.check(groups)
        quick = pairs.short_form(groups)
        require(fingerprint([asdict(pair) for pair in roster]) == DATASET_FINGERPRINT, "Delivery design changed")
        require(fingerprint(forms) == FULL_FINGERPRINT and fingerprint(quick) == QUICK_FINGERPRINT, "Packets changed")
        exports = [_Export(path.read_bytes()) for path in paths]
        payloads = [json.loads(export.read_text("utf-8"), object_pairs_hook=pairs.unique_object) for export in exports]
        require(all(type(p) is dict and type(p.get("batch")) is str for p in payloads), "Expected a form export")
        packet_ids = sorted(p["batch"] for p in payloads)
        mode = "quick" if quick["batch"] in packet_ids else "full"
        if mode == "quick":
            require(all(batch == quick["batch"] for batch in packet_ids), "Cannot mix quick and full review exports")
        answers = pairs.load_answers(exports, [quick] if mode == "quick" else forms)
        result = pairs.review(groups, answers, quick if mode == "quick" else None)
        export_hashes = sorted(hashlib.sha256(export.raw).hexdigest() for export in exports)
        review_counts = {
            "manual_returns": result["manual_returns"],
            "pair_decisions": result["pair_decisions"],
        }
        admitted, skipped = [], Counter()
        for pair, row in zip(roster, result["pairs"], strict=True):
            require(row["cards"] == [card["id"] for card in pair.cards()], "Review roster changed")
            if row["status"] != "consistent":
                skipped[pair.split, row["status"]] += 1
                continue
            source = "manual"
            if row["source"] == "proposal_review":
                require(row["review"]["decision"] == "confirm", "Expected explicit confirmation")
                source = "proposal_confirmed"
            choices = tuple(Choice(**member["choices"]) for member in row["members"])
            admitted.append(ExamplePair(pair, choices, source))

    families = {}
    for pair in roster:
        require(families.setdefault(pair.family, pair.split) == pair.split, "Family leakage")
    train, dev = ([example for example in admitted if example.pair.split == split] for split in ("train", "dev"))
    require(bool(train) and bool(dev), "Need complete consistent pairs in both train and dev")
    splits = {}
    for split, examples in (("train", train), ("dev", dev)):
        splits[split] = {
            "assigned_pairs": sum(pair.split == split for pair in roster),
            "admitted_pairs": len(examples),
            "skipped_pairs": {status: skipped[split, status] for status in ("incomplete", "unclear", "needs_review")},
            "sources": dict(Counter(example.source for example in examples)),
        }
    provenance = {
        "mode": mode,
        "version": "smoke-v1" if smoke else deliveries.VERSION,
        "dataset_fingerprint": fingerprint([asdict(pair) for pair in roster]),
        "packet_fingerprints": packet_ids,
        "export_fingerprints": export_hashes,
        "admitted_fingerprint": fingerprint([asdict(example) for example in admitted]),
        "independently_adjudicated": False,
        "splits": splits,
        **review_counts,
    }
    return train, dev, provenance
