"""Build one common set of complete training pairs for SFT and three contrasts."""

from itertools import product
from typing import NamedTuple

from structured_permission_contract import canonical, fingerprint, spec_from_target


class _Option(NamedTuple):
    rank: str
    identity: str
    target: dict


def _structure(target, request):
    """Materialize defaults and remove arbitrary names while retaining references."""
    spec = spec_from_target(target, request)
    indices = {rule.pop("rule_id"): i for i, rule in enumerate(spec["rules"])}
    for state in spec["state_requirements"]:
        del state["requirement_id"]
    for row in spec["rules"] + spec["state_requirements"]:
        del row["request_span"]
        row["after"] = sorted(indices[name] for name in row["after"])
    for field in ("budget_group", "limit_group"):
        groups = {}
        for rule in spec["rules"]:
            if rule[field] is not None:
                rule[field] = groups.setdefault(rule[field], len(groups))
    return spec


def _edits(left, right):
    """Align objects by key and lists by index. Each added or removed subtree,
    changed scalar or type replacement costs one. This is order-sensitive.
    """
    if type(left) is not type(right):
        return 1
    if isinstance(left, dict):
        return len(left.keys() ^ right.keys()) + sum(
            _edits(left[k], right[k]) for k in left.keys() & right.keys()
        )
    if isinstance(left, list):
        return abs(len(left) - len(right)) + sum(_edits(a, b) for a, b in zip(left, right, strict=False))
    return int(left != right)


def _select(pair, label, side, partner, seed, counts):
    from controls import outcome

    # Match the type of error, allowing different actions in the three negatives.
    chosen = outcome(pair, side, side.target).status_key
    opposite = outcome(pair, side, partner.target).status_key
    reference = _structure(side.target, side.request)
    pools = {"paired": {}, "hard": {}, "random": {}}
    metadata = {}
    for candidate in side.candidates:
        counts["input_candidates"] += 1
        arm = candidate.arm
        if arm not in pools:
            raise ValueError("unknown candidate arm")
        if not isinstance(candidate.difficulty, str) or not candidate.difficulty.strip():
            raise ValueError("difficulty must be a nonempty string")
        if any(type(x) is not int or x < 1 for x in (candidate.exposure, candidate.tokens)):
            raise ValueError("exposure and tokens must be positive integers")
        raw = canonical(candidate.target)
        if arm == "paired" and raw != canonical(partner.target):
            raise ValueError("paired target must equal the opposite reference")
        supplied = (candidate.difficulty, candidate.exposure, candidate.tokens)
        if metadata.setdefault(raw, supplied) != supplied:
            raise ValueError("conflicting controls for the same target")
        result = outcome(pair, side, candidate.target).status_key
        if result == chosen:
            counts["no_op_candidates"] += 1
            continue
        if result != opposite:
            counts["mismatched_outcomes"] += 1
            continue
        structure = _structure(candidate.target, side.request)
        key = (*supplied, _edits(reference, structure))
        identity = canonical(structure)
        rank = fingerprint([seed, pair.id, label, arm, candidate.target])
        pool = pools[arm].setdefault(key, {})
        if identity in pool:
            counts["duplicate_candidates"] += 1
            if pool[identity].rank <= rank:
                continue
        pool[identity] = _Option(rank, identity, candidate.target)

    # The opposite reference fixes a single stratum. Search past cross-arm
    # collisions before discarding a side. Rejected outcomes must coincide.
    for key in pools["paired"]:
        options = [sorted(pool.get(key, {}).values()) for pool in pools.values()]
        for triple in product(*options):
            if len({option.identity for option in triple}) == 3:
                return {
                    "rejected": {arm: option.target for arm, option in zip(pools, triple, strict=True)},
                    "match": dict(zip(("difficulty", "exposure", "tokens", "edits"), key, strict=True)),
                }
    return None


def match(pairs, seed: int) -> dict:
    """Return shared rows in pair ID and A/B order, including counts if none match."""
    from controls import messages

    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    pairs = sorted(pairs, key=lambda p: p.id)
    if len({pair.id for pair in pairs}) != len(pairs):
        raise ValueError("duplicate pair ID")
    counts = dict(input_pairs=len(pairs), matched_pairs=0, dropped_pairs=0, unmatched_sides=0,
                  input_candidates=0, no_op_candidates=0, mismatched_outcomes=0, duplicate_candidates=0)
    rows = []
    for pair in pairs:
        a, b = pair.sides
        selections = [
            _select(pair, "A", a, b, seed, counts),
            _select(pair, "B", b, a, seed, counts),
        ]
        if None in selections:
            counts["unmatched_sides"] += selections.count(None)
            counts["dropped_pairs"] += 1
            continue
        counts["matched_pairs"] += 1
        for label, side, selection in zip("AB", pair.sides, selections, strict=True):
            rows.append({
                "id": pair.id, "side": label, "messages": messages(pair, side),
                "chosen": side.target, **selection,
            })
    return {"seed": seed, "counts": counts, "rows": rows}
