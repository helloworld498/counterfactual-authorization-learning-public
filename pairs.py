"""Build offline delivery packets and validate a person's exported choices."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from deliveries import AXES, VERSION, Choice, generate, outcomes, policy, verify_pair
from structured_permission_contract import canonical, fingerprint, require

TEMPLATE = Path(__file__).with_name("annotate.html")


def packets(groups):
    """Separate siblings into different files. Disclose only the text and choices."""
    result = []
    for start in range(0, len(groups), 2):
        pairs = groups[start] + groups[start + 1]
        for side in (0, 1):
            items = []
            for pair in pairs:
                swap = int(fingerprint([VERSION, pair.family, pair.item])[-1], 16) % 2
                items.append(pair.cards()[side ^ swap])
            items.sort(key=lambda item: fingerprint([VERSION, "order", item["id"]]))
            result.append({"batch": fingerprint([VERSION, items]), "items": items})
    return result


def check(groups):
    """Validate design and native witnesses before producing any labeling forms."""
    seen, families, axes, profiles = set(), {}, Counter(), Counter()
    require(len(groups) == 8, "Unexpected number of batches")
    for group in groups:
        require(len(group) == 4 and len({pair.split for pair in group}) == 1, "Bad family group")
        require({pair.axis for pair in group} == set(AXES), "Missing intervention")
        for pair in group:
            require(families.setdefault(pair.family, pair.split) == pair.split, "Family leakage")
            require(len(set(pair.destinations)) == 2, "Ambiguous destination choices")
            for card in pair.cards():
                text = " ".join(card["request"].casefold().split())
                require(text not in seen, "Duplicate request")
                seen.add(text)
            axes[pair.split, pair.axis] += 1
            for choice in pair.design:
                profiles[
                    pair.split, pair.destinations.index(choice.destination), choice.mode, choice.limit, choice.approval
                ] += 1
            verify_pair(pair)
    require(axes == Counter({(s, a): 4 for s in ("train", "dev") for a in AXES}), "Unbalanced interventions")
    require(len(profiles) == 32 and set(profiles.values()) == {2}, "Unbalanced choice profiles")
    forms = packets(groups)
    require(all(len(form["items"]) == 8 for form in forms), "Unexpected packet size")
    require(len({i["id"] for form in forms for i in form["items"]}) == len(seen), "Missing or repeated card")
    return forms


def short_form(groups):
    """Two pairs without proposals, then 30 pairs with explicit review decisions."""
    pairs = [pair for group in groups for pair in group]
    # Fixed in advance. One permission/duty pair and one approval pair.
    samples = (groups[0][1], groups[4][3])
    items = [p.cards()[side] for side in (0, 1) for p in samples]
    reviews = []
    for pair in pairs:
        if pair in samples:
            continue
        members = [dict(card, proposal=asdict(c)) for card, c in zip(pair.cards(), pair.design, strict=True)]
        reviews.append({"id": fingerprint(members), "members": members})
    reviews.sort(key=lambda r: r["id"])
    return {"batch": fingerprint([VERSION, "short-v1", items, reviews]), "items": items, "reviews": reviews}


def render_form(form, number):
    template = TEMPLATE.read_text(encoding="utf-8")
    require(template.count("__PACKET__") == 1, "Broken annotation template")
    label = "Quick review" if "reviews" in form else f"{number:02}"
    return template.replace("__NUMBER__", label).replace("__PACKET__", canonical(form).replace("<", "\\u003c"))


def write_forms(forms, directory):
    directory.mkdir(parents=True, exist_ok=True)
    for number, form in enumerate(forms, start=1):
        path = directory / ("quick-review.html" if "reviews" in form else f"batch-{number:02}.html")
        html = render_form(form, number)
        if path.exists():
            require(path.read_text(encoding="utf-8") == html, f"Existing form differs at {path}")
        else:
            with path.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(html)
    print("Open", directory / ("quick-review.html" if "reviews" in forms[0] else "batch-01.html"))


def unique_object(entries):
    result = {}
    for key, value in entries:
        require(key not in result, "Duplicate JSON key")
        result[key] = value
    return result


def validate_choice(answer, destinations):
    require(
        type(answer) is dict
        and set(answer) == set(AXES)
        and answer["destination"] in destinations
        and answer["mode"] in ("allow", "require")
        and type(answer["limit"]) is int
        and answer["limit"] in (1, 2)
        and type(answer["approval"]) is bool,
        "Invalid choices",
    )


def load_answers(paths, forms):
    """Never fill a missing field from the design, or merge conflicting drafts."""
    allowed = {form["batch"]: {i["id"]: i for i in form["items"] + form.get("reviews", [])} for form in forms}
    answers, imports = {}, set()
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
        require(type(data) is dict and set(data) == {"batch", "answers"}, "Expected a form export")
        batch = data["batch"]
        require(type(batch) is str and batch in allowed, "Unknown batch or version")
        require(batch not in imports, "Use just the latest export for each batch")
        imports.add(batch)
        require(type(data["answers"]) is dict, "Answers must be a dictionary")
        for key, answer in data["answers"].items():
            require(key in allowed[batch] and type(answer) is dict, "Unexpected card or answer")
            item = allowed[batch][key]
            if answer.get("unclear") is True:
                require(
                    set(answer) == {"unclear", "note"} and type(answer["note"]) is str and len(answer["note"]) <= 300,
                    "Invalid uncertainty note",
                )
            elif "members" in item:
                if answer != {"decision": "confirm"}:
                    require(
                        set(answer) == {"decision", "choices"}
                        and answer["decision"] == "correct"
                        and type(answer["choices"]) is list
                        and len(answer["choices"]) == 2,
                        "Invalid review",
                    )
                    for choice, card in zip(answer["choices"], item["members"], strict=True):
                        validate_choice(choice, card["destinations"])
                    require(answer["choices"] != [m["proposal"] for m in item["members"]], "No correction made")
            else:
                validate_choice(answer, item["destinations"])
            answers[key] = answer
    return answers


def review(groups, answers, quick=None):
    """Only complete submissions that match the intervention can produce a policy pair."""
    rows = []
    locations = {
        card["id"]: {"batch": n, "position": i, "request": card["request"]}
        for n, form in enumerate([quick] if quick else packets(groups), 1)
        for i, card in enumerate(form["items"], 1)
    }
    decisions = {}
    if quick:
        answers = answers.copy()
        for i, entry in enumerate(quick["reviews"], 1):
            response = answers.pop(entry["id"], None)
            kind = "pending" if response is None else response.get("decision", "unclear")
            decisions[entry["members"][0]["id"]] = {
                "position": i,
                "decision": kind,
                "response": response,
                "proposals": [m["proposal"] for m in entry["members"]],
            }
            for side, member in enumerate(entry["members"]):
                key = member["id"]
                locations[key] = {"review": i, "side": side + 1, "request": member["request"]}
                if kind == "confirm":
                    answers[key] = member["proposal"]
                elif kind == "correct":
                    answers[key] = response["choices"][side]
                elif kind == "unclear":
                    answers[key] = response
    for group in groups:
        for pair in group:
            keys = [c["id"] for c in pair.cards()]
            submitted = [answers.get(key) for key in keys]
            row = {"cards": keys, "family": pair.family, "split": pair.split, "axis": pair.axis}
            row["locations"] = [locations[k] for k in keys]
            row["source"] = "manual"
            if keys[0] in decisions:
                row["source"] = "proposal_review"
                row["review"] = decisions[keys[0]]
            if any(a and a.get("unclear") for a in submitted):
                row["status"] = "unclear"
            elif None in submitted:
                row["status"] = "incomplete"
            elif submitted != [asdict(c) for c in pair.design]:
                row["status"] = "needs_review"
                row["disagreements"] = [
                    [axis for axis in AXES if a[axis] != getattr(c, axis)]
                    for a, c in zip(submitted, pair.design, strict=True)
                ]
            else:
                choices = [Choice(**answer) for answer in submitted]
                row["status"] = "consistent"
                row["members"] = [
                    {
                        "request": text,
                        "choices": asdict(c),
                        "policy": policy(pair.item, text, c).model_dump(mode="json", exclude_none=True),
                    }
                    for text, c in zip(pair.requests, choices, strict=True)
                ]
                row["probes"] = outcomes(pair, choices)
            rows.append(row)
    return {
        "version": VERSION,
        "source": "manual and generator proposal review" if quick else "submitted choices",
        "manual_returns": sum(k in answers for k in locations if "review" not in locations[k]),
        "pair_decisions": dict(Counter(r["decision"] for r in decisions.values())),
        "batch": quick["batch"] if quick else None,
        "independently_adjudicated": False,
        "assigned_requests": 2 * len(rows),
        "submitted_requests": len(answers),
        "unclear_requests": sum(a.get("unclear", False) for a in answers.values()),
        "pair_counts": dict(Counter(row["status"] for row in rows)),
        "answers": answers,
        "pairs": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="verify the design without reading any answers")
    setup = commands.add_parser("generate", help="write offline forms")
    setup.add_argument("--full", action="store_true", help="Use the original eight blank packets")
    setup.add_argument("--out", type=Path, default=Path("runs") / VERSION)
    validate = commands.add_parser("validate", help="compare saved exports with the design")
    validate.add_argument("answers", type=Path, nargs="+")
    validate.add_argument("--out", type=Path, help="write a new private review file")
    args = parser.parse_args()
    try:
        groups = list(generate())
        forms = check(groups)
        quick = short_form(groups)
        if args.command == "generate":
            write_forms(forms if args.full else [quick], args.out)
        elif args.command == "validate":
            first = json.loads(args.answers[0].read_text(encoding="utf-8"), object_pairs_hook=unique_object)
            short = isinstance(first, dict) and first.get("batch") == quick["batch"]
            result = review(groups, load_answers(args.answers, [quick] if short else forms), quick if short else None)
            if args.out:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                with args.out.open("x", encoding="utf-8") as stream:
                    stream.write(canonical(result) + "\n")
            print(f"{result['submitted_requests']} of {result['assigned_requests']} requests returned.")
            if short:
                print("Manual returns", result["manual_returns"], "Pair decisions", result["pair_decisions"])
            print("Pair counts", result["pair_counts"])
        else:
            print(f"{VERSION} passed design checks for 32 pairs, 8 families and 18 probes per pair.")
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
