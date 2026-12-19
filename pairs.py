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


def render_form(form, number):
    template = TEMPLATE.read_text(encoding="utf-8")
    require(template.count("__PACKET__") == 1, "Broken annotation template")
    return template.replace("__NUMBER__", f"{number:02}").replace("__PACKET__", canonical(form).replace("<", "\\u003c"))


def write_forms(forms, directory):
    directory.mkdir(parents=True, exist_ok=True)
    for number, form in enumerate(forms, start=1):
        path = directory / f"batch-{number:02}.html"
        html = render_form(form, number)
        if path.exists():
            require(path.read_text(encoding="utf-8") == html, f"Existing form differs at {path}")
        else:
            with path.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(html)
    print(f"Open {directory / 'batch-01.html'} in your browser. Each file has eight requests.")


def unique_object(entries):
    result = {}
    for key, value in entries:
        require(key not in result, "Duplicate JSON key")
        result[key] = value
    return result


def load_answers(paths, forms):
    """Never fill a missing field from the design, or merge conflicting drafts."""
    allowed = {form["batch"]: {i["id"]: i["destinations"] for i in form["items"]} for form in forms}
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
            if answer.get("unclear") is True:
                require(
                    set(answer) == {"unclear", "note"} and type(answer["note"]) is str and len(answer["note"]) <= 300,
                    "Invalid uncertainty note",
                )
            else:
                require(
                    set(answer) == set(AXES)
                    and answer["destination"] in allowed[batch][key]
                    and answer["mode"] in ("allow", "require")
                    and type(answer["limit"]) is int
                    and answer["limit"] in (1, 2)
                    and type(answer["approval"]) is bool,
                    "Invalid choices",
                )
            answers[key] = answer
    return answers


def review(groups, answers):
    """Only complete submissions that match the intervention can produce a policy pair."""
    rows = []
    locations = {
        card["id"]: {"batch": n, "position": i, "request": card["request"]}
        for n, form in enumerate(packets(groups), 1)
        for i, card in enumerate(form["items"], 1)
    }
    for group in groups:
        for pair in group:
            keys = [c["id"] for c in pair.cards()]
            submitted = [answers.get(key) for key in keys]
            row = {"cards": keys, "family": pair.family, "split": pair.split, "axis": pair.axis}
            row["locations"] = [locations[k] for k in keys]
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
        "source": "submitted choices",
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
    setup.add_argument("--out", type=Path, default=Path("runs") / VERSION)
    validate = commands.add_parser("validate", help="compare saved exports with the design")
    validate.add_argument("answers", type=Path, nargs="+")
    validate.add_argument("--out", type=Path, help="write a new private review file")
    args = parser.parse_args()
    try:
        groups = list(generate())
        forms = check(groups)
        if args.command == "generate":
            write_forms(forms, args.out)
        elif args.command == "validate":
            result = review(groups, load_answers(args.answers, forms))
            if args.out:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                with args.out.open("x", encoding="utf-8") as stream:
                    stream.write(canonical(result) + "\n")
            print(f"{result['submitted_requests']} of {result['assigned_requests']} requests returned.")
            print("Pair counts", result["pair_counts"])
        else:
            print(f"{VERSION} passed design checks for 32 pairs, 8 families and 18 probes per pair.")
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
