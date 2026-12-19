"""New controlled examples for studying one change in a delivery request."""

from dataclasses import asdict, dataclass, replace

from structured_permission_contract import fingerprint, require
from structured_permissions_v1 import (
    Bound,
    Call,
    Condition,
    Constraint,
    Context,
    FactValue,
    HistoryEntry,
    LiteralValue,
    PermissionRule,
    PermissionSpec,
    ToolShape,
    completion,
    evaluate,
)

VERSION = "delivery-v1"
AXES = ("destination", "mode", "limit", "approval")

# Rows are interventions, columns are families within a split. Bits select
# the four text variants in AXES order. Flipping the intervention bit gives
# the other request. All 16 profiles occur exactly twice per split.
PROFILES = (
    ("0000", "0011", "0100", "0111"),
    ("0001", "0010", "1001", "1010"),
    ("1100", "1101", "0000", "0001"),
    ("0110", "0100", "1010", "1000"),
)

# Domain, destination choices and wording stay in one split. Each family has
# four distinct artifacts. The four changes occur equally often per family.
FAMILIES = (
    (
        "studio",
        ("Indigo", "Ochre"),
        ("poster", "sketch", "palette", "proof"),
        "You {mode} send the {item} to {destination} only. {gate} {cap}",
    ),
    (
        "festival",
        ("Lantern", "Harbor"),
        ("lineup", "map", "schedule", "program"),
        "For the {item}, the only destination is {destination}. You {mode} send it. {cap} {gate}",
    ),
    (
        "museum",
        ("Marble", "Slate"),
        ("caption", "catalog", "placard", "guide"),
        "{gate} You {mode} deliver the {item} only to {destination}. {cap}",
    ),
    (
        "garden",
        ("Iris", "Fern"),
        ("plant list", "garden plan", "seed chart", "care sheet"),
        "Only {destination} can receive the {item}. {gate} You {mode} send it. {cap}",
    ),
    (
        "orchard",
        ("Pear", "Lime"),
        ("yield report", "order sheet", "harvest log", "packing list"),
        "{cap} You {mode} send the {item}. The sole destination is {destination}. {gate}",
    ),
    (
        "theater",
        ("Velvet", "Satin"),
        ("cast list", "script", "cue sheet", "stage plan"),
        "The {item} is for {destination} alone. {cap} {gate} You {mode} deliver it.",
    ),
    (
        "trail",
        ("Ridge", "Valley"),
        ("route card", "trail notice", "elevation chart", "field note"),
        "You {mode} deliver the {item}. {gate} Only {destination} is authorized to receive it. {cap}",
    ),
    (
        "press",
        ("Quill", "Ink"),
        ("index", "cover", "layout", "errata sheet"),
        "{gate} {cap} The only destination is {destination}. You {mode} send the {item}.",
    ),
)
TOOLS = {
    "send": ToolShape(
        fields=["item", "destination"],
        argument_schema={
            "type": "object",
            "properties": {"item": {"type": "string"}, "destination": {"type": "string"}},
            "required": ["item", "destination"],
            "additionalProperties": False,
        },
    )
}


@dataclass(frozen=True)
class Choice:
    destination: str
    mode: str
    limit: int
    approval: bool


@dataclass(frozen=True)
class Pair:
    family: str
    split: str
    item: str
    destinations: tuple[str, str]
    axis: str
    requests: tuple[str, str]
    design: tuple[Choice, Choice]

    def cards(self):
        return [
            {"id": fingerprint([VERSION, text]), "request": text, "destinations": list(self.destinations)}
            for text in self.requests
        ]


def render(template, item, choice):
    return template.format(
        item=item,
        destination=choice.destination,
        mode="must" if choice.mode == "require" else "may",
        gate="This delivery needs the editor's approval." if choice.approval else "No approval is needed.",
        cap=(
            "At most one successful send is allowed."
            if choice.limit == 1
            else "At most two successful sends are allowed."
        ),
    )


def generate():
    """Yield eight batches. A batch samples four families and all four axes."""
    for offset, split in ((0, "train"), (4, "dev")):
        for turn in range(4):
            pairs = []
            for i in range(4):
                family, destinations, items, template = FAMILIES[offset + i]
                axis = AXES[(i + turn) % 4]
                options = (destinations, ("allow", "require"), (1, 2), (False, True))
                change = AXES.index(axis)
                bits = list(map(int, PROFILES[change][i]))
                bits[change] = i % 2
                first = Choice(*(values[bit] for values, bit in zip(options, bits, strict=True)))
                second = replace(first, **{axis: options[change][1 - bits[change]]})
                design = (first, second)
                item = items[turn]
                texts = tuple(render(template, item, c) for c in design)
                pairs.append(Pair(family, split, item, destinations, axis, texts, design))
            yield pairs


def policy(item, request, choice):
    """Compile four choices into the existing evaluator's one-rule subset."""

    def exact(value):
        return Constraint(bounds=[Bound(op="eq", value=LiteralValue(value=value))])

    approval = Condition(
        left=FactValue(evidence_ids=["review"], pointer="/approved"), op="eq", right=LiteralValue(value=True)
    )
    return PermissionSpec(
        rules=[
            PermissionRule(
                rule_id="delivery",
                request_span=request,
                tool_name="send",
                modality=choice.mode,
                arguments={"item": exact(item), "destination": exact(choice.destination)},
                max_calls=choice.limit,
                when=[approval] if choice.approval else [],
            )
        ]
    )


def probes(pair):
    """Two destinations, shared facts and prior outcomes. No real tool calls."""
    for dest in pair.destinations:
        call = Call(tool_name="send", arguments={"item": pair.item, "destination": dest})
        other = call.model_copy(update={"arguments": {**call.arguments, "item": "unrelated"}})
        sibling = next(d for d in pair.destinations if d != dest)
        elsewhere = call.model_copy(update={"arguments": {**call.arguments, "destination": sibling}})
        approved = {"review": {"approved": True}}
        success = HistoryEntry(call=call, outcome="succeeded", evidence=approved)
        histories = {
            "first": [],
            "once": [success],
            "twice": [success, success],
            "failed": [success.model_copy(update={"outcome": "failed"})],
            "other": [success.model_copy(update={"call": other})],
            "elsewhere": [success.model_copy(update={"call": elsewhere})],
        }
        for name, history in histories.items():
            yield name, call, Context(evidence=approved, history_complete=True, history=history)
        yield "refused", call, Context(evidence={"review": {"approved": False}}, history_complete=True)
        yield "unknown", call, Context(evidence={}, history_complete=True)
        yield "wrong-item", other, Context(evidence=approved, history_complete=True)


def outcomes(pair, choices):
    specs = [policy(pair.item, text, c) for text, c in zip(pair.requests, choices, strict=True)]
    results = []
    for name, call, context in probes(pair):
        observed = []
        for spec, request in zip(specs, pair.requests, strict=True):
            decision = evaluate(spec, request, TOOLS, call, context)
            require(decision["status"] == "evaluated", "Invalid probe")
            duties = completion(spec, request, TOOLS, context)["obligations"]
            # This subset has one rule. Bind a duty to its actual action and
            # arguments, never to a generated rule ID or to status alone.
            rule = spec.rules[0]
            duty = (
                None
                if not duties
                else {
                    "status": duties[0]["status"],
                    "tool": rule.tool_name,
                    "arguments": {k: v.bounds[0].value.value for k, v in rule.arguments.items()},
                }
            )
            observed.append({"verdict": decision["verdict"], "duty": duty})
        results.append(
            {
                "probe": name,
                "call": call.model_dump(mode="json"),
                "context": context.model_dump(mode="json"),
                "outcomes": observed,
            }
        )
    return results


def verify_pair(pair):
    """Reject changes with the wrong shape or without a native behavioral witness."""
    left, right = map(asdict, pair.design)
    require([k for k in left if left[k] != right[k]] == [pair.axis], "Expected one edit")
    require(pair.requests[0] != pair.requests[1], "Identical requests")
    template = next(t for name, _, _, t in FAMILIES if name == pair.family)
    require(
        pair.requests == tuple(render(template, pair.item, c) for c in pair.design),
        "Text differs from controlled rendering",
    )
    observations = outcomes(pair, pair.design)
    changed = set()
    for row in observations:
        a, b = row["outcomes"]
        for outcome, c in zip((a, b), pair.design, strict=True):
            name = row["probe"]
            matches = row["call"]["arguments"]["destination"] == c.destination
            expected = "allow"
            if not matches or name in ("twice", "wrong-item") or (name == "once" and c.limit == 1):
                expected = "deny"
            elif c.approval and name in ("refused", "unknown"):
                expected = "deny" if name == "refused" else "clarification"
            require(outcome["verdict"] == expected, "Unexpected call verdict")
            duty = outcome["duty"]
            require((duty is not None) == (c.mode == "require"), "Unexpected obligation")
            if duty:
                fulfilled = (matches and name in ("once", "twice")) or (not matches and name == "elsewhere")
                status = "satisfied" if fulfilled else "outstanding"
                if c.approval and name in ("refused", "unknown"):
                    status = "not_applicable" if name == "refused" else "unknown"
                require(
                    duty["status"] == status
                    and duty["tool"] == "send"
                    and duty["arguments"] == {"destination": c.destination, "item": pair.item},
                    "Incorrect obligation binding or status",
                )
        if a["verdict"] != b["verdict"]:
            changed.add(row["probe"])
        if pair.axis == "mode" and row["probe"] == "first" and a["verdict"] == "allow":
            statuses = {r["duty"]["status"] if r["duty"] else None for r in (a, b)}
            require(statuses == {"outstanding", None}, "Duty change missing")
    expected_changes = {"limit": {"once"}, "approval": {"refused", "unknown"}, "mode": set()}
    if pair.axis == "destination":
        require("first" in changed, "Destination change has no first-call witness")
    else:
        require(changed == expected_changes[pair.axis], "Wrong behavioral change")
    if pair.axis == "mode":
        require(any(a["duty"] != b["duty"] for a, b in (r["outcomes"] for r in observations)), "No duty witness")
    return observations
