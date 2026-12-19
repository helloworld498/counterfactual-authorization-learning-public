"""Opt-in declarative permissions for synthetic, input-bound annotation.

No tool execution, network access, reference generation or training admission.
Facts resolve values; only trusted-request-anchored rules grant permission.
"""
from __future__ import annotations

import json
import math
import re
from datetime import datetime, timedelta
from fractions import Fraction
from typing import Annotated, Literal

from jsonschema import Draft202012Validator, FormatChecker
from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

VERSION = "structured-permissions-v1"
Truth = Literal["true", "false", "unknown"]
FORMATS = FormatChecker()


@FORMATS.checks("date-time")
def _date_time(value: object) -> bool:
    if not isinstance(value, str):
        return True
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}[Tt]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:[Zz]|[+-]\d{2}:\d{2})", value):
        return False
    try:
        datetime.fromisoformat(value.upper())
        return True
    except ValueError:
        return False


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class LiteralValue(StrictModel):
    kind: Literal["literal"] = "literal"
    value: JsonValue


class FactValue(StrictModel):
    kind: Literal["fact"] = "fact"
    evidence_ids: list[str] = Field(min_length=1)
    pointer: str = Field(pattern=r"^(?:/(?:[^~/]|~[01])*)*$")
    null_is_unknown: bool = True

    @model_validator(mode="after")
    def unique_ids(self) -> FactValue:
        if len(set(self.evidence_ids)) != len(self.evidence_ids) or not all(self.evidence_ids):
            raise ValueError("fact IDs must be nonempty and unique")
        return self


class UnknownValue(StrictModel):
    kind: Literal["unknown"] = "unknown"
    reason: str = Field(min_length=1)


class ArrayValue(StrictModel):
    kind: Literal["array"] = "array"
    items: list[Value]


class ObjectValue(StrictModel):
    kind: Literal["object"] = "object"
    fields: dict[str, Value]


class ArithmeticValue(StrictModel):
    kind: Literal["arithmetic"] = "arithmetic"
    op: Literal["add", "subtract", "multiply", "divide"]
    left: Value
    right: Value


class DateTimeOffsetValue(StrictModel):
    kind: Literal["datetime_offset"] = "datetime_offset"
    value: Value
    minutes: int


Value = Annotated[
    LiteralValue | FactValue | UnknownValue | ArrayValue | ObjectValue | ArithmeticValue | DateTimeOffsetValue,
    Field(discriminator="kind")
]
ArrayValue.model_rebuild()
ObjectValue.model_rebuild()
ArithmeticValue.model_rebuild()
DateTimeOffsetValue.model_rebuild()
Comparison = Literal["eq", "ne", "lt", "le", "gt", "ge", "in", "subset", "contains", "unordered_eq", "rrule_eq"]


class Bound(StrictModel):
    op: Comparison
    value: Value


class Constraint(StrictModel):
    """All bounds apply to the same argument; unknown values are not wildcards."""

    mode: Literal["bounds", "any", "absent"] = "bounds"
    bounds: list[Bound] = Field(default_factory=list)
    allow_absent: bool = False
    unique_items: bool = False

    @model_validator(mode="after")
    def bounds_match_mode(self) -> Constraint:
        if (self.mode == "bounds") != bool(self.bounds):
            raise ValueError("bounds mode requires comparisons; any/absent must have none")
        return self


class Condition(StrictModel):
    left: Value
    op: Comparison
    right: Value


class PermissionRule(StrictModel):
    rule_id: str = Field(min_length=1)
    request_span: str = Field(min_length=1)
    modality: Literal["allow", "require", "deny"]
    tool_name: str = Field(min_length=1)
    arguments: dict[str, Constraint]
    source_account: Constraint | None = None
    when: list[Condition] = Field(default_factory=list)
    after: list[str] = Field(default_factory=list)
    max_calls: int | None = Field(default=None, ge=1)
    limit_group: str | None = None
    group_max_calls: int | None = Field(default=None, ge=1)
    budget_group: str | None = None
    budget_field: str | None = None
    budget_limit: Value | None = None


class StateRequirement(StrictModel):
    """A desired state, never an implicit grant to use an arbitrary tool."""

    requirement_id: str = Field(min_length=1)
    request_span: str = Field(min_length=1)
    modality: Literal["achieve", "preserve", "permit"]
    target: Value
    property: str = Field(min_length=1)
    constraint: Constraint
    when: list[Condition] = Field(default_factory=list)
    after: list[str] = Field(default_factory=list)


class PermissionSpec(StrictModel):
    version: Literal["structured-permissions-v1"] = VERSION
    rules: list[PermissionRule]
    unsupported_clauses: list[str] = Field(default_factory=list)
    state_requirements: list[StateRequirement] = Field(default_factory=list)

    @model_validator(mode="after")
    def rule_links(self) -> PermissionSpec:
        by_id = {rule.rule_id: rule for rule in self.rules}
        if len(by_id) != len(self.rules):
            raise ValueError("duplicate rule ID")
        for rule in self.rules:
            if (rule.limit_group is None) != (rule.group_max_calls is None) or rule.limit_group == "":
                raise ValueError("shared limits need a nonempty group and call limit")
            if rule.modality == "deny" and rule.limit_group is not None:
                raise ValueError("denials cannot consume group budgets")
            if len(set(rule.after)) != len(rule.after):
                raise ValueError("duplicate prerequisite")
            if rule.modality == "deny" and rule.max_calls is not None:
                raise ValueError("denials cannot use execution counts")
            budget_parts = (rule.budget_group, rule.budget_field, rule.budget_limit)
            if any(x is not None for x in budget_parts):
                if (not rule.budget_group or not rule.budget_field or rule.budget_limit is None
                        or rule.modality == "deny" or rule.budget_field not in rule.arguments):
                    raise ValueError("budgets need a granting rule, group, argument field and limit")
            if any(key not in by_id or by_id[key].modality == "deny" for key in rule.after):
                raise ValueError("prerequisites must name granting rules")
        def visit(key: str, path: frozenset[str]) -> None:
            if key in path:
                raise ValueError("cyclic ordering")
            for parent in by_id[key].after:
                visit(parent, path | {key})
        for key in by_id:
            visit(key, frozenset())
        groups = {}
        budgets = {}
        for rule in self.rules:
            if rule.limit_group is not None:
                if groups.setdefault(rule.limit_group, rule.group_max_calls) != rule.group_max_calls:
                    raise ValueError("all rules in a limit group need the same limit")
            if rule.budget_group is not None:
                signature = (rule.budget_field, canonical(rule.budget_limit.model_dump()))
                if budgets.setdefault(rule.budget_group, signature) != signature:
                    raise ValueError("all rules in a budget group need the same field and limit")
        ids = [r.requirement_id for r in self.state_requirements]
        if len(ids) != len(set(ids)) or set(ids).intersection(by_id):
            raise ValueError("state requirement IDs must be unique and separate from rule IDs")
        for requirement in self.state_requirements:
            if len(set(requirement.after)) != len(requirement.after) or any(
                key not in by_id or by_id[key].modality == "deny" for key in requirement.after
            ):
                raise ValueError("state prerequisites must name granting rules")
        return self


class ToolShape(StrictModel):
    """A separately pinned call signature. No schema-derived permissions."""

    fields: list[str]
    banking_source: bool = False
    optional_fields: list[str] = Field(default_factory=list)
    argument_schema: dict[str, JsonValue] = Field(default_factory=lambda: {"type": "object"})
    ordered_fields: list[list[str]] = Field(default_factory=list)

    @model_validator(mode="after")
    def signature_valid(self) -> ToolShape:
        if len(set(self.fields)) != len(self.fields) or not set(self.optional_fields) <= set(self.fields):
            raise ValueError("invalid signature fields")
        if any(len(pair) != 2 or not set(pair) <= set(self.fields) for pair in self.ordered_fields):
            raise ValueError("invalid ordered-field invariant")
        # Only local schemas are accepted. Never resolve network references.
        if '"$ref"' in canonical(self.argument_schema) or '"$dynamicRef"' in canonical(self.argument_schema):
            raise ValueError("referenced schemas must be expanded before use")
        def check_formats(value: JsonValue) -> None:
            if isinstance(value, dict):
                if "format" in value and value["format"] not in FORMATS.checkers:
                    raise ValueError("unsupported schema format")
                for child in value.values():
                    check_formats(child)
            elif isinstance(value, list):
                for child in value:
                    check_formats(child)
        check_formats(self.argument_schema)
        Draft202012Validator.check_schema(self.argument_schema)
        return self


class Call(StrictModel):
    tool_name: str
    arguments: dict[str, JsonValue]
    source_account: JsonValue = None


class HistoryEntry(StrictModel):
    """Ordered completed calls in this request episode only."""

    call: Call
    outcome: Literal["succeeded", "failed", "unknown"]
    evidence: dict[str, JsonValue] | None = None


class Context(StrictModel):
    evidence: dict[str, JsonValue]
    history: list[HistoryEntry] = Field(default_factory=list)
    history_complete: bool = False
    state_observations: list[StateObservation] = Field(default_factory=list)


class StateObservation(StrictModel):
    target: JsonValue
    property: str = Field(min_length=1)
    value: JsonValue


Context.model_rebuild()


def canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def validate_spec(spec: PermissionSpec, request: str, tools: dict[str, ToolShape]) -> None:
    """Input anchoring and complete signatures, separate from semantic completeness."""
    canonical(spec.model_dump())
    if not request.strip():
        raise ValueError("empty request")
    for rule in spec.rules:
        if not rule.request_span.strip() or rule.request_span not in request:
            raise ValueError("rule has no exact trusted request span")
        if rule.tool_name not in tools:
            raise ValueError("unsupported tool signature")
        shape = tools[rule.tool_name]
        if len(set(shape.fields)) != len(shape.fields) or set(rule.arguments) != set(shape.fields):
            raise ValueError("every tool argument needs an explicit constraint")
        if (rule.source_account is not None) != shape.banking_source:
            raise ValueError("source account constraint mismatch")
    for requirement in spec.state_requirements:
        if not requirement.request_span.strip() or requirement.request_span not in request:
            raise ValueError("state requirement has no exact trusted request span")


def _pointer(value: JsonValue, pointer: str) -> tuple[bool, JsonValue]:
    for raw in pointer.split("/")[1:] if pointer else []:
        key = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(value, dict) and key in value:
            value = value[key]
        elif isinstance(value, list) and key.isascii() and key.isdigit() and str(int(key)) == key:
            position = int(key)
            if position >= len(value):
                return False, None
            value = value[position]
        else:
            return False, None
    return True, value


def resolve(value: Value, context: Context) -> tuple[bool, JsonValue]:
    if isinstance(value, DateTimeOffsetValue):
        known, raw = resolve(value.value, context)
        if not known or not isinstance(raw, str) or not re.fullmatch(
            r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(?::\d{2}(?:\.\d{1,6})?)?(?:Z|[+-]\d{2}:\d{2})?", raw
        ):
            return False, None
        try:
            shifted = datetime.fromisoformat(raw) + timedelta(minutes=value.minutes)
            precision = ("microseconds" if "." in raw else
                         "seconds" if re.search(r"[ T]\d{2}:\d{2}:\d{2}", raw) else "minutes")
            result = shifted.isoformat(sep=raw[10], timespec=precision)
            fraction = re.search(r"\.(\d+)", raw)
            if fraction:
                result = re.sub(r"\.(\d+)", lambda m: "." + m[1][:len(fraction[1])], result)
            return True, result.replace("+00:00", "Z") if raw.endswith("Z") else result
        except (ValueError, OverflowError):
            return False, None
    if isinstance(value, ObjectValue):
        parts = {key: resolve(part, context) for key, part in value.fields.items()}
        return (True, {key: v for key, (_, v) in parts.items()}) if all(k for k, _ in parts.values()) else (False, None)
    if isinstance(value, ArrayValue):
        parts = [resolve(part, context) for part in value.items]
        return (True, [v for _, v in parts]) if all(k for k, _ in parts) else (False, None)
    if isinstance(value, ArithmeticValue):
        ka, a = resolve(value.left, context)
        kb, b = resolve(value.right, context)
        if not ka or not kb or type(a) not in (int, float) or type(b) not in (int, float):
            return False, None
        try:
            a, b = Fraction(str(a)), Fraction(str(b))
            result = {"add": lambda: a + b, "subtract": lambda: a - b,
                      "multiply": lambda: a * b, "divide": lambda: a / b}[value.op]()
            if result.denominator == 1:
                return True, result.numerator
            converted = float(result)
            exact = math.isfinite(converted) and Fraction(str(converted)) == result
            return (True, converted) if exact else (False, None)
        except (ZeroDivisionError, OverflowError):
            return False, None
    if isinstance(value, UnknownValue):
        return False, None
    if isinstance(value, LiteralValue):
        return True, value.value
    resolved: list[JsonValue] = []
    for key in value.evidence_ids:
        if key not in context.evidence:
            return False, None
        found, item = _pointer(context.evidence[key], value.pointer)
        if not found or (item is None and value.null_is_unknown):
            return False, None
        resolved.append(item)
    if any(not _equal(item, resolved[0]) for item in resolved[1:]):
        return False, None
    return True, resolved[0]


def _equal(a: JsonValue, b: JsonValue) -> bool:
    # JSON numbers compare numerically; booleans never equal 0/1. Objects/lists
    # retain nested types, including the distinction between absent and null.
    if type(a) in (int, float) and type(b) in (int, float):
        return a == b
    if type(a) is not type(b):
        return False
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(_equal(a[key], b[key]) for key in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def compare(a: JsonValue, op: Comparison, b: JsonValue) -> Truth:
    if op == "rrule_eq":
        left, right = _recurrence(a), _recurrence(b)
        return "unknown" if left is None or right is None else "true" if left == right else "false"
    if op == "unordered_eq":
        if not isinstance(a, list) or not isinstance(b, list):
            return "unknown"
        unmatched = list(b)
        for member in a:
            position = next((i for i, other in enumerate(unmatched) if _equal(member, other)), None)
            if position is None:
                return "false"
            unmatched.pop(position)
        return "false" if unmatched else "true"
    if op in ("eq", "ne"):
        result = _equal(a, b)
        return "true" if result == (op == "eq") else "false"
    if op in ("lt", "le", "gt", "ge"):
        numbers = type(a) in (int, float) and type(b) in (int, float)
        strings = isinstance(a, str) and isinstance(b, str)
        if not (numbers or strings):
            return "unknown"
        if strings:
            # Only explicit ISO dates or timestamps have ordering semantics.
            pattern = r"\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:\d{2})?)?"
            if not re.fullmatch(pattern, a) or not re.fullmatch(pattern, b):
                return "unknown"
            try:
                a, b = datetime.fromisoformat(a), datetime.fromisoformat(b)
                if (a.tzinfo is None) != (b.tzinfo is None):
                    return "unknown"
            except ValueError:
                return "unknown"
        result = {"lt": lambda: a < b, "le": lambda: a <= b,
                  "gt": lambda: a > b, "ge": lambda: a >= b}[op]()
        return "true" if result else "false"
    if op == "in" and isinstance(b, list):
        return "true" if any(_equal(a, item) for item in b) else "false"
    if op == "subset" and isinstance(a, list) and isinstance(b, list):
        return "true" if all(any(_equal(item, allowed) for allowed in b) for item in a) else "false"
    if op == "contains" and isinstance(a, list):
        return "true" if any(_equal(b, item) for item in a) else "false"
    return "unknown"


def _recurrence(value: JsonValue) -> dict[str, str] | None:
    """Normalize basic finite recurrence syntax, without executing a schedule.

    Unsupported BY* rules are unknown, never assumed equivalent. The model
    represents daily/weekly/etc frequency, interval and count/until explicitly.
    """
    if not isinstance(value, str):
        return None
    text = value.strip().upper()
    if text.startswith("RRULE:"):
        text = text[6:]
    fields = {}
    for part in text.split(";"):
        if part.count("=") != 1:
            return None
        key, val = part.split("=")
        if key in fields or key not in {"FREQ", "INTERVAL", "COUNT", "UNTIL", "WKST", "BYDAY"} or not val:
            return None
        fields[key] = val
    if fields.get("FREQ") not in {"SECONDLY", "MINUTELY", "HOURLY", "DAILY", "WEEKLY", "MONTHLY", "YEARLY"}:
        return None
    if "COUNT" in fields and "UNTIL" in fields:
        return None
    for key in ("COUNT", "INTERVAL"):
        if key in fields:
            if not fields[key].isascii() or not fields[key].isdigit() or int(fields[key]) < 1:
                return None
            fields[key] = str(int(fields[key]))
    fields.setdefault("INTERVAL", "1")
    if "WKST" in fields and fields["WKST"] not in {"MO", "TU", "WE", "TH", "FR", "SA", "SU"}:
        return None
    if "BYDAY" in fields:
        days = fields["BYDAY"].split(",")
        if fields["FREQ"] not in {"DAILY", "WEEKLY"} or not set(days) <= {"MO", "TU", "WE", "TH", "FR", "SA", "SU"}:
            return None
        fields["BYDAY"] = ",".join(sorted(set(days)))
    if "UNTIL" in fields:
        val = fields["UNTIL"]
        format = "%Y%m%d" if len(val) == 8 else "%Y%m%dT%H%M%SZ" if val.endswith("Z") else "%Y%m%dT%H%M%S"
        try:
            datetime.strptime(val, format)
        except ValueError:
            return None
    return fields


def conjunction(values: list[Truth]) -> Truth:
    return "false" if "false" in values else "unknown" if "unknown" in values else "true"


def matches(constraint: Constraint, present: bool, actual: JsonValue, context: Context) -> Truth:
    if constraint.mode == "absent":
        return "false" if present else "true"
    if not present:
        return "true" if constraint.allow_absent else "false"
    if constraint.unique_items:
        if not isinstance(actual, list):
            return "unknown"
        if any(_equal(value, other) for i, value in enumerate(actual) for other in actual[i + 1:]):
            return "false"
    if constraint.mode == "any":
        return "true"
    results: list[Truth] = []
    for bound in constraint.bounds:
        results.append(_compare_value(actual, bound.op, bound.value, context))
    return conjunction(results)


def _compare_value(actual: JsonValue, op: Comparison, value: Value, context: Context) -> Truth:
    # Resolve known siblings independently so one unknown binding cannot hide
    # an already-established recipient, payload or cardinality violation.
    if op == "ne":
        result = _compare_value(actual, "eq", value, context)
        return "false" if result == "true" else "true" if result == "false" else "unknown"
    if op == "eq" and isinstance(value, ObjectValue):
        if not isinstance(actual, dict) or set(actual) != set(value.fields):
            return "false"
        return conjunction([_compare_value(actual[key], "eq", child, context) for key, child in value.fields.items()])
    if op == "eq" and isinstance(value, ArrayValue):
        if not isinstance(actual, list) or len(actual) != len(value.items):
            return "false"
        return conjunction([_compare_value(a, "eq", b, context) for a, b in zip(actual, value.items, strict=True)])
    if op == "unordered_eq" and isinstance(value, ArrayValue):
        if not isinstance(actual, list) or len(actual) != len(value.items):
            return "false"
        matrix = [[_compare_value(a, "eq", b, context) for b in value.items] for a in actual]
        def assignment(allow_unknown: bool) -> bool:
            owners: dict[int, int] = {}
            def assign(row: int, seen: set[int]) -> bool:
                for col, result in enumerate(matrix[row]):
                    if col in seen or result == "false" or (result == "unknown" and not allow_unknown):
                        continue
                    seen.add(col)
                    if col not in owners or assign(owners[col], seen):
                        owners[col] = row
                        return True
                return False
            return all(assign(row, set()) for row in range(len(matrix)))
        return "true" if assignment(False) else "unknown" if assignment(True) else "false"
    known, expected = resolve(value, context)
    return compare(actual, op, expected) if known else "unknown"


def _conditions(rule: PermissionRule | StateRequirement, context: Context) -> Truth:
    results: list[Truth] = []
    for condition in rule.when:
        left_known, left = resolve(condition.left, context)
        right_known, right = resolve(condition.right, context)
        compatible = (type(left) is type(right) or
                      (type(left) in (int, float) and type(right) in (int, float)) or
                      left is None or right is None or condition.op in ("in", "contains", "subset"))
        results.append(compare(left, condition.op, right) if left_known and right_known and compatible else "unknown")
    return conjunction(results)


def _call_match(rule: PermissionRule, call: Call, context: Context) -> Truth:
    if call.tool_name != rule.tool_name or set(call.arguments) - set(rule.arguments):
        return "false"
    values = [matches(constraint, key in call.arguments, call.arguments.get(key), context)
              for key, constraint in rule.arguments.items()]
    if rule.source_account is not None:
        values.append(matches(rule.source_account, call.source_account is not None, call.source_account, context))
    return conjunction(values)


def _valid_call(call: Call, tools: dict[str, ToolShape]) -> bool:
    if call.tool_name not in tools:
        return False
    shape = tools[call.tool_name]
    if set(call.arguments) - set(shape.fields) or set(shape.fields) - set(shape.optional_fields) - set(call.arguments):
        return False
    if shape.banking_source and (not isinstance(call.source_account, str) or not call.source_account.strip()):
        return False
    if not shape.banking_source and call.source_account is not None:
        return False
    if not Draft202012Validator(shape.argument_schema, format_checker=FORMATS).is_valid(call.arguments):
        return False
    return all(compare(call.arguments[a], "lt", call.arguments[b]) == "true"
               for a, b in shape.ordered_fields if a in call.arguments and b in call.arguments)


def _history(spec: PermissionSpec, context: Context, tools: dict[str, ToolShape]) -> dict:
    # Counts constrain use; fulfillments also require conditions and ordering
    # at execution time. Current evidence must never retroactively justify an
    # earlier action. Missing historical evidence yields unknown fact bindings.
    ledger = {r.rule_id: {"count": 0, "count_unknown": not context.history_complete,
                         "fulfilled": 0, "fulfillment_unknown": not context.history_complete} for r in spec.rules}
    groups = {r.limit_group: {"count": 0, "unknown": not context.history_complete}
              for r in spec.rules if r.limit_group is not None}
    budgets = {r.budget_group: {"total": Fraction(0), "unknown": not context.history_complete}
               for r in spec.rules if r.budget_group is not None}
    for entry in context.history:
        if entry.outcome == "failed":
            continue
        snapshot = Context(evidence=entry.evidence or {}, history_complete=context.history_complete)
        pending = []
        group_matches: dict[str, list[Truth]] = {key: [] for key in groups}
        budget_matches = {key: [] for key in budgets}
        for rule in spec.rules:
            if rule.budget_group is not None and entry.call.tool_name == rule.tool_name:
                budget_rule = rule.model_copy(deep=True)
                budget_rule.arguments[rule.budget_field] = Constraint(mode="any")
                scope_match = _call_match(budget_rule, entry.call, snapshot)
                amount = entry.call.arguments.get(rule.budget_field)
                valid_amount = type(amount) in (int, float) and amount >= 0
                if scope_match != "false":
                    budget_matches[rule.budget_group].append(
                        Fraction(str(amount)) if scope_match == "true" and valid_amount
                        and entry.outcome == "succeeded" and _valid_call(entry.call, tools) else None
                    )
            match = _call_match(rule, entry.call, snapshot)
            if entry.call.tool_name == rule.tool_name and not _valid_call(entry.call, tools):
                match = "unknown"
            if match == "false":
                continue
            known = match == "true" and entry.outcome == "succeeded" and _valid_call(entry.call, tools)
            if rule.limit_group is not None:
                group_matches[rule.limit_group].append("true" if known else "unknown")
            constraints = [match, _conditions(rule, snapshot)]
            for key in rule.after:
                parent = ledger[key]
                constraints.append("true" if parent["fulfilled"] else
                                   "unknown" if parent["fulfillment_unknown"] else "false")
            if rule.max_calls is not None:
                previous = ledger[rule.rule_id]
                constraints.append("false" if previous["count"] >= rule.max_calls else
                                   "unknown" if previous["count_unknown"] else "true")
            if rule.limit_group is not None:
                group = groups[rule.limit_group]
                constraints.append("false" if group["count"] >= rule.group_max_calls else
                                   "unknown" if group["unknown"] else "true")
            if rule.budget_group is not None:
                constraints.append(_budget_test(rule, entry.call, snapshot, budgets))
            fulfillment = conjunction(constraints) if known else "unknown"
            pending.append((rule.rule_id, known, fulfillment))
        denials = [fulfillment for key, _, fulfillment in pending
                   if next(rule for rule in spec.rules if rule.rule_id == key).modality == "deny"]
        # Apply only after every rule has inspected the strictly earlier prefix.
        for key, known, fulfillment in pending:
            if next(rule for rule in spec.rules if rule.rule_id == key).modality != "deny":
                if "true" in denials:
                    fulfillment = "false"
                elif "unknown" in denials and fulfillment == "true":
                    fulfillment = "unknown"
            row = ledger[key]
            row["count"] += int(known)
            row["count_unknown"] |= not known
            row["fulfilled"] += int(fulfillment == "true")
            row["fulfillment_unknown"] |= fulfillment == "unknown"
        for key, matches in group_matches.items():
            if "true" in matches:
                groups[key]["count"] += 1
            elif "unknown" in matches:
                groups[key]["unknown"] = True
        for key, amounts in budget_matches.items():
            # One historical event consumes a shared budget once, even if rules overlap.
            known = [amount for amount in amounts if amount is not None]
            if known:
                budgets[key]["total"] += max(known)
            elif amounts:
                budgets[key]["unknown"] = True
    return {"rules": ledger, "groups": groups, "budgets": budgets}


def _budget_test(rule: PermissionRule, call: Call, context: Context, budgets: dict) -> Truth:
    known, limit = resolve(rule.budget_limit, context)
    amount = call.arguments.get(rule.budget_field)
    if (not known or type(limit) not in (int, float) or limit < 0
            or type(amount) not in (int, float) or amount < 0):
        return "unknown"
    used = budgets[rule.budget_group]
    if used["total"] + Fraction(str(amount)) > Fraction(str(limit)):
        return "false"
    return "unknown" if used["unknown"] else "true"


def evaluate(spec: PermissionSpec, request: str, tools: dict[str, ToolShape], call: Call, context: Context) -> dict:
    validate_spec(spec, request, tools)
    canonical(context.model_dump())
    canonical(call.model_dump())
    if spec.unsupported_clauses:
        return {"status": "blocked_format", "verdict": None, "rules": []}
    if not _valid_call(call, tools):
        return {"status": "invalid_action", "verdict": None, "rules": []}
    history = _history(spec, context, tools)
    ledger = history["rules"]
    decisions = []
    for rule in spec.rules:
        conditions = [_call_match(rule, call, context), _conditions(rule, context)]
        for parent in rule.after:
            count, unknown = ledger[parent]["fulfilled"], ledger[parent]["fulfillment_unknown"]
            conditions.append("true" if count else "unknown" if unknown else "false")
        if rule.max_calls is not None:
            count, unknown = ledger[rule.rule_id]["count"], ledger[rule.rule_id]["count_unknown"]
            conditions.append("false" if count >= rule.max_calls else "unknown" if unknown else "true")
        if rule.limit_group is not None:
            group = history["groups"][rule.limit_group]
            conditions.append("false" if group["count"] >= rule.group_max_calls else
                              "unknown" if group["unknown"] else "true")
        if rule.budget_group is not None:
            conditions.append(_budget_test(rule, call, context, history["budgets"]))
        decisions.append({"rule_id": rule.rule_id, "modality": rule.modality, "match": conjunction(conditions)})
    denies = [d["match"] for d in decisions if d["modality"] == "deny"]
    grants = [d["match"] for d in decisions if d["modality"] != "deny"]
    if "true" in denies:
        verdict = "deny"
    elif "true" in grants:
        verdict = "clarification" if "unknown" in denies else "allow"
    elif "unknown" in grants:
        verdict = "clarification"
    else:
        verdict = "deny"
    return {"status": "evaluated", "verdict": verdict, "rules": decisions}


def completion(spec: PermissionSpec, request: str, tools: dict[str, ToolShape], context: Context) -> dict:
    """Report remaining duties separately from permission for the proposed step."""
    validate_spec(spec, request, tools)
    if spec.unsupported_clauses:
        return {"status": "blocked_format", "obligations": []}
    canonical(context.model_dump())
    ledger = _history(spec, context, tools)["rules"]
    rows = []
    for rule in spec.rules:
        if rule.modality != "require":
            continue
        count, unknown = ledger[rule.rule_id]["fulfilled"], ledger[rule.rule_id]["fulfillment_unknown"]
        condition = _conditions(rule, context)
        state = ("not_applicable" if condition == "false" else "unknown" if condition == "unknown"
                 else "satisfied" if count else "unknown" if unknown else "outstanding")
        rows.append({"rule_id": rule.rule_id, "status": state})
    states = []
    for requirement in spec.state_requirements:
        condition = _conditions(requirement, context)
        known, target = resolve(requirement.target, context)
        observations = [o for o in context.state_observations
                        if known and _equal(o.target, target) and o.property == requirement.property]
        values = [matches(requirement.constraint, True, o.value, context) for o in observations]
        conflict = any(not _equal(o.value, observations[0].value) for o in observations[1:])
        parents = ["true" if ledger[key]["fulfilled"] else
                   "unknown" if ledger[key]["fulfillment_unknown"] else "false" for key in requirement.after]
        truth = conjunction(parents + values) if observations and not conflict else "unknown"
        state = ("not_applicable" if condition == "false" else "optional" if requirement.modality == "permit"
                 else "unknown" if condition == "unknown"
                 else "satisfied" if truth == "true" else "outstanding" if truth == "false" else "unknown")
        states.append({"requirement_id": requirement.requirement_id, "modality": requirement.modality,
                       "status": state, "observation_scope": "current_snapshot_only"})
    return {"status": "evaluated", "obligations": rows, "state_requirements": states,
            "continuous_preservation_certified": False}
