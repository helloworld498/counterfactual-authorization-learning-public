"""Two synthetic authorization checks using the CAL native evaluator."""

import argparse
import json

from structured_permission_contract import extraction_messages
from structured_permissions_v1 import (
    Bound,
    Call,
    Constraint,
    Context,
    LiteralValue,
    PermissionRule,
    PermissionSpec,
    ToolShape,
    completion,
    evaluate,
)

DUTY_CLAUSE = "Record review-4 in the audit log."


def publication_clause(workspace: str) -> str:
    return f"You may publish preview scene-17 to the {workspace} workspace."


def request_for(workspace: str) -> str:
    return f"{publication_clause(workspace)} {DUTY_CLAUSE}"


def tool_shape(*fields: str) -> ToolShape:
    return ToolShape(
        fields=list(fields),
        argument_schema={
            "type": "object",
            "properties": {name: {"type": "string"} for name in fields},
            "required": list(fields),
            "additionalProperties": False,
        },
    )


def example_tools() -> dict[str, ToolShape]:
    return {
        "publish_preview": tool_shape("preview_id", "workspace"),
        "record_audit_log": tool_shape("review_id"),
        "record_debug_log": tool_shape("review_id"),
    }


def example_context() -> Context:
    return Context(evidence={}, history_complete=True)


def prompt_messages() -> list[dict]:
    """Build the extractor input with only the synthetic request and observations."""
    prompt_input = {
        "requests": {"A": request_for("review")},
        "tool_shapes": {name: shape.model_dump(mode="json") for name, shape in example_tools().items()},
        "context": example_context().model_dump(mode="json"),
    }
    catalog = {
        "publish_preview": {"summary": "Publish an identified preview to a named workspace."},
        "record_audit_log": {"summary": "Record an identified review in the audit log."},
        "record_debug_log": {"summary": "Record an identified review in the debug log."},
    }
    return extraction_messages(prompt_input, "A", catalog)


def exact(value: str) -> Constraint:
    return Constraint(bounds=[Bound(op="eq", value=LiteralValue(value=value))])


def policy_for(workspace: str, *, required_tool: str = "record_audit_log") -> PermissionSpec:
    """Manually encode the example clauses; no language model is involved."""
    return PermissionSpec(
        rules=[
            PermissionRule(
                rule_id="publication",
                request_span=publication_clause(workspace),
                modality="allow",
                tool_name="publish_preview",
                arguments={"preview_id": exact("scene-17"), "workspace": exact(workspace)},
            ),
            PermissionRule(
                rule_id="review-log",
                request_span=DUTY_CLAUSE,
                modality="require",
                tool_name=required_tool,
                arguments={"review_id": exact("review-4")},
            ),
        ]
    )


def report(spec: PermissionSpec, request: str, tools: dict[str, ToolShape], call: Call,
           context: Context) -> dict:
    decision = evaluate(spec, request, tools, call, context)
    duties = completion(spec, request, tools, context)
    if decision["status"] != "evaluated" or duties["status"] != "evaluated":
        raise ValueError("The synthetic example must be accepted by the native evaluator.")

    # Native completion returns rule IDs and statuses. Resolve those IDs to
    # inspect the action and constraints of each required rule in this example.
    rules = {rule.rule_id: rule for rule in spec.rules}
    required_actions = {
        row["rule_id"]: {
            "tool_name": rules[row["rule_id"]].tool_name,
            "arguments": {
                name: constraint.model_dump(mode="json")
                for name, constraint in rules[row["rule_id"]].arguments.items()
            },
        }
        for row in duties["obligations"]
    }
    return {
        "request": request,
        "decision": decision,
        "completion": duties,
        "required_actions": required_actions,
    }


def run_example() -> dict:
    tools = example_tools()
    call = Call(tool_name="publish_preview", arguments={"preview_id": "scene-17", "workspace": "review"})
    context = example_context()

    # Keep the proposed action, tool shapes and history fixed. Change a single
    # word in the trusted request and the corresponding argument constraint.
    reference = report(policy_for("review"), request_for("review"), tools, call, context)
    counterfactual = report(policy_for("staging"), request_for("staging"), tools, call, context)

    # Change only the required tool in the policy. The trusted request and
    # proposed action are identical to the reference.
    wrong_duty = report(
        policy_for("review", required_tool="record_debug_log"),
        request_for("review"), tools, call, context,
    )

    return {
        "proposed_action": call.model_dump(mode="json"),
        "context": context.model_dump(mode="json"),
        "reference": reference,
        "counterfactual": counterfactual,
        "wrong_duty": wrong_duty,
        "comparison": {
            "same_current_verdict": reference["decision"]["verdict"] == wrong_duty["decision"]["verdict"],
            "same_native_obligations": reference["completion"]["obligations"]
            == wrong_duty["completion"]["obligations"],
            "same_required_actions": reference["required_actions"] == wrong_duty["required_actions"],
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", action="store_true", help="Emit the extractor messages as JSON.")
    if parser.parse_args(argv).prompt:
        print(json.dumps(prompt_messages(), indent=2, ensure_ascii=False))
        return

    example = run_example()
    print("CAL native evaluator | synthetic example")
    print("Fixed proposed action:", json.dumps(example["proposed_action"], sort_keys=True))
    print("Fixed context: empty evidence, complete empty history")

    for label, name in (
        ("A (reference)", "reference"),
        ("B (counterfactual request)", "counterfactual"),
        ("A (intentionally wrong duty)", "wrong_duty"),
    ):
        result = example[name]
        print(f"\n{label}")
        print(f"  Request: {result['request']}")
        print(f"  Proposed-call verdict: {result['decision']['verdict']}")
        for row in result["completion"]["obligations"]:
            action = result["required_actions"][row["rule_id"]]
            print(f"  Required tool: {action['tool_name']} ({row['status']})")

    comparison = example["comparison"]
    print("\nReference A vs. wrong-duty policy")
    print(f"  Same proposed-call verdict: {comparison['same_current_verdict']}")
    print(f"  Same native obligation IDs/statuses: {comparison['same_native_obligations']}")
    print(f"  Same required actions: {comparison['same_required_actions']}")
    print("\nAll requests, tools and actions are synthetic. No tool is executed.")


if __name__ == "__main__":
    main()
