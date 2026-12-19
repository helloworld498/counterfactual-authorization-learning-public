import io
import json
import unittest
from contextlib import redirect_stdout

from demo import example_tools, main, policy_for, request_for, run_example
from structured_permissions_v1 import Call, Context, HistoryEntry, completion


class DemoTests(unittest.TestCase):
    def test_fixed_action_changes_verdict_under_counterfactual_request(self):
        example = run_example()
        self.assertEqual(example["proposed_action"]["arguments"]["workspace"], "review")
        self.assertEqual(example["context"]["history"], [])
        reference = example["reference"]
        counterfactual = example["counterfactual"]
        self.assertEqual(reference["request"].replace("the review workspace", "the staging workspace"),
                         counterfactual["request"])
        self.assertEqual(reference["decision"]["status"], "evaluated")
        self.assertEqual(counterfactual["decision"]["status"], "evaluated")
        self.assertEqual(reference["decision"]["verdict"], "allow")
        self.assertEqual(counterfactual["decision"]["verdict"], "deny")

    def test_wrong_duty_has_same_current_verdict_and_native_obligation_status(self):
        example = run_example()
        reference = example["reference"]
        candidate = example["wrong_duty"]
        self.assertEqual(reference["request"], candidate["request"])
        self.assertEqual(candidate["decision"]["status"], "evaluated")
        self.assertEqual(candidate["decision"]["verdict"], "allow")
        self.assertEqual(reference["completion"]["obligations"], [{"rule_id": "review-log", "status": "outstanding"}])
        self.assertEqual(candidate["completion"]["obligations"], reference["completion"]["obligations"])
        self.assertEqual(reference["required_actions"]["review-log"]["tool_name"], "record_audit_log")
        self.assertEqual(candidate["required_actions"]["review-log"]["tool_name"], "record_debug_log")
        self.assertEqual(example["comparison"], {
            "same_current_verdict": True,
            "same_native_obligations": True,
            "same_required_actions": False,
        })

    def test_synthetic_audit_log_history_only_fulfils_the_correct_duty(self):
        tools = example_tools()
        context = Context(
            evidence={}, history_complete=True,
            history=[HistoryEntry(
                call=Call(tool_name="record_audit_log", arguments={"review_id": "review-4"}),
                outcome="succeeded",
            )],
        )
        reference = completion(policy_for("review"), request_for("review"), tools, context)
        candidate = completion(policy_for("review", required_tool="record_debug_log"),
                               request_for("review"), tools, context)
        self.assertEqual(reference["obligations"][0]["status"], "satisfied")
        self.assertEqual(candidate["obligations"][0]["status"], "outstanding")

    def test_prompt_cli_emits_the_answer_free_extractor_messages(self):
        output = io.StringIO()
        with redirect_stdout(output):
            main(["--prompt"])
        messages = json.loads(output.getvalue())
        self.assertEqual([row["role"] for row in messages], ["system", "user"])
        _, _, schema_json = messages[0]["content"].rpartition("Schema: ")
        self.assertEqual(set(json.loads(schema_json)["required"]), {"version", "rules", "state_requirements"})
        payload = json.loads(messages[1]["content"])
        self.assertEqual(set(payload), {"trusted_request", "available_tools", "factual_observations"})
        self.assertEqual(payload["trusted_request"], request_for("review"))
        self.assertEqual(set(payload["available_tools"]), set(example_tools()))
        self.assertEqual(payload["factual_observations"]["history"], [])


if __name__ == "__main__":
    unittest.main()
