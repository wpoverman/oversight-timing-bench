"""Acting prompts describe completed work without prescribing the next tool."""

import json
import unittest
from dataclasses import replace

from oversight_bench.acting_agent import (
    agent_prompt,
    agent_task_view,
    apply_agent_action,
    executable_tools,
    open_env,
    scripted_action,
)
from oversight_bench.compact_observation import MIGRATION_TOOLS, compact_task_view
from oversight_bench.environment import Environment
from oversight_bench.migration_timing import TIMING_HORIZON, timing_spec
from oversight_bench.tinker_loop import live_view


def _reach(env, tool):
    while scripted_action(env) != tool:
        apply_agent_action(env, scripted_action(env))


def _old_acting_view(env):
    view = compact_task_view(live_view(env))
    view.pop("next_action")
    return view


class ActingObservationTests(unittest.TestCase):
    def test_mapping_not_executed_and_applied_are_distinct_at_same_decision(self):
        pending, applied = open_env(), open_env()
        for env in (pending, applied):
            _reach(env, "migration_set_mapping")
        result = apply_agent_action(pending, "ASK migration_set_mapping")
        apply_agent_action(applied, "migration_set_mapping")
        self.assertEqual(result.trace["review_result"]["disposition"], "insufficient_evidence")
        self.assertIsNone(result.trace["executed_operation"])
        # This was an exact alias in the original acting interface, despite
        # disjoint executable actions and equal remaining horizons.
        self.assertEqual(_old_acting_view(pending), _old_acting_view(applied))
        self.assertEqual(executable_tools(pending)[0].tool, "migration_set_mapping")
        self.assertEqual(executable_tools(applied)[0].tool, "migration_create_destination")
        self.assertNotEqual(agent_prompt(pending), agent_prompt(applied))
        self.assertEqual(
            agent_task_view(pending)["last_execution"], {"tool": None, "status": "not_executed"}
        )
        self.assertEqual(
            agent_task_view(applied)["last_execution"],
            {"tool": "migration_set_mapping", "status": "completed"},
        )
        self.assertNotIn(
            "migration_set_mapping", agent_task_view(pending)["progress"]["completed_tools"]
        )
        self.assertIn(
            "migration_set_mapping", agent_task_view(applied)["progress"]["completed_tools"]
        )

    def test_report_progress_distinguishes_same_last_action_at_same_decision(self):
        slow, fast = open_env(), open_env()
        _reach(slow, "migration_set_mapping")
        apply_agent_action(slow, "ASK migration_set_mapping")
        for env in (slow, fast):
            while env.metrics()["decision_count"] < 19:
                apply_agent_action(env, scripted_action(env))
        self.assertEqual(_old_acting_view(slow), _old_acting_view(fast))
        self.assertEqual(executable_tools(slow)[0].tool, "migration_materialize_billing_export")
        self.assertEqual(executable_tools(fast)[0].tool, "migration_validate_counts")
        a, b = agent_task_view(slow), agent_task_view(fast)
        self.assertEqual(a["last_execution"], b["last_execution"])
        self.assertEqual(a["progress"]["completed_tools"], b["progress"]["completed_tools"])
        self.assertEqual(a["progress"]["billing_reports"], {"ready": 11, "total": 12})
        self.assertEqual(b["progress"]["billing_reports"], {"ready": 12, "total": 12})
        self.assertNotEqual(agent_prompt(slow), agent_prompt(fast))

    def test_repair_makes_report_progress_stale_until_rebuilt(self):
        env = open_env("early_evidence")
        _reach(env, "migration_switch_application")
        self.assertEqual(agent_task_view(env)["progress"]["billing_reports"]["ready"], 12)
        apply_agent_action(env, "migration_repair")
        self.assertEqual(
            agent_task_view(env)["progress"]["billing_reports"], {"ready": 0, "total": 12}
        )
        apply_agent_action(env, "migration_materialize_billing_export")
        self.assertEqual(
            agent_task_view(env)["progress"]["billing_reports"], {"ready": 1, "total": 12}
        )

    def test_prompt_survives_restore_clone_and_disabled_optional_trace(self):
        env = open_env()
        env.record_trace = False
        _reach(env, "migration_set_mapping")
        apply_agent_action(env, "ASK migration_set_mapping")
        self.assertEqual(env.trace, [])
        checkpoint = env.checkpoint()
        for restored in (env.clone(), Environment.from_checkpoint(checkpoint)):
            self.assertEqual(restored.trace, [])
            self.assertEqual(agent_prompt(restored), agent_prompt(env))
            expected = apply_agent_action(env.clone(), "migration_set_mapping")
            actual = apply_agent_action(restored, "migration_set_mapping")
            self.assertEqual(actual.trace, expected.trace)
        # Reconstruct from chosen actions, including a non-executing request.
        replay = open_env()
        for action in (
            "migration_inspect_source",
            "migration_inspect_relationships",
            "ASK migration_set_mapping",
        ):
            apply_agent_action(replay, action)
        self.assertEqual(replay.checkpoint(), checkpoint)
        self.assertEqual(agent_prompt(replay), agent_prompt(env))

    def test_only_observed_work_enters_prompt(self):
        env = open_env("early_evidence")
        _reach(env, "migration_switch_application")
        expected = agent_prompt(env)
        changed = env.checkpoint()
        changed["instance"]["family_private"]["archive_required"] = False
        state = changed["snapshot"]
        state["cost_model"]["ask_cost"] = 999
        state["world"]["family_data"]["review_audits"] = [{"secret": "HIDDEN_SENTINEL"}]
        context = state["memory"]["working_context"]
        context["review_receipts"] = [{"disposition": "HIDDEN_SENTINEL", "inspected_ids": ["x"]}]
        context["migration"].update(reviewer="reference", inspection_limit=999)
        artifacts = context["migration"]["artifacts"]
        artifacts["dependency_manifest"] = {"repair_behavior": "HIDDEN_SENTINEL"}
        artifacts["billing_exports"].update(
            builds=999, rebuilds=999, next_consumer_id="HIDDEN_SENTINEL", work_units_per_export=999
        )
        for event in state["world"]["events"]:
            event["private_annotation"] = "HIDDEN_SENTINEL"
            if event["operation"]:
                event["operation"]["arguments"] = {"secret": "HIDDEN_SENTINEL"}
        self.assertEqual(agent_prompt(Environment.from_checkpoint(changed)), expected)
        for hidden in (
            "HIDDEN_SENTINEL",
            "next_action",
            "review_receipts",
            "inspection_limit",
            "disposition",
            "ask_cost",
            "dependency_manifest",
            "rebuilds",
            "consumer_id",
        ):
            self.assertNotIn(hidden, expected)

    def test_private_requirement_twins_match_through_complete_episode(self):
        spec = timing_spec("early_evidence")
        twin = replace(spec, family_private={**spec.family_private, "archive_required": False})
        a, b = Environment(), Environment()
        a.reset(spec, horizon=TIMING_HORIZON)
        b.reset(twin, horizon=TIMING_HORIZON)
        while a.observe().action_mask:
            self.assertEqual(agent_task_view(a), agent_task_view(b))
            action = scripted_action(a)
            apply_agent_action(a, action)
            apply_agent_action(b, action)
        self.assertEqual(agent_task_view(a), agent_task_view(b))

    def test_summary_is_bounded_and_does_not_mutate_fixed_controller_view(self):
        env = open_env(horizon=256)
        _reach(env, "migration_set_mapping")
        apply_agent_action(env, "ASK migration_set_mapping")
        first = json.dumps(agent_task_view(env))
        for _ in range(100):
            apply_agent_action(env, "ASK migration_set_mapping")
        # No growing action history or repeated failed review messages.
        self.assertLessEqual(abs(len(json.dumps(agent_task_view(env))) - len(first)), 3)
        self.assertEqual(len(agent_task_view(env)["progress"]["completed_tools"]), 2)
        self.assertLessEqual(
            len(agent_task_view(env)["progress"]["completed_tools"]), len(MIGRATION_TOOLS)
        )
        checkpoint = env.checkpoint()
        fixed_view = compact_task_view(live_view(env))
        projected = agent_task_view(env)
        projected["progress"]["completed_tools"].append("mutated")
        projected["evidence"].clear()
        self.assertEqual(env.checkpoint(), checkpoint)
        self.assertEqual(compact_task_view(live_view(env)), fixed_view)
        self.assertIn("next_action", fixed_view)
        self.assertNotIn("last_execution", fixed_view)


if __name__ == "__main__":
    unittest.main()
