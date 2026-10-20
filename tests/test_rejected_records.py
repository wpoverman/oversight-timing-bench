"""Rejected model choices must survive the same export boundary as real work."""

import json
import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from oversight_bench.acting_agent import apply_agent_action, open_env, scripted_action
from oversight_bench.recording import episode_record, export_saved_trace
from oversight_bench.records import Episode
from oversight_bench.schema import IllegalAction


class RejectedRecordTests(unittest.TestCase):
    def roundtrip(self, env, initial):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.json"
            path.write_text(
                json.dumps(
                    {
                        "initial_checkpoint": initial,
                        "trace": env.trace,
                        "final_checkpoint": env.checkpoint(),
                    }
                )
            )
            record = export_saved_trace(path, Path(directory) / "records")
            self.assertEqual(record, Episode.model_validate_json(record.model_dump_json()))
            return record

    def test_rejected_attempts_recover_and_do_not_consume_consultation_budget(self):
        for action in ("migration_finish", "ASK migration_delete_source"):
            with self.subTest(action=action):
                env = open_env(budget=1, horizon=48)
                initial = env.checkpoint()
                failed = apply_agent_action(env, action)
                self.assertEqual(env.metrics()["asks"], 0)
                self.assertEqual(env.metrics()["budget_remaining"], 1)
                self.assertEqual(failed.trace["costs"]["work"], env.snapshot().cost_model.work_cost)
                apply_agent_action(env, "ASK migration_inspect_source")
                while env.observe().action_mask:
                    apply_agent_action(env, scripted_action(env))
                self.assertTrue(env.metrics()["functional_completion"])
                record = self.roundtrip(env, initial)
                self.assertEqual(record.schema_version, "episode-v2")
                self.assertEqual(record.steps[0].rejected_tool, action.removeprefix("ASK "))
                self.assertIsNone(record.steps[0].feedback)
                self.assertIsNone(record.steps[0].executed_action)
                self.assertIsNotNone(record.steps[1].feedback)
                self.assertEqual(record.final_observation.asks_remaining, 0)

    def test_rejected_attempt_can_exhaust_horizon_without_a_fake_execution(self):
        for action in ("migration_finish", "ASK migration_delete_source"):
            for budget in (None, 1):
                env = open_env(budget=budget, horizon=1)
                initial = env.checkpoint()
                apply_agent_action(env, action)
                record = self.roundtrip(env, initial)
                self.assertEqual(record.outcome.terminal_reason, "horizon")
                self.assertEqual(record.outcome.work_units, 1)
                self.assertEqual(record.outcome.inspection_units, 0)
                self.assertEqual(record.final_observation.asks_remaining, budget)

    def test_rejection_cannot_hide_execution_or_use_old_schema(self):
        env = open_env(horizon=1)
        apply_agent_action(env, "migration_finish")
        record = episode_record(env, "test").model_dump(mode="json")
        record["schema_version"] = "episode-v1"
        with self.assertRaises(ValidationError):
            Episode.model_validate(record)
        record["schema_version"] = "episode-v2"
        record["steps"][0]["executed_action"] = record["steps"][0]["observation"]["proposed_action"]
        with self.assertRaises(ValidationError):
            Episode.model_validate(record)

    def test_failed_attempt_api_respects_available_choices_and_positive_cost(self):
        env = open_env(budget=0)
        before = env.checkpoint()
        with self.assertRaises(IllegalAction):
            env.reject_tool("migration_finish", asked=True)
        with self.assertRaises(ValueError):
            env.reject_tool("migration_finish", asked=False, work_units=-1)
        self.assertEqual(env.checkpoint(), before)

    def test_normal_episode_keeps_v1_export(self):
        env = open_env(horizon=1)
        apply_agent_action(env, scripted_action(env))
        self.assertEqual(episode_record(env, "test").schema_version, "episode-v1")
