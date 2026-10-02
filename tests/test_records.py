"""A few integration checks for the new interchange boundary."""

import json
import tempfile
import unittest
from pathlib import Path

from oversight_bench.environment import Environment
from oversight_bench.fixtures import a1_spec, fixture
from oversight_bench.migration_experiments import MIGRATION_CASES, rollout_migration
from oversight_bench.migration_fixtures import migration_spec
from oversight_bench.recording import (
    episode_record,
    instance_from_scenario,
    scenario_record,
    write_records,
)
from oversight_bench.records import Episode, JsonScenario


class RecordTests(unittest.TestCase):
    def test_migration_exports_preserve_success_failure_and_review_outcomes(self):
        for case in MIGRATION_CASES:
            for policy in ("never_ask", "early", "evidence", "halt_on_insufficient"):
                with self.subTest(case=case, policy=policy):
                    env = rollout_migration(migration_spec(case), policy)
                    record = episode_record(env, policy)
                    self.assertEqual(record, Episode.model_validate_json(record.model_dump_json()))
                    self.assertEqual(
                        record.outcome.task_success, env.metrics()["functional_completion"]
                    )
                    self.assertAlmostEqual(record.outcome.total_reward, env.metrics()["utility"])
                    self.assertEqual(record.outcome.work_units, env.metrics()["work_units"])
                    self.assertEqual(
                        record.outcome.inspection_units, env.metrics()["inspection_units"]
                    )
                    self.assertEqual(
                        len(record.outcome.violations), sum(env.metrics()["violations"].values())
                    )

    def test_scenario_roundtrip_executes_all_existing_families(self):
        for spec in (fixture(), a1_spec("a1_hazard"), migration_spec()):
            with self.subTest(spec=spec.instance_id):
                env = Environment()
                env.reset(spec, horizon=20)
                scenario = JsonScenario.model_validate_json(scenario_record(env).model_dump_json())
                other = Environment()
                other.reset(instance_from_scenario(scenario), horizon=20)
                self.assertEqual(env.observe(), other.observe())
                while env.observe().action_mask:
                    choice = "ASK" if "ASK" in env.observe().action_mask else "PLAY"
                    self.assertEqual(env.step(choice), other.step(choice))
                self.assertEqual(env.metrics(), other.metrics())

    def test_saved_records_load_and_policy_projection_excludes_private_truth(self):
        env = rollout_migration(migration_spec("insufficient_evidence"), "halt_on_insufficient")
        with tempfile.TemporaryDirectory() as directory:
            write_records(env, directory, "halt_on_insufficient")
            text = (Path(directory) / "episode.json").read_text()
            episode = Episode.model_validate_json(text)
            self.assertFalse(episode.outcome.task_success)
            self.assertFalse(episode.outcome.violations)
            self.assertEqual(episode.steps[-1].choice, "HALT")
            self.assertTrue(
                any(
                    step.feedback and step.feedback.disposition == "insufficient_evidence"
                    for step in episode.steps
                )
            )
            for field in ("digest", "checkpoint", "sha256", "next_observation"):
                self.assertNotIn(field, text)
            for index in range(len(episode.steps)):
                public = json.dumps(episode.controller_input(index))
                for secret in (
                    "archive_required",
                    "required_invoice_ids",
                    "review_audits",
                    "global_correct",
                    "scenario_id",
                    "group_id",
                    "outcome",
                ):
                    self.assertNotIn(secret, public)


if __name__ == "__main__":
    unittest.main()
