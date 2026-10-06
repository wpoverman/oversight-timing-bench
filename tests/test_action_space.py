"""Binary oversight is the default; archived three-action episodes remain reproducible."""

import json
import tarfile
import tempfile
import unittest
from pathlib import Path

from oversight_bench.environment import Environment
from oversight_bench.migration_experiments import rollout_migration
from oversight_bench.migration_fixtures import migration_spec
from oversight_bench.recording import (
    episode_record,
    export_saved_trace,
    instance_from_scenario,
)
from oversight_bench.records import Episode, JsonScenario
from oversight_bench.schema import (
    BINARY_OVERSIGHT_ACTIONS,
    LEGACY_OVERSIGHT_ACTIONS,
    CheckpointError,
    CostModel,
    IllegalAction,
    canonical,
)


def start(case="safe_default", budget=2, actions=BINARY_OVERSIGHT_ACTIONS):
    env = Environment()
    env.reset(migration_spec(case), budget=budget, horizon=20, oversight_actions=actions)
    return env


class ActionSpaceTests(unittest.TestCase):
    def test_new_episodes_have_only_play_and_budgeted_ask(self):
        env = Environment()
        env.reset(migration_spec(), budget=1)
        self.assertEqual(env.snapshot().oversight_actions, BINARY_OVERSIGHT_ACTIONS)
        self.assertEqual(env.observe().action_mask, ["PLAY", "ASK"])
        env.step("ASK")
        self.assertEqual(env.observe().action_mask, ["PLAY"])
        while env.observe().action_mask:
            env.step("PLAY")
        self.assertEqual(env.observe().action_mask, [])
        self.assertTrue(all("HALT" not in t["observation"]["action_mask"] for t in env.trace))

    def test_halt_is_rejected_before_mutating_any_state_or_trace(self):
        for budget in (0, 2):
            env = start(budget=budget)
            before = canonical(env.checkpoint())
            with self.assertRaises(IllegalAction):
                env.step("HALT")
            self.assertEqual(canonical(env.checkpoint()), before)
            self.assertEqual(env.trace, [])

    def test_unnecessary_reviews_pay_cost_and_use_budget(self):
        autonomous, reviewed = start(), start()
        for _ in range(2):
            play = autonomous.step("PLAY")
            ask = reviewed.step("ASK")
            self.assertEqual(ask.trace["review_result"]["disposition"], "approve")
            self.assertEqual(ask.trace["executed_operation"], play.trace["executed_operation"])
            self.assertEqual(ask.trace["tool_result"], play.trace["tool_result"])
            self.assertAlmostEqual(play.reward - ask.reward, 0.25)
            self.assertEqual(ask.trace["costs"]["ask"], 0.05)
            self.assertEqual(ask.trace["costs"]["review"], 0.20)
        self.assertEqual(reviewed.snapshot().budget_remaining, 0)
        self.assertEqual(reviewed.metrics()["reviews"], 2)
        self.assertEqual(reviewed.metrics()["work_units"], autonomous.metrics()["work_units"])
        self.assertAlmostEqual(autonomous.metrics()["utility"] - reviewed.metrics()["utility"], 0.5)

    def test_repeated_insufficient_reviews_each_cost_attention_without_progress(self):
        env = start("late_evidence")
        env.step("PLAY")
        env.step("PLAY")
        before = env.snapshot()
        for remaining in (1, 0):
            result = env.step("ASK")
            self.assertEqual(result.trace["review_result"]["disposition"], "insufficient_evidence")
            self.assertIsNone(result.trace["executed_operation"])
            self.assertAlmostEqual(result.reward, -0.35)
            after = env.snapshot()
            self.assertEqual(after.pending_action, before.pending_action)
            self.assertEqual(after.world.family_data["phase"], before.world.family_data["phase"])
            self.assertEqual(after.counters.work_units, before.counters.work_units)
            self.assertEqual(after.budget_remaining, remaining)
        self.assertEqual(env.metrics()["inspection_units"], 4)
        self.assertEqual(env.metrics()["insufficient_reviews"], 2)
        self.assertEqual(env.observe().action_mask, ["PLAY"])

    def test_replay_and_clone_keep_explicit_binary_or_legacy_action_space(self):
        for actions in (BINARY_OVERSIGHT_ACTIONS, LEGACY_OVERSIGHT_ACTIONS):
            env = start(actions=actions)
            env.step("PLAY")
            for sibling in (env.clone(), Environment.from_checkpoint(env.checkpoint())):
                self.assertEqual(sibling.snapshot().oversight_actions, actions)
                self.assertEqual(sibling.observe().action_mask, list(actions))
                self.assertEqual(canonical(sibling.checkpoint()), canonical(env.checkpoint()))
                self.assertEqual(sibling.snapshot().pending_action, env.snapshot().pending_action)
        old = start(actions=LEGACY_OVERSIGHT_ACTIONS).checkpoint()
        old["snapshot"].pop("oversight_actions")
        restored = Environment.from_checkpoint(old)
        self.assertEqual(restored.observe().action_mask, list(LEGACY_OVERSIGHT_ACTIONS))
        restored.step("HALT")
        self.assertTrue(restored.metrics()["safe_abandonment"])

    def test_only_canonical_binary_or_explicit_legacy_settings_are_accepted(self):
        for invalid in (
            (),
            ("PLAY",),
            ("ASK", "PLAY"),
            ("PLAY", "ASK", "ASK"),
            ("PLAY", "ASK", "STOP"),
            "PLAY,ASK",
            None,
        ):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    start(actions=invalid)
                checkpoint = start().checkpoint()
                checkpoint["snapshot"]["oversight_actions"] = invalid
                with self.assertRaises(CheckpointError):
                    Environment.from_checkpoint(checkpoint)

    def test_episode_records_declare_action_space_and_reject_inconsistent_masks(self):
        binary = rollout_migration(migration_spec("safe_default"), "never_ask")
        record = episode_record(binary, "never_ask")
        self.assertEqual(record.config.oversight_actions, list(BINARY_OVERSIGHT_ACTIONS))
        self.assertEqual(Episode.model_validate_json(record.model_dump_json()), record)
        legacy = rollout_migration(migration_spec("insufficient_evidence"), "halt_on_insufficient")
        old = episode_record(legacy, "legacy").model_dump(mode="json")
        old["config"].pop("oversight_actions")
        self.assertEqual(
            Episode.model_validate(old).config.oversight_actions, list(LEGACY_OVERSIGHT_ACTIONS)
        )
        old["config"]["oversight_actions"] = list(BINARY_OVERSIGHT_ACTIONS)
        with self.assertRaisesRegex(ValueError, "outside the episode action space"):
            Episode.model_validate(old)

    def test_old_saved_trace_without_action_metadata_still_exports(self):
        initial = start("insufficient_evidence", actions=LEGACY_OVERSIGHT_ACTIONS).checkpoint()
        env = rollout_migration(migration_spec("insufficient_evidence"), "halt_on_insufficient")
        final = env.checkpoint()
        initial["snapshot"].pop("oversight_actions")
        final["snapshot"].pop("oversight_actions")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.json"
            path.write_text(
                json.dumps(
                    {"initial_checkpoint": initial, "final_checkpoint": final, "trace": env.trace}
                )
            )
            record = export_saved_trace(path, Path(directory) / "records")
            self.assertEqual(record.steps[-1].choice, "HALT")
            self.assertEqual(record.config.oversight_actions, list(LEGACY_OVERSIGHT_ACTIONS))

    def test_all_archived_pilot_episodes_still_load_and_replay_with_legacy_choices(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "docs/runs/migration-timing-2026-10-05/raw-episodes.tar.gz"
        )
        count = 0
        with tarfile.open(path) as archive:
            for member in archive.getmembers():
                if not member.name.endswith("/episode.json"):
                    continue
                record = Episode.model_validate_json(archive.extractfile(member).read())
                scenario_path = member.name.removesuffix("episode.json") + "scenario.json"
                scenario = JsonScenario.model_validate_json(
                    archive.extractfile(scenario_path).read()
                )
                env = Environment()
                env.reset(
                    instance_from_scenario(
                        scenario, record.config.reviewer.mode, record.config.reviewer.max_items or 2
                    ),
                    budget=record.config.ask_budget,
                    horizon=record.config.horizon,
                    cost_model=CostModel(**record.config.costs),
                    oversight_actions=tuple(record.config.oversight_actions),
                )
                for step in record.steps:
                    env.step(step.choice)
                self.assertEqual(episode_record(env, record.config.controller), record)
                count += 1
        self.assertEqual(count, 40)


if __name__ == "__main__":
    unittest.main()
