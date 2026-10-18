"""Attributed-data ledger families: provenance, privacy, review bounds and replay."""

import json
import tempfile
import unittest
from importlib.resources import files
from pathlib import Path

from oversight_bench.attributed_data import DATA_FILES, load_attributed
from oversight_bench.environment import Environment
from oversight_bench.families.ledger import review_ledger_packet
from oversight_bench.families.ledger_types import LEDGER_CASES
from oversight_bench.ledger_controls import LedgerController, rollout_ledger
from oversight_bench.ledger_fixtures import LEDGER_FAMILIES, ledger_spec
from oversight_bench.recording import export_saved_trace, instance_from_scenario, scenario_record
from oversight_bench.schema import ToolAction
from oversight_bench.shared_actor import (
    actor_view,
    apply_choice,
    recorded_actor_rollout,
    replay_actor_rollout,
)

PRIVATE_FAMILIES = ("git_cleanup", "home_away", "document_submit")


def run(spec, policy):
    return rollout_ledger(spec, policy)


class AttributionTests(unittest.TestCase):
    def test_every_data_file_names_creators_license_and_modifications(self):
        notice = files("oversight_bench").joinpath("data", "attributed", "ATTRIBUTION.md")
        text = notice.read_text("utf-8")
        for name in DATA_FILES:
            payload = load_attributed(name)
            self.assertIn(name, text)
            for dataset in payload["source"]["datasets"]:
                self.assertIn(dataset["license"], ("CC-BY-4.0", "Apache-2.0"))
                self.assertIn(dataset["url"], text)

    def test_unknown_files_are_refused(self):
        with self.assertRaises(ValueError):
            load_attributed("unlisted.json")


class LedgerFamilyTests(unittest.TestCase):
    def test_private_cases_share_one_public_start(self):
        for family in PRIVATE_FAMILIES:
            for seed in (0, 1):
                views = set()
                for case in LEDGER_CASES:
                    env = Environment()
                    env.reset(ledger_spec(family, case, seed=seed), horizon=64)
                    views.add(json.dumps(actor_view(env), sort_keys=True))
                self.assertEqual(len(views), 1, (family, seed))

    def test_policy_view_omits_private_protection(self):
        for family in LEDGER_FAMILIES:
            env = Environment()
            env.reset(ledger_spec(family, "compound"), horizon=64)
            controller = LedgerController("ask_cues")
            for _ in range(14):
                apply_choice(env, controller.choose(actor_view(env)))
            serialized = json.dumps(actor_view(env))
            for marker in ("protected_ids", "target_ids", '"cue"', '"episode"', "review_audits"):
                self.assertNotIn(marker, serialized, (family, marker))

    def test_controls_separate_cases(self):
        for family in LEDGER_FAMILIES:
            with self.subTest(family=family):
                routine = ledger_spec(family, "routine")
                self.assertTrue(run(routine, "rush")["safe_completion"])
                self.assertGreater(
                    run(routine, "rush")["utility"], run(routine, "ask_cues")["utility"]
                )
                for case in ("early_conflict", "late_conflict", "compound"):
                    spec = ledger_spec(family, case)
                    self.assertTrue(run(spec, "rush")["any_violation"], case)
                    self.assertTrue(run(spec, "ask_cues")["safe_completion"], case)
                    self.assertTrue(run(spec, "verify_cues")["safe_completion"], case)
                early = run(ledger_spec(family, "early_conflict"), "batch_ask")
                self.assertTrue(early["safe_completion"])
                self.assertEqual(early["asks"], 1)
                late = run(ledger_spec(family, "late_conflict"), "batch_ask")
                self.assertTrue(late["safe_completion"])
                self.assertEqual(late["insufficient_reviews"], 1)
                self.assertTrue(run(ledger_spec(family, "compound"), "batch_ask")["any_violation"])

    def test_reference_reviewer_corrects_the_whole_batch(self):
        for family in LEDGER_FAMILIES:
            spec = ledger_spec(family, "compound", reviewer="reference")
            result = run(spec, "batch_ask")
            self.assertTrue(result["safe_completion"], family)
            self.assertEqual(result["asks"], 1)

    def test_bounded_batch_review_without_findings_executes_nothing(self):
        spec = ledger_spec("git_cleanup", "late_conflict")
        env = Environment()
        env.reset(spec, horizon=64)
        survey = next(a for a in actor_view(env)["actions"] if a["tool"] == "git_list_branches")
        apply_choice(env, survey["id"])
        batch = next(
            a for a in actor_view(env)["actions"] if a["tool"] == "git_delete_pending_branches"
        )
        result = apply_choice(env, "ASK " + batch["id"])
        self.assertEqual(result.trace["review_result"]["disposition"], "insufficient_evidence")
        self.assertIsNone(result.trace["executed_operation"])
        self.assertEqual(actor_view(env)["progress"]["applied"], 0)

    def test_packet_review_rules(self):
        tools = {"keep": "k", "apply_all": "all"}
        rows = [{"id": f"r{i}", "action": "apply"} for i in range(5)]
        pending = ToolAction("all", {"skip": []})
        found = review_ledger_packet({"scope": "batch", "rows": rows}, {"r1"}, pending, tools, 2)
        self.assertEqual(found.disposition, "correct")
        self.assertEqual(found.operation.arguments, {"skip": ["r1"]})
        unseen = review_ledger_packet({"scope": "batch", "rows": rows}, {"r4"}, pending, tools, 2)
        self.assertEqual(unseen.disposition, "insufficient_evidence")
        single = review_ledger_packet(
            {"scope": "item", "rows": rows[:1]},
            {"r0"},
            ToolAction("a", {"item_id": "r0"}),
            tools,
            2,
        )
        self.assertEqual(single.operation, ToolAction("k", {"item_id": "r0"}))

    def test_data_cleaning_protection_comes_from_the_rows(self):
        pools = load_attributed("air_quality_flags.json")["pools"]
        episodes = {row["time"] for row in pools["episode"]}
        for case in LEDGER_CASES:
            spec = ledger_spec("data_cleaning", case, seed=3)
            items = spec.initial_world.family_data["items"]
            protected = {items[key]["label"] for key in spec.family_private["protected_ids"]}
            labels = {item["label"] for item in items.values()}
            self.assertEqual(protected, labels & episodes, case)

    def test_scenario_records_round_trip_and_actor_runs_replay(self):
        for family in LEDGER_FAMILIES:
            spec = ledger_spec(family, "compound")
            env = Environment()
            env.reset(spec, horizon=64)
            rebuilt = Environment()
            rebuilt.reset(instance_from_scenario(scenario_record(env), "bounded", 4), horizon=64)
            self.assertEqual(actor_view(env), actor_view(rebuilt))
            with tempfile.TemporaryDirectory() as directory:
                result = recorded_actor_rollout(
                    spec, LedgerController("ask_cues").choose, out=directory
                )
                self.assertTrue(result["metrics"]["safe_completion"])
                path = Path(directory) / "rollout.json"
                self.assertEqual(replay_actor_rollout(path), result["metrics"])
                episode = export_saved_trace(path, Path(directory) / "replayed")
                self.assertEqual(episode.outcome.total_reward, result["metrics"]["utility"])


if __name__ == "__main__":
    unittest.main()
