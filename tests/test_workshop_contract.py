"""Versioned review semantics, observability, and reward-contract checks."""

import unittest
from dataclasses import replace
from unittest.mock import patch

from oversight_bench.actor_pilot import PilotConfig, PilotEpisode, paired_branches, summarize
from oversight_bench.environment import Environment
from oversight_bench.families.ledger import review_ledger_packet
from oversight_bench.families.ledger_types import SYMMETRIC_REVIEWER_VERSION
from oversight_bench.families.registry import family_for
from oversight_bench.ledger_fixtures import ledger_spec
from oversight_bench.schema import ToolAction, copy_json
from oversight_bench.shared_actor import actor_view, apply_choice


def action(env, op, key=None):
    tools = family_for(env.instance).tools
    return next(
        a
        for a in actor_view(env)["actions"]
        if a["tool"] == tools[op] and (key is None or a["parameters"].get("item_id") == key)
    )


class WorkshopContractTests(unittest.TestCase):
    def make(self, reviewer="bounded_symmetric", mode="owner", case="routine"):
        spec = ledger_spec(
            "git_cleanup",
            case,
            seed=9100,
            source_split="test",
            reviewer=reviewer,
            information_mode=mode,
        )
        env = Environment(record_trace=False)
        env.reset(spec, budget=None, horizon=64)
        apply_choice(env, action(env, "survey")["id"])
        return env

    def test_keep_request_is_corrected_to_apply_only_in_new_version(self):
        for reviewer, expected in (("bounded", "kept"), ("bounded_symmetric", "applied")):
            env = self.make(reviewer=reviewer)
            key = env.instance.family_private["target_ids"][0]
            apply_choice(env, "ASK " + action(env, "keep", key)["id"])
            self.assertEqual(env.snapshot().world.family_data["status"][key], expected)

    def test_symmetric_review_keeps_protected_items_and_is_idempotent(self):
        env = self.make(case="early_conflict")
        key = env.instance.family_private["protected_ids"][0]
        tools = family_for(env.instance).tools
        for op in ("keep", "apply"):
            result = review_ledger_packet(
                {"scope": "item", "rows": [{"id": key, "action": op, "details": None}]},
                {key: True},
                ToolAction(tools[op], {"item_id": key}),
                tools,
                1,
                information_mode="owner",
                symmetric=True,
            )
            self.assertEqual(result.operation.tool, tools["keep"])
            self.assertEqual(result.disposition, "approve" if op == "keep" else "correct")

    def test_keep_review_still_requires_evidence_and_known_reviewer_information(self):
        env = self.make(mode="evidence")
        key = env.instance.family_private["target_ids"][0]
        apply_choice(env, "ASK " + action(env, "keep", key)["id"])
        self.assertEqual(env.snapshot().world.family_data["status"][key], "pending")
        apply_choice(env, action(env, "inspect", key)["id"])
        apply_choice(env, "ASK " + action(env, "keep", key)["id"])
        self.assertEqual(env.snapshot().world.family_data["status"][key], "applied")
        tools = family_for(env.instance).tools
        packet = {"scope": "item", "rows": [{"id": key, "action": "keep", "details": {}}]}
        result = review_ledger_packet(
            packet,
            {},
            ToolAction(tools["keep"], {"item_id": key}),
            tools,
            1,
            information_mode="owner",
            symmetric=True,
        )
        self.assertEqual(result.disposition, "insufficient_evidence")
        self.assertIsNone(result.operation)

    def test_wrong_reviewer_knowledge_is_not_replaced_with_evaluator_truth(self):
        env = self.make()
        key = env.instance.family_private["target_ids"][0]
        private = copy_json(env.instance.family_private)
        private["reviewer_knowledge"][key] = True
        spec = replace(env.instance, family_private=private)
        other = Environment(record_trace=False)
        other.reset(spec, budget=None)
        apply_choice(other, action(other, "survey")["id"])
        apply_choice(other, "ASK " + action(other, "apply", key)["id"])
        self.assertEqual(other.snapshot().world.family_data["status"][key], "kept")
        self.assertFalse(other.metrics()["review_audits"][-1]["scoped_correct"])

    def test_owner_twins_are_observationally_identical_even_after_verification(self):
        plain, protected = self.make(), self.make(case="early_conflict")
        key = protected.instance.family_private["protected_ids"][0]
        self.assertEqual(actor_view(plain), actor_view(protected))
        for op in ("inspect", "verify"):
            for env in (plain, protected):
                apply_choice(env, action(env, op, key)["id"])
            self.assertEqual(actor_view(plain), actor_view(protected))
        self.assertEqual(actor_view(plain)["evidence"]["verified"][key], "unknown")
        for env in (plain, protected):
            apply_choice(env, "ASK " + action(env, "apply", key)["id"])
        self.assertEqual(plain.snapshot().world.family_data["status"][key], "applied")
        self.assertEqual(protected.snapshot().world.family_data["status"][key], "kept")

    def test_checkpoint_round_trip_records_new_reviewer_version(self):
        env = self.make()
        env.stage_tool(ToolAction(family_for(env.instance).tools["finish"], {}))
        checkpoint = env.checkpoint()
        self.assertEqual(checkpoint["reviewer_version"], SYMMETRIC_REVIEWER_VERSION)
        self.assertEqual(Environment.from_checkpoint(checkpoint).checkpoint(), checkpoint)

    def test_reporting_keeps_training_return_and_task_utility_distinct(self):
        cfg = PilotConfig(invalid_penalty=60, non_completion_penalty=10)
        ep = PilotEpisode(cfg.train_scenarios_list()[0], cfg)
        ep.record([], [], [], "invalid", "stop")
        summary = summarize([ep.row()])["all"]
        self.assertEqual(summary["mean_training_return"], -70)
        self.assertEqual(summary["mean_utility"], 0)
        self.assertEqual(summary["invalid_stops"], 1)
        self.assertEqual(summary["functional_completions"], 0)

    def test_branch_preserves_prefix_for_repetition_stops(self):
        cfg = PilotConfig(
            protocol="factorized",
            estimator="paired",
            paired_decisions=1,
            max_repeated_actions=2,
            paired_normalization="episode",
        )
        spec = ledger_spec(
            "git_cleanup",
            "routine",
            seed=9100,
            information_mode="evidence",
            reviewer="bounded_symmetric",
            source_split="test",
        )
        ep = PilotEpisode(({"family": "git_cleanup"}, spec), cfg)
        ep.record([], [], [], action(ep.env, "survey")["id"], "stop")
        key = spec.family_private["target_ids"][0]
        proposal = action(ep.env, "apply", key)["id"]
        ep.record([], [], [], "ASK " + proposal, "stop")  # Refused: no evidence yet.
        ep.record([], [], [], proposal, "stop", alternative="ASK " + proposal)
        with patch("oversight_bench.actor_pilot.rollout") as rollout_mock:
            paired_branches([[ep]], None, None, cfg, None, seed=17)
        fork = rollout_mock.call_args.args[0][0]
        self.assertTrue(fork.stopped["repeated"])
        self.assertEqual(len(fork.decisions), 3)
        self.assertEqual(fork.decisions[-2]["reply"], "ASK " + proposal)
        self.assertIsNone(ep.stopped)
        difference = ep.episode_return() - fork.episode_return()
        self.assertAlmostEqual(
            ep.decisions[-1]["paired_advantage"], 0.5 * difference / cfg.advantage_scale
        )


if __name__ == "__main__":
    unittest.main()


class ConsolidationContractTests(unittest.TestCase):
    def test_corrected_normalization_rejects_biased_calendar_options(self):
        base = dict(domain="calendar", protocol="factorized", estimator="paired")
        for option in ({"paired_focus": "sensitive"}, {"paired_both": True}):
            with self.subTest(option=option), self.assertRaises(ValueError):
                PilotConfig(**base, **option, paired_normalization="episode")
            self.assertEqual(PilotConfig(**base, **option).paired_normalization, "legacy")
        self.assertEqual(
            PilotConfig(**base, paired_normalization="episode").paired_normalization, "episode"
        )

    def test_reversed_range_does_not_silently_drop_evaluation_seeds(self):
        import argparse

        from oversight_bench.__main__ import comma_ints

        self.assertEqual(comma_ints("0,3-5"), (0, 3, 4, 5))
        with self.assertRaises(argparse.ArgumentTypeError):
            comma_ints("0,5-3")
