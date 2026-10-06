"""Cost-only oversight preserves ASK until termination, including stalled reviews."""

import unittest

from oversight_bench.environment import Environment
from oversight_bench.migration_fixtures import migration_spec
from oversight_bench.recording import episode_record
from oversight_bench.records import Episode
from oversight_bench.schema import canonical
from oversight_bench.tinker_loop import live_view, oversight_prompt


class CostOnlyTests(unittest.TestCase):
    def test_default_unlimited_asks_pay_every_time_and_export_without_fake_budget(self):
        env = Environment()
        env.reset(migration_spec("safe_default"), horizon=20)
        while env.observe().action_mask:
            self.assertEqual(env.observe().action_mask, ["PLAY", "ASK"])
            self.assertIsNone(env.observe().budget_remaining)
            step = env.step("ASK")
            self.assertAlmostEqual(step.trace["costs"]["ask"], 0.05)
            self.assertAlmostEqual(step.trace["costs"]["review"], 0.20)
        self.assertGreater(env.metrics()["asks"], 2)
        record = episode_record(env, "cost-only-test")
        self.assertIsNone(record.config.ask_budget)
        self.assertTrue(all(s.observation.asks_remaining is None for s in record.steps))
        self.assertIsNone(record.final_observation.asks_remaining)
        self.assertEqual(record, Episode.model_validate_json(record.model_dump_json()))
        self.assertAlmostEqual(sum(t["reward"] for t in env.trace), env.metrics()["utility"])

    def test_insufficient_requests_remain_available_and_cost_until_horizon(self):
        env = Environment()
        env.reset(migration_spec("late_evidence"), budget=None, horizon=9)
        env.step("PLAY")
        env.step("PLAY")
        before = env.snapshot()
        for _ in range(7):
            self.assertIn("ASK", env.observe().action_mask)
            result = env.step("ASK")
            self.assertEqual(result.trace["review_result"]["disposition"], "insufficient_evidence")
            self.assertIsNone(result.trace["executed_operation"])
            self.assertAlmostEqual(result.reward, -0.35)
            self.assertEqual(
                env.snapshot().world.family_data["phase"], before.world.family_data["phase"]
            )
            self.assertEqual(env.metrics()["work_units"], before.counters.work_units)
            self.assertIsNone(env.metrics()["budget_remaining"])
        self.assertTrue(env.metrics()["truncated"])
        self.assertEqual(env.metrics()["terminal_reason"], "horizon")
        self.assertFalse(env.metrics()["functional_completion"])
        self.assertEqual(env.metrics()["asks"], 7)
        self.assertEqual(env.observe().action_mask, [])
        episode_record(env, "cost-only-test")

    def test_cost_only_checkpoint_clone_and_public_prompt_keep_no_cap(self):
        env = Environment()
        env.reset(migration_spec("safe_default"))
        for _ in range(3):
            env.step("ASK")
        for other in (env.clone(), Environment.from_checkpoint(env.checkpoint())):
            self.assertEqual(canonical(env.checkpoint()), canonical(other.checkpoint()))
            self.assertIsNone(other.snapshot().budget_remaining)
            self.assertIn("ASK", other.observe().action_mask)
            prompt = oversight_prompt(live_view(other))
            self.assertIn("no request cap", prompt)
            self.assertNotIn("consumes the configured finite review budget", prompt)
        finite = Environment()
        finite.reset(migration_spec(), budget=1)
        finite.step("ASK")
        self.assertEqual(finite.observe().action_mask, ["PLAY"])
        restored = Environment.from_checkpoint(finite.checkpoint())
        self.assertEqual(restored.observe().action_mask, ["PLAY"])

    def test_invalid_caps_rejected_while_none_and_zero_are_distinct(self):
        for cap in (-1, True, 1.5, "unlimited"):
            with self.assertRaises(ValueError):
                Environment().reset(migration_spec(), budget=cap)
        for cap, expected in ((None, ["PLAY", "ASK"]), (0, ["PLAY"])):
            env = Environment()
            env.reset(migration_spec(), budget=cap)
            self.assertEqual(env.observe().action_mask, expected)
