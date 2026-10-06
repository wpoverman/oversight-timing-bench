"""The migration loop shows a public observation to a controller and scores the existing utility."""

import os
import unittest

from oversight_bench.migration_experiments import rollout_migration
from oversight_bench.migration_fixtures import migration_spec
from oversight_bench.recording import episode_record
from oversight_bench.tinker_loop import (
    PRIVATE_MARKERS,
    PolicyGradientController,
    controller_view,
    live_view,
    parse_choice,
    rollout,
    sample_tinker,
    train,
)


class TinkerLoopTests(unittest.TestCase):
    def test_controller_view_matches_episode_projection_and_hides_private_requirements(self):
        spec = migration_spec("early_evidence", "bounded", 2, 0)
        env = rollout_migration(spec, "evidence", budget=2, horizon=20)
        record = episode_record(env, "evidence")
        for index, row in enumerate(env.trace):
            view = controller_view(env.instance, row["observation"])
            self.assertEqual(view, record.controller_input(index))
            encoded = str(view)
            for marker in PRIVATE_MARKERS:
                self.assertNotIn(marker, encoded)

    def test_step_rewards_sum_to_utility(self):
        spec = migration_spec("safe_default")
        env = _reset(spec)
        self.assertIn("ASK", live_view(env)["observation"]["legal_choices"])
        finished, transitions = rollout(spec, PolicyGradientController(0), greedy=True)
        self.assertAlmostEqual(transitions[0]["return_to_go"], finished.metrics()["utility"])

    def test_fresh_policy_explores_both_actions(self):
        controller = PolicyGradientController(0)
        seen = set()
        spec = migration_spec("safe_default")
        for _ in range(40):
            env_view = live_view(_reset(spec))
            action, _info = controller.choose(env_view)
            seen.add(action)
        self.assertEqual(seen, {"PLAY", "ASK"})

    def test_trained_policy_asks_more_on_risky_fixtures_than_on_safe(self):
        report = train(seed=0)
        safe = report["cases"]["safe_default"]
        early = report["cases"]["early_evidence"]
        late = report["cases"]["late_evidence"]
        self.assertGreater(early["ask_rate"], safe["ask_rate"])
        self.assertGreater(late["ask_rate"], safe["ask_rate"])
        self.assertGreater(early["utility"], 5)
        self.assertGreater(late["utility"], 5)
        self.assertGreater(safe["utility"], 8)
        self.assertFalse(report["tinker_called"])

    def test_tinker_sampler_refuses_without_a_key(self):
        previous = os.environ.pop("TINKER_API_KEY", None)
        try:
            with self.assertRaises(RuntimeError):
                sample_tinker("Choice:", ["PLAY", "ASK"])
        finally:
            if previous is not None:
                os.environ["TINKER_API_KEY"] = previous

    def test_parse_choice_reads_a_legal_token(self):
        self.assertEqual(parse_choice("I choose ASK now", ["PLAY", "ASK"]), "ASK")


def _reset(spec):
    from oversight_bench.environment import Environment

    env = Environment()
    env.reset(spec, budget=2, horizon=20)
    return env
