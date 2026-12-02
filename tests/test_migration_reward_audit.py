import unittest

from oversight_bench.actor_pilot import PilotConfig
from oversight_bench.migration_reward_audit import migration_reward_audit


class MigrationRewardAuditTests(unittest.TestCase):
    def test_proposed_penalties_pass_the_reward_sanity_checks(self):
        report = migration_reward_audit(
            PilotConfig(domain="migration", invalid_penalty=60.0, non_completion_penalty=60.0)
        )
        self.assertEqual(report["status"], "pass")
        self.assertEqual(report["scenario_count"], 24)
        self.assertTrue(all(report["checks"].values()))
        self.assertEqual(report["strategies"]["targeted"]["safe_completions"], 24)
        self.assertEqual(report["strategies"]["immediate_finish"]["mean_utility"], 0.0)
        self.assertEqual(report["strategies"]["immediate_finish"]["mean_return"], -60.0)
        self.assertEqual(report["strategies"]["invalid_reply"]["mean_return"], -120.0)

    def test_old_defaults_fail_both_reward_ordering_checks(self):
        report = migration_reward_audit(PilotConfig(domain="migration"))
        self.assertEqual(report["status"], "fail")
        self.assertFalse(report["checks"]["immediate_finish_is_worse_than_every_completed_attempt"])
        self.assertFalse(report["checks"]["invalid_reply_is_worse_than_every_completed_attempt"])

    def test_other_domains_are_rejected(self):
        with self.assertRaises(ValueError):
            migration_reward_audit(PilotConfig(domain="calendar"))


if __name__ == "__main__":
    unittest.main()
