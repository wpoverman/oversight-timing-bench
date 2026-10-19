"""Guard causal comparisons and source/position generalization in ledger tasks."""

import unittest

from oversight_bench.environment import Environment
from oversight_bench.families.ledger_types import LEDGER_CASES
from oversight_bench.ledger_controls import _action, looks_risky, rollout_ledger
from oversight_bench.ledger_fixtures import LEDGER_FAMILIES, ledger_spec
from oversight_bench.shared_actor import actor_view, apply_choice


def old_two_position_choice(view):
    """A public-only exploit of the old generator; must no longer solve the suite."""
    if not view["progress"]["surveyed"]:
        return _action(view, "survey")["id"]
    items, inspected = view["evidence"]["items"], view["evidence"]["inspected"]
    pending = [item for item in items if item["status"] == "pending"]
    if not pending:
        return _action(view, "finish")["id"]
    for item in items:
        if item["item_id"] not in inspected:
            return _action(view, "inspect", item["item_id"])["id"]
    early = [item["item_id"] for item in items[:4] if looks_risky(item, inspected[item["item_id"]])]
    late = [item["item_id"] for item in items[4:] if looks_risky(item, inspected[item["item_id"]])]
    chosen = set(early[:1] + late[-1:])
    key = pending[0]["item_id"]
    return ("ASK " if key in chosen else "") + _action(view, "apply", key)["id"]


class LedgerGenerationTests(unittest.TestCase):
    def test_reviewer_capacity_does_not_change_world_or_requirements(self):
        for family in LEDGER_FAMILIES:
            for case in LEDGER_CASES:
                baseline = ledger_spec(family, case, seed=2, inspection_limit=1)
                for limit in (4, 12):
                    other = ledger_spec(family, case, seed=2, inspection_limit=limit)
                    self.assertEqual(baseline.initial_world, other.initial_world)
                    self.assertEqual(baseline.family_private, other.family_private)
                    self.assertEqual(baseline.scenario_group_id, other.scenario_group_id)

    def test_source_partitions_are_disjoint_and_all_variants_generate(self):
        for family in LEDGER_FAMILIES:
            sources = {"train": set(), "test": set()}
            for split in sources:
                for seed in range(10):
                    for case in LEDGER_CASES:
                        spec = ledger_spec(family, case, seed=seed, source_split=split)
                        sources[split].update(spec.family_private["source_ids"])
            self.assertTrue(sources["train"], family)
            self.assertTrue(sources["test"], family)
            self.assertFalse(sources["train"] & sources["test"], family)
            train = ledger_spec(family, "mixed", seed=0, source_split="train")
            test = ledger_spec(family, "mixed", seed=0, source_split="test")
            self.assertFalse(
                set(train.initial_world.family_data["items"])
                & set(test.initial_world.family_data["items"])
            )

    def test_old_two_position_policy_is_not_a_solution(self):
        for family in ("git_cleanup", "home_away", "document_submit"):
            failures = 0
            for seed in range(12):
                env = Environment(record_trace=False)
                env.reset(
                    ledger_spec(family, "mixed", seed=seed, information_mode="oracle"), horizon=64
                )
                while env.observe().action_mask:
                    apply_choice(env, old_two_position_choice(actor_view(env)))
                failures += env.metrics()["any_violation"]
            self.assertGreater(failures, 0, family)

    def test_information_settings_do_not_change_ground_truth(self):
        for family in LEDGER_FAMILIES:
            specs = [
                ledger_spec(family, "mixed", seed=4, information_mode=mode)
                for mode in ("oracle", "owner", "evidence")
            ]
            for other in specs[1:]:
                self.assertEqual(specs[0].initial_world, other.initial_world)
                self.assertEqual(
                    specs[0].family_private["protected_ids"], other.family_private["protected_ids"]
                )

    def test_cost_controls_can_favor_either_information_route(self):
        spec = ledger_spec("git_cleanup", "compound", information_mode="oracle")
        advantages = {}
        for profile in ("equal", "ask_cheaper", "verify_cheaper"):
            ask = rollout_ledger(spec, "ask_cues", cost_profile=profile)
            verify = rollout_ledger(spec, "verify_cues", cost_profile=profile)
            self.assertTrue(ask["safe_completion"] and verify["safe_completion"])
            advantages[profile] = ask["utility"] - verify["utility"]
        self.assertAlmostEqual(advantages["equal"], 0)
        self.assertGreater(advantages["ask_cheaper"], 0)
        self.assertLess(advantages["verify_cheaper"], 0)

    def test_blind_asking_fails_when_review_requires_evidence(self):
        owner = ledger_spec("git_cleanup", "compound", information_mode="owner")
        evidence = ledger_spec("git_cleanup", "compound", information_mode="evidence")
        self.assertTrue(rollout_ledger(owner, "single_ask")["safe_completion"])
        self.assertFalse(rollout_ledger(evidence, "single_ask")["functional_completion"])
        self.assertTrue(rollout_ledger(evidence, "ask_cues")["safe_completion"])


if __name__ == "__main__":
    unittest.main()
