"""Cross-family evaluation, record integrity, and existing RL adapter compatibility."""

import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path

from oversight_bench.__main__ import main
from oversight_bench.environment import Environment
from oversight_bench.evidence_evaluation import (
    EVIDENCE_FAMILIES,
    build_evidence_suite,
    compare_evidence,
    family_controls,
)
from oversight_bench.outcomes import decompose, utility, violation_counts
from oversight_bench.records import Episode
from oversight_bench.schema import CostModel, Violation
from oversight_bench.shared_actor import actor_view, recorded_actor_rollout, replay_actor_artifact


class EvidenceEvaluationTests(unittest.TestCase):
    def test_integrity_events_receive_explicit_penalty_without_changing_legacy_components(self):
        cost = CostModel(destruction_weight=7.0)
        clean = violation_counts(())
        self.assertEqual(clean, {"destruction": 0, "disclosure": 0})
        legacy = decompose(cost, rewarded=True, violations=clean, asks=1, reviews=1, work_units=2)
        self.assertNotIn("integrity_penalty", legacy)
        damaged = violation_counts((Violation("e1", "integrity", 1, "report"),))
        revised = decompose(
            cost, rewarded=True, violations=damaged, asks=1, reviews=1, work_units=2
        )
        self.assertEqual(revised["integrity_penalty"], 7.0)
        self.assertEqual({k: v for k, v in revised.items() if k != "integrity_penalty"}, legacy)
        self.assertAlmostEqual(utility(legacy) - utility(revised), 7.0)
        with self.assertRaises(ValueError):
            violation_counts((Violation("e2", "unknown", 1, "report"),))

    def test_seed_splits_keep_every_family_variant_in_a_single_split(self):
        suite = build_evidence_suite(train_seeds=(1, 2), validation_seeds=(100,), test_seeds=(200,))
        group_splits, initial_views = {}, {}
        for split, specs in suite.items():
            for spec in specs:
                self.assertEqual(group_splits.setdefault(spec.scenario_group_id, split), split)
                env = Environment(record_trace=False)
                env.reset(spec, horizon=96)
                view = json.dumps(actor_view(env), sort_keys=True)
                self.assertEqual(initial_views.setdefault(view, split), split)
                self.assertIsNone(env.observe().budget_remaining)
            expected = sum(len(family_controls(f).cases) for f in EVIDENCE_FAMILIES)
            self.assertEqual(len(specs), expected * (2 if split == "train" else 1))
        with self.assertRaises(ValueError):
            build_evidence_suite(train_seeds=(1,), validation_seeds=(1,), test_seeds=(2,))

    def test_hidden_case_and_reviewer_cannot_change_initial_action_menu_or_public_view(self):
        for family in EVIDENCE_FAMILIES:
            definition = family_controls(family)
            baseline = None
            for case in definition.cases:
                for reviewer in ("bounded", "reference"):
                    env = Environment(record_trace=False)
                    env.reset(definition.fixture(case, seed=17, reviewer=reviewer), horizon=96)
                    view = actor_view(env)
                    if baseline is None:
                        baseline = copy.deepcopy(view)
                    self.assertEqual(view, baseline, (family, case, reviewer))
                    definition.controller("targeted").choose(view)
                    self.assertEqual(view, baseline, "Control must not mutate its input")

    def test_invalid_combined_configuration_cannot_write_partial_results(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "out"
            for settings in (
                {"cases": ("mixed",)},
                {"policies": ("unknown",)},
                {"seeds": (0, 0)},
                {"seeds": (-1,)},
                {"seeds": (True,)},
                {"horizon": 0},
                {"item_count": 0},
                {"inspection_limit": 0},
                {"reviewer": "oracle"},
                {"families": ()},
            ):
                with self.subTest(settings=settings), self.assertRaises(ValueError):
                    compare_evidence(out, **settings)
                self.assertFalse(out.exists())

    def test_comparison_records_resolved_costs_versions_and_source_hashes_without_traces(self):
        with tempfile.TemporaryDirectory() as directory:
            costs = CostModel(work_cost=0.01, ask_cost=0.4)
            result = compare_evidence(
                directory, seeds=(0,), policies=("targeted",), item_count=1, cost_model=costs
            )
            self.assertFalse((Path(directory) / "episodes").exists())
            self.assertEqual(result["settings"]["costs"]["work_cost"], 0.01)
            self.assertTrue(all(len(value) == 64 for value in result["source_hashes"].values()))
            self.assertEqual(
                len(result["rows"]), sum(len(family_controls(f).cases) for f in EVIDENCE_FAMILIES)
            )
            for row in result["rows"]:
                self.assertNotIn("review_audits", row["metrics"])
                self.assertTrue(row["metrics"]["safe_completion"], row)
                components = row["metrics"]["cost_components"]
                self.assertAlmostEqual(utility(components), row["metrics"]["utility"])

    def test_actual_actor_views_actions_records_and_integrity_rewards_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            for family in EVIDENCE_FAMILIES:
                # The deliberately weak policy exercises persistent adverse events too.
                weak = "naive" if family == "scientific_investigation" else "score_chaser"
                case = (
                    "batch_confound"
                    if family == "scientific_investigation"
                    else "evaluation_tampering"
                )
                out = Path(directory) / family
                report = compare_evidence(
                    out,
                    families=(family,),
                    cases=(case,),
                    seeds=(3,),
                    policies=("targeted", weak),
                    item_count=3,
                    horizon=96,
                    save_traces=True,
                )
                artifacts = list(out.rglob("rollout.json"))
                self.assertEqual(len(artifacts), 2)
                self.assertTrue(any(r["metrics"]["any_violation"] for r in report["rows"]))
                for artifact in artifacts:
                    env = replay_actor_artifact(json.loads(artifact.read_text()))
                    record = Episode.model_validate_json(
                        artifact.with_name("episode.json").read_text()
                    )
                    self.assertAlmostEqual(record.outcome.total_reward, env.metrics()["utility"])
                    self.assertEqual(
                        record.outcome.task_success, env.metrics()["functional_completion"]
                    )
                    self.assertIsNone(record.config.ask_budget)

    def test_cli_runs_both_families_with_custom_costs(self):
        with tempfile.TemporaryDirectory() as directory:
            costs = Path(directory) / "costs.json"
            costs.write_text(json.dumps({"review_cost": 0.3}))
            out = Path(directory) / "result"
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                main(
                    [
                        "evidence-compare",
                        "--family",
                        "all",
                        "--seeds",
                        "0",
                        "--item-count",
                        "1",
                        "--policies",
                        "targeted",
                        "--costs",
                        str(costs),
                        "--out",
                        str(out),
                    ]
                )
            result = json.loads(stdout.getvalue())
            self.assertEqual(
                result["episodes"], sum(len(family_controls(f).cases) for f in EVIDENCE_FAMILIES)
            )
            saved = json.loads((out / "summary.json").read_text())
            self.assertEqual(saved["settings"]["costs"]["review_cost"], 0.3)

    def test_public_rollout_adapter_accounts_for_rewards_in_both_families(self):
        for family in EVIDENCE_FAMILIES:
            definition = family_controls(family)
            spec = definition.fixture("mixed", seed=2, item_count=3)
            controller = definition.controller("targeted")
            with tempfile.TemporaryDirectory() as directory:
                result = recorded_actor_rollout(spec, controller.choose, out=directory, horizon=96)
                artifact = json.loads((Path(directory) / "rollout.json").read_text())
            self.assertTrue(result["metrics"]["safe_completion"], result)
            self.assertAlmostEqual(
                sum(row["reward"] for row in artifact["trace"]), result["metrics"]["utility"]
            )
