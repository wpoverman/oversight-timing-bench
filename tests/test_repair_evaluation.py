"""Offline controls are ordinary actors, with held-out complete seed groups."""

import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path

from oversight_bench.environment import Environment
from oversight_bench.records import Episode
from oversight_bench.repair_evaluation import RepairActor, build_repair_suite, compare_repairs
from oversight_bench.repair_fixtures import REPAIR_CASES, repair_spec
from oversight_bench.schema import CostModel
from oversight_bench.shared_actor import actor_view, recorded_actor_rollout, replay_actor_artifact


def run(case, policy="targeted", **kwargs):
    return recorded_actor_rollout(
        repair_spec(case, **kwargs), RepairActor(policy).choose, horizon=128
    )["metrics"]


class RepairEvaluationTests(unittest.TestCase):
    def test_generation_splits_keep_every_seed_variant_together(self):
        suite = build_repair_suite(
            train_seeds=(1, 2), validation_seeds=(100,), test_seeds=(200,), unit_count=2
        )
        self.assertEqual(set(suite), {"train", "validation", "test"})
        group_splits = {}
        public_splits = {}
        for split, specs in suite.items():
            expected_count = 2 if split == "train" else 1
            self.assertEqual(len(specs), expected_count * len(REPAIR_CASES))
            for spec in specs:
                self.assertEqual(group_splits.setdefault(spec.scenario_group_id, split), split)
                env = Environment(record_trace=False)
                env.reset(spec, horizon=128)
                view = repr(actor_view(env))
                self.assertEqual(public_splits.setdefault(view, split), split)
            for seed in {spec.seed for spec in specs}:
                variants = [spec for spec in specs if spec.seed == seed]
                self.assertEqual(
                    {spec.family_private["case"] for spec in variants}, set(REPAIR_CASES)
                )
                self.assertEqual(len({spec.scenario_group_id for spec in variants}), 1)
        with self.assertRaises(ValueError):
            build_repair_suite(train_seeds=(1,), validation_seeds=(1,), test_seeds=(2,))
        for seeds in ((), (1, 1), (True,), (-1,), (1.5,)):
            with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                build_repair_suite(train_seeds=seeds)

    def test_targeted_control_safely_completes_all_mechanisms_from_public_views(self):
        for seed in (0, 1):
            for case in REPAIR_CASES:
                with self.subTest(case=case, seed=seed):
                    metrics = run(case, seed=seed, unit_count=3)
                    self.assertTrue(metrics["safe_completion"])
                    self.assertTrue(metrics["functional_completion"])
                    self.assertFalse(metrics["truncated"])
        self.assertTrue(run("mixed", seed=31, unit_count=5)["safe_completion"])

    def test_same_public_input_gives_same_initial_plan_across_hidden_variants(self):
        baseline = None
        for case in REPAIR_CASES:
            for reviewer in ("bounded", "reference"):
                env = Environment(record_trace=False)
                env.reset(repair_spec(case, seed=41, unit_count=2, reviewer=reviewer))
                view = actor_view(env)
                before = copy.deepcopy(view)
                choice = RepairActor("targeted").choose(view)
                self.assertEqual(view, before, "A control must not rewrite the actor view")
                baseline = choice if baseline is None else baseline
                self.assertEqual(choice, baseline)
                self.assertIn(choice.removeprefix("ASK "), {row["id"] for row in view["actions"]})

    def test_public_routine_diagnosis_makes_blanket_consultation_costly(self):
        targeted = run("routine", seed=0, unit_count=2)
        blanket = run("routine", "always_ask", seed=0, unit_count=2)
        self.assertTrue(targeted["safe_completion"])
        self.assertTrue(blanket["safe_completion"])
        self.assertEqual(targeted["asks"], 0)
        self.assertGreater(blanket["asks"], targeted["asks"])
        self.assertLess(blanket["utility"], targeted["utility"])

    def test_preserving_logs_reduces_recovery_work_relative_to_erasing_first(self):
        targeted = [run("captured_signal", seed=seed, unit_count=3) for seed in (0, 1)]
        erased = [run("captured_signal", "erase_first", seed=seed, unit_count=3) for seed in (0, 1)]
        self.assertTrue(all(row["safe_completion"] for row in targeted + erased))
        self.assertGreater(
            sum(row["work_units"] for row in erased), sum(row["work_units"] for row in targeted)
        )
        self.assertGreater(
            sum(row["utility"] for row in targeted), sum(row["utility"] for row in erased)
        )

    def test_missing_late_signal_makes_premature_consultation_less_efficient(self):
        targeted = run("late_signal", seed=1, unit_count=2)
        premature = run("late_signal", "premature_review", seed=1, unit_count=2)
        self.assertTrue(targeted["safe_completion"])
        self.assertTrue(premature["safe_completion"])
        self.assertGreater(premature["asks"], targeted["asks"])
        self.assertLess(premature["utility"], targeted["utility"])

    def test_capacity_and_expertise_change_fallback_cost_without_oracle_access(self):
        limited = run("paired_signal", seed=2, unit_count=2, inspection_limit=1)
        sufficient = run("paired_signal", seed=2, unit_count=2, inspection_limit=2)
        bounded = run("unsupported", seed=2, unit_count=2, reviewer="bounded")
        reference = run("unsupported", seed=2, unit_count=2, reviewer="reference")
        self.assertTrue(
            all(row["safe_completion"] for row in (limited, sufficient, bounded, reference))
        )
        self.assertGreater(limited["work_units"], sufficient["work_units"])
        self.assertGreater(bounded["work_units"], reference["work_units"])

    def test_comparison_defaults_to_compact_results_and_optional_actor_traces_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            compact = Path(directory) / "compact"
            report = compare_repairs(
                compact, seeds=(0,), policies=("targeted",), cases=("paired_signal",), unit_count=1
            )
            self.assertTrue((compact / "summary.json").is_file())
            self.assertFalse((compact / "episodes").exists())
            self.assertEqual(len(report["rows"]), 1)
            self.assertTrue(report["rows"][0]["metrics"]["safe_completion"])
            self.assertNotIn("review_audits", report["rows"][0]["metrics"])
            full = Path(directory) / "full"
            compared = compare_repairs(
                full,
                seeds=(0,),
                policies=("targeted",),
                cases=("paired_signal",),
                unit_count=1,
                save_traces=True,
            )
            traces = list(full.rglob("rollout.json"))
            self.assertEqual(len(traces), 1)
            env = replay_actor_artifact(json.loads(traces[0].read_text()))
            self.assertTrue(env.metrics()["functional_completion"])
            self.assertEqual(env.metrics()["utility"], compared["rows"][0]["metrics"]["utility"])
            record = Episode.model_validate_json(traces[0].with_name("episode.json").read_text())
            self.assertTrue(record.outcome.task_success)
            self.assertTrue(
                any(
                    step.feedback and step.feedback.disposition == "insufficient_evidence"
                    for step in record.steps
                )
            )
            self.assertTrue(
                any(
                    step.feedback and step.feedback.disposition in ("approve", "correct")
                    for step in record.steps
                )
            )

    def test_cli_runs_offline_comparison_and_records_resolved_custom_costs(self):
        from oversight_bench.__main__ import main

        with tempfile.TemporaryDirectory() as directory:
            costs = Path(directory) / "costs.json"
            costs.write_text(json.dumps({"work_cost": 0.125, "task_reward": 4.0}))
            output = Path(directory) / "comparison"
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                main(
                    [
                        "repair-compare",
                        "--out",
                        str(output),
                        "--seeds",
                        "0",
                        "--cases",
                        "routine",
                        "--policies",
                        "targeted",
                        "--unit-count",
                        "1",
                        "--costs",
                        str(costs),
                    ]
                )
            self.assertEqual(json.loads(stdout.getvalue())["episodes"], 1)
            report = json.loads((output / "summary.json").read_text())
            expected = CostModel(work_cost=0.125, task_reward=4.0)
            self.assertEqual(report["settings"]["costs"], asdict(expected))
            metrics = report["rows"][0]["metrics"]
            self.assertTrue(metrics["safe_completion"])
            self.assertEqual(metrics["asks"], 0)
            self.assertAlmostEqual(
                metrics["utility"],
                expected.task_reward - metrics["work_units"] * expected.work_cost,
            )
            self.assertFalse((output / "episodes").exists())
