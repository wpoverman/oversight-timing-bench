"""Restore integrity, matched evaluation, and unbiased stage coverage."""

import json
import random
import tempfile
import unittest
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from oversight_bench.gate_evaluation import restored_cases, run, verify_policy
from oversight_bench.gate_learning import LinearBackend, probability, selected_checkpoints, suite
from oversight_bench.gate_pilot import run_comparison


class GateFollowupTests(unittest.TestCase):
    def test_coverage_comparison_evaluates_every_seed(self):
        with tempfile.TemporaryDirectory() as d, patch("builtins.print"):
            result = run_comparison(
                Path(d) / "run",
                lambda arm: LinearBackend(),
                updates=1,
                batch_size=2,
                checkpoints=3,
                arms=("ordinary", "paired_shared"),
                checkpoint_selection="stage",
                sampled_eval_seeds=(50101, 50102),
            )
            for evaluation in [
                result["initial_evaluation"],
                *[a["evaluations"]["1"] for a in result["arms"].values()],
            ]:
                self.assertEqual(evaluation["sampled"]["summary"]["all"]["episodes"], 16)
                self.assertEqual(set(evaluation["sampled"]["by_seed"]), {"50101", "50102"})
                self.assertEqual(evaluation["greedy"]["summary"]["all"]["episodes"], 8)

    def manifest(self):
        return {
            "development_eval": [
                {**m, "digest": s.specification_digest}
                for m, s in suite((9401,), source_split="test")
            ],
            "epsilon": 0.05,
            "calibration": {"center": 0, "temperature": 1},
            "horizon": 96,
            "updates": 5,
        }

    def test_instances_must_match_source_digests(self):
        m = self.manifest()
        self.assertEqual(len(restored_cases(m)), 8)
        m["development_eval"][0]["digest"] = "changed"
        with self.assertRaisesRegex(ValueError, "changed"):
            restored_cases(m)

    def test_restore_check_rejects_wrong_policy(self):
        class Fixed:
            def score(self, views):
                return [{"logit": 2} for _ in views]

        row = {"view": {}, "ask_probability": probability(2, 0.05)}
        evaluation = {"sampled": {"episodes": [{"decisions": [row] * 3}]}}
        self.assertEqual(verify_policy(Fixed(), evaluation, 0.05)["maximum_probability_error"], 0)
        row["ask_probability"] = 0.5
        with self.assertRaisesRegex(ValueError, "anchor"):
            verify_policy(Fixed(), evaluation, 0.05)

    def test_frozen_evaluation_uses_identical_seed_streams_without_updates(self):
        class Frozen(LinearBackend):
            def update(self, rows):
                raise AssertionError("Evaluation must not train")

        with tempfile.TemporaryDirectory() as d, patch("builtins.print"):
            source = Path(d) / "source"
            source.mkdir()
            (source / "manifest.json").write_text(json.dumps(self.manifest()))
            (source / "summary.json").write_text(
                json.dumps(
                    {
                        "status": "success",
                        "initial_evaluation": {},
                        "arms": {
                            a: {"checkpoint": {"training_state": a}, "evaluations": {"5": {}}}
                            for a in ("ordinary", "paired_shared")
                        },
                    }
                )
            )
            calls = []

            def factory(arm, path):
                calls.append((arm, path))
                return Frozen()

            result = run(source, Path(d) / "out", factory, seeds=(11, 12), verify=False)
            self.assertEqual(result["status"], "success")
            self.assertEqual(
                calls,
                [("before", None), ("ordinary", "ordinary"), ("paired_shared", "paired_shared")],
            )
            self.assertEqual(result["policies"]["before"]["summary"]["all"]["episodes"], 16)
            for c in result["comparisons"].values():
                self.assertEqual(c["mean_utility_difference"], 0)

    def episode(self):
        tools = (
            ["migration_inspect_source"] * 2
            + ["migration_switch_application"] * 2
            + ["migration_delete_source"]
        )
        values = [1, 7, -2, 6, 13]
        return SimpleNamespace(
            metadata={"family": "migration"},
            records=[
                {"value": v, "view": {"proposed_action": {"tool": t}}}
                for t, v in zip(tools, values, strict=True)
            ],
        )

    def test_stage_sampling_covers_cutover_and_cleanup(self):
        e = self.episode()
        for seed in range(20):
            rows = selected_checkpoints([e], 3, random.Random(seed), strategy="stage")
            self.assertEqual({r["selection_stage"] for r in rows}, {"work", "commit", "cleanup"})
            self.assertEqual(len(rows), 3)
        with self.assertRaisesRegex(ValueError, "every visited stage"):
            selected_checkpoints([e], 2, random.Random(1), strategy="stage")

    def test_stage_weights_are_unbiased_by_enumerating_all_subsets(self):
        e = self.episode()
        estimates = []
        for choices in product((0, 1), (2, 3), (4,)):

            class Chosen:
                def __init__(self):
                    self.next = iter(choices)

                def sample(self, pool, k):
                    self_choice = next(self.next)
                    assert k == 1 and self_choice in pool
                    return [self_choice]

            rows = selected_checkpoints([e], 3, Chosen(), strategy="stage")
            estimates.append(sum(r["weight"] * r["value"] for r in rows))
        self.assertEqual(sum(estimates) / len(estimates), sum(r["value"] for r in e.records))

    def test_stage_sampling_never_selects_on_returns(self):
        e = self.episode()
        first = selected_checkpoints([e], 3, random.Random(73), strategy="stage")
        for r in e.records:
            r["return_to_go"] = 10000000
            r["delta"] = -10000000
        second = selected_checkpoints([e], 3, random.Random(73), strategy="stage")
        self.assertEqual([r["index"] for r in first], [r["index"] for r in second])


if __name__ == "__main__":
    unittest.main()
