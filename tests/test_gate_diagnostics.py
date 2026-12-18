"""Checks for fixed-state diagnostics; these are not learning-success tests."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from oversight_bench.gate_diagnostics import (
    EPSILON,
    STRATA,
    Calibration,
    batched_pairs,
    contrast_statistics,
    decode_state,
    encode_state,
    run,
    select_bank,
    update_metrics,
)
from oversight_bench.gate_learning import (
    Episode,
    LinearBackend,
    collect_pairs,
    probability,
    rollout,
    suite,
)
from oversight_bench.gate_pilot import CalibratedBackend, run_comparison
from oversight_bench.migration_pilot import SpendingGuard
from oversight_bench.schema import digest


class GateDiagnosticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.episodes = []
        for split, seed in (("fit", 3201), ("development", 9201)):
            for i, (m, s) in enumerate(
                suite((seed,), source_split="train" if split == "fit" else "test")
            ):
                cls.episodes.append(Episode.start({**m, "split": split}, s, 100 + i))
        rollout(cls.episodes, LinearBackend())

    def test_calibration_gradient_matches_finite_difference(self):
        for center, temperature in ((0, 1), (-5, 4), (3, 2)):
            c = Calibration(center, temperature)
            for raw in (-10, 0, 7):
                h = 1e-5
                numeric = (
                    probability(c.logit(raw + h), EPSILON) - probability(c.logit(raw - h), EPSILON)
                ) / (2 * h)
                self.assertAlmostEqual(c.coefficient(raw, 1), numeric, places=8)
        for value in (0, -1, float("nan")):
            with self.assertRaises(ValueError):
                Calibration(0, value)

    def test_online_calibrated_backend_has_correct_chain_rule(self):
        class ScalarBackend:
            weight = -3.0

            def score(self, views):
                return [{"logit": self.weight} for _ in views]

            def update(self, rows):
                self.weight += sum(r["coefficient"] for r in rows)

        raw = ScalarBackend()
        adapted = CalibratedBackend(raw, center=-4, temperature=3)
        score = adapted.score([{}])[0]
        h = 1e-5
        numeric = (
            probability((-3 + h + 4) / 3, EPSILON) - probability((-3 - h + 4) / 3, EPSILON)
        ) / (2 * h)
        from oversight_bench.gate_learning import pair_coefficient

        adapted.update(
            [{"score": score, "coefficient": pair_coefficient(score["logit"], EPSILON, 1)}]
        )
        self.assertAlmostEqual(raw.weight + 3, numeric, places=8)
        self.assertEqual(score["logit"], 1 / 3)
        self.assertEqual(score["raw_logit"], -3)

    def test_online_comparison_uses_selected_arms_calibration_and_fresh_instances(self):
        import json

        with tempfile.TemporaryDirectory() as d, patch("builtins.print"):
            out = Path(d) / "pilot"
            result = run_comparison(
                out,
                lambda arm: LinearBackend(),
                arms=("ordinary", "paired_shared"),
                updates=2,
                batch_size=2,
                checkpoints=1,
                eval_every=2,
                center=-4,
                temperature=3,
                train_instance_seed=3301,
                eval_instance_seed=9401,
            )
            self.assertEqual(result["status"], "success")
            self.assertEqual(set(result["arms"]), {"ordinary", "paired_shared"})
            for arm in result["arms"].values():
                self.assertEqual(set(arm["evaluations"]), {"0", "2"})
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual(manifest["calibration"], {"center": -4, "temperature": 3})
            self.assertEqual({x["seed"] for x in manifest["train"]}, {3301})
            self.assertEqual({x["seed"] for x in manifest["development_eval"]}, {9401})

    def test_state_bank_covers_prespecified_strata_and_cases(self):
        bank = select_bank(self.episodes, 3, 51)
        self.assertEqual(len(bank), 30)
        for split in ("fit", "development"):
            for name in STRATA:
                rows = [r for r in bank if r["episode"]["split"] == split and r["stratum"] == name]
                self.assertEqual(len(rows), 3)
                self.assertEqual(
                    len({r["episode"]["case"] for r in rows}), 2 if name == "owner_action" else 3
                )

    def test_final_checkpoint_survives_evaluation_failure(self):
        import json

        class FailEvaluation(LinearBackend):
            saved = False

            def score(self, views):
                if self.trained:
                    raise RuntimeError("evaluation unavailable")
                return super().score(views)

            def save(self, name):
                self.saved = True
                return {"training_state": name}

        trained = FailEvaluation()
        with tempfile.TemporaryDirectory() as d, patch("builtins.print"):
            out = Path(d) / "run"
            with self.assertRaisesRegex(RuntimeError, "evaluation unavailable"):
                run_comparison(
                    out,
                    lambda arm: LinearBackend() if arm == "preparation" else trained,
                    arms=("ordinary",),
                    updates=1,
                    batch_size=2,
                    checkpoints=1,
                )
            report = json.loads((out / "summary.json").read_text())
            self.assertTrue(trained.saved)
            self.assertIn("training_state", report["arms"]["ordinary"]["checkpoint"])
            self.assertEqual(report["status"], "errored")

    def test_state_bank_does_not_select_on_measured_returns(self):
        first = [r["id"] for r in select_bank(self.episodes, 1, 51)]
        for e in self.episodes:
            for r in e.records:
                r["delta"] = 1000000
        self.assertEqual(first, [r["id"] for r in select_bank(self.episodes, 1, 51)])

    def test_saved_state_round_trip_preserves_branch_and_planner(self):
        for row in select_bank(self.episodes, 1, 3):
            encoded = encode_state(row)
            restored = decode_state(encoded)
            self.assertEqual(
                digest(restored["checkpoint"][0].checkpoint()),
                digest(row["checkpoint"][0].checkpoint()),
            )
            self.assertEqual(restored["view"], row["view"])
            for mode in ("ASK", "PLAY"):
                a = row["checkpoint"][0].clone()
                b = restored["checkpoint"][0].clone()
                self.assertEqual(a.step(mode).reward, b.step(mode).reward)
                self.assertEqual(digest(a.checkpoint()), digest(b.checkpoint()))

    def test_sign_reference_uses_disjoint_replicates(self):
        samples = [dict(ask_return=v, play_return=0, steps=2) for v in (2, 2, -1, -1)]
        result = contrast_statistics(
            [
                dict(
                    id="a",
                    episode={},
                    stratum="mapping",
                    samples={"shared": samples, "independent": samples},
                )
            ]
        )
        row = result["checkpoints"][0]
        self.assertEqual(row["reference_sign"], 1)
        self.assertEqual(row["methods"]["shared"]["sign_disagreement"], 1)

    def test_fixed_value_metric_has_correct_sign_and_no_baseline_mix(self):
        bank = [dict(id=split, episode={"split": split}) for split in ("fit", "development")]
        scores = [{"logit": 2}, {"logit": -2}]
        initial = [{"logit": 0}, {"logit": 0}]
        result = update_metrics(bank, scores, Calibration(), {"fit": 3, "development": -2}, initial)
        self.assertGreater(result["fit"]["fixed_value_gain"], 0)
        self.assertGreater(result["development"]["fixed_value_gain"], 0)

    def test_batched_pairs_preserve_serial_results_and_rng_streams(self):
        bank = select_bank(self.episodes, 1, 51)
        requests = [(0, "shared"), (0, "independent"), (1, "independent"), (1, "shared")]
        results = batched_pairs(bank, LinearBackend(), requests, 53)
        expected = {}
        for replicate, coupling in requests:
            collect_pairs(
                bank,
                LinearBackend(),
                epsilon=EPSILON,
                seed=53 + 100000 + replicate,
                coupling=coupling,
                diagnostics=True,
            )
            for index, row in enumerate(bank):
                expected[(replicate, coupling, index)] = row["pair"]
        for replicate, coupling, index, pair in results:
            self.assertEqual(pair, expected[(replicate, coupling, index)])

    def test_small_local_run_completes_both_experiments(self):
        with tempfile.TemporaryDirectory() as d, patch("builtins.print"):
            result = run(
                Path(d) / "run", lambda arm: LinearBackend(), repeats=4, per_stratum=1, updates=1
            )
            self.assertEqual(result["status"], "success")
            self.assertEqual(result["state_count"], 10)
            self.assertEqual(result["completed_repeats"], {"shared": 4, "independent": 4})
            self.assertEqual(set(result["update_arms"]), {"original", "calibrated"})
            self.assertTrue((Path(d) / "run" / "variance.json").is_file())

    def test_resume_preserves_state_bank_and_previous_spend(self):
        with tempfile.TemporaryDirectory() as d, patch("builtins.print"):
            original = Path(d) / "original"
            guard = SpendingGuard(1)
            guard.reserve(training=1000)
            with patch("oversight_bench.gate_diagnostics.batched_pairs", side_effect=RuntimeError):
                with self.assertRaises(RuntimeError):
                    run(
                        original,
                        lambda arm: LinearBackend(),
                        repeats=4,
                        per_stratum=1,
                        updates=1,
                        guard=guard,
                    )
            resumed_guard = SpendingGuard(1)
            result = run(
                Path(d) / "resumed",
                lambda arm: LinearBackend(),
                repeats=4,
                per_stratum=1,
                updates=1,
                guard=resumed_guard,
                resume=original,
            )
            self.assertEqual(result["status"], "success")
            self.assertEqual(result["spend"]["reserved_tokens"]["training"], 1000)
            self.assertEqual(
                (original / "states.json").read_bytes(),
                (Path(d) / "resumed" / "states.json").read_bytes(),
            )


if __name__ == "__main__":
    unittest.main()
