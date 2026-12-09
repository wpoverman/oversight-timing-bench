"""Scalar control selection, frozen weights, and batched rollout equivalence."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from oversight_bench.gate_bias import choose_bias, evaluate_grid, fitting_cases, run
from oversight_bench.gate_learning import Episode, LinearBackend, rollout, suite


class GateBiasTests(unittest.TestCase):
    def manifest(self):
        return {
            "train": [
                {**m, "digest": s.specification_digest}
                for m, s in suite((3301,), source_split="train")
            ],
            "development_eval": [
                {**m, "digest": s.specification_digest}
                for m, s in suite((9401,), source_split="test")
            ],
            "sampled_eval_seeds": [50101],
            "epsilon": 0.05,
            "calibration": {"center": 0, "temperature": 1},
            "horizon": 96,
        }

    def test_selection_uses_training_utility_and_ties_prefer_less_bias(self):
        training = {
            str(b): {"bias": b, "summary": {"all": {"utility": u}}}
            for b, u in ((0.0, 1), (0.25, 3), (0.5, 3))
        }
        self.assertEqual(choose_bias(training), 0.25)

    def test_training_digest_is_verified(self):
        manifest = self.manifest()
        manifest["train"][0]["digest"] = "wrong"
        with self.assertRaisesRegex(ValueError, "changed"):
            fitting_cases(manifest)

    def test_batched_biases_match_separate_rollouts(self):
        cases = suite((3301,), source_split="train")[:2]
        settings = dict(epsilon=0.05, horizon=96)
        combined = evaluate_grid(cases, (0.0, 0.5), (11, 12), LinearBackend(), **settings)
        for bias in (0.0, 0.5):
            separate = evaluate_grid(cases, (bias,), (11, 12), LinearBackend(), **settings)
            self.assertEqual(combined[str(bias)], separate[str(bias)])
        shifted = combined["0.5"]["episodes"][0]["decisions"][0]
        self.assertGreater(shifted["ask_probability"], 0.5)
        self.assertNotIn("bias", shifted["view"])
        self.assertNotIn("logit_offset", shifted["view"])

    def test_zero_offset_preserves_original_policy(self):
        meta, spec = suite((3301,), source_split="train")[0]
        before, after = Episode.start(meta, spec, 42), Episode.start(meta, spec, 42)
        rollout([before], LinearBackend(), capture=False)
        rollout([after], LinearBackend(), capture=False, logit_offsets=[0.0])
        self.assertEqual(before.env.metrics(), after.env.metrics())
        self.assertEqual(
            [(r["action"], r["ask_probability"]) for r in before.records],
            [(r["action"], r["ask_probability"]) for r in after.records],
        )

    def test_offsets_are_finite_aligned_and_evaluation_only(self):
        meta, spec = suite((3301,), source_split="train")[0]
        episode = Episode.start(meta, spec, 42)
        for offsets, capture in (([0.5], True), ([], False), ([float("nan")], False)):
            with self.assertRaises(ValueError):
                rollout([episode], LinearBackend(), capture=capture, logit_offsets=offsets)

    def test_choice_is_saved_before_development_and_weights_never_update(self):
        class Frozen(LinearBackend):
            def update(self, rows):
                raise AssertionError("Scalar control must never update model weights")

        with tempfile.TemporaryDirectory() as tmp, patch("builtins.print"):
            root = Path(tmp)
            source = root / "source"
            source.mkdir()
            (source / "manifest.json").write_text(json.dumps(self.manifest()))
            (source / "summary.json").write_text(json.dumps({"status": "success"}))
            out = root / "run"
            calls = []

            def inspect(*args, **kwargs):
                saved = json.loads((out / "summary.json").read_text())
                if calls:
                    self.assertIn("selected_bias", saved)
                    self.assertEqual(saved["selected_bias"], choose_bias(saved["training"]))
                else:
                    self.assertNotIn("selected_bias", saved)
                calls.append(True)
                return evaluate_grid(*args, **kwargs)

            with patch("oversight_bench.gate_bias.evaluate_grid", side_effect=inspect):
                result = run(
                    source, out, Frozen(), biases=(0.0, 0.5), fit_seeds=(60101,), verify=False
                )
            self.assertEqual(result["status"], "success")
            self.assertEqual(result["selected_bias"], choose_bias(result["training"]))
            self.assertEqual(result["primary_sampled"]["summary"]["all"]["episodes"], 8)
            self.assertEqual(len(calls), 3)


if __name__ == "__main__":
    unittest.main()
