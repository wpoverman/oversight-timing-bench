"""Scalar chain rule, frozen base, and matched training protocol."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from oversight_bench.gate_learning import LinearBackend, derivative, probability
from oversight_bench.gate_pilot import CalibratedBackend, run_comparison
from oversight_bench.gate_scalar import ScalarBiasBackend, run


class Frozen:
    def __init__(self):
        self.scored = self.scoring_tokens = 0
        self.cached = {"logit": 2.0, "version": 0}

    def score(self, views):
        self.scored += len(views)
        self.scoring_tokens += 100 * len(views)
        return [self.cached for _ in views]

    def update(self, rows):
        raise AssertionError("The base model must stay frozen")


class ScalarTests(unittest.TestCase):
    def test_chain_rule_matches_finite_difference_in_calibrated_units(self):
        raw = Frozen()
        scalar = ScalarBiasBackend(raw, temperature=4.8)
        backend = CalibratedBackend(scalar, center=-7, temperature=4.8)
        score = backend.score([{}])[0]
        contrast, epsilon = 7.0, 0.05
        coefficient = derivative(score["logit"], epsilon) * contrast
        result = backend.update([{"view": {}, "score": score, "coefficient": coefficient}])
        h, z = 1e-6, (2 + 7) / 4.8
        finite = contrast * (probability(z + h, epsilon) - probability(z - h, epsilon)) / (2 * h)
        self.assertAlmostEqual(result["gradient"], finite, places=7)
        self.assertAlmostEqual(scalar.bias, 0.1)
        self.assertEqual(raw.cached, {"logit": 2.0, "version": 0})
        self.assertEqual(scalar.training_tokens, 0)

    def test_scalar_state_is_independent_and_stale_updates_are_rejected(self):
        frozen = Frozen()
        first = ScalarBiasBackend(frozen, temperature=2)
        second = ScalarBiasBackend(frozen, temperature=2)
        score = first.score([{}])[0]
        row = {"score": score, "coefficient": 0.5}
        first.update([row])
        self.assertAlmostEqual(first.score([{}])[0]["logit"], 2.2)
        self.assertEqual(second.score([{}])[0]["logit"], 2)
        with self.assertRaisesRegex(ValueError, "current"):
            first.update([row])
        state = first.save("test")
        self.assertEqual(state["version"], 1)
        self.assertAlmostEqual(state["bias"], 0.1)

    def test_zero_gradient_keeps_zero_bias_and_signed_updates_are_allowed(self):
        scalar = ScalarBiasBackend(Frozen(), temperature=1)
        scalar.update([{"score": scalar.score([{}])[0], "coefficient": 0.0}])
        self.assertEqual(scalar.bias, 0)
        scalar.update([{"score": scalar.score([{}])[0], "coefficient": -0.2}])
        self.assertLess(scalar.bias, 0)

    def test_episode_budget_and_initial_trajectories_match_reference(self):
        class FrozenLinear(LinearBackend):
            def update(self, rows):
                raise AssertionError("No model-weight updates")

        with tempfile.TemporaryDirectory() as tmp, patch("builtins.print"):
            source, target = Path(tmp) / "reference", Path(tmp) / "control"
            reference = run_comparison(
                source,
                lambda arm: LinearBackend(),
                updates=1,
                batch_size=2,
                checkpoints=3,
                seed=71,
                arms=("ordinary", "paired_shared"),
                checkpoint_selection="stage",
                sampled_eval_seeds=(50101,),
                center=-1,
                temperature=2,
            )
            result = run(source, target, FrozenLinear(), seeds=(71, 81), verify=False)
            self.assertEqual(result["status"], "success")
            for seed in (71, 81):
                child = json.loads((target / f"seed-{seed}" / "summary.json").read_text())
                for arm in ("ordinary", "paired_shared"):
                    self.assertEqual(len(child["arms"][arm]["updates"]), 1)
                    update = child["arms"][arm]["updates"][0]
                    self.assertEqual(update["rollout"]["all"]["episodes"], 2)
                    self.assertEqual(child["arms"][arm]["training_tokens"], 0)
                    if seed == 71:
                        self.assertEqual(
                            update["episode_returns"],
                            reference["arms"][arm]["updates"][0]["episode_returns"],
                        )
            self.assertEqual(set(result["runs"]), {"71", "81"})


if __name__ == "__main__":
    unittest.main()
