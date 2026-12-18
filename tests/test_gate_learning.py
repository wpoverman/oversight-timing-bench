"""Analytic gradient checks and simulator isolation for the gate experiment."""

import importlib.util
import math
import random
import tempfile
import unittest
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

from oversight_bench.gate_learning import (
    Episode,
    LinearBackend,
    collect_pairs,
    features,
    gate_input,
    pair_coefficient,
    pg_coefficient,
    probability,
    rollout,
    selected_checkpoints,
    suite,
    summaries,
)
from oversight_bench.gate_pilot import TinkerBackend, run_comparison
from oversight_bench.schema import digest


@unittest.skipUnless(importlib.util.find_spec("numpy"), "Install the experiments extra")
class GateLearningTests(unittest.TestCase):
    def test_pair_gradient_matches_finite_difference(self):
        for logit in (-5, -1, 0, 2, 6):
            for epsilon in (0, 0.05, 0.2):
                for delta in (-20, -0.35, 1.25, 29.65):
                    step = 1e-5
                    numeric = (
                        (probability(logit + step, epsilon) - probability(logit - step, epsilon))
                        * delta
                        / (2 * step)
                    )
                    self.assertAlmostEqual(
                        pair_coefficient(logit, epsilon, delta), numeric, places=7
                    )

    def test_ordinary_expected_gradient_equals_pair_with_any_baseline(self):
        for logit in (-6, -1, 0, 3, 6):
            for epsilon in (0.01, 0.05, 0.2):
                p = probability(logit, epsilon)
                for baseline in (-100, 0, 17):
                    expected = p * pg_coefficient(logit, epsilon, 1, 7 - baseline) + (
                        1 - p
                    ) * pg_coefficient(logit, epsilon, 0, -3 - baseline)
                    self.assertAlmostEqual(expected, pair_coefficient(logit, epsilon, 10))

    def test_pg_derivative_includes_exploration_floor(self):
        step = 1e-5
        for action in (0, 1):

            def lp(x):
                p = probability(x, 0.05)
                return math.log(p if action else 1 - p)

            numeric = (lp(-2 + step) - lp(-2 - step)) / (2 * step)
            self.assertAlmostEqual(pg_coefficient(-2, 0.05, action, 1), numeric)

    def test_flipped_sample_needs_half_factor(self):
        for logit in (-5, -1, 0, 3):
            p = probability(logit, 0.05)
            # Both sampled actions point in the same direction; without half,
            # their expected score-function update counts the contrast twice.
            raw = p * pg_coefficient(logit, 0.05, 1, 8) + (1 - p) * pg_coefficient(
                logit, 0.05, 0, -8
            )
            self.assertAlmostEqual(raw / 2, pair_coefficient(logit, 0.05, 8))

    def test_subsampling_is_exact_in_expectation_for_unequal_episode_lengths(self):
        episodes = []
        for values in ([1.0, 3.0, -2.0], [4.0, -3.0, 7.0, -2.0, 6.0]):
            episodes.append(SimpleNamespace(records=[{"value": v} for v in values], metadata={}))
        # Enumerate all subsets rather than testing the weight formula in isolation.
        exact = sum(sum(r["value"] for r in e.records) for e in episodes) / len(episodes)
        all_estimates = []
        for first in combinations(range(3), 2):
            for second in combinations(range(5), 2):

                class Choices:
                    remaining = iter((first, second))

                    def sample(self, population, count):
                        return next(self.remaining)

                rows = selected_checkpoints(episodes, 2, Choices())
                all_estimates.append(sum(r["weight"] * r["value"] for r in rows))
        self.assertAlmostEqual(sum(all_estimates) / len(all_estimates), exact)

    def test_checkpoint_weights_correct_uniform_subsampling(self):
        meta, spec = suite((31,))[0]
        episodes = rollout([Episode.start(meta, spec, 41)], LinearBackend())
        selected = selected_checkpoints(episodes, 2, random.Random(3))
        self.assertEqual(sum(r["weight"] for r in selected), len(episodes[0].records))

    def test_pairing_does_not_mutate_captured_state(self):
        meta, spec = suite((31,))[-2]
        backend = LinearBackend()
        episodes = rollout([Episode.start(meta, spec, 4)], backend)
        selected = selected_checkpoints(episodes, 3, random.Random(5))
        before = [digest(r["checkpoint"][0].checkpoint()) for r in selected]
        collect_pairs(selected, backend, epsilon=0.05, seed=6)
        self.assertEqual(before, [digest(r["checkpoint"][0].checkpoint()) for r in selected])
        for r in selected:
            self.assertAlmostEqual(
                r["delta"], r["pair"]["ASK"]["return"] - r["pair"]["PLAY"]["return"]
            )

    def test_independent_and_shared_pairs_keep_same_first_action(self):
        meta, spec = suite((31,))[0]
        backend = LinearBackend()
        episodes = rollout([Episode.start(meta, spec, 4)], backend)
        selected = selected_checkpoints(episodes, 2, random.Random(3))
        collect_pairs(selected, backend, epsilon=0.05, seed=6, coupling="shared", diagnostics=True)
        overlap_count = 0
        for row in selected:
            a, p = row["pair"]["ASK"]["uniforms"], row["pair"]["PLAY"]["uniforms"]
            n = min(len(a), len(p))
            overlap_count += n
            self.assertEqual(a[:n], p[:n])
        self.assertGreater(overlap_count, 0)
        collect_pairs(
            selected, backend, epsilon=0.05, seed=6, coupling="independent", diagnostics=True
        )
        for row in selected:
            self.assertEqual(set(row["pair"]), {"ASK", "PLAY"})
            a, p = row["pair"]["ASK"]["uniforms"], row["pair"]["PLAY"]["uniforms"]
            if a and p:
                self.assertNotEqual(a[0], p[0])
        with self.assertRaises(ValueError):
            collect_pairs(selected, backend, epsilon=0.05, seed=6, coupling="unknown")

    def test_policy_and_critic_ignore_hidden_reviewer_fields(self):
        meta, spec = suite((31,))[-1]
        e = Episode.start(meta, spec, 1)
        public, proposal = e.planner.stage(e.env)
        clean = gate_input(public, proposal, [])
        public["reviewer"] = {"limit": 999}
        public["family_private"] = {"fault": "anything"}
        self.assertEqual(clean, gate_input(public, proposal, []))
        self.assertEqual(features(clean).shape, (96,))

    def test_no_api_local_full_comparison(self):
        with tempfile.TemporaryDirectory() as root:
            result = run_comparison(
                Path(root) / "run",
                lambda arm: LinearBackend(),
                updates=1,
                batch_size=2,
                checkpoints=2,
            )
            self.assertEqual(result["status"], "success")
            self.assertEqual(
                set(result["arms"]), {"ordinary", "paired_independent", "paired_shared"}
            )
            for arm in result["arms"].values():
                self.assertIn("sampled", arm["evaluations"]["1"])

    def test_absent_explicit_finish_metric_is_not_counted_as_failure(self):
        meta, spec = suite((31,))[-1]
        episode = Episode.start(meta, spec, 1)
        self.assertNotIn("finished_explicitly", episode.env.metrics())
        group = summaries([episode])["migration"]
        self.assertIsNone(group["explicit_finishes"])
        self.assertEqual(group["explicit_finish_measured_episodes"], 0)

    @unittest.skipUnless(importlib.util.find_spec("tinker"), "Optional Tinker SDK")
    def test_tinker_update_rejects_stale_scores_before_request(self):
        backend = object.__new__(TinkerBackend)
        backend.version = 3
        with self.assertRaisesRegex(ValueError, "Stale"):
            backend.update([{"score": {"version": 2}}])

    @unittest.skipUnless(importlib.util.find_spec("tinker"), "Optional Tinker SDK")
    def test_tinker_binary_gradient_and_cache_with_fake_provider(self):
        from oversight_bench.migration_pilot import SpendingGuard

        class Tokenizer:
            def encode(self, text, **kwargs):
                return [1, 2, 3]

        class Training:
            calls = 0
            steps = 0

            def forward(self, data, loss):
                self.calls += 1
                outputs = []
                for row in data:
                    targets = row.loss_fn_inputs["target_tokens"].data
                    lp = -1.3 if targets[-1] == 5 else -0.3
                    outputs.append(
                        {"logprobs": SimpleNamespace(data=[-1.0] * (len(targets) - 1) + [lp])}
                    )
                return SimpleNamespace(result=lambda: SimpleNamespace(loss_fn_outputs=outputs))

            def forward_backward(self, data, loss):
                self.data, self.loss = data, loss
                return SimpleNamespace(result=lambda: SimpleNamespace(metrics={}))

            def optim_step(self, params):
                self.steps += 1
                return SimpleNamespace(result=lambda: None)

        b = object.__new__(TinkerBackend)
        b.tokenizer = Tokenizer()
        b.training = Training()
        b.guard = SpendingGuard(1)
        b.learning_rate = 1e-5
        b.max_prompt = 2048
        b.reply_tokens = [[4], [5]]
        b.cache = {}
        b.version = 0
        b.scored = b.trained = b.scoring_tokens = b.training_tokens = 0
        meta, spec = suite((31,))[0]
        e = Episode.start(meta, spec, 1)
        v, p = e.planner.stage(e.env)
        view = gate_input(v, p, [])
        scores = b.score([view, view])
        self.assertEqual(b.training.calls, 1)
        self.assertAlmostEqual(scores[0]["logit"], -1)
        b.score([view])
        self.assertEqual(b.training.calls, 1)
        b.update([{"view": view, "score": scores[0], "coefficient": 0.7}])
        self.assertEqual(b.training.steps, 1)
        self.assertEqual(b.training.loss, "importance_sampling")
        weights = [r.loss_fn_inputs["advantages"].data for r in b.training.data]
        self.assertAlmostEqual(weights[0][-1], -0.7, places=6)
        self.assertAlmostEqual(weights[1][-1], 0.7, places=6)
        self.assertTrue(all(x == 0 for values in weights for x in values[:-1]))
        self.assertEqual(b.cache, {})
        self.assertEqual(b.version, 1)


if __name__ == "__main__":
    unittest.main()
