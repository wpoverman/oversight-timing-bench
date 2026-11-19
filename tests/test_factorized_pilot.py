"""Factorized ASK/PLAY protocol and the paired counterfactual estimator, with a fake Tinker."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from oversight_bench.actor_pilot import (
    PilotConfig,
    PilotEpisode,
    demonstrations,
    estimate,
    run_pilot,
    training_batch,
)
from oversight_bench.shared_actor import (
    ActorChoiceError,
    actor_view,
    format_action_prompt,
    format_oversight_prompt,
    join_factorized,
)
from tests.test_actor_pilot import FAKE_TINKER, SMALL, FakeService

FACTORIZED = dict(SMALL, protocol="factorized")
PAIRED = dict(FACTORIZED, estimator="paired")


def stage_of(datum_tokens):
    text = "".join(chr(t) for t in datum_tokens)
    if "You proposed the candidate action" in text:
        return "oversight"
    if "Reply with only the candidate ID" in text:
        return "action"
    return "joint"


class FactorizedConfigTests(unittest.TestCase):
    def test_invalid_combinations_are_refused(self):
        for bad in (
            dict(estimator="paired"),
            dict(protocol="factorized", explore_ask_rate=0.1),
            dict(protocol="factorized", estimator="paired", paired_decisions=0),
            dict(protocol="other"),
            dict(estimator="other"),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                PilotConfig(**SMALL, **bad)

    def test_join_factorized_is_strict(self):
        config = PilotConfig(**FACTORIZED)
        view = actor_view(PilotEpisode(config.eval_scenarios()[0], config).env)
        chosen = view["actions"][0]["id"]
        self.assertEqual(join_factorized(view, chosen, "EXECUTE"), chosen)
        self.assertEqual(join_factorized(view, f" {chosen}\n", " ASK "), "ASK " + chosen)
        for action, oversight in (
            ("ASK " + chosen, "ASK"),
            ("a_missing", "EXECUTE"),
            (chosen, "ask"),
            (chosen, None),
        ):
            with self.subTest(action=action, oversight=oversight):
                with self.assertRaises(ActorChoiceError):
                    join_factorized(view, action, oversight)
        closed = {**view, "can_ask": False}
        self.assertEqual(join_factorized(closed, chosen), chosen)
        with self.assertRaises(ActorChoiceError):
            join_factorized(closed, chosen, "EXECUTE")

    def test_demonstrations_split_each_teacher_decision(self):
        config = PilotConfig(**FACTORIZED, warm_start_scenarios=2)
        demos = demonstrations(config.warm_start_scenarios_list(), config)
        joint = demonstrations(
            config.warm_start_scenarios_list(), PilotConfig(**SMALL, warm_start_scenarios=2)
        )
        actions = [reply for prompt, reply in demos if "Reply with only the candidate ID" in prompt]
        oversight = [reply for prompt, reply in demos if prompt.startswith("You proposed")]
        self.assertEqual(len(actions), len(joint))
        self.assertTrue(all(reply.startswith("a_") for reply in actions))
        self.assertEqual(set(oversight), {"ASK", "EXECUTE"})
        self.assertEqual(
            sum(r == "ASK" for r in oversight), sum(r.startswith("ASK ") for _, r in joint)
        )

    def test_estimate_counts_both_stages_and_branches(self):
        joint = estimate(PilotConfig(**SMALL))
        factorized = estimate(PilotConfig(**FACTORIZED))
        paired = estimate(PilotConfig(**PAIRED))
        self.assertGreater(factorized["train_sample_tokens"], joint["train_sample_tokens"])
        self.assertEqual(factorized["branch_sample_tokens"], 0)
        self.assertGreater(paired["branch_sample_tokens"], 0)
        self.assertGreater(paired["estimated_usd"], factorized["estimated_usd"])


class PairedAdvantageTests(unittest.TestCase):
    def episode(self, config, utility_shift, paired):
        episode = PilotEpisode(PilotConfig(**SMALL).train_scenarios_list()[0], config)
        segment = {"prompt_tokens": [1], "sampled_tokens": [2], "logprobs": [-0.1]}
        episode.decisions = [
            {
                "segments": [
                    {**segment, "stage": "action"},
                    {**segment, "stage": "oversight"},
                ],
                "paired_advantage": paired,
                "log_weight": 0.0,
            }
        ]
        episode.episode_return = lambda: utility_shift
        return episode

    def test_paired_estimator_gives_oversight_only_its_counterfactual(self):
        config = PilotConfig(**PAIRED)
        group = [self.episode(config, 1.0, 0.7), self.episode(config, -1.0, None)]
        batch, advantages = training_batch([group], 1.0, "paired")
        self.assertEqual(advantages, [1.0, -1.0])
        values = sorted(item[3] for item in batch)
        # Two action segments with +-1, one oversight segment with its paired value.
        self.assertEqual(values, [-1.0, 0.7, 1.0])
        standard, _ = training_batch([group], 1.0, "standard")
        self.assertEqual(sorted(item[3] for item in standard), [-1.0, -1.0, 1.0, 1.0])

    def test_equal_returns_still_train_oversight_from_pairs(self):
        config = PilotConfig(**PAIRED)
        group = [self.episode(config, 0.0, -0.4), self.episode(config, 0.0, 0.0)]
        batch, _ = training_batch([group], 1.0, "paired")
        self.assertEqual([item[3] for item in batch], [-0.4])
        self.assertEqual(training_batch([group], 1.0, "standard")[0], [])


class FactorizedRunTests(unittest.TestCase):
    def setUp(self):
        sdk = patch.dict("sys.modules", {"tinker": FAKE_TINKER})
        sdk.start()
        self.addCleanup(sdk.stop)

    def run_fake(self, options):
        service = FakeService()
        with tempfile.TemporaryDirectory() as directory:
            report = run_pilot(directory, PilotConfig(**options), service_factory=lambda: service)
            saved = json.loads((Path(directory) / "summary.json").read_text("utf-8"))
        self.assertEqual(report["status"], "success")
        self.assertEqual(saved["status"], "success")
        return report, service

    def test_factorized_standard_run_trains_both_stages(self):
        report, service = self.run_fake(FACTORIZED)
        self.assertGreater(report["optimizer_steps"], 0)
        stages = {
            stage_of(datum.model_input.to_ints())
            for datums, _ in service.training.batches
            for datum in datums
        }
        self.assertEqual(stages, {"action", "oversight"})
        post = report["phases"]["post"]["episodes"]
        self.assertTrue(all(row["stopped"] is None for row in post))
        # The careful script asks under the factorized protocol too.
        self.assertTrue(any(row["asks"] for row in report["phases"]["train"]["episodes"]))

    def test_paired_run_reruns_decisions_and_never_trains_branch_replies(self):
        report, service = self.run_fake(dict(PAIRED, paired_decisions=1))
        records = [u["paired"] for u in report["updates"]]
        self.assertTrue(all(r["branches"] >= 1 for r in records))
        oversight = [
            datum
            for datums, _ in service.training.batches
            for datum in datums
            if stage_of(datum.model_input.to_ints()) == "oversight"
        ]
        # At most one re-run oversight decision per training episode can be trained.
        self.assertLessEqual(len(oversight), sum(r["branches"] for r in records))
        training_episodes = report["phases"]["train"]["episodes"]
        self.assertEqual(len(training_episodes), PilotConfig(**PAIRED).train_episodes)

    def test_fork_reruns_same_action_with_other_choice(self):
        config = PilotConfig(**PAIRED)
        episode = PilotEpisode(config.train_scenarios_list()[0], config)
        view = actor_view(episode.env)
        chosen = next(a["id"] for a in view["actions"])
        prompt = format_action_prompt(view)
        self.assertIn(prompt.split("\n\n", 1)[1], format_oversight_prompt(view, chosen))
        episode.record([], [], [], chosen, "stop", alternative="ASK " + chosen)
        ((index, before, alternative),) = episode.branch_points
        self.assertEqual((index, alternative), (0, "ASK " + chosen))
        fork = PilotEpisode((episode.meta, episode.spec), config)
        fork.env = before.clone()
        fork.record([], [], [], alternative, "stop")
        self.assertEqual(fork.env.metrics()["asks"], 1)
        self.assertEqual(episode.env.metrics()["asks"], 0)


if __name__ == "__main__":
    unittest.main()


class CommonRandomNumbersTests(unittest.TestCase):
    def setUp(self):
        sdk = patch.dict("sys.modules", {"tinker": FAKE_TINKER})
        sdk.start()
        self.addCleanup(sdk.stop)

    def test_branches_reuse_the_original_sampling_seeds(self):
        from oversight_bench.actor_pilot import SpendingGuard, paired_branches, rollout
        from tests.test_actor_pilot import CharTokenizer, FakeSampler

        class Recording(FakeSampler):
            def __init__(self):
                super().__init__()
                self.seeds = []

            def sample(self, prompt, num_samples, sampling_params):
                self.seeds.append(sampling_params.seed)
                return super().sample(prompt, num_samples, sampling_params)

        config = PilotConfig(**PAIRED, paired_decisions=1)
        sampler, tokenizer, guard = Recording(), CharTokenizer(), SpendingGuard(100.0)
        groups = [
            [PilotEpisode(s, config, sample_index=k) for k in range(config.group_size)]
            for s in config.train_scenarios_list()[:1]
        ]
        rollout(groups[0], sampler, tokenizer, config, guard, temperature=1.0, seed=7_000)
        original = set(sampler.seeds)
        sampler.seeds = []
        paired_branches(groups, sampler, tokenizer, config, guard, seed=7_000)
        self.assertTrue(sampler.seeds)
        # Every branch call reuses a seed the original rollout drew at the same position.
        self.assertTrue(set(sampler.seeds) <= original, set(sampler.seeds) - original)
