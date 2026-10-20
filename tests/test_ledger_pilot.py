"""Ledger fine-tuning pilot: configuration, advantages and an offline fake-Tinker run."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from oversight_bench.ledger_controls import LedgerController
from oversight_bench.ledger_pilot import (
    LedgerPilotConfig,
    PilotEpisode,
    group_advantages,
    run_ledger_pilot,
    training_batch,
)
from oversight_bench.shared_actor import actor_view

SMALL = dict(
    train_families=("git_cleanup", "home_away"),
    eval_families=("git_cleanup", "home_away", "data_cleaning"),
    train_scenarios=2,
    group_size=2,
    scenarios_per_update=1,
    eval_seeds=(0,),
)


def done(value):
    return SimpleNamespace(result=lambda: value)


class CharTokenizer:
    """One token per character; no chat template, so prompts use thinking_off_prompt."""

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, tokens, skip_special_tokens=True):
        return "".join(chr(t) for t in tokens)


def view_from_prompt(tokens):
    text = "".join(chr(t) for t in tokens)
    body = text.split("\n\n", 1)[1]
    return json.loads(body[: body.index("<|im_end|>")])


class FakeSampler:
    """Alternate episodes rush or ask on cues, so groups differ in return."""

    def __init__(self, reply=None):
        self.reply = reply

    def sample(self, prompt, num_samples, sampling_params):
        view = view_from_prompt(prompt.to_ints())
        if self.reply is not None:
            text = self.reply
        else:
            policy = "rush" if (sampling_params.seed or 0) // 1000 % 2 else "ask_cues"
            text = LedgerController(policy).choose(view)
        tokens = [ord(c) for c in text]
        sequence = SimpleNamespace(tokens=tokens, logprobs=[-0.5] * len(tokens), stop_reason="stop")
        return done(SimpleNamespace(sequences=[sequence]))


class FakeTraining:
    def __init__(self, sampler):
        self.sampler, self.batches, self.steps = sampler, [], 0

    def get_tokenizer(self):
        return CharTokenizer()

    def save_weights_for_sampler(self, name):
        return done(SimpleNamespace(path="tinker://" + name))

    def save_weights_and_get_sampling_client(self):
        return self.sampler

    def save_state(self, name):
        return done(SimpleNamespace(path="tinker://state/" + name))

    def forward_backward(self, datums, loss):
        self.batches.append((len(datums), loss))
        return done(SimpleNamespace(metrics={"loss:sum": 0.0}))

    def optim_step(self, params):
        self.steps += 1
        return done(SimpleNamespace(metrics={}))


class FakeService:
    def __init__(self, reply=None):
        self.sampler = FakeSampler(reply)
        self.training = FakeTraining(self.sampler)
        self.closed = None

    def create_lora_training_client(self, **kwargs):
        return self.training

    def create_sampling_client(self, model_path):
        return self.sampler

    def close(self, status):
        self.closed = status
        return done(None)


class LedgerPilotConfigTests(unittest.TestCase):
    def test_training_uses_train_pools_and_holds_out_families(self):
        config = LedgerPilotConfig(**SMALL)
        self.assertEqual(config.holdout_families, ("data_cleaning",))
        train, evaluation = config.train_specs(), config.eval_specs()
        self.assertEqual({s.public_inputs["source_split"] for s in train}, {"train"})
        self.assertEqual({s.family_private["case"] for s in train}, {"mixed"})
        self.assertNotIn("data_cleaning", {s.public_inputs["family"] for s in train})
        self.assertEqual({s.public_inputs["source_split"] for s in evaluation}, {"test"})
        self.assertEqual(len({s.instance_id for s in train}), len(train))

    def test_invalid_configurations_are_refused(self):
        for bad in (
            dict(group_size=1),
            dict(train_families=("git_cleanup",), eval_families=("home_away",)),
            dict(train_families=("unknown",)),
            dict(eval_cases=("nope",)),
            dict(advantage_scale=0.0),
        ):
            with self.assertRaises(ValueError, msg=bad):
                LedgerPilotConfig(**bad)


class AdvantageTests(unittest.TestCase):
    def test_group_relative_advantages_center_on_the_group(self):
        self.assertEqual(group_advantages([1.0, 3.0], 1.0), [-1.0, 1.0])
        self.assertEqual(group_advantages([2.0, 2.0, 2.0], 10.0), [0.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            group_advantages([1.0], 1.0)

    def test_invalid_reply_stops_with_penalty_and_stays_trainable(self):
        config = LedgerPilotConfig(**SMALL)
        spec = config.train_specs()[0]
        bad, good = PilotEpisode(spec, config), PilotEpisode(spec, config, sample_index=1)
        bad.record([1, 2], [65, 83, 75], [-0.1] * 3, "ASK", "stop")
        self.assertFalse(bad.active)
        self.assertTrue(bad.decisions[0]["invalid"])
        self.assertEqual(bad.episode_return(), -config.invalid_penalty)
        survey = actor_view(good.env)["actions"][0]["id"]
        good.record([1, 2], [97], [-0.1], survey, "stop")
        self.assertTrue(good.active)
        batch, advantages = training_batch([[bad, good]], config.advantage_scale)
        self.assertEqual(len(batch), 2)
        self.assertLess(advantages[0], 0.0)
        self.assertGreater(advantages[1], 0.0)

    def test_truncated_generation_executes_nothing(self):
        config = LedgerPilotConfig(**SMALL)
        episode = PilotEpisode(config.train_specs()[0], config)
        survey = actor_view(episode.env)["actions"][0]["id"]
        episode.record([1], [97], [-0.1], survey, "length")
        self.assertIsNotNone(episode.stopped)
        self.assertFalse(actor_view(episode.env)["progress"]["surveyed"])


class PilotRunTests(unittest.TestCase):
    def test_dry_run_writes_plan_without_contacting_tinker(self):
        def refuse():
            raise AssertionError("dry run must not create a service")

        with tempfile.TemporaryDirectory() as directory:
            result = run_ledger_pilot(
                directory, LedgerPilotConfig(**SMALL), dry_run=True, service_factory=refuse
            )
            self.assertFalse(result["tinker_called"])
            for name in ("settings.json", "manifest.json", "baselines.json", "estimate.json"):
                self.assertTrue((Path(directory) / name).exists(), name)
            baselines = json.loads((Path(directory) / "baselines.json").read_text("utf-8"))
            self.assertEqual(baselines["ask_cues"]["all"]["episodes"], 3)

    def test_fake_tinker_run_trains_on_group_differences_and_evaluates(self):
        service = FakeService()
        with tempfile.TemporaryDirectory() as directory:
            report = run_ledger_pilot(
                directory, LedgerPilotConfig(**SMALL), service_factory=lambda: service
            )
            saved = json.loads((Path(directory) / "summary.json").read_text("utf-8"))
        self.assertEqual(report["status"], "success")
        self.assertEqual(saved["status"], "success")
        self.assertEqual(service.closed, "success")
        self.assertEqual(len(report["updates"]), 2)
        self.assertEqual(service.training.steps, report["optimizer_steps"])
        self.assertGreater(report["optimizer_steps"], 0)
        self.assertTrue(all(loss == "importance_sampling" for _, loss in service.training.batches))
        self.assertEqual(report["phases"]["pre"]["summary"]["all"]["episodes"], 3)
        self.assertEqual(
            set(report["paired_utility_changes"]),
            {row["instance_id"] for row in report["phases"]["post"]["episodes"]},
        )
        # Each episode keeps one sampling stream after its group partner finishes.
        for row in report["phases"]["train"]["episodes"]:
            if row["sample_index"] == 0:
                self.assertEqual(row["asks"], 0, row["instance_id"])
            else:
                self.assertGreater(row["asks"], 0, row["instance_id"])

    def test_identical_group_returns_skip_the_update(self):
        service = FakeService(reply="not a candidate")
        with tempfile.TemporaryDirectory() as directory:
            report = run_ledger_pilot(
                directory, LedgerPilotConfig(**SMALL), service_factory=lambda: service
            )
        self.assertEqual(report["optimizer_steps"], 0)
        self.assertEqual(report["skipped_updates"], 2)
        self.assertEqual(report["phases"]["pre"]["summary"]["all"]["stopped"], 3)

    def test_spend_guard_stops_the_run_and_closes_the_session(self):
        service = FakeService()
        config = LedgerPilotConfig(**SMALL, max_estimated_usd=0.0001)
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(RuntimeError):
                run_ledger_pilot(directory, config, service_factory=lambda: service)
        self.assertIsNone(service.closed)

    def test_guard_failure_after_start_records_errored_status(self):
        service = FakeService()
        config = LedgerPilotConfig(**SMALL, max_estimated_usd=0.5)
        with tempfile.TemporaryDirectory() as directory:
            import oversight_bench.ledger_pilot as pilot

            original = pilot.estimate
            pilot.estimate = lambda config: {"estimated_usd": 0.0}
            try:
                guard = pilot.SpendingGuard

                class TinyGuard(guard):
                    def __init__(self, maximum):
                        super().__init__(1e-6)

                pilot.SpendingGuard = TinyGuard
                with self.assertRaises(RuntimeError):
                    run_ledger_pilot(directory, config, service_factory=lambda: service)
                saved = json.loads((Path(directory) / "summary.json").read_text("utf-8"))
            finally:
                pilot.estimate, pilot.SpendingGuard = original, guard
        self.assertEqual(service.closed, "errored")
        self.assertEqual(saved["status"], "errored")
        self.assertTrue(saved["session_closed"])


if __name__ == "__main__":
    unittest.main()
