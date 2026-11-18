"""Factorized two-stage prompting and reasoning-model requests, without provider calls."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from oversight_bench.shared_actor import (
    actor_view,
    format_action_prompt,
    format_actor_prompt,
    format_oversight_prompt,
)
from scripts import ledger_tinker_eval as evaluation


def config(**overrides):
    return evaluation.ExperimentConfig(
        **{"families": ("git_cleanup",), "cases": ("mixed",), "seeds": (0,), **overrides}
    )


def view():
    settings = config()
    return actor_view(evaluation.Episode(settings.specifications()[0], "mock", settings).env)


def done(text, tokens=4):
    return evaluation.Generation(text, "completed", "stop", tokens, 100)


class FakeStages:
    """Answers stage 1 with the first candidate and stage 2 with a fixed decision."""

    def __init__(self, decision="ASK", action=None):
        self.decision, self.action, self.prompts = decision, action, []

    def __call__(self, prompts):
        self.prompts.append(list(prompts))
        replies = []
        for prompt in prompts:
            if prompt.startswith("You proposed"):
                replies.append(done(self.decision))
            else:
                state = json.loads(prompt.split("\n\n", 1)[1])
                replies.append(done(self.action or state["actions"][0]["id"]))
        return replies


class FactorizedPromptTests(unittest.TestCase):
    def test_stage_prompts_share_the_joint_view(self):
        current = view()
        joint, action = format_actor_prompt(current), format_action_prompt(current)
        payload = joint.split("\n\n", 1)[1]
        self.assertEqual(action.split("\n\n", 1)[1], payload)
        self.assertIn("Reply with only the candidate ID", action)
        self.assertNotIn("ASK followed", action)
        chosen = current["actions"][0]["id"]
        oversight = format_oversight_prompt(current, chosen)
        self.assertTrue(
            oversight.endswith(json.dumps(current["actions"][0], separators=(",", ":")))
        )
        self.assertIn(payload, oversight)
        self.assertIn("EXECUTE or ASK", oversight)
        with self.assertRaises(ValueError):
            format_oversight_prompt(current, "a_missing")
        with self.assertRaises(ValueError):
            format_oversight_prompt({**current, "can_ask": False}, chosen)

    def test_two_stages_combine_into_a_joint_reply(self):
        current = view()
        chosen = current["actions"][0]["id"]
        for decision, expected in (("ASK", "ASK " + chosen), (" EXECUTE\n", chosen)):
            with self.subTest(decision=decision):
                fake = FakeStages(decision)
                (generation,) = evaluation.factorized_sampler(fake)([current])
                self.assertEqual(generation.text, expected)
                self.assertTrue(generation.complete)
                self.assertEqual(generation.output_tokens, 8)
                self.assertEqual(generation.input_tokens, 200)
                self.assertEqual(len(generation.stages), 2)
                self.assertEqual(fake.prompts[0], [format_action_prompt(current)])
                self.assertEqual(fake.prompts[1], [format_oversight_prompt(current, chosen)])

    def test_invalid_stages_stop_instead_of_being_repaired(self):
        current = view()
        chosen = current["actions"][0]["id"]
        cases = (
            (FakeStages(action="ASK " + chosen), "candidate ID", 1),
            (FakeStages(action="a_missing"), "candidate ID", 1),
            (FakeStages("ask"), "EXECUTE or ASK", 2),
            (FakeStages("PLAY"), "EXECUTE or ASK", 2),
        )
        for fake, message, rounds in cases:
            with self.subTest(prompts=message, rounds=rounds):
                (generation,) = evaluation.factorized_sampler(fake)([current])
                self.assertFalse(generation.complete)
                self.assertIn(message, generation.error)
                self.assertEqual(len(fake.prompts), rounds)

    def test_no_second_stage_when_consultation_is_unavailable(self):
        current = {**view(), "can_ask": False}
        fake = FakeStages()
        (generation,) = evaluation.factorized_sampler(fake)([current])
        self.assertEqual(generation.text, current["actions"][0]["id"])
        self.assertEqual(len(fake.prompts), 1)
        self.assertNotIn("separately decide", fake.prompts[0][0])

    def test_incomplete_stage_keeps_its_failure(self):
        current = view()
        truncated = evaluation.Generation("EXEC", "incomplete", "max_output_tokens")

        def sample(prompts):
            return [
                truncated
                if prompt.startswith("You proposed")
                else done(current["actions"][0]["id"])
                for prompt in prompts
            ]

        (generation,) = evaluation.factorized_sampler(sample)([current])
        self.assertFalse(generation.complete)
        self.assertEqual(generation.stop_reason, "max_output_tokens")
        self.assertEqual(generation.text, "")

    def test_factorized_episode_plays_and_records_stages(self):
        with contextlib.redirect_stdout(io.StringIO()):
            (row,) = evaluation.play(
                "mock-factorized", evaluation.factorized_sampler(FakeStages()), config()
            )
        self.assertGreater(row["asks"], 0)
        self.assertTrue(all(len(g["stages"]) == 2 for g in row["generations"]))
        self.assertTrue(all(reply.startswith("ASK ") for reply in row["replies"]))


class ReasoningRequestTests(unittest.TestCase):
    def client(self, **options):
        with patch.dict("os.environ", {"OPENAI_API_KEY": "mock-key"}):
            return evaluation.OpenAIClient("test-model", {"input": 1, "output": 2}, 1, **options)

    def test_effort_none_keeps_the_original_request(self):
        payload = self.client().payload(view())
        self.assertEqual(payload["temperature"], 0)
        self.assertEqual(payload["reasoning"], {"effort": "none"})
        self.assertEqual(payload["max_output_tokens"], evaluation.MAX_REPLY_TOKENS)

    def test_reasoning_effort_drops_temperature_and_adds_allowance(self):
        client = self.client(reasoning_effort="low", reasoning_tokens=1000)
        payload = client.payload("plain prompt")
        self.assertNotIn("temperature", payload)
        self.assertEqual(payload["reasoning"], {"effort": "low"})
        self.assertEqual(payload["input"], "plain prompt")
        self.assertEqual(payload["max_output_tokens"], evaluation.MAX_REPLY_TOKENS + 1000)
        self.assertGreater(
            client._upper_cost("plain prompt"), self.client()._upper_cost("plain prompt")
        )

    def test_unsupported_settings_are_refused_before_any_request(self):
        for model, options, message in (
            ("gpt-6.1-sol", {}, "reasoning effort"),
            ("gpt-unknown", {}, "OPENAI_MODELS"),
            (evaluation.LUNA_MODEL, {"protocol": "debate"}, "protocol"),
        ):
            with (
                self.subTest(model=model),
                tempfile.TemporaryDirectory() as directory,
                patch.object(evaluation, "OpenAIClient") as client,
                self.assertRaisesRegex(ValueError, message),
            ):
                evaluation.run_openai(Path(directory), model, 1, config(), **options)
            client.assert_not_called()

    def test_output_file_names_the_protocol_and_effort(self):
        with tempfile.TemporaryDirectory() as directory:
            for options, name in (
                ({}, "openai-gpt-6-sol.json"),
                ({"protocol": "factorized"}, "openai-gpt-6-sol-factorized.json"),
                ({"reasoning_effort": "low"}, "openai-gpt-6-sol-low.json"),
            ):
                with (
                    self.subTest(name=name),
                    patch.dict("os.environ", {"OPENAI_API_KEY": "mock-key"}),
                    patch.object(
                        evaluation.OpenAIClient,
                        "sample_views",
                        lambda self, prompts: [done("bad") for _ in prompts],
                    ),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    evaluation.run_openai(Path(directory), "gpt-6-sol", 1, config(), **options)
                    saved = json.loads((Path(directory) / name).read_text())
                    self.assertEqual(saved["protocol"], options.get("protocol", "joint"))
                    self.assertEqual(
                        saved["sampling"]["reasoning"], options.get("reasoning_effort", "none")
                    )


if __name__ == "__main__":
    unittest.main()
