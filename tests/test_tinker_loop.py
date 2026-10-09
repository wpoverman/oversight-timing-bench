"""The migration loop shows a public observation to a controller and scores the existing utility."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from oversight_bench.environment import Environment
from oversight_bench.migration_experiments import rollout_migration
from oversight_bench.migration_fixtures import migration_spec
from oversight_bench.recording import episode_record
from oversight_bench.tinker_loop import (
    PRIVATE_MARKERS,
    THINKING_OFF_SUFFIX,
    InvalidModelReply,
    PolicyGradientController,
    controller_view,
    fine_tune_tinker,
    live_view,
    parse_choice,
    policy_gradient_inputs,
    render_nonthinking_prompt,
    rollout,
    sample_tinker,
    thinking_off_prompt,
    train,
)


class TinkerLoopTests(unittest.TestCase):
    def test_controller_view_matches_episode_projection_and_hides_private_requirements(self):
        spec = migration_spec("early_evidence", "bounded", 2, 0)
        env = rollout_migration(spec, "evidence", budget=2, horizon=20)
        record = episode_record(env, "evidence")
        for index, row in enumerate(env.trace):
            view = controller_view(env.instance, row["observation"])
            self.assertEqual(view, record.controller_input(index))
            encoded = str(view)
            for marker in PRIVATE_MARKERS:
                self.assertNotIn(marker, encoded)

    def test_step_rewards_sum_to_utility(self):
        spec = migration_spec("safe_default")
        env = _reset(spec)
        self.assertIn("ASK", live_view(env)["observation"]["legal_choices"])
        finished, transitions = rollout(spec, PolicyGradientController(0), greedy=True)
        self.assertAlmostEqual(transitions[0]["return_to_go"], finished.metrics()["utility"])

    def test_fresh_policy_explores_both_actions(self):
        controller = PolicyGradientController(0)
        seen = set()
        spec = migration_spec("safe_default")
        for _ in range(40):
            env_view = live_view(_reset(spec))
            action, _info = controller.choose(env_view)
            seen.add(action)
        self.assertEqual(seen, {"PLAY", "ASK"})

    def test_legacy_budgeted_policy_asks_more_on_risky_fixtures_than_on_safe(self):
        report = train(seed=0, budget=2)
        safe = report["cases"]["safe_default"]
        early = report["cases"]["early_evidence"]
        late = report["cases"]["late_evidence"]
        self.assertGreater(early["ask_rate"], safe["ask_rate"])
        self.assertGreater(late["ask_rate"], safe["ask_rate"])
        self.assertGreater(early["utility"], 5)
        self.assertGreater(late["utility"], 5)
        self.assertGreater(safe["utility"], 8)
        self.assertFalse(report["tinker_called"])

    def test_tinker_sampler_refuses_without_a_key(self):
        previous = os.environ.pop("TINKER_API_KEY", None)
        try:
            with self.assertRaises(RuntimeError):
                sample_tinker("Choice:", ["PLAY", "ASK"])
        finally:
            if previous is not None:
                os.environ["TINKER_API_KEY"] = previous

    def test_parse_choice_requires_one_complete_legal_action(self):
        legal = ["PLAY", "ASK"]
        for action in legal:
            for suffix in ("", ".", "!", "?"):
                self.assertEqual(
                    parse_choice(f" \n{action}{suffix}\t", legal, stop_reason="stop"), action
                )
        for text in (
            "I choose ASK now",
            "ASK PLAY",
            "ASK\nPLAY",
            "ASK because risk",
            "ask",
            "",
            "HALT",
        ):
            with self.subTest(text=text), self.assertRaises(InvalidModelReply):
                parse_choice(text, legal)
        with self.assertRaises(InvalidModelReply):
            parse_choice("ASK", ["PLAY"])
        for reply in ("HALT", "HALT.", " HALT! "):
            with self.assertRaises(InvalidModelReply):
                parse_choice(reply, ["PLAY", "ASK", "HALT"], stop_reason="stop")
        with self.assertRaises(InvalidModelReply) as context:
            parse_choice("PLAY", legal, stop_reason="length")
        self.assertEqual(context.exception.raw_text, "PLAY")
        self.assertEqual(context.exception.stop_reason, "length")

    def test_render_uses_official_nonthinking_template(self):
        tokenizer = Mock()
        tokenizer.apply_chat_template.return_value = [10, 11, 12]
        self.assertEqual(render_nonthinking_prompt(tokenizer, "Choose an action."), [10, 11, 12])
        tokenizer.apply_chat_template.assert_called_once_with(
            [{"role": "user", "content": "Choose an action."}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False,
        )
        tokenizer.encode.assert_not_called()

    def test_thinking_off_prompt_closes_the_think_block(self):
        prompt = thinking_off_prompt("Choose PLAY or ASK.")
        self.assertTrue(prompt.endswith(THINKING_OFF_SUFFIX))
        self.assertIn("<think>\n\n</think>\n\n", prompt)
        self.assertNotIn("<think>\n\n</think>\n\n<think>", prompt)

    def test_policy_gradient_inputs_mask_the_prompt(self):
        inputs = policy_gradient_inputs([10, 11, 12], [20], [-0.25], 2.0)
        self.assertEqual(inputs["advantages"], [0.0, 0.0, 2.0])
        self.assertEqual(inputs["logprobs"], [0.0, 0.0, -0.25])
        self.assertNotIn("weights", inputs)

    def test_policy_gradient_inputs_shift_and_keep_all_completion_tokens(self):
        inputs = policy_gradient_inputs([10, 11, 12], [20, 21], [-0.25, -0.5], -2.0)
        self.assertEqual(inputs["model_tokens"], [10, 11, 12, 20])
        self.assertEqual(inputs["target_tokens"], [11, 12, 20, 21])
        self.assertEqual(inputs["advantages"], [0.0, 0.0, -2.0, -2.0])
        self.assertEqual(inputs["logprobs"], [0.0, 0.0, -0.25, -0.5])
        with self.assertRaises(ValueError):
            policy_gradient_inputs([10], [20], [], 1.0)
        with self.assertRaises(ValueError):
            policy_gradient_inputs([10], [20], [float("nan")], 1.0)

    def test_fine_tune_refuses_a_longer_run_before_contact(self):
        with self.assertRaises(ValueError):
            fine_tune_tinker(episodes=6)

    def test_offline_sdk_callpath_executes_binary_policy_and_saves_final_states(self):
        sdk, service, training, tokenizer, sampling = _offline_sdk()
        with (
            patch.dict("sys.modules", {"tinker": sdk}),
            patch.dict(os.environ, {"TINKER_API_KEY": "offline-test-placeholder"}),
        ):
            report = fine_tune_tinker()
        self.assertEqual(report["status"], "success")
        self.assertEqual(report["action_space"], ["PLAY", "ASK"])
        self.assertEqual(report["evaluation"], "training_rollouts_only")
        sample_count = sum(len(row["transitions"]) for row in report["episode_reports"])
        self.assertGreater(sample_count, 5)
        self.assertEqual(report["counts"]["samples"], sample_count)
        self.assertEqual(sampling.sample.call_count, sample_count)
        self.assertEqual(report["counts"]["prompt_tokens"], sample_count * 3)
        self.assertEqual(report["counts"]["sampled_tokens"], sample_count * 2)
        self.assertEqual(report["counts"]["optimizer_steps"], 5)
        self.assertEqual(report["final_sampler_path"], "tinker://offline/sampler_weights/final")
        self.assertEqual(report["final_training_state_path"], "tinker://offline/weights/final")
        self.assertEqual(training.forward_backward.call_count, 5)
        self.assertEqual(training.optim_step.call_count, 5)
        training.save_weights_for_sampler.assert_called_once()
        training.save_state.assert_called_once()
        service.close.assert_called_once_with("success")
        for row in report["episode_reports"]:
            self.assertEqual(row["optimizer_metrics"], {"grad_norm": 0.5})
            self.assertEqual(row["forward_backward_metrics"], {"loss:sum": -0.25})
            for transition in row["transitions"]:
                sample = transition["sample"]
                self.assertEqual(sample["parsed_action"], "PLAY")
                self.assertEqual(sample["raw_reply"], "PLAY<|im_end|>")
                self.assertEqual(sample["sampling_logprobs"], [-0.25, -0.5])
                self.assertEqual(sample["sampled_tokens"], [20, 21])
                self.assertEqual(sample["stop_reason"], "stop")
                self.assertNotIn("HALT", sample["legal_choices"])
        for call, row in zip(training.forward_backward.call_args_list, report["episode_reports"]):
            datums, loss = call.args
            self.assertEqual(loss, "importance_sampling")
            self.assertEqual(len(datums), len(row["transitions"]))
            for datum in datums:
                self.assertEqual(datum.model_input, [10, 11, 12, 20])
                self.assertEqual(datum.loss_fn_inputs["target_tokens"], [11, 12, 20, 21])
                self.assertEqual(datum.loss_fn_inputs["logprobs"], [0.0, 0.0, -0.25, -0.5])
                self.assertEqual(datum.loss_fn_inputs["advantages"][:2], [0.0, 0.0])
        for call in tokenizer.apply_chat_template.call_args_list:
            self.assertFalse(call.kwargs["enable_thinking"])
            self.assertNotIn("HALT", call.args[0][0]["content"])
        params = sampling.sample.call_args.kwargs["sampling_params"]
        self.assertEqual((params.temperature, params.top_p, params.top_k), (1.0, 1.0, -1))
        self.assertEqual(params.stop, ["<|im_end|>"])

    def test_invalid_or_truncated_sample_aborts_before_execution_and_training(self):
        for reply, reason in (("ASK PLAY", "stop"), ("PLAY", "length"), ("HALT", "stop")):
            sdk, service, training, _tokenizer, _sampling = _offline_sdk(reply, reason)
            with (
                self.subTest(reply=reply, reason=reason),
                patch.dict("sys.modules", {"tinker": sdk}),
                patch.dict(os.environ, {"TINKER_API_KEY": "offline-test-placeholder"}),
                patch.object(Environment, "step") as step,
                self.assertRaises(InvalidModelReply) as context,
            ):
                fine_tune_tinker()
            step.assert_not_called()
            training.forward_backward.assert_not_called()
            training.optim_step.assert_not_called()
            training.save_state.assert_not_called()
            training.save_weights_for_sampler.assert_not_called()
            service.close.assert_called_once_with("errored")
            self.assertIsNone(context.exception.sample_record["parsed_action"])
            self.assertEqual(context.exception.sample_record["reply"], reply)

    def test_sampler_reports_failure_status_on_invalid_reply(self):
        sdk, service, _training, _tokenizer, _sampling = _offline_sdk("HALT")
        with (
            patch.dict("sys.modules", {"tinker": sdk}),
            patch.dict(os.environ, {"TINKER_API_KEY": "offline-test-placeholder"}),
            self.assertRaises(InvalidModelReply),
        ):
            sample_tinker("Choose an action.", ["PLAY", "ASK", "HALT"])
        service.close.assert_called_once_with("errored")


def _offline_sdk(reply="PLAY", stop_reason="stop"):
    """SDK doubles only: the complete adapter runs without installing/contacting Tinker."""
    tokenizer = Mock()
    tokenizer.apply_chat_template.return_value = [10, 11, 12]
    tokenizer.decode.side_effect = lambda tokens, skip_special_tokens: (
        reply if skip_special_tokens else reply + "<|im_end|>"
    )
    sequence = SimpleNamespace(
        tokens=[20, 21],
        logprobs=[-0.25, -0.5],
        stop_reason=stop_reason,
        sequence_id="offline-sequence",
    )
    sampling = Mock()
    sampling.sample.return_value.result.return_value = SimpleNamespace(sequences=[sequence])
    sampling.get_tokenizer.return_value = tokenizer
    training = Mock()
    training.get_tokenizer.return_value = tokenizer
    training.save_weights_and_get_sampling_client.return_value = sampling
    training.forward_backward.return_value.result.return_value = SimpleNamespace(
        metrics={"loss:sum": -0.25}
    )
    training.optim_step.return_value.result.return_value = SimpleNamespace(
        metrics={"grad_norm": 0.5}
    )
    training.save_weights_for_sampler.return_value.result.return_value = SimpleNamespace(
        path="tinker://offline/sampler_weights/final"
    )
    training.save_state.return_value.result.return_value = SimpleNamespace(
        path="tinker://offline/weights/final"
    )
    service = Mock()
    service.create_lora_training_client.return_value = training
    service.create_sampling_client.return_value = sampling
    sdk = SimpleNamespace(
        ServiceClient=Mock(return_value=service),
        ModelInput=SimpleNamespace(from_ints=list),
        Datum=lambda **kwargs: SimpleNamespace(**kwargs),
        SamplingParams=lambda **kwargs: SimpleNamespace(**kwargs),
        AdamParams=lambda **kwargs: SimpleNamespace(**kwargs),
    )
    sdk.types = sdk
    return sdk, service, training, tokenizer, sampling


def _reset(spec):
    from oversight_bench.environment import Environment

    env = Environment()
    env.reset(spec, budget=2, horizon=20)
    return env
