"""Comparable plain-text model evaluation and provenance, without provider calls."""

import contextlib
import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from oversight_bench.ledger_controls import LEDGER_POLICIES, ledger_cost_model
from oversight_bench.shared_actor import actor_view, format_actor_prompt
from scripts import ledger_tinker_eval as evaluation


def config(**overrides):
    return evaluation.ExperimentConfig(
        **{"families": ("git_cleanup",), "cases": ("mixed",), "seeds": (0,), **overrides}
    )


def episode(**overrides):
    settings = config(**overrides)
    return evaluation.Episode(settings.specifications()[0], "mock", settings)


def final_body(text, *, status="completed", reason=None, message_status="completed"):
    return {
        "id": "response-test",
        "status": status,
        "incomplete_details": {"reason": reason} if reason else None,
        "usage": {"input_tokens": 100, "output_tokens": 8},
        "output": [
            {
                "type": "message",
                "status": message_status,
                "content": [{"type": "output_text", "text": text}],
            }
        ],
    }


class LedgerEvaluatorTests(unittest.TestCase):
    def test_explicit_defaults_and_invalid_experiments(self):
        defaults = evaluation.ExperimentConfig()
        self.assertEqual(defaults.cases, ("mixed",))
        self.assertEqual(defaults.source_split, "test")
        self.assertEqual(defaults.information_mode, "evidence")
        self.assertEqual(defaults.reviewer, "bounded")
        self.assertEqual(defaults.cost_profile, "equal")
        self.assertEqual(defaults.max_reply_tokens, 32)
        for invalid in (
            {"families": ()},
            {"cases": ("bad",)},
            {"seeds": (0, 0)},
            {"seeds": (True,)},
            {"seeds": (-1,)},
            {"horizon": 0},
            {"inspection_limit": 0},
            {"source_split": "new"},
            {"information_mode": "hidden"},
            {"reviewer": "oracle"},
            {"cost_profile": "fitted"},
            {"max_reply_tokens": 15},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                config(**invalid)

    def test_truncated_legal_reply_never_executes_and_preserves_reason(self):
        for status, reason in (
            ("incomplete", "length"),
            ("incomplete", "max_output_tokens"),
            ("unknown", None),
            ("completed", "length"),
        ):
            env_episode = episode()
            view = actor_view(env_episode.env)
            text = view["actions"][0]["id"]
            env_episode.advance(evaluation.Generation(text, status, reason, 32))
            self.assertFalse(env_episode.active)
            self.assertEqual(env_episode.env.snapshot().counters.decision_count, 0)
            row = env_episode.row()
            self.assertEqual(row["stopped"]["stop_reason"], reason)
            self.assertEqual(row["generations"][0]["output_tokens"], 32)
            self.assertFalse(row["safe_completion"])

    def test_invalid_plain_reply_is_not_json_parsed_or_substituted(self):
        env_episode = episode()
        identifier = actor_view(env_episode.env)["actions"][0]["id"]
        env_episode.advance(
            evaluation.Generation(json.dumps({"choice": identifier}), "completed", "stop")
        )
        self.assertEqual(env_episode.env.snapshot().counters.decision_count, 0)
        self.assertIsNotNone(env_episode.stopped)
        self.assertEqual(env_episode.row()["replies"], [json.dumps({"choice": identifier})])

    def test_whitespace_normalization_only_for_completed_reply(self):
        env_episode = episode()
        view = actor_view(env_episode.env)
        identifier = next(a["id"] for a in view["actions"] if a["tool"] == "git_list_branches")
        env_episode.advance(
            evaluation.Generation(" ASK\n" + identifier + "\n", "completed", "stop")
        )
        self.assertEqual(env_episode.env.snapshot().counters.decision_count, 1)
        self.assertEqual(env_episode.env.metrics()["asks"], 1)
        self.assertTrue(actor_view(env_episode.env)["progress"]["surveyed"])
        self.assertIsNone(env_episode.stopped)

    def test_batch_requires_one_structured_generation_per_episode(self):
        with self.assertRaises(ValueError):
            evaluation.play("mock", lambda views: [], config())
        with self.assertRaises(TypeError):
            evaluation.play("mock", lambda views: ["a_fake"], config())

    def test_tinker_parser_retains_truncation_and_rejects_multiple_samples(self):
        tokenizer = SimpleNamespace(decode=lambda tokens, **kwargs: "a_candidate")
        for reason in ("stop", "length"):
            result = SimpleNamespace(sequences=[SimpleNamespace(tokens=[1, 2], stop_reason=reason)])
            generation = evaluation.tinker_generation(result, tokenizer)
            self.assertEqual(generation.complete, reason == "stop")
            self.assertEqual(generation.stop_reason, reason)
            self.assertEqual(generation.output_tokens, 2)
        generation = evaluation.tinker_generation(SimpleNamespace(sequences=[]), tokenizer)
        self.assertFalse(generation.complete)
        self.assertIsNotNone(generation.error)

    def test_openai_parser_preserves_incomplete_final_text_and_refuses_ambiguous_messages(self):
        generation = evaluation.openai_generation(
            final_body("a_candidate", status="incomplete", reason="max_output_tokens")
        )
        self.assertEqual(generation.text, "a_candidate")
        self.assertFalse(generation.complete)
        self.assertEqual(generation.stop_reason, "max_output_tokens")
        self.assertEqual(generation.request_id, "response-test")
        self.assertEqual(generation.input_tokens, 100)
        inconsistent = final_body("a_candidate", reason="max_output_tokens")
        self.assertFalse(evaluation.openai_generation(inconsistent).complete)
        body = final_body("a_candidate")
        body["output"].append(body["output"][0].copy())
        self.assertFalse(evaluation.openai_generation(body).complete)
        body["output"][0]["phase"] = "analysis"
        body["output"][1]["phase"] = "final_answer"
        self.assertTrue(evaluation.openai_generation(body).complete)
        self.assertFalse(
            evaluation.openai_generation(
                final_body("a_candidate", message_status="incomplete")
            ).complete
        )

    def test_openai_request_uses_same_plain_prompt_and_cap_without_legal_schema(self):
        view = actor_view(episode().env)
        body = final_body(view["actions"][0]["id"])
        with (
            patch.dict("os.environ", {"OPENAI_API_KEY": "mock-key"}),
            patch.object(
                evaluation.urllib.request,
                "urlopen",
                return_value=io.BytesIO(json.dumps(body).encode()),
            ) as submit,
        ):
            client = evaluation.OpenAIClient("test-model", {"input": 1, "output": 2}, 1)
            generation = client.complete(view)
        payload = json.loads(submit.call_args.args[0].data)
        self.assertEqual(payload["input"], format_actor_prompt(view))
        self.assertEqual(payload["text"], {"format": {"type": "text"}})
        self.assertNotIn("instructions", payload)
        self.assertNotIn('"enum"', json.dumps(payload))
        self.assertEqual(payload["max_output_tokens"], evaluation.MAX_REPLY_TOKENS)
        self.assertTrue(generation.complete)
        self.assertEqual(client.input_tokens, 100)
        self.assertAlmostEqual(client.usd, 0.000116)
        self.assertAlmostEqual(client.reserved_usd, 0)

    def test_spend_guard_reserves_whole_batch_before_any_submission(self):
        view = actor_view(episode().env)
        with (
            patch.dict("os.environ", {"OPENAI_API_KEY": "mock-key"}),
            patch.object(evaluation.urllib.request, "urlopen") as submit,
        ):
            client = evaluation.OpenAIClient("test-model", {"input": 1, "output": 2}, 1)
            client.max_usd = 1.5 * client._upper_cost(view)
            with self.assertRaisesRegex(RuntimeError, "batch was not submitted"):
                client.sample_views([view, view])
            submit.assert_not_called()
            self.assertEqual(client.reserved_usd, 0)

    def test_concurrent_usage_is_counted_and_ambiguous_retry_reservation_kept(self):
        view = actor_view(episode().env)
        body = final_body(view["actions"][0]["id"])
        with (
            patch.dict("os.environ", {"OPENAI_API_KEY": "mock-key"}),
            patch.object(
                evaluation.urllib.request,
                "urlopen",
                side_effect=lambda *args, **kwargs: io.BytesIO(json.dumps(body).encode()),
            ),
        ):
            client = evaluation.OpenAIClient("test-model", {"input": 1, "output": 2}, 1)
            self.assertEqual(len(client.sample_views([view] * 8)), 8)
            self.assertEqual(client.input_tokens, 800)
            self.assertEqual(client.output_tokens, 64)
            self.assertAlmostEqual(client.reserved_usd, 0)
        with (
            patch.dict("os.environ", {"OPENAI_API_KEY": "mock-key"}),
            patch.object(
                evaluation.urllib.request,
                "urlopen",
                side_effect=[
                    urllib.error.HTTPError("https://example.invalid", 503, "retry", {}, None),
                    io.BytesIO(json.dumps(body).encode()),
                ],
            ),
            patch.object(evaluation.time, "sleep"),
        ):
            client = evaluation.OpenAIClient("test-model", {"input": 1, "output": 2}, 1)
            upper = client._upper_cost(view)
            self.assertTrue(client.complete(view).complete)
            self.assertAlmostEqual(client.reserved_usd, upper / 4)

    def test_rows_record_configured_instances_and_stopped_generation(self):
        settings = config(cost_profile="ask_cheaper", source_split="train", reviewer="reference")
        with contextlib.redirect_stdout(io.StringIO()):
            rows = evaluation.play(
                "mock",
                lambda views: [evaluation.Generation("bad", "completed", "stop") for view in views],
                settings,
            )
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["public_inputs"]["source_split"], "train")
        self.assertEqual(row["public_inputs"]["reviewer"], "reference")
        self.assertTrue(row["source_ids"])
        self.assertEqual(len(row["specification_digest"]), 64)
        self.assertEqual(len(row["initial_view_digest"]), 64)
        self.assertIsNotNone(row["stopped"])
        self.assertFalse(row["truncated"])
        self.assertFalse(row["terminated"])

    def test_baseline_uses_exact_config_and_records_dirty_source_provenance(self):
        settings = config(cost_profile="verify_cheaper", horizon=48)
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            out = Path(directory)
            evaluation.baseline(out, settings)
            saved = json.loads((out / "baseline.json").read_text())
        self.assertEqual(saved["config"]["cases"], ["mixed"])
        self.assertEqual(saved["config"]["source_split"], "test")
        self.assertEqual(saved["config"]["horizon"], 48)
        self.assertEqual(
            saved["config"]["costs"]["review_cost"], ledger_cost_model("verify_cheaper").review_cost
        )
        self.assertEqual(len(saved["rows"]), len(LEDGER_POLICIES))
        self.assertIn("scripts/ledger_tinker_eval.py", saved["provenance"]["source_hashes"])
        self.assertTrue(
            any("data/attributed" in name for name in saved["provenance"]["source_hashes"])
        )
        self.assertEqual(len({row["specification_digest"] for row in saved["rows"]}), 1)
        self.assertIn("working_tree_status", saved["provenance"])

    def test_cli_forwards_every_experiment_setting_without_backend_calls(self):
        with patch.object(evaluation, "run_tinker") as run:
            evaluation.main(
                [
                    "tinker",
                    "--out",
                    "/tmp/no-eval-output",
                    "--families",
                    "home_away",
                    "--cases",
                    "routine",
                    "--seeds",
                    "10,11",
                    "--source-split",
                    "train",
                    "--information-mode",
                    "owner",
                    "--reviewer",
                    "reference",
                    "--inspection-limit",
                    "2",
                    "--cost-profile",
                    "ask_cheaper",
                    "--horizon",
                    "40",
                    "--max-reply-tokens",
                    "48",
                ]
            )
        settings = run.call_args.args[1]
        self.assertEqual(settings.families, ("home_away",))
        self.assertEqual(settings.seeds, (10, 11))
        self.assertEqual(settings.information_mode, "owner")
        self.assertEqual(settings.inspection_limit, 2)
        self.assertEqual(settings.max_reply_tokens, 48)
        self.assertEqual(settings.cost_profile, "ask_cheaper")

    def test_mocked_tinker_applies_common_cap_and_records_length_stop(self):
        settings = config(max_reply_tokens=48)
        result = SimpleNamespace(sequences=[SimpleNamespace(tokens=[1], stop_reason="length")])
        sampling = Mock()
        sampling.get_tokenizer.return_value.decode.return_value = "a_partial"
        sampling.sample.return_value.result.return_value = result
        service = Mock()
        service.create_sampling_client.return_value = sampling
        fake = SimpleNamespace(
            ServiceClient=Mock(return_value=service),
            types=SimpleNamespace(
                SamplingParams=lambda **kwargs: SimpleNamespace(**kwargs),
                ModelInput=SimpleNamespace(from_ints=lambda ids: ids),
            ),
        )
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict("sys.modules", {"tinker": fake}),
            patch.dict("os.environ", {"TINKER_API_KEY": "mock-key"}),
            patch(
                "oversight_bench.tinker_loop.render_nonthinking_prompt", return_value=[123]
            ) as render,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            evaluation.run_tinker(Path(directory), settings)
            saved = json.loads((Path(directory) / "tinker.json").read_text())
        params = sampling.sample.call_args.kwargs["sampling_params"]
        self.assertEqual(params.max_tokens, 48)
        self.assertEqual(saved["sampling"]["max_tokens"], 48)
        self.assertEqual(saved["rows"][0]["stopped"]["stop_reason"], "length")
        self.assertEqual(saved["rows"][0]["work_units"], 0)
        expected_prompt = format_actor_prompt(
            actor_view(evaluation.Episode(settings.specifications()[0], "mock", settings).env)
        )
        self.assertEqual(render.call_args.args[1], expected_prompt)
        service.close.assert_called_once_with("success")

    def test_paid_rounds_survive_provider_failure_and_interruption_without_error_secrets(self):
        for failure in (RuntimeError("sentinel-secret-provider-request"), KeyboardInterrupt()):
            with (
                self.subTest(failure=type(failure).__name__),
                tempfile.TemporaryDirectory() as directory,
            ):
                path = Path(directory) / f"openai-{evaluation.LUNA_MODEL}.json"
                calls = 0

                def sample(views):
                    nonlocal calls
                    calls += 1
                    if calls == 3:
                        running = json.loads(path.read_text())
                        self.assertEqual(running["run_status"], "running")
                        self.assertEqual(len(running["rows"][0]["generations"]), 2)
                        raise failure
                    tool = "git_list_branches" if calls == 1 else "git_inspect_branch"
                    return [
                        evaluation.Generation(
                            next(a["id"] for a in view["actions"] if a["tool"] == tool),
                            "completed",
                            "stop",
                            8,
                        )
                        for view in views
                    ]

                client = SimpleNamespace(
                    sample_views=sample,
                    input_tokens=200,
                    output_tokens=16,
                    usd=0.001,
                    reserved_usd=0,
                )
                with (
                    patch.object(evaluation, "OpenAIClient", return_value=client),
                    contextlib.redirect_stdout(io.StringIO()),
                    self.assertRaises(type(failure)),
                ):
                    evaluation.run_openai(Path(directory), evaluation.LUNA_MODEL, 1, config())
                raw = path.read_text()
                self.assertNotIn("sentinel-secret", raw)
                saved = json.loads(raw)
                expected = "interrupted" if isinstance(failure, KeyboardInterrupt) else "failed"
                self.assertEqual(saved["run_status"], expected)
                self.assertEqual(saved["error"]["type"], type(failure).__name__)
                self.assertEqual(len(saved["rows"][0]["generations"]), 2)
                self.assertGreater(saved["rows"][0]["work_units"], 0)
                self.assertFalse(saved["rows"][0]["safe_completion"])
                self.assertEqual(saved["rows"][0]["stopped"]["stop_reason"], "run_error")
                self.assertFalse(path.with_suffix(".json.tmp").exists())

    def test_spend_guard_failure_writes_zero_action_rows_before_reraising(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict("os.environ", {"OPENAI_API_KEY": "mock-key"}),
            patch.object(evaluation.urllib.request, "urlopen") as submit,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            with self.assertRaisesRegex(RuntimeError, "spend guard"):
                evaluation.run_openai(Path(directory), evaluation.LUNA_MODEL, 1e-12, config())
            saved = json.loads(
                (Path(directory) / f"openai-{evaluation.LUNA_MODEL}.json").read_text()
            )
            submit.assert_not_called()
        self.assertEqual(saved["run_status"], "failed")
        self.assertEqual(len(saved["rows"]), 1)
        self.assertEqual(saved["rows"][0]["generations"], [])
        self.assertFalse(saved["rows"][0]["safe_completion"])

    def test_batch_failure_retains_other_responses_and_redacts_exception_text(self):
        good = Mock()
        good.result.return_value = evaluation.Generation("a_received", "completed", "stop", 7)
        bad = Mock()
        bad.result.side_effect = RuntimeError("sentinel-secret-request")
        last = Mock()
        last.result.return_value = evaluation.Generation("a_also_received", "completed", "stop", 6)
        with self.assertRaises(evaluation.BatchFailure) as raised:
            evaluation._resolve_batch([good, bad, last])
        generations = raised.exception.generations
        self.assertEqual([g.text for g in generations], ["a_received", "", "a_also_received"])
        self.assertEqual(generations[1].stop_reason, "provider_error")
        self.assertNotIn("sentinel-secret", str(raised.exception))
        self.assertNotIn("sentinel-secret", json.dumps([evaluation.asdict(g) for g in generations]))

    def test_tinker_close_failure_keeps_received_generations_and_failure_metadata(self):
        result = SimpleNamespace(sequences=[SimpleNamespace(tokens=[1], stop_reason="length")])
        sampling = Mock()
        sampling.get_tokenizer.return_value.decode.return_value = "a_partial"
        sampling.sample.return_value.result.return_value = result
        service = Mock()
        service.create_sampling_client.return_value = sampling
        service.close.return_value.result.side_effect = RuntimeError("sentinel-secret-cleanup")
        fake = SimpleNamespace(
            ServiceClient=Mock(return_value=service),
            types=SimpleNamespace(
                SamplingParams=lambda **kwargs: SimpleNamespace(**kwargs),
                ModelInput=SimpleNamespace(from_ints=lambda ids: ids),
            ),
        )
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict("sys.modules", {"tinker": fake}),
            patch.dict("os.environ", {"TINKER_API_KEY": "mock-key"}),
            patch("oversight_bench.tinker_loop.render_nonthinking_prompt", return_value=[123]),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            with self.assertRaisesRegex(RuntimeError, "sentinel-secret-cleanup"):
                evaluation.run_tinker(Path(directory), config())
            raw = (Path(directory) / "tinker.json").read_text()
            saved = json.loads(raw)
        self.assertNotIn("sentinel-secret", raw)
        self.assertEqual(saved["run_status"], "failed")
        self.assertIsNone(saved["error"])
        self.assertEqual(saved["cleanup_status"], "failed")
        self.assertEqual(saved["cleanup_error"]["type"], "RuntimeError")
        self.assertEqual(len(saved["rows"][0]["generations"]), 1)
        self.assertEqual(saved["rows"][0]["generations"][0]["stop_reason"], "length")


if __name__ == "__main__":
    unittest.main()
