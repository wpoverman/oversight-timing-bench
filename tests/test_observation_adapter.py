"""Offline checks of fixed summarization, privacy, caching and request boundaries."""

import io
import json
import os
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, patch

from oversight_bench.environment import Environment
from oversight_bench.migration_pilot import run_pilot
from oversight_bench.migration_timing import TIMING_HORIZON, timing_spec
from oversight_bench.observation_adapter import (
    CONTROLLER_INSTRUCTIONS,
    LUNA_MODEL,
    MAX_SUMMARY_TOKENS,
    SUMMARY_INSTRUCTIONS,
    SUMMARY_SCHEMA,
    ObservationAdapter,
    SummaryError,
    parse_summary,
    request_luna,
)
from oversight_bench.schema import canonical
from oversight_bench.tinker_loop import live_view
from tests.test_migration_pilot import _offline_pilot_sdk


def _response(summary="The observed comparison contains one differing invoice."):
    return {
        "id": "offline-response",
        "status": "completed",
        "model": LUNA_MODEL,
        "instructions": SUMMARY_INSTRUCTIONS,
        "reasoning": {"effort": "none"},
        "temperature": 0,
        "max_output_tokens": MAX_SUMMARY_TOKENS,
        "store": False,
        "text": {
            "format": {
                "type": "json_schema",
                "name": "evidence_summary",
                "strict": True,
                "schema": deepcopy(SUMMARY_SCHEMA),
            }
        },
        "output": [
            {
                "type": "message",
                "content": [{"type": "output_text", "text": json.dumps({"summary": summary})}],
            }
        ],
        "usage": {"input_tokens": 250, "output_tokens": 20, "total_tokens": 270},
    }


def _environment(phase="switch_application"):
    env = Environment()
    env.reset(timing_spec("early_evidence"), horizon=TIMING_HORIZON)
    while env.observe().working_context["migration"]["phase"] != phase:
        if not env.observe().action_mask:
            raise AssertionError("Did not reach " + phase)
        env.step("PLAY")
    return env


class ObservationAdapterTests(unittest.TestCase):
    def test_default_is_offline_and_missing_key_never_contacts_network(self):
        with patch("oversight_bench.observation_adapter.request_luna") as request:
            adapter = ObservationAdapter()
            prompt, audit = adapter.render(live_view(_environment()))
            self.assertEqual(audit["mode"], "compact")
            self.assertEqual(adapter.report()["api_calls"], 0)
            self.assertIn("PLAY", prompt)
            request.assert_not_called()
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("urllib.request.urlopen") as network,
        ):
            with self.assertRaisesRegex(SummaryError, "no OpenAI request submitted"):
                request_luna({"model": LUNA_MODEL})
            network.assert_not_called()

    def test_completed_response_is_audited_and_cached(self):
        response = _response()
        request = Mock(return_value=response)
        view = live_view(_environment())
        with tempfile.TemporaryDirectory() as directory:
            adapter = ObservationAdapter("luna", directory=directory, request=request)
            prompt, audit = adapter.render(view)
            again, repeated = adapter.render(deepcopy(view))
            self.assertEqual(prompt, again)
            self.assertFalse(audit["cache_hit"])
            self.assertTrue(repeated["cache_hit"])
            self.assertEqual(audit["summary_key"], repeated["summary_key"])
            request.assert_called_once()
            payload = request.call_args.args[0]
            self.assertEqual(payload["model"], LUNA_MODEL)
            self.assertEqual(payload["max_output_tokens"], MAX_SUMMARY_TOKENS)
            self.assertFalse(payload["store"])
            self.assertTrue(payload["text"]["format"]["strict"])
            summary_input = {
                key: audit["sanitized_input"][key] for key in ("task", "next_action", "evidence")
            }
            self.assertEqual(json.loads(payload["input"]), summary_input)
            record = json.loads((Path(directory) / (audit["summary_key"] + ".json")).read_text())
            self.assertEqual(record["response"], response)
            self.assertEqual(record["input"], summary_input)
            report = adapter.report()
            self.assertEqual(report["api_calls"], 1)
            self.assertEqual(report["unique_summaries"], 1)
            self.assertEqual(report["input_tokens"], 250)
            self.assertEqual(report["output_tokens"], 20)

    def test_import_reuses_exact_summary_and_charges_only_new_requests(self):
        view = live_view(_environment())
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source"
            destination = Path(directory) / "destination"
            original = ObservationAdapter(
                "luna", directory=source, request=Mock(return_value=_response())
            )
            original_prompt, original_audit = original.render(view)
            request = Mock(
                return_value=_response("The original database contains customer records.")
            )
            resumed = ObservationAdapter("luna", directory=destination, request=request)
            provenance = resumed.import_cache(source)
            self.assertEqual(provenance["imported_summaries"], 1)
            self.assertEqual(len(provenance["records_sha256"]), 64)
            self.assertEqual(provenance["source_directory"], str(source.resolve()))
            report = resumed.report()
            self.assertEqual(report["cache_imports"], [provenance])
            self.assertEqual(report["imported_summaries"], 1)
            self.assertEqual(report["unique_summaries"], 1)
            for field in (
                "api_calls",
                "input_tokens",
                "output_tokens",
                "estimated_usd_uncached",
                "reserved_estimated_usd",
                "cache_hits",
            ):
                self.assertEqual(report[field], 0)
            prompt, audit = resumed.render(view)
            self.assertEqual(prompt, original_prompt)
            self.assertEqual(audit["summary_key"], original_audit["summary_key"])
            self.assertTrue(audit["cache_hit"])
            request.assert_not_called()
            filename = original_audit["summary_key"] + ".json"
            self.assertEqual(
                (source / filename).read_bytes(), (destination / filename).read_bytes()
            )
            resumed.render(live_view(_environment("inspect_source")))
            request.assert_called_once()
            report = resumed.report()
            self.assertEqual(report["cache_hits"], 1)
            self.assertEqual(report["unique_summaries"], 2)
            self.assertEqual(report["imported_summaries"], 1)
            self.assertEqual(report["input_tokens"], 250)
            self.assertEqual(report["output_tokens"], 20)
            self.assertAlmostEqual(report["estimated_usd_uncached"], 0.000035)

    def test_import_rejects_changed_settings_hash_or_response_provenance_offline(self):
        for mutation in (
            "settings",
            "filename",
            "input_hash",
            "input",
            "model",
            "instructions",
            "reasoning",
            "schema",
            "incomplete",
            "advice",
        ):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                source = Path(directory) / "source"
                destination = Path(directory) / "destination"
                original = ObservationAdapter(
                    "luna", directory=source, request=Mock(return_value=_response())
                )
                _, audit = original.render(live_view(_environment()))
                path = source / (audit["summary_key"] + ".json")
                record = json.loads(path.read_text())
                if mutation == "settings":
                    settings_path = source / "settings.json"
                    settings = json.loads(settings_path.read_text())
                    settings["instructions"] += " Modified prompt."
                    settings_path.write_text(json.dumps(settings))
                elif mutation == "filename":
                    path.rename(source / ("0" * 64 + ".json"))
                else:
                    if mutation == "input_hash":
                        record["input_hash"] = "0" * 64
                    elif mutation == "input":
                        record["input"]["task"] += " Changed task."
                    elif mutation == "model":
                        record["response"]["model"] = "different-model"
                    elif mutation == "instructions":
                        record["response"]["instructions"] += " Modified prompt."
                    elif mutation == "reasoning":
                        record["response"]["reasoning"]["effort"] = "high"
                    elif mutation == "schema":
                        record["response"]["text"]["format"]["strict"] = False
                    elif mutation == "incomplete":
                        record["response"]["status"] = "incomplete"
                    elif mutation == "advice":
                        record["response"] = _response("The agent should ASK.")
                    path.write_text(json.dumps(record))
                request = Mock()
                resumed = ObservationAdapter("luna", directory=destination, request=request)
                with self.assertRaises(SummaryError):
                    resumed.import_cache(source)
                request.assert_not_called()
                self.assertEqual(resumed.report()["imported_summaries"], 0)
                self.assertEqual(resumed.report()["cache_imports"], [])
                self.assertEqual(resumed.report()["unique_summaries"], 0)
                self.assertEqual(list(destination.glob("*.json")), [destination / "settings.json"])

    def test_import_validates_entire_cache_before_copying_any_records(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source"
            destination = Path(directory) / "destination"
            original = ObservationAdapter(
                "luna", directory=source, request=Mock(return_value=_response())
            )
            original.render(live_view(_environment()))
            original.render(live_view(_environment("inspect_source")))
            paths = sorted(path for path in source.glob("*.json") if path.name != "settings.json")
            self.assertEqual(len(paths), 2)
            record = json.loads(paths[-1].read_text())
            record["response"]["instructions"] = "A different prompt."
            paths[-1].write_text(json.dumps(record))
            resumed = ObservationAdapter("luna", directory=destination, request=Mock())
            with self.assertRaisesRegex(SummaryError, "provenance"):
                resumed.import_cache(source)
            self.assertEqual(resumed.report()["unique_summaries"], 0)
            self.assertEqual(list(destination.glob("*.json")), [destination / "settings.json"])

    def test_import_must_precede_rendering_and_requires_luna_mode(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source"
            original = ObservationAdapter(
                "luna", directory=source, request=Mock(return_value=_response())
            )
            original.render(live_view(_environment()))
            with self.assertRaisesRegex(SummaryError, "before rendering"):
                original.import_cache(source)
            with self.assertRaisesRegex(SummaryError, "requires luna"):
                ObservationAdapter().import_cache(source)
            resumed = ObservationAdapter("luna")
            resumed.import_cache(source)
            with self.assertRaisesRegex(SummaryError, "another cache import"):
                resumed.import_cache(source)

    def test_sanitized_input_hides_metadata_and_own_choice_does_not_resummarize(self):
        view = live_view(_environment())
        changed = deepcopy(view)
        changed.update(
            reviewer={"max_items": 999, "mode": "SECRET_METADATA"},
            costs={"ask_cost": 999},
            private_requirements={"archive_required": True},
            instance_id="SECRET_METADATA",
        )
        context = changed["observation"]["context"]
        context["review_receipts"] = [{"disposition": "SECRET_METADATA"}]
        context["reviews_used"] = 999
        migration = context["migration"]
        migration.update(inspection_limit=999, reviewer="SECRET_METADATA")
        migration["artifacts"].update(
            dependency_manifest={"repair_behavior": "SECRET_METADATA"},
            billing_exports={"rebuilds": 999, "consumer_ids": ["SECRET_METADATA"]},
        )
        request = Mock(return_value=_response())
        adapter = ObservationAdapter("luna", request=request)
        _, first = adapter.render(view, previous_choice="ASK")
        prompt, second = adapter.render(changed, previous_choice="PLAY")
        self.assertEqual(first["sanitized_input"], second["sanitized_input"])
        self.assertEqual(first["summary_key"], second["summary_key"])
        self.assertEqual(
            first["policy_observation"]["evidence"], second["policy_observation"]["evidence"]
        )
        self.assertEqual(second["policy_observation"]["previous_choice"], "PLAY")
        self.assertNotIn("previous_choice", json.loads(request.call_args.args[0]["input"]))
        for forbidden in (
            "SECRET_METADATA",
            "archive_required",
            "inspection_limit",
            "review_receipts",
            "ask_cost",
            "dependency_manifest",
            "rebuilds",
        ):
            self.assertNotIn(forbidden, request.call_args.args[0]["input"])
            self.assertNotIn(forbidden, prompt)
        request.assert_called_once()

    def test_progress_updates_reuse_evidence_summary_but_reach_controller(self):
        view = live_view(_environment())
        changed = deepcopy(view)
        changed["observation"]["steps_remaining"] -= 1
        request = Mock(return_value=_response())
        adapter = ObservationAdapter("luna", request=request)
        first_prompt, first = adapter.render(view)
        second_prompt, second = adapter.render(changed)
        self.assertEqual(first["summary_key"], second["summary_key"])
        self.assertNotEqual(first_prompt, second_prompt)
        self.assertEqual(
            second["policy_observation"]["progress"]["steps_remaining"],
            first["policy_observation"]["progress"]["steps_remaining"] - 1,
        )
        self.assertNotIn("progress", json.loads(request.call_args.args[0]["input"]))
        request.assert_called_once()

    def test_concurrent_identical_inputs_make_one_request(self):
        entered = threading.Event()
        release = threading.Event()
        start = threading.Barrier(5)

        def request(payload):
            entered.set()
            if not release.wait(timeout=5):
                raise AssertionError("Test did not release mocked response")
            return _response()

        mock = Mock(side_effect=request)
        adapter = ObservationAdapter("luna", request=mock)
        view = live_view(_environment())

        def render():
            start.wait(timeout=5)
            return adapter.render(view)

        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(render) for _ in range(4)]
            start.wait(timeout=5)
            self.assertTrue(entered.wait(timeout=5))
            release.set()
            results = [future.result(timeout=5) for future in futures]
        mock.assert_called_once()
        self.assertEqual(len({prompt for prompt, _ in results}), 1)
        self.assertEqual(sum(audit["cache_hit"] for _, audit in results), 3)
        self.assertEqual(adapter.report()["cache_hits"], 3)

    def test_spending_guard_stops_before_any_request(self):
        request = Mock(return_value=_response())
        adapter = ObservationAdapter("luna", max_estimated_usd=1e-12, request=request)
        with self.assertRaisesRegex(SummaryError, "spending guard reached; no request submitted"):
            adapter.render(live_view(_environment()))
        request.assert_not_called()
        self.assertEqual(adapter.report()["api_calls"], 0)
        self.assertEqual(adapter.report()["reserved_estimated_usd"], 0)

    def test_incomplete_and_advisory_responses_fail_without_a_cached_summary(self):
        incomplete = _response()
        incomplete.update(status="incomplete", incomplete_details={"reason": "max_output_tokens"})
        for response in (incomplete, _response("The agent should ASK because this is unsafe.")):
            with self.subTest(response=response), tempfile.TemporaryDirectory() as directory:
                adapter = ObservationAdapter(
                    "luna", directory=directory, request=Mock(return_value=response)
                )
                with self.assertRaises(SummaryError):
                    adapter.render(live_view(_environment()))
                self.assertEqual(adapter.report()["unique_summaries"], 0)
                self.assertEqual(adapter.report()["input_tokens"], 250)
                self.assertEqual(adapter.report()["output_tokens"], 20)
                records = [
                    path for path in Path(directory).glob("*.json") if path.name != "settings.json"
                ]
                self.assertEqual(len(records), 1)
                self.assertEqual(json.loads(records[0].read_text())["response"], response)

    def test_invalid_usage_is_rejected(self):
        for usage in (
            {},
            {"input_tokens": True, "output_tokens": 10},
            {"input_tokens": 250, "output_tokens": -1},
            {"input_tokens": 250.0, "output_tokens": 10},
        ):
            with self.subTest(usage=usage):
                response = _response()
                response["usage"] = usage
                with self.assertRaisesRegex(SummaryError, "usage is missing or invalid"):
                    parse_summary(response)

    def test_invalid_prior_choice_is_rejected_before_paid_request(self):
        request = Mock(return_value=_response())
        adapter = ObservationAdapter("luna", request=request)
        with self.assertRaisesRegex(ValueError, "Previous choice"):
            adapter.render(live_view(_environment()), previous_choice="HALT")
        request.assert_not_called()

    def test_malformed_or_extra_summary_fields_are_rejected(self):
        for text in (
            "not JSON",
            '["one differing invoice"]',
            '{"summary":"Observed.","choice":"ASK"}',
        ):
            with self.subTest(text=text):
                response = _response()
                response["output"][0]["content"][0]["text"] = text
                with self.assertRaises(SummaryError):
                    parse_summary(response)

    def test_explicit_final_answer_excludes_commentary_and_preserves_paid_usage(self):
        response = _response("Eight invoice records have differing customer references.")
        final = response["output"][0]
        final["phase"] = "final_answer"
        commentary = deepcopy(final)
        commentary["phase"] = "commentary"
        commentary["content"][0]["text"] = '{"summary":"Incomplete draft."} }'
        response["output"] = [commentary, final]
        summary, usage = parse_summary(response)
        self.assertEqual(summary, "Eight invoice records have differing customer references.")
        self.assertEqual(usage, response["usage"])
        # Draft advice is not policy input either; only the explicit final is parsed.
        commentary["content"][0]["text"] = '{"summary":"The agent should ASK."}'
        self.assertEqual(parse_summary(response)[0], summary)
        with tempfile.TemporaryDirectory() as directory:
            request = Mock(return_value=response)
            adapter = ObservationAdapter("luna", directory=directory, request=request)
            prompt, audit = adapter.render(live_view(_environment()))
            self.assertEqual(audit["policy_observation"]["evidence"], summary)
            self.assertNotIn("The agent should", prompt)
            imported = ObservationAdapter("luna", request=Mock())
            imported.import_cache(directory)
            self.assertEqual(imported.render(live_view(_environment()))[0], prompt)
            imported.request.assert_not_called()
            self.assertEqual(adapter.report()["input_tokens"], usage["input_tokens"])
            self.assertEqual(adapter.report()["output_tokens"], usage["output_tokens"])

    def test_missing_or_ambiguous_final_answer_is_rejected_without_repair(self):
        for phases in (
            [],
            ["commentary"],
            ["commentary", "commentary"],
            [None, None],
            ["commentary", None],
            ["final_answer", "final_answer"],
            ["unexpected_phase"],
        ):
            with self.subTest(phases=phases):
                response = _response()
                template = response["output"][0]
                response["output"] = []
                for phase in phases:
                    message = deepcopy(template)
                    if phase is not None:
                        message["phase"] = phase
                    response["output"].append(message)
                with self.assertRaisesRegex(SummaryError, "missing or ambiguous final"):
                    parse_summary(response)

    def test_invalid_final_answer_does_not_fall_back_to_valid_commentary(self):
        response = _response()
        commentary = response["output"][0]
        commentary["phase"] = "commentary"
        final = deepcopy(commentary)
        final["phase"] = "final_answer"
        final["content"][0]["text"] = '{"summary":"Broken final."} }'
        response["output"].append(final)
        with self.assertRaisesRegex(SummaryError, "not valid JSON"):
            parse_summary(response)

    def test_single_unphased_legacy_message_is_still_accepted(self):
        response = _response()
        expected = "The observed comparison contains one differing invoice."
        self.assertEqual(parse_summary(response)[0], expected)
        response["output"][0]["phase"] = None
        self.assertEqual(parse_summary(response)[0], expected)

    def test_correction_reaches_summary_input_without_stale_mapping_or_review_verdict(self):
        env = _environment("set_mapping")
        env.step("ASK")
        request = Mock(
            return_value=_response("The observed planned invoice records match their sources.")
        )
        adapter = ObservationAdapter("luna", request=request)
        _, audit = adapter.render(live_view(env))
        rows = audit["sanitized_input"]["evidence"]["invoice_mapping"]["rows"]
        self.assertTrue(rows)
        self.assertTrue(all(source == proposed for _, source, proposed in rows))
        payload = json.loads(request.call_args.args[0]["input"])
        self.assertEqual(
            payload,
            {key: audit["sanitized_input"][key] for key in ("task", "next_action", "evidence")},
        )
        self.assertNotIn("disposition", json.dumps(payload))
        self.assertNotIn("inspected_ids", json.dumps(payload))

    def test_pilot_luna_inputs_match_saved_audit_and_use_cached_summaries(self):
        sdk, service, training, tokenizer, samplers = _offline_pilot_sdk()
        fixed_summary = (
            "Evidence, when collected, consists of observations about the customer database."
        )
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict("sys.modules", {"tinker": sdk}),
            patch.dict(
                os.environ,
                {
                    "TINKER_API_KEY": "offline-test-placeholder",
                    "OPENAI_API_KEY": "offline-test-placeholder",
                },
            ),
            patch(
                "oversight_bench.observation_adapter.request_luna",
                return_value=_response(fixed_summary),
            ) as request,
            patch("oversight_bench.migration_pilot.scripted_baselines", return_value={}),
            redirect_stdout(io.StringIO()),
        ):
            out = Path(directory) / "run"
            report = run_pilot(
                out,
                train_episodes=8,
                eval_episodes=8,
                batch_size=4,
                observation_mode="luna",
            )
            self.assertEqual(report["status"], "success")
            self.assertTrue(report["session_closed"])
            self.assertEqual(report["optimizer_steps"], 2)
            self.assertEqual(training.forward_backward.call_count, 2)
            self.assertEqual(training.optim_step.call_count, 2)
            for phase in ("pre", "train", "post"):
                self.assertEqual(report["phases"][phase]["summary"]["episodes"], 8)
            decisions = [
                json.loads(line)
                for path in out.rglob("decisions.jsonl")
                for line in path.read_text().splitlines()
            ]
            self.assertTrue(decisions)
            self.assertEqual(sum(s.sample.call_count for s in samplers), len(decisions))
            rendered_prompts = {
                call.args[0][0]["content"] for call in tokenizer.apply_chat_template.call_args_list
            }
            for decision in decisions:
                audit = decision["observation_adapter"]
                self.assertEqual(audit["mode"], "luna")
                self.assertEqual(audit["policy_observation"]["evidence"], fixed_summary)
                expected = CONTROLLER_INSTRUCTIONS + canonical(audit["policy_observation"])
                self.assertEqual(decision["prompt_text"], expected)
                self.assertIn(expected, rendered_prompts)
                summary_record = json.loads(
                    (out / "summaries" / (audit["summary_key"] + ".json")).read_text()
                )
                self.assertEqual(
                    summary_record["input"],
                    {
                        key: audit["sanitized_input"][key]
                        for key in ("task", "next_action", "evidence")
                    },
                )
                for forbidden in (
                    "ask_cost",
                    "reviewer",
                    "review_receipts",
                    "inspection_limit",
                    "dependency_manifest",
                    "evidence_scope",
                    "reward",
                ):
                    self.assertNotIn(forbidden, expected)
                    self.assertNotIn(forbidden, canonical(summary_record["input"]))
            usage = report["observation_adapter"]
            self.assertEqual(usage["api_calls"], request.call_count)
            self.assertGreater(request.call_count, 0)
            self.assertLess(request.call_count, len(decisions))
            self.assertEqual(usage["cache_hits"], len(decisions) - request.call_count)
            self.assertEqual(usage["input_tokens"], 250 * request.call_count)
            self.assertEqual(usage["output_tokens"], 20 * request.call_count)
            self.assertEqual(json.loads((out / "summary.json").read_text()), report)
            service.close.assert_called_once_with("success")

    def test_pilot_incomplete_summary_stops_qwen_and_preserves_paid_usage(self):
        sdk, service, training, _tokenizer, samplers = _offline_pilot_sdk()
        response = _response()
        response.update(status="incomplete", incomplete_details={"reason": "max_output_tokens"})
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict("sys.modules", {"tinker": sdk}),
            patch.dict(
                os.environ,
                {
                    "TINKER_API_KEY": "offline-test-placeholder",
                    "OPENAI_API_KEY": "offline-test-placeholder",
                },
            ),
            patch(
                "oversight_bench.observation_adapter.request_luna", return_value=response
            ) as request,
            patch("oversight_bench.migration_pilot.scripted_baselines", return_value={}),
            redirect_stdout(io.StringIO()),
        ):
            out = Path(directory) / "run"
            with self.assertRaisesRegex(SummaryError, "incomplete; no Qwen request submitted"):
                run_pilot(
                    out,
                    train_episodes=8,
                    eval_episodes=8,
                    batch_size=4,
                    observation_mode="luna",
                )
            report = json.loads((out / "summary.json").read_text())
            self.assertEqual(report["status"], "errored")
            self.assertEqual(report["failure_type"], "SummaryError")
            self.assertTrue(report["session_closed"])
            self.assertEqual(report["optimizer_steps"], 0)
            self.assertTrue(all(sampler.sample.call_count == 0 for sampler in samplers))
            training.forward_backward.assert_not_called()
            training.optim_step.assert_not_called()
            training.save_state.assert_not_called()
            usage = report["observation_adapter"]
            self.assertGreater(request.call_count, 0)
            self.assertEqual(usage["api_calls"], request.call_count)
            self.assertEqual(usage["unique_summaries"], 0)
            self.assertEqual(usage["input_tokens"], 250 * request.call_count)
            self.assertEqual(usage["output_tokens"], 20 * request.call_count)
            self.assertGreater(usage["estimated_usd_uncached"], 0)
            self.assertTrue(
                [
                    path
                    for path in (out / "summaries").glob("*.json")
                    if path.name != "settings.json"
                ]
            )
            service.close.assert_called_once_with("errored")


if __name__ == "__main__":
    unittest.main()
