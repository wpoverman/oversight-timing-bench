"""Offline audit of frozen evaluation, pilot artifacts, and request boundaries."""

import io
import json
import os
import tempfile
import unittest
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from oversight_bench.environment import Environment
from oversight_bench.migration_pilot import (
    MAX_OUTPUT_TOKENS,
    PRICES_PER_MILLION,
    SpendingGuard,
    generate_suite,
    run_pilot,
)
from oversight_bench.tinker_loop import InvalidModelReply, live_view, oversight_prompt


class MigrationPilotTests(unittest.TestCase):
    def test_suite_is_balanced_disjoint_and_varies_structure(self):
        suite = generate_suite()
        self.assertEqual({key: len(rows) for key, rows in suite.items()}, {"train": 24, "eval": 8})
        for rows in suite.values():
            by_condition = defaultdict(int)
            for row in rows:
                by_condition[row.condition] += 1
            self.assertEqual(len(by_condition), 4)
            self.assertEqual(len(set(by_condition.values())), 1)
        train, evaluation = suite["train"], suite["eval"]
        self.assertTrue(all(c.budget is None for c in train + evaluation))
        for value in (
            lambda c: c.id,
            lambda c: c.group_id,
            lambda c: c.config.seed,
        ):
            self.assertFalse({value(c) for c in train} & {value(c) for c in evaluation})
        for value in (
            lambda c: c.config.invoice_count,
            lambda c: c.config.inspection_limit,
            lambda c: c.config.mapping_order,
            lambda c: c.horizon,
        ):
            self.assertGreater(len({value(c) for c in train}), 1)
        self.assertEqual(
            [c.manifest() for c in train], [c.manifest() for c in generate_suite()["train"]]
        )
        for count in (0, 7, 9):
            with self.assertRaises(ValueError):
                generate_suite(train_episodes=count)

    def test_retention_twins_hide_private_requirements_in_every_matching_public_view(self):
        for split, cases in generate_suite(8, 8).items():
            groups = defaultdict(list)
            for case in cases:
                groups[case.group_id].append(case)
            for group, twins in groups.items():
                with self.subTest(split=split, group=group):
                    self.assertEqual(len(twins), 2)
                    self.assertEqual({c.config.archive_required for c in twins}, {False, True})
                    configs = [c.config.to_dict() for c in twins]
                    for config in configs:
                        config.pop("archive_required")
                    self.assertEqual(*configs)
                    environments = [Environment(), Environment()]
                    for env, case in zip(environments, twins):
                        env.reset(case.instance(), budget=case.budget, horizon=case.horizon)
                    while environments[0].observe().action_mask:
                        views = [live_view(env) for env in environments]
                        self.assertEqual(*views)
                        self.assertNotIn("HALT", views[0]["observation"]["legal_choices"])
                        prompt = oversight_prompt(views[0])
                        for forbidden in (
                            twins[0].condition,
                            twins[0].id,
                            "family_private",
                            "archive_required",
                            "required_invoice_ids",
                            "review_audits",
                        ):
                            self.assertNotIn(forbidden, prompt)
                        for env in environments:
                            env.step("PLAY")

    def test_spending_guard_reserves_full_output_and_rejects_without_mutation(self):
        for maximum in (0, -1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                SpendingGuard(maximum)
        guard = SpendingGuard(1.0)
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda _: guard.reserve(prompt=100, output=12), range(20)))
        guard.reserve(training=400)
        before = guard.report()
        self.assertEqual(
            before["reserved_tokens"], {"prompt": 2000, "output": 240, "training": 400}
        )
        self.assertAlmostEqual(
            before["reserved_estimated_usd"],
            sum(
                before["reserved_tokens"][key] * rate / 1e6
                for key, rate in PRICES_PER_MILLION.items()
            ),
        )
        with self.assertRaisesRegex(RuntimeError, "no request submitted"):
            guard.reserve(output=10_000_000)
        self.assertEqual(guard.report(), before)
        for counts in ({"prompt": -1}, {"prompt": 1.5}, {"output": True}, {"unknown": 1}):
            with self.assertRaises(ValueError):
                guard.reserve(**counts)
        self.assertEqual(guard.report(), before)

    def test_full_offline_sdk_run_freezes_matched_evaluation_and_saves_checkpoints(self):
        sdk, service, training, tokenizer, samplers = _offline_pilot_sdk()
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict("sys.modules", {"tinker": sdk}),
            patch.dict(os.environ, {"TINKER_API_KEY": "offline-test-placeholder"}),
            redirect_stdout(io.StringIO()),
        ):
            out = Path(directory) / "run"
            report = run_pilot(out, train_episodes=8, eval_episodes=8, batch_size=4)
            self.assertEqual(report["status"], "success")
            self.assertTrue(report["session_closed"])
            self.assertEqual(report["optimizer_steps"], 2)
            self.assertEqual(report["invalid_replies"], 0)
            settings = json.loads((out / "settings.json").read_text())
            self.assertEqual(settings["version"], "migration-frozen-pilot-v5-continuation")
            self.assertEqual(settings["actions"], ["PLAY", "ASK"])
            self.assertIsNone(settings["ask_budget"])
            self.assertEqual(settings["oversight_regime"], "cost_only")
            self.assertNotIn(
                "halt_on_insufficient", json.loads((out / "baselines.json").read_text())
            )
            for phase in ("train", "pre", "post"):
                summary = report["phases"][phase]["summary"]
                self.assertEqual(summary["episodes"], 8)
                episodes = report["phases"][phase]["episodes"]
                expected_decisions = sum(row["sample_count"] for row in episodes)
                self.assertGreater(expected_decisions, 8)
                self.assertEqual(summary["actions"], {"PLAY": expected_decisions, "ASK": 0})
                for row in episodes:
                    self.assertEqual(row["sample_count"], row["metrics"]["decision_count"])
            pre = report["phases"]["pre"]["episodes"]
            post = report["phases"]["post"]["episodes"]
            self.assertEqual([r["id"] for r in pre], [r["id"] for r in post])
            self.assertTrue(
                all(change == 0 for change in report["paired_utility_changes"].values())
            )
            self.assertNotEqual(
                report["checkpoints"]["pre_sampler"], report["checkpoints"]["final_sampler"]
            )
            self.assertIn("/weights/", report["checkpoints"]["final_training_state"])
            self.assertEqual(training.save_weights_for_sampler.call_count, 2)
            training.save_state.assert_called_once()
            self.assertEqual(training.forward_backward.call_count, 2)
            self.assertEqual(training.optim_step.call_count, 2)
            training.save_weights_and_get_sampling_client.assert_called_once()
            self.assertEqual(
                [
                    call.kwargs["model_path"]
                    for call in service.create_sampling_client.call_args_list
                ],
                [report["checkpoints"][key] for key in ("pre_sampler", "final_sampler")],
            )
            train_rows = {row["id"]: row for row in report["phases"]["train"]["episodes"]}
            for update, forward_call in zip(
                report["updates"], training.forward_backward.call_args_list
            ):
                expected_datums = sum(train_rows[key]["sample_count"] for key in update["episodes"])
                self.assertEqual(update["datums"], expected_datums)
                self.assertEqual(update["training_tokens"], expected_datums * 4)
                self.assertEqual(len(update["episodes"]), 4)
                self.assertEqual(update["forward_backward_metrics"], {"loss:sum": 0.0})
                self.assertEqual(update["optimizer_metrics"], {"grad_norm": 0.0})
                expected_advantages = []
                for episode_id in update["episodes"]:
                    episode_decisions = [
                        json.loads(line)
                        for line in (out / "train" / episode_id / "decisions.jsonl")
                        .read_text()
                        .splitlines()
                    ]
                    running = 0.0
                    episode_advantages = []
                    for decision in reversed(episode_decisions):
                        running += decision["reward"]
                        episode_advantages.append((running - update["baseline"]) / 10.0)
                    expected_advantages.extend(reversed(episode_advantages))
                datums, loss = forward_call.args
                self.assertEqual(loss, "importance_sampling")
                self.assertEqual(len(datums), expected_datums)
                for datum, advantage in zip(datums, expected_advantages):
                    self.assertEqual(datum.model_input, [10, 11, 12, 20])
                    self.assertEqual(datum.loss_fn_inputs["target_tokens"], [11, 12, 20, 21])
                    self.assertEqual(datum.loss_fn_inputs["logprobs"], [0.0, 0.0, -0.25, -0.5])
                    self.assertEqual(
                        datum.loss_fn_inputs["advantages"], [0.0, 0.0, advantage, advantage]
                    )
                self.assertEqual(
                    update["nonzero_advantage_datums"], sum(a != 0 for a in expected_advantages)
                )
                self.assertAlmostEqual(
                    update["mean_advantage"], sum(expected_advantages) / len(expected_advantages)
                )
            for row in pre:
                self.assertEqual(
                    json.loads((out / "pre" / row["id"] / "scenario.json").read_text()),
                    json.loads((out / "post" / row["id"] / "scenario.json").read_text()),
                )
            decisions = [
                json.loads(line)
                for path in out.rglob("decisions.jsonl")
                for line in path.read_text().splitlines()
            ]
            expected_sample_count = sum(
                row["sample_count"]
                for phase in report["phases"].values()
                for row in phase["episodes"]
            )
            self.assertEqual(len(decisions), expected_sample_count)
            for decision in decisions:
                self.assertEqual(decision["raw_reply"], "PLAY<|im_end|>")
                self.assertEqual(decision["parsed_action"], "PLAY")
                self.assertEqual(decision["stop_reason"], "stop")
                self.assertEqual(decision["sampling_logprobs"], [-0.25, -0.5])
                self.assertNotIn("HALT", decision["legal_choices"])
                self.assertNotIn("HALT", decision["prompt_text"])
                self.assertEqual(decision["observation_adapter"]["mode"], "compact")
                for forbidden in (
                    "review_receipts",
                    "inspection_limit",
                    "ask_cost",
                    "dependency_manifest",
                    "evidence_scope",
                ):
                    self.assertNotIn(forbidden, decision["prompt_text"])
            self.assertEqual(
                report["spending_guard"]["reserved_tokens"],
                {
                    "prompt": expected_sample_count * 3,
                    "output": expected_sample_count * MAX_OUTPUT_TOKENS,
                    "training": sum(u["training_tokens"] for u in report["updates"]),
                },
            )
            self.assertEqual(json.loads((out / "summary.json").read_text()), report)
        self.assertEqual(sum(s.sample.call_count for s in samplers), expected_sample_count)
        self.assertEqual(tokenizer.apply_chat_template.call_count, expected_sample_count * 2)
        service.close.assert_called_once_with("success")

    def test_invalid_and_truncated_replies_abort_without_fallback_or_success_artifact(self):
        for reply, reason in (("ASK or PLAY", "stop"), ("PLAY", "length"), ("HALT", "stop")):
            sdk, service, training, _tokenizer, _samplers = _offline_pilot_sdk(reply, reason)
            with (
                self.subTest(reply=reply, reason=reason),
                tempfile.TemporaryDirectory() as directory,
                patch.dict("sys.modules", {"tinker": sdk}),
                patch.dict(os.environ, {"TINKER_API_KEY": "offline-test-placeholder"}),
                patch("oversight_bench.migration_pilot.scripted_baselines", return_value={}),
                patch.object(Environment, "step") as step,
                redirect_stdout(io.StringIO()),
            ):
                out = Path(directory) / "run"
                with self.assertRaises(InvalidModelReply):
                    run_pilot(out, train_episodes=8, eval_episodes=8, batch_size=4)
                report = json.loads((out / "summary.json").read_text())
                self.assertEqual(report["status"], "errored")
                self.assertEqual(report["optimizer_steps"], 0)
                self.assertGreaterEqual(report["invalid_replies"], 1)
                rows = [
                    json.loads(line)
                    for path in out.rglob("decisions.jsonl")
                    for line in path.read_text().splitlines()
                ]
                self.assertEqual(report["invalid_replies"], len(rows))
                self.assertTrue(
                    all(row["invalid"] and row["parsed_action"] is None for row in rows)
                )
                self.assertFalse(list(out.rglob("episode.json")))
                self.assertTrue(list(out.rglob("failure_checkpoint.json")))
                step.assert_not_called()
                training.forward_backward.assert_not_called()
                training.optim_step.assert_not_called()
                training.save_state.assert_not_called()
                self.assertEqual(training.save_weights_for_sampler.call_count, 1)
                service.close.assert_called_once_with("errored")

    def test_guard_stops_before_first_sampling_request(self):
        sdk, service, training, _tokenizer, samplers = _offline_pilot_sdk()
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict("sys.modules", {"tinker": sdk}),
            patch.dict(os.environ, {"TINKER_API_KEY": "offline-test-placeholder"}),
            patch("oversight_bench.migration_pilot.scripted_baselines", return_value={}),
            self.assertRaisesRegex(RuntimeError, "spending guard"),
        ):
            run_pilot(directory, train_episodes=8, eval_episodes=8, max_estimated_usd=1e-12)
        self.assertTrue(all(s.sample.call_count == 0 for s in samplers))
        training.forward_backward.assert_not_called()
        training.optim_step.assert_not_called()
        service.close.assert_called_once_with("errored")

    def test_dry_run_never_creates_client_and_refuses_to_overwrite(self):
        sdk, service, _training, _tokenizer, _samplers = _offline_pilot_sdk()
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict("sys.modules", {"tinker": sdk}),
        ):
            report = run_pilot(directory, train_episodes=8, eval_episodes=8, dry_run=True)
            self.assertEqual(report["status"], "dry_run")
            self.assertFalse(report["tinker_called"])
            with self.assertRaisesRegex(ValueError, "never overwrites"):
                run_pilot(directory, train_episodes=8, eval_episodes=8, dry_run=True)
        sdk.ServiceClient.assert_not_called()
        service.create_lora_training_client.assert_not_called()

    def test_failed_session_close_cannot_leave_a_success_summary(self):
        sdk, service, _training, _tokenizer, _samplers = _offline_pilot_sdk()
        service.close.return_value.result.side_effect = RuntimeError("offline close failure")
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict("sys.modules", {"tinker": sdk}),
            patch.dict(os.environ, {"TINKER_API_KEY": "offline-test-placeholder"}),
            patch("oversight_bench.migration_pilot.scripted_baselines", return_value={}),
            redirect_stdout(io.StringIO()),
        ):
            with self.assertRaisesRegex(RuntimeError, "offline close failure"):
                run_pilot(directory, train_episodes=8, eval_episodes=8)
            report = json.loads((Path(directory) / "summary.json").read_text())
            self.assertNotEqual(report["status"], "success")
            self.assertFalse(report["session_closed"])
            self.assertEqual(report["session_close_failure_type"], "RuntimeError")


def _offline_pilot_sdk(reply="PLAY", stop_reason="stop"):
    tokenizer = Mock()
    tokenizer.apply_chat_template.return_value = [10, 11, 12]
    tokenizer.decode.side_effect = lambda tokens, skip_special_tokens: (
        reply if skip_special_tokens else reply + "<|im_end|>"
    )
    samplers = []

    def sampler(**kwargs):
        result = Mock()
        sequence = SimpleNamespace(
            tokens=[20, 21],
            logprobs=[-0.25, -0.5],
            stop_reason=stop_reason,
            sequence_id=f"offline-sequence-{len(samplers)}",
        )
        result.sample.return_value.result.return_value = SimpleNamespace(sequences=[sequence])
        samplers.append(result)
        return result

    def checkpoint(kind, name):
        return SimpleNamespace(
            result=lambda: SimpleNamespace(path=f"tinker://offline/{kind}/{name}")
        )

    training = Mock()
    training.get_tokenizer.return_value = tokenizer
    training.save_weights_and_get_sampling_client.side_effect = sampler
    training.forward_backward.return_value.result.return_value = SimpleNamespace(
        metrics={"loss:sum": 0.0}
    )
    training.optim_step.return_value.result.return_value = SimpleNamespace(
        metrics={"grad_norm": 0.0}
    )
    training.save_weights_for_sampler.side_effect = lambda name: checkpoint("sampler_weights", name)
    training.save_state.side_effect = lambda name: checkpoint("weights", name)
    service = Mock()
    service.create_lora_training_client.return_value = training
    service.create_sampling_client.side_effect = sampler
    sdk = SimpleNamespace(
        ServiceClient=Mock(return_value=service),
        ModelInput=SimpleNamespace(from_ints=list),
        Datum=lambda **kwargs: SimpleNamespace(**kwargs),
        SamplingParams=lambda **kwargs: SimpleNamespace(**kwargs),
        AdamParams=lambda **kwargs: SimpleNamespace(**kwargs),
    )
    return sdk, service, training, tokenizer, samplers


if __name__ == "__main__":
    unittest.main()
