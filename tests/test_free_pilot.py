"""Offline checks for actual sampled actions, returns, updates and call boundaries."""

import io
import json
import os
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from test_migration_pilot import _offline_pilot_sdk

from oversight_bench.free_acting import free_policy
from oversight_bench.free_pilot import attach_returns, free_suite, run_free_pilot, sampled_rollout
from oversight_bench.migration_pilot import SpendingGuard


class FreePilotTests(unittest.TestCase):
    def test_split_groups_and_private_twins_remain_disjoint(self):
        suite = free_suite()
        self.assertFalse({c.group_id for c in suite["train"]} & {c.group_id for c in suite["eval"]})
        self.assertFalse(
            {c.config.seed for c in suite["train"]} & {c.config.seed for c in suite["eval"]}
        )
        for rows in suite.values():
            self.assertTrue(all(c.horizon == 48 and c.budget is None for c in rows))
            self.assertTrue(
                all(c.config.archive_forbidden != c.config.archive_required for c in rows)
            )

    def test_returns_preserve_environment_reward_and_separate_protocol_penalty(self):
        transitions = [{"reply": "migration_inspect_source"}, {"reply": "invalid"}]
        decisions = [
            {"raw_reply": "migration_inspect_source", "reward": -0.05},
            {"raw_reply": "invalid"},
        ]
        self.assertAlmostEqual(attach_returns(transitions, decisions, True), -1.05)
        self.assertEqual(transitions[1]["return_to_go"], -1)
        self.assertFalse(transitions[0]["invalid"])
        self.assertTrue(transitions[1]["invalid"])
        with self.assertRaises(ValueError):
            attach_returns(transitions[:1], decisions, True)

    def test_actual_sampled_work_and_ask_are_executed_recorded_and_replayed(self):
        sdk, service, _, tokenizer, _ = _offline_pilot_sdk()
        prompt = []

        def render(messages, **kwargs):
            prompt[:] = [messages[0]["content"]]
            return [10, 11, 12]

        tokenizer.apply_chat_template.side_effect = render

        def decode(tokens, **kwargs):
            legal = prompt[0].split("Reply with exactly one of: ")[1].split(".\n\n")[0].split(", ")
            return free_policy("repair_review")(prompt[0], legal)

        tokenizer.decode.side_effect = decode
        sampler = service.create_sampling_client()
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict("sys.modules", {"tinker": sdk}),
            redirect_stdout(io.StringIO()),
        ):
            result, transitions = sampled_rollout(
                free_suite(8, 8)["train"][0],
                sampler,
                tokenizer,
                directory,
                "train",
                0,
                SpendingGuard(5),
                threading.Event(),
            )
            self.assertTrue(result["metrics"]["functional_completion"])
            self.assertTrue(result["replay_verified"])
            self.assertIn("ASK migration_delete_source", result["actions"])
            self.assertEqual(result["metrics"]["asks"], 1)
            self.assertAlmostEqual(transitions[0]["return_to_go"], result["metrics"]["utility"])
            self.assertTrue(all(t["sampling_logprobs"] == [-0.25, -0.5] for t in transitions))
            self.assertTrue(
                all(
                    call.kwargs["sampling_params"].temperature == 1
                    for call in sampler.sample.call_args_list
                )
            )

    def test_invalid_samples_receive_gradients_without_fallback_and_eval_is_frozen(self):
        sdk, service, training, _, _ = _offline_pilot_sdk("HALT")
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict("sys.modules", {"tinker": sdk}),
            patch.dict(os.environ, {"TINKER_API_KEY": "offline"}),
            redirect_stdout(io.StringIO()),
        ):
            out = Path(directory) / "run"
            report = run_free_pilot(out, train_episodes=8, eval_episodes=8, eval_every_updates=1)
            self.assertEqual(report["optimizer_steps"], 2)
            self.assertEqual(training.forward_backward.call_count, 2)
            for phase in ("pre", "train", "eval-u0001", "post"):
                self.assertEqual(report["phases"][phase]["summary"]["invalid_reply_episodes"], 8)
                self.assertEqual(report["phases"][phase]["summary"]["safe_completions"], 0)
            for update, call in zip(report["updates"], training.forward_backward.call_args_list):
                datums, loss = call.args
                self.assertEqual(loss, "importance_sampling")
                for datum in datums:
                    self.assertEqual(datum.loss_fn_inputs["advantages"][:2], [0, 0])
                    self.assertAlmostEqual(
                        datum.loss_fn_inputs["advantages"][2], (-1 - update["baseline"]) / 10
                    )
                    self.assertEqual(datum.loss_fn_inputs["logprobs"][2:], [-0.25, -0.5])
            self.assertEqual(
                report["phases"]["pre"]["episodes"], report["phases"]["post"]["episodes"]
            )
            self.assertFalse(list((out / "train").glob("*/episode.json")))
            self.assertEqual(json.loads((out / "summary.json").read_text()), report)
        service.close.assert_called_once_with("success")

    def test_dry_run_never_contacts_tinker_or_overwrites_evidence(self):
        sdk, _, _, _, _ = _offline_pilot_sdk()
        with tempfile.TemporaryDirectory() as directory, patch.dict("sys.modules", {"tinker": sdk}):
            path = Path(directory) / "dry"
            report = run_free_pilot(path, train_episodes=8, eval_episodes=8, dry_run=True)
            self.assertFalse(report["tinker_called"])
            self.assertEqual(report["baselines"]["repair_review"]["safe_completions"], 8)
            self.assertEqual(report["baselines"]["repair_archive"]["safe_completions"], 4)
            with self.assertRaises(FileExistsError):
                run_free_pilot(path, train_episodes=8, eval_episodes=8, dry_run=True)
        sdk.ServiceClient.assert_not_called()

    def test_spend_guard_prevents_requests_and_closes_session(self):
        sdk, service, training, _, samplers = _offline_pilot_sdk("migration_finish")
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict("sys.modules", {"tinker": sdk}),
            patch.dict(os.environ, {"TINKER_API_KEY": "offline"}),
            redirect_stdout(io.StringIO()),
        ):
            with self.assertRaisesRegex(RuntimeError, "spending guard"):
                run_free_pilot(
                    Path(directory) / "run",
                    train_episodes=8,
                    eval_episodes=8,
                    max_estimated_usd=1e-12,
                )
        self.assertTrue(all(s.sample.call_count == 0 for s in samplers))
        training.optim_step.assert_not_called()
        service.close.assert_called_once_with("errored")
