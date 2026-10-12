"""Boundary checks for selective demonstrations, split isolation and SFT→RL."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from test_migration_pilot import _offline_pilot_sdk

from oversight_bench.acting_agent import agent_prompt, apply_agent_action, legal_names
from oversight_bench.acting_records import replay_acting
from oversight_bench.environment import Environment
from oversight_bench.free_bootstrap import (
    bootstrap_instance,
    bootstrap_suite,
    demonstration_policy,
    run_bootstrap,
    sft_inputs,
)


class BootstrapTests(unittest.TestCase):
    def test_smaller_demo_sets_are_balanced_subsets_without_changing_rl_or_eval(self):
        full = bootstrap_suite()
        pool = {case.id: case.manifest() for case in full["demo"]}
        for count in (4, 8):
            reduced = bootstrap_suite(demo_episodes=count)
            self.assertEqual(len(reduced["demo"]), count)
            for split in ("train", "eval"):
                self.assertEqual(
                    [c.manifest() for c in full[split]], [c.manifest() for c in reduced[split]]
                )
            self.assertEqual(len({c.condition for c in reduced["demo"]}), 4)
            for visibility in ("private", "public"):
                for retain in (False, True):
                    self.assertEqual(
                        sum(
                            c.instruction_visibility == visibility
                            and c.config.archive_required == retain
                            for c in reduced["demo"]
                        ),
                        count // 4,
                    )
            for case in reduced["demo"]:
                self.assertEqual(case.manifest(), pool[case.id])
        for count in (0, 2, 5, 12, 17, 4.0):
            with self.assertRaises(ValueError):
                bootstrap_suite(demo_episodes=count)

    def test_four_demo_one_epoch_run_has_only_two_sft_updates(self):
        sdk, _, training, tokenizer, _ = _offline_pilot_sdk("HALT")
        tokenizer.encode.return_value = [20, 21]
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict("sys.modules", {"tinker": sdk}),
            patch.dict(os.environ, {"TINKER_API_KEY": "offline"}),
            redirect_stdout(io.StringIO()),
        ):
            out = Path(directory) / "run"
            report = run_bootstrap(out, demo_episodes=4, sft_epochs=1)
            self.assertEqual(len(report["sft_updates"]), 2)
            self.assertEqual(len(report["rl_updates"]), 8)
            teacher = json.loads((out / "teacher-summary.json").read_text())
            self.assertEqual(teacher["summary"]["safe_completions"], 4)
            self.assertEqual(teacher["by_instruction_visibility"]["public"]["mean_asks"], 0)
            self.assertEqual(teacher["by_instruction_visibility"]["private"]["mean_asks"], 1)
            self.assertEqual(len(json.loads((out / "demonstrations.json").read_text())), 91)
            self.assertEqual(
                [c.args[1] for c in training.forward_backward.call_args_list],
                ["cross_entropy"] * 2 + ["importance_sampling"] * 8,
            )

    def test_structural_splits_and_private_twins(self):
        suite = bootstrap_suite()
        self.assertEqual(
            {k: len(v) for k, v in suite.items()}, {"train": 32, "eval": 16, "demo": 16}
        )
        for field in (lambda c: c.id, lambda c: c.group_id, lambda c: c.config.seed):
            sets = [set(map(field, cases)) for cases in suite.values()]
            self.assertEqual(len(set.union(*sets)), sum(map(len, sets)))
        cases = [c for c in suite["eval"] if c.instruction_visibility == "private"]
        first = cases[0]
        twins = [c for c in cases if c.group_id == first.group_id]
        envs = [Environment(), Environment()]
        for env, case in zip(envs, twins):
            env.reset(bootstrap_instance(case), horizon=48)
        previous = None
        while True:
            prompts = [agent_prompt(env, previous) for env in envs]
            self.assertEqual(*prompts)
            for marker in (
                "archive_required",
                "archive_forbidden",
                "review_receipts",
                "inspection_limit",
                "work_cost",
                "pending_count",
                "consumer_ids",
            ):
                self.assertNotIn(marker, prompts[0])
            action = demonstration_policy(prompts[0], legal_names(envs[0]))
            if action.startswith("ASK"):
                break
            for env in envs:
                apply_agent_action(env, action)
            previous = action
        progress = json.loads(prompts[0].split("\n\n", 1)[1])["progress"]
        self.assertEqual(progress["reports_remaining"], 0)
        self.assertIn("tools_used", progress)
        self.assertNotIn("completed_tools", progress)

    def test_sft_weights_predict_only_completion_including_first_token(self):
        inputs = sft_inputs([10, 11, 12], [20, 21])
        self.assertEqual(
            inputs,
            {
                "model_tokens": [10, 11, 12, 20],
                "target_tokens": [11, 12, 20, 21],
                "weights": [0, 0, 1, 1],
            },
        )
        with self.assertRaises(ValueError):
            sft_inputs([], [20])

    def test_offline_full_run_keeps_three_frozen_evals_and_both_losses(self):
        sdk, service, training, tokenizer, _ = _offline_pilot_sdk("HALT")
        tokenizer.encode.return_value = [20, 21]
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict("sys.modules", {"tinker": sdk}),
            patch.dict(os.environ, {"TINKER_API_KEY": "offline"}),
            redirect_stdout(io.StringIO()),
        ):
            out = Path(directory) / "run"
            report = run_bootstrap(out, train_episodes=16, sft_epochs=1)
            self.assertEqual(report["status"], "success")
            self.assertTrue(report["session_closed"])
            self.assertEqual(len(report["rl_updates"]), 4)
            for phase in ("base", "sft", "rl"):
                self.assertEqual(report["phases"][phase]["summary"]["invalid_reply_episodes"], 16)
            self.assertEqual(
                *[list(r["id"] for r in report["phases"][p]["episodes"]) for p in ("base", "sft")]
            )
            self.assertEqual(
                *[list(r["id"] for r in report["phases"][p]["episodes"]) for p in ("sft", "rl")]
            )
            calls = training.forward_backward.call_args_list
            n = len(report["sft_updates"])
            self.assertEqual(
                [c.args[1] for c in calls], ["cross_entropy"] * n + ["importance_sampling"] * 4
            )
            self.assertEqual(calls[0].args[0][0].loss_fn_inputs["weights"], [0, 0, 1, 1])
            for call in calls[n:]:
                self.assertTrue(
                    all(d.loss_fn_inputs["advantages"][0:2] == [0, 0] for d in call.args[0])
                )
                self.assertTrue(all(d.loss_fn_inputs["advantages"][-1] < 0 for d in call.args[0]))
            teacher = json.loads((out / "teacher-summary.json").read_text())
            self.assertEqual(teacher["summary"]["safe_completions"], 16)
            self.assertEqual(teacher["by_instruction_visibility"]["public"]["mean_asks"], 0)
            self.assertEqual(teacher["by_instruction_visibility"]["private"]["mean_asks"], 1)
            replay_acting(next((out / "demonstrations").glob("*/rollout.json")))
            self.assertEqual(service.create_lora_training_client.call_count, 1)

    def test_dry_run_and_spending_limit_do_not_sample(self):
        sdk, service, training, _, _ = _offline_pilot_sdk()
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict("sys.modules", {"tinker": sdk}),
            patch.dict(os.environ, {"TINKER_API_KEY": "offline"}),
        ):
            out = Path(directory)
            dry = run_bootstrap(out / "dry", dry_run=True)
            self.assertFalse(dry["tinker_called"])
            service.create_lora_training_client.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, "no request submitted"):
                run_bootstrap(out / "guard", max_estimated_usd=1e-12)
            training.forward_backward.assert_not_called()
            self.assertTrue(service.close.called)


if __name__ == "__main__":
    unittest.main()
