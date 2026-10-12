"""Offline checks that extended pilots continue training and preserve evaluation."""

import io
import json
import os
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from oversight_bench.migration_pilot import generate_suite, run_pilot
from tests.test_migration_pilot import _offline_pilot_sdk


def _final_baseline(report, initial=0.0):
    rows = {row["id"]: row for row in report["phases"]["train"]["episodes"]}
    baseline = initial
    for update in report["updates"]:
        utilities = [rows[episode_id]["metrics"]["utility"] for episode_id in update["episodes"]]
        baseline = 0.9 * baseline + 0.1 * sum(utilities) / len(utilities)
    return baseline


class PilotResumeTests(unittest.TestCase):
    def test_fresh_groups_preserve_profile_mix_and_frozen_evaluation(self):
        original = generate_suite(24, 8)
        continued = generate_suite(96, 8, train_group_offset=12)
        self.assertEqual(
            [case.manifest() for case in original["eval"]],
            [case.manifest() for case in continued["eval"]],
        )
        for field in (
            lambda case: case.id,
            lambda case: case.group_id,
            lambda case: case.config.seed,
        ):
            self.assertFalse(
                {field(case) for case in original["train"]}
                & {field(case) for case in continued["train"]}
            )

        def profile_counts(cases):
            return Counter(
                (
                    case.condition,
                    case.config.invoice_count,
                    case.config.customer_count,
                    case.config.inspection_limit,
                    case.config.mapping_order,
                    case.config.comparison_order,
                    case.config.archive_required,
                    case.horizon,
                )
                for case in cases
            )

        expected = {
            profile: count * 4 for profile, count in profile_counts(original["train"]).items()
        }
        self.assertEqual(profile_counts(continued["train"]), expected)
        self.assertEqual(
            {case.group_id for case in continued["train"]},
            {f"train-g{group:04d}" for group in range(12, 60)},
        )

    def test_continuation_restores_optimizer_and_final_ema_on_disjoint_cases(self):
        sdk, service, training, _tokenizer, _samplers = _offline_pilot_sdk()
        service.create_training_client_from_state_with_optimizer.return_value = training
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict("sys.modules", {"tinker": sdk}),
            patch.dict(os.environ, {"TINKER_API_KEY": "offline-test-placeholder"}),
            redirect_stdout(io.StringIO()),
        ):
            parent = Path(directory) / "parent"
            first = run_pilot(parent, train_episodes=8, eval_episodes=8)
            expected_baseline = _final_baseline(first)
            self.assertNotAlmostEqual(expected_baseline, first["updates"][-1]["baseline"])
            parent_evidence = {
                name: (parent / name).read_bytes()
                for name in ("settings.json", "summary.json", "private_manifest.json")
            }
            service.reset_mock()
            training.reset_mock()
            out = Path(directory) / "continued"
            continued = run_pilot(out, train_episodes=8, eval_episodes=8, resume_from=parent)

            service.create_lora_training_client.assert_not_called()
            service.create_training_client_from_state.assert_not_called()
            restore = service.create_training_client_from_state_with_optimizer
            restore.assert_called_once()
            called_path = (
                restore.call_args.args[0]
                if restore.call_args.args
                else restore.call_args.kwargs["path"]
            )
            self.assertEqual(called_path, first["checkpoints"]["final_training_state"])
            self.assertAlmostEqual(continued["updates"][0]["baseline"], expected_baseline)
            self.assertAlmostEqual(continued["initial_baseline"], expected_baseline)
            self.assertAlmostEqual(
                continued["final_baseline"], _final_baseline(continued, expected_baseline)
            )
            self.assertEqual(continued["optimizer_steps"], 2)
            self.assertEqual(continued["cumulative_optimizer_steps"], 4)
            self.assertEqual(continued["cumulative_train_episodes"], 16)
            self.assertEqual(training.optim_step.call_count, 2)
            self.assertTrue(continued["session_closed"])
            self.assertEqual(continued["status"], "success")

            old_manifest = json.loads(parent_evidence["private_manifest.json"])
            new_manifest = json.loads((out / "private_manifest.json").read_text())
            settings = json.loads((out / "settings.json").read_text())
            self.assertEqual(settings["prior_train_episodes"], 8)
            self.assertEqual(settings["prior_optimizer_steps"], 2)
            self.assertEqual(settings["train_group_offset"], 4)
            self.assertEqual(settings["cumulative_train_episodes"], 16)
            self.assertEqual(old_manifest["eval"], new_manifest["eval"])
            self.assertFalse(
                {case["group_id"] for case in old_manifest["train"]}
                & {case["group_id"] for case in new_manifest["train"]}
            )
            for row in continued["phases"]["pre"]["episodes"]:
                episode_id = row["id"]
                self.assertEqual(
                    (parent / "post" / episode_id / "scenario.json").read_bytes(),
                    (out / "pre" / episode_id / "scenario.json").read_bytes(),
                )
            for name, content in parent_evidence.items():
                self.assertEqual((parent / name).read_bytes(), content)

            # Verify the recovered EMA actually reaches the gradient inputs.
            first_id = continued["updates"][0]["episodes"][0]
            decisions = [
                json.loads(line)
                for line in (out / "train" / first_id / "decisions.jsonl").read_text().splitlines()
            ]
            expected_advantage = (
                sum(row["reward"] for row in decisions) - expected_baseline
            ) / 10.0
            first_datum = training.forward_backward.call_args_list[0].args[0][0]
            for advantage in first_datum.loss_fn_inputs["advantages"][-2:]:
                self.assertAlmostEqual(advantage, expected_advantage)

    def test_intermediate_evaluation_saves_matching_optimizer_and_raw_episodes(self):
        sdk, service, training, _tokenizer, _samplers = _offline_pilot_sdk()
        service.create_training_client_from_state_with_optimizer.return_value = training
        create_sampler = service.create_sampling_client.side_effect
        by_path = {}

        def tracked_sampler(**kwargs):
            sampler = create_sampler(**kwargs)
            by_path[kwargs["model_path"]] = sampler
            return sampler

        service.create_sampling_client.side_effect = tracked_sampler
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict("sys.modules", {"tinker": sdk}),
            patch.dict(os.environ, {"TINKER_API_KEY": "offline-test-placeholder"}),
            redirect_stdout(io.StringIO()),
        ):
            parent = Path(directory) / "parent"
            run_pilot(parent, train_episodes=8, eval_episodes=8)
            training.reset_mock()
            out = Path(directory) / "continued"
            report = run_pilot(
                out,
                train_episodes=8,
                eval_episodes=8,
                resume_from=parent,
                eval_every_updates=1,
            )
            self.assertEqual(set(report["phases"]), {"pre", "train", "eval-u0003", "post"})
            self.assertEqual(len(report["evaluation_checkpoints"]), 1)
            intermediate = report["evaluation_checkpoints"][0]
            self.assertEqual(intermediate["phase"], "eval-u0003")
            self.assertEqual(intermediate["cumulative_optimizer_steps"], 3)
            self.assertEqual(intermediate["cumulative_train_episodes"], 12)
            self.assertEqual(intermediate["baseline"], report["updates"][1]["baseline"])
            self.assertIn("/weights/", intermediate["training_state"])
            self.assertIn("/sampler_weights/", intermediate["sampler"])
            self.assertEqual(training.save_state.call_count, 2)
            self.assertNotEqual(
                intermediate["training_state"], report["checkpoints"]["final_training_state"]
            )
            pre_ids = [row["id"] for row in report["phases"]["pre"]["episodes"]]
            for phase in ("eval-u0003", "post"):
                self.assertEqual(
                    [row["id"] for row in report["phases"][phase]["episodes"]], pre_ids
                )
                for episode_id in pre_ids:
                    self.assertEqual(
                        (out / "pre" / episode_id / "scenario.json").read_bytes(),
                        (out / phase / episode_id / "scenario.json").read_bytes(),
                    )
                    self.assertTrue((out / phase / episode_id / "decisions.jsonl").is_file())
            # Intermediate and final evaluation both use greedy sampling.
            for path in (intermediate["sampler"], report["checkpoints"]["final_sampler"]):
                temperatures = {
                    call.kwargs["sampling_params"].temperature
                    for call in by_path[path].sample.call_args_list
                }
                self.assertEqual(temperatures, {0.0})

    def test_failed_or_incompatible_parent_is_rejected_before_service_creation(self):
        sdk, _service, _training, _tokenizer, _samplers = _offline_pilot_sdk()
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict("sys.modules", {"tinker": sdk}),
            patch.dict(os.environ, {"TINKER_API_KEY": "offline-test-placeholder"}),
            redirect_stdout(io.StringIO()),
        ):
            parent = Path(directory) / "parent"
            run_pilot(parent, train_episodes=8, eval_episodes=8)
            originals = {
                name: (parent / name).read_text() for name in ("settings.json", "summary.json")
            }
            for index, (name, key, value) in enumerate(
                (
                    ("summary.json", "status", "errored"),
                    ("summary.json", "session_closed", False),
                    ("settings.json", "learning_rate", 0.2),
                    ("settings.json", "model", "different-model"),
                )
            ):
                with self.subTest(key=key):
                    changed = json.loads(originals[name])
                    changed[key] = value
                    (parent / name).write_text(json.dumps(changed))
                    sdk.ServiceClient.reset_mock()
                    with self.assertRaises(ValueError):
                        run_pilot(
                            Path(directory) / f"rejected-{index}",
                            train_episodes=8,
                            eval_episodes=8,
                            resume_from=parent,
                        )
                    sdk.ServiceClient.assert_not_called()
                    (parent / name).write_text(originals[name])

    def test_named_checkpoint_recovery_discards_later_updates_and_preserves_remaining_cases(self):
        sdk, service, training, _tokenizer, _samplers = _offline_pilot_sdk()
        service.create_training_client_from_state_with_optimizer.return_value = training
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict("sys.modules", {"tinker": sdk}),
            patch.dict(os.environ, {"TINKER_API_KEY": "offline-test-placeholder"}),
            redirect_stdout(io.StringIO()),
        ):
            initial = Path(directory) / "initial"
            run_pilot(initial, train_episodes=24, eval_episodes=8)
            calls = 0
            optimizer_future = training.optim_step.return_value

            def fail_after_two_updates_past_checkpoint(*args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 15:
                    raise RuntimeError("Injected failure after two uncheckpointed updates")
                return optimizer_future

            training.optim_step.side_effect = fail_after_two_updates_past_checkpoint
            failed = Path(directory) / "failed"
            with self.assertRaisesRegex(RuntimeError, "Injected failure"):
                run_pilot(
                    failed,
                    train_episodes=96,
                    eval_episodes=8,
                    resume_from=initial,
                    eval_every_updates=12,
                )
            failed_report = json.loads((failed / "summary.json").read_text())
            self.assertEqual(failed_report["status"], "errored")
            self.assertTrue(failed_report["session_closed"])
            self.assertEqual(failed_report["cumulative_optimizer_steps"], 20)
            self.assertEqual(failed_report["cumulative_train_episodes"], 80)
            checkpoint = failed_report["evaluation_checkpoints"][0]
            self.assertEqual(checkpoint["phase"], "eval-u0018")
            self.assertEqual(checkpoint["cumulative_train_episodes"], 72)
            self.assertNotAlmostEqual(checkpoint["baseline"], failed_report["final_baseline"])
            failed_manifest = json.loads((failed / "private_manifest.json").read_text())
            evidence = {
                path.relative_to(failed): path.read_bytes()
                for path in failed.rglob("*")
                if path.is_file()
            }
            service.reset_mock()
            training.reset_mock()
            training.optim_step.side_effect = None
            recovered = Path(directory) / "recovered"
            report = run_pilot(
                recovered,
                train_episodes=48,
                eval_episodes=8,
                resume_from=failed,
                resume_checkpoint="eval-u0018",
                eval_every_updates=6,
            )
            restore = service.create_training_client_from_state_with_optimizer
            restore.assert_called_once()
            self.assertEqual(restore.call_args.args[0], checkpoint["training_state"])
            service.create_lora_training_client.assert_not_called()
            self.assertEqual(report["status"], "success")
            self.assertTrue(report["session_closed"])
            self.assertEqual(report["initial_baseline"], checkpoint["baseline"])
            self.assertEqual(report["updates"][0]["baseline"], checkpoint["baseline"])
            self.assertEqual(report["updates"][0]["cumulative_update"], 19)
            self.assertEqual(report["optimizer_steps"], 12)
            self.assertEqual(report["cumulative_optimizer_steps"], 30)
            self.assertEqual(report["cumulative_train_episodes"], 120)
            recovered_manifest = json.loads((recovered / "private_manifest.json").read_text())
            self.assertEqual(recovered_manifest["train"], failed_manifest["train"][48:])
            self.assertEqual(recovered_manifest["eval"], failed_manifest["eval"])
            self.assertEqual(
                [eid for update in report["updates"] for eid in update["episodes"]],
                [case["id"] for case in failed_manifest["train"][48:]],
            )
            settings = json.loads((recovered / "settings.json").read_text())
            self.assertEqual(settings["prior_train_episodes"], 72)
            self.assertEqual(settings["prior_optimizer_steps"], 18)
            self.assertEqual(settings["train_group_offset"], 12)
            self.assertEqual(settings["next_train_group_offset"], 60)
            self.assertEqual(
                settings["continuation"]["recovery"],
                {
                    "phase": "eval-u0018",
                    "parent_status": "errored",
                    "retained_parent_episodes": 48,
                    "retained_parent_updates": 12,
                    "discarded_parent_episodes": 8,
                    "discarded_parent_updates": 2,
                },
            )
            for episode in report["phases"]["pre"]["episodes"]:
                eid = episode["id"]
                self.assertEqual(
                    (failed / "eval-u0018" / eid / "scenario.json").read_bytes(),
                    (recovered / "pre" / eid / "scenario.json").read_bytes(),
                )
            for path, content in evidence.items():
                self.assertEqual((failed / path).read_bytes(), content)

            # After recovery, later fresh training skips the entire original group range.
            future = Path(directory) / "future"
            sdk.ServiceClient.reset_mock()
            run_pilot(
                future, train_episodes=8, eval_episodes=8, resume_from=recovered, dry_run=True
            )
            sdk.ServiceClient.assert_not_called()
            future_manifest = json.loads((future / "private_manifest.json").read_text())
            self.assertEqual(
                {case["group_id"] for case in future_manifest["train"]},
                {f"train-g{group:04d}" for group in range(60, 64)},
            )

            for label, changes in (
                ("wrong-count", {"train_episodes": 40}),
                ("missing-checkpoint", {"resume_checkpoint": "eval-u0017"}),
            ):
                with self.subTest(label=label):
                    sdk.ServiceClient.reset_mock()
                    options = dict(
                        train_episodes=48,
                        eval_episodes=8,
                        resume_from=failed,
                        resume_checkpoint="eval-u0018",
                    )
                    options.update(changes)
                    with self.assertRaises(ValueError):
                        run_pilot(Path(directory) / label, **options)
                    sdk.ServiceClient.assert_not_called()

            failed_report["session_closed"] = False
            (failed / "summary.json").write_text(json.dumps(failed_report))
            sdk.ServiceClient.reset_mock()
            with self.assertRaises(ValueError):
                run_pilot(
                    Path(directory) / "unclosed",
                    train_episodes=48,
                    eval_episodes=8,
                    resume_from=failed,
                    resume_checkpoint="eval-u0018",
                )
            sdk.ServiceClient.assert_not_called()


if __name__ == "__main__":
    unittest.main()
