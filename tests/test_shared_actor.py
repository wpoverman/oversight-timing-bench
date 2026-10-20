"""The same proposal/ASK protocol must preserve task choice, privacy, and replay."""

import json
import tempfile
import unittest
from pathlib import Path

from oversight_bench.actor_evaluation import ScriptedActor, comparison_instances
from oversight_bench.branching import label_checkpoint
from oversight_bench.calendar_week_fixtures import calendar_week_spec
from oversight_bench.environment import Environment
from oversight_bench.families.calendar_free import free_calendar_instance
from oversight_bench.recording import export_saved_trace, public_state
from oversight_bench.schema import IllegalAction, copy_json
from oversight_bench.shared_actor import (
    ActorChoiceError,
    actor_prompt,
    actor_view,
    apply_choice,
    candidates,
    recorded_actor_rollout,
    replay_actor_artifact,
    replay_actor_rollout,
)


class SharedActorTests(unittest.TestCase):
    def open_calendar(self, budget=None):
        env = Environment()
        env.reset(free_calendar_instance(calendar_week_spec("compound")), horizon=48, budget=budget)
        return env

    def choose_tool(self, env, tool, *, ask=False):
        option = next(a for a in actor_view(env)["actions"] if a["tool"] == tool)
        return apply_choice(env, ("ASK " if ask else "") + option["id"])

    def test_free_reset_requires_selection_and_rejected_attempt_records_remain_valid(self):
        from dataclasses import asdict

        from oversight_bench.recording import episode_record

        env = self.open_calendar()
        self.assertIsNone(env.observe().pending_action)
        self.assertTrue(public_state(asdict(env.observe())).selection_pending)
        with self.assertRaises(IllegalAction):
            env.step("PLAY")
        initial = env.checkpoint()
        self.assertEqual(actor_view(env), actor_view(Environment.from_checkpoint(initial)))
        env.reject_tool("unavailable_tool", asked=True)
        self.choose_tool(env, "calendar_finish")
        record = episode_record(env, "test")
        self.assertEqual(record.schema_version, "episode-v2")
        self.assertTrue(record.steps[0].observation.selection_pending)
        self.assertEqual(record.outcome.work_units, 1)

    def test_argument_variants_have_distinct_stable_ids_and_exact_dispatch(self):
        env = self.open_calendar()
        view = actor_view(env)
        options = [a for a in view["actions"] if a["tool"] == "calendar_set_automatic_replies"]
        self.assertEqual(len(options), 2)
        self.assertNotEqual(options[0]["id"], options[1]["id"])
        self.assertEqual(candidates(env), candidates(env.clone()))
        action = candidates(env)[options[0]["id"]]
        result = apply_choice(env, options[0]["id"])
        self.assertEqual(result.trace["executed_operation"]["arguments"], action.arguments)
        self.assertIsNone(env.observe().pending_action)

    def test_invalid_reply_never_silently_executes_or_consults(self):
        env = self.open_calendar(budget=0)
        initial = env.checkpoint()
        candidate = actor_view(env)["actions"][0]["id"]
        for text in (
            "",
            "ASK",
            "PLAY",
            "not-a-candidate",
            "ASK " + candidate,
            candidate + " extra",
        ):
            with self.assertRaises(ActorChoiceError):
                apply_choice(env, text)
            self.assertEqual(env.checkpoint(), initial)

    def test_policy_inputs_omit_private_metadata_and_do_not_alias_environment(self):
        env = self.open_calendar()
        self.choose_tool(env, "calendar_list_view")
        view = actor_view(env)
        serialized = json.dumps(view)
        for marker in (
            "keep_event_ids",
            "reason_private",
            "review_receipts",
            "review_audits",
            "inspection_limit",
            "review_cost",
            "ask_cost",
            "next_action",
            "iCalUId",
        ):
            self.assertNotIn(marker, serialized)
        before = env.checkpoint()
        view["actions"].clear()
        view["progress"].clear()
        self.assertEqual(env.checkpoint(), before)

    def test_shared_protocol_records_and_replays_both_families(self):
        instances = comparison_instances((0,))
        chosen = [
            next(spec for meta, spec in instances if meta["family"] == family)
            for family in ("migration_free", "calendar_free")
        ]
        for spec in chosen:
            with (
                self.subTest(family=spec.public_inputs["family"]),
                tempfile.TemporaryDirectory() as directory,
            ):
                result = recorded_actor_rollout(
                    spec, ScriptedActor("targeted").choose, out=directory
                )
                self.assertTrue(result["metrics"]["safe_completion"])
                path = Path(directory) / "rollout.json"
                self.assertEqual(replay_actor_rollout(path), result["metrics"])
                episode = export_saved_trace(path, Path(directory) / "replayed")
                self.assertEqual(episode.config.executor, "recorded-tool-actions-v1")
                self.assertEqual(episode.outcome.total_reward, result["metrics"]["utility"])

    def test_actor_replay_rejects_changed_choices_views_versions_and_final_state(self):
        env = self.open_calendar()
        spec = env.instance

        def finish(view):
            return next(a["id"] for a in view["actions"] if a["tool"] == "calendar_finish")

        with tempfile.TemporaryDirectory() as directory:
            recorded_actor_rollout(spec, finish, out=directory)
            path = Path(directory) / "rollout.json"
            artifact = json.loads(path.read_text())
            mutations = []
            modified = copy_json(artifact)
            modified["choices"][0] = "not-a-candidate"
            mutations.append(modified)
            modified = copy_json(artifact)
            modified["policy_views"][0]["task"] = "Changed policy task"
            mutations.append(modified)
            modified = copy_json(artifact)
            modified["view_version"] = "unknown-version"
            mutations.append(modified)
            modified = copy_json(artifact)
            modified["final_checkpoint"]["snapshot"]["steps_remaining"] -= 1
            mutations.append(modified)
            for modified in mutations:
                with self.assertRaises(ValueError):
                    replay_actor_artifact(modified)
                path.write_text(json.dumps(modified))
                with self.assertRaises(ValueError):
                    export_saved_trace(path, Path(directory) / "bad-export")

    def test_fixed_workflow_labels_do_not_silently_label_free_actions(self):
        env = self.open_calendar()
        with self.assertRaisesRegex(ValueError, "continuation policy"):
            label_checkpoint(env.checkpoint())
        self.assertIn("candidate ID", actor_prompt(env))
