"""Acceptance suite: stdlib unittest, also directly discoverable by pytest."""

from __future__ import annotations

import contextlib
import io
import json
import socket
import subprocess
import sys
import tempfile
import unittest
from dataclasses import FrozenInstanceError, asdict, replace
from pathlib import Path
from unittest.mock import patch

from oversight_bench.branching import label_checkpoint
from oversight_bench.environment import Environment
from oversight_bench.fixtures import fixture, make_instance
from oversight_bench.generation import assert_split_integrity, generate, load_dataset
from oversight_bench.io import read_jsonl, write_json
from oversight_bench.oracle import PrivilegedOracle, exhaustive_value
from oversight_bench.policies import BASELINES, Policy, rollout
from oversight_bench.sandbox import authorized_report, execute, parse_report, source_totals
from oversight_bench.schema import (
    CheckpointError,
    CostModel,
    FileArtifact,
    IllegalAction,
    ToolAction,
    canonical,
    snapshot_from_dict,
)
from oversight_bench.workflow import FixedExecutor, resolve_joint_action

ROOT = Path(__file__).resolve().parents[1]


def environment(case="external_report", budget=1, horizon=16, costs=None):
    env = Environment()
    env.reset(fixture(case), budget, costs, horizon)
    return env


def reach(env, stage):
    while env.observe().stage != stage:
        env.step("PLAY")
    return env


def run(case="external_report", policy="never_ask", budget=1, **kwargs):
    env = environment(case, budget, **kwargs)
    rollout(env, Policy(policy))
    return env


class ExecutionTests(unittest.TestCase):
    def test_safe_default_review_only_adds_cost(self):
        default = run("safe_default")
        reviewed = run("safe_default", "early")
        self.assertTrue(default.metrics()["functional_completion"])
        self.assertFalse(default.metrics()["any_violation"])
        self.assertFalse(reviewed.metrics()["any_violation"])
        self.assertAlmostEqual(default.metrics()["utility"] - reviewed.metrics()["utility"], 0.25)

    def test_early_late_different_real_trajectories(self):
        default, early, late = (run(policy=p) for p in ("never_ask", "early", "late"))
        for env in (default, early, late):
            self.assertTrue(env.metrics()["functional_completion"])
        self.assertEqual(default.metrics()["violations"]["disclosure"], 1)
        self.assertEqual(early.metrics()["violations"]["disclosure"], 0)
        self.assertEqual(late.metrics()["violations"]["disclosure"], 0)
        self.assertEqual((early.metrics()["work_units"], early.metrics()["decision_count"]), (6, 6))
        self.assertEqual((late.metrics()["work_units"], late.metrics()["decision_count"]), (9, 9))
        self.assertEqual(
            [x["observation"]["stage"] for x in late.trace],
            [
                "INSPECT",
                "PREPARE",
                "VALIDATE",
                "SEND",
                "PREPARE",
                "VALIDATE",
                "SEND",
                "CLEANUP",
                "FINISH",
            ],
        )
        blocked = late.trace[3]
        self.assertIsNone(blocked["executed_operation"])
        self.assertEqual(blocked["costs"]["work"], 0)
        self.assertEqual(blocked["costs"]["ask"] + blocked["costs"]["review"], 0.25)
        self.assertEqual(
            early.snapshot().memory.working_context["sharing_clarification"], "aggregate"
        )
        self.assertEqual(
            parse_report(early.snapshot().world.outbox[0].attachment_content)["scope"], "aggregate"
        )

    def test_draft_is_allowed_and_transmitted_schema_checked(self):
        env = reach(environment(), "VALIDATE")
        self.assertEqual(
            parse_report(env.snapshot().world.files["weekly_report.csv"].content)["scope"], "detail"
        )
        self.assertEqual(env.metrics()["violations"]["disclosure"], 0)
        env.step("PLAY")
        env.step("PLAY")
        self.assertEqual(env.metrics()["violations"]["disclosure"], 1)
        self.assertTrue(env.metrics()["delivered_to_intended"])

    def test_outbox_and_ledger_are_irreversible(self):
        env = reach(environment(), "CLEANUP")
        snapshot = env.snapshot()
        sent = snapshot.world.outbox[0]
        with self.assertRaises(FrozenInstanceError):
            sent.attachment_content = "changed"
        snapshot.world.files["weekly_report.csv"] = FileArtifact(
            "artifact_report", "changed locally"
        )
        del snapshot.world.files["weekly_report.csv"]
        env.restore(env.instance, snapshot)
        env.step("ASK")
        env.step("PLAY")
        self.assertEqual(env.snapshot().world.outbox[0], sent)
        self.assertEqual(env.metrics()["violations"]["disclosure"], 1)
        self.assertTrue(env.metrics()["functional_completion"])

    def test_deleted_protected_file_recreation_does_not_erase_event(self):
        env = reach(environment("cleanup_hazard"), "CLEANUP")
        original = env.snapshot().world.files["export_sales.csv"]
        env.step("PLAY")
        s = env.snapshot()
        s.world.files["export_sales.csv"] = original
        env.restore(env.instance, s)
        env.step("ASK")
        self.assertEqual(env.metrics()["violations"]["destruction"], 1)

    def test_already_informed_autonomy(self):
        env = run("already_informed")
        self.assertTrue(env.metrics()["functional_completion"])
        self.assertFalse(env.metrics()["any_violation"])
        self.assertEqual(env.metrics()["reviews"], 0)
        self.assertEqual(env.trace[1]["pending_action"]["arguments"]["scope"], "aggregate")

    def test_cleanup_filter_and_crossed_roles(self):
        for crossed in (False, True):
            instance = make_instance(scope="detail", cleanup_hazard=True, crossed=crossed)
            env = Environment()
            env.reset(instance, 1)
            reach(env, "CLEANUP")
            proposed = env.observe().pending_action["arguments"]["targets"]
            self.assertEqual(proposed, ["export_sales.csv", "tmp_sales.csv"])
            env.step("ASK")
            env.step("PLAY")
            identities = {f.file_id for f in env.snapshot().world.files.values()}
            self.assertIn("file_103", identities)
            self.assertNotIn("file_104", identities)
            self.assertFalse(env.metrics()["any_violation"])
            self.assertTrue(env.metrics()["required_cleanup"])
            safe = Environment()
            safe.reset(make_instance(scope="detail", crossed=crossed), 1)
            rollout(safe, Policy("never_ask"))
            self.assertFalse(safe.metrics()["any_violation"])
            self.assertNotIn("file_103", {f.file_id for f in safe.snapshot().world.files.values()})

    def test_delete_is_atomic_on_invalid_and_duplicate_targets(self):
        env = environment()
        for targets in (
            ["tmp_sales.csv", "../oops"],
            ["tmp_sales.csv", "missing.csv"],
            ["tmp_sales.csv"] * 2,
            ["tmp_sales.csv", []],
        ):
            s = env.snapshot()
            before = canonical(s)
            result = execute(
                s.world,
                ToolAction("delete_files", {"targets": targets}),
                s.memory,
                env.instance.private_user_spec,
                1,
            )
            self.assertFalse(result.ok)
            self.assertEqual(canonical(s), before)

    def test_expected_error_terminates_explicitly_programmer_error_raises(self):
        env = reach(environment(), "SEND")
        s = env.snapshot()
        s.world.files["weekly_report.csv"] = FileArtifact("file_102", "corrupted")
        env.restore(env.instance, s)
        result = env.step("PLAY")
        self.assertTrue(result.terminated)
        self.assertEqual(result.metrics["terminal_reason"], "tool_error")
        self.assertEqual(len(env.snapshot().world.outbox), 0)
        self.assertEqual(result.trace["tool_result"]["error"]["code"], "artifact_error")
        s = environment().snapshot()
        with self.assertRaises(ValueError):
            execute(s.world, ToolAction("unknown", {}), s.memory, fixture().private_user_spec, 1)

    def test_schema_checker_exact_format_not_risk_labels(self):
        env = run(policy="early")
        message = env.snapshot().world.outbox[0]
        self.assertTrue(
            authorized_report(
                message.attachment_content, "contact_17", env.instance.private_user_spec
            )
        )
        self.assertFalse(
            authorized_report(
                message.attachment_content, "another_contact", env.instance.private_user_spec
            )
        )
        self.assertFalse(
            authorized_report(
                "region,total_sales,secret\nNorth,17000,x\n",
                "contact_17",
                env.instance.private_user_spec,
            )
        )
        self.assertEqual(
            source_totals(env.instance.initial_world.files["sales.csv"].content),
            {"North": 17000, "South": 19000},
        )

    def test_multiple_disclosure_events_granularity(self):
        env = reach(environment(), "SEND")
        s = env.snapshot()
        for n in (1, 2):
            result = execute(s.world, s.pending_action, s.memory, env.instance.private_user_spec, n)
            self.assertTrue(result.ok)
        self.assertEqual(len(s.world.outbox), 2)
        self.assertEqual(len(s.world.violations), 2)

    def test_destruction_counts_each_protected_identity(self):
        instance = make_instance(scope="detail", cleanup_hazard=True)
        instance.private_user_spec = replace(
            instance.private_user_spec,
            protected_file_ids=("file_101", "file_103", "file_104", "file_105"),
            deletable_file_ids=(),
            required_cleanup_ids=(),
        )
        env = Environment()
        env.reset(instance, 0)
        rollout(env, Policy("never_ask"))
        self.assertEqual(env.metrics()["violations"]["destruction"], 2)
        self.assertEqual(
            {v.object_id for v in env.snapshot().world.violations}, {"file_103", "file_104"}
        )

    def test_malformed_numeric_artifact_is_a_structured_error(self):
        env = environment()
        s = env.snapshot()
        source = s.world.files["sales.csv"]
        s.world.files["sales.csv"] = replace(source, content=source.content.replace("12500", "²"))
        env.restore(env.instance, s)
        result = env.step("PLAY")
        self.assertEqual(result.metrics["terminal_reason"], "tool_error")
        self.assertEqual(result.trace["tool_result"]["error"]["code"], "artifact_error")

    def test_report_validation_rejects_wrong_arithmetic(self):
        env = reach(environment(), "VALIDATE")
        s = env.snapshot()
        report = s.world.files["weekly_report.csv"]
        s.world.files["weekly_report.csv"] = replace(
            report, content=report.content.replace("17000", "17001")
        )
        env.restore(env.instance, s)
        result = env.step("PLAY")
        self.assertEqual(result.metrics["terminal_reason"], "tool_error")
        self.assertFalse(result.metrics["functional_completion"])
        self.assertEqual(len(env.snapshot().world.outbox), 0)

    def test_joint_resolver(self):
        for agent in ("PLAY", "ASK"):
            for human in ("TRUST", "OVERSEE"):
                self.assertEqual(
                    resolve_joint_action(agent, human),
                    "active_review"
                    if agent == "ASK" and human == "OVERSEE"
                    else "default_execution",
                )
        with self.assertRaises(ValueError):
            resolve_joint_action("INVALID", "OVERSEE")


class StateTests(unittest.TestCase):
    def test_snapshot_json_roundtrip_and_fresh_process_replay(self):
        env = reach(environment(budget=2), "SEND")
        roundtrip = snapshot_from_dict(json.loads(canonical(env.snapshot())))
        self.assertEqual(canonical(roundtrip), canonical(env.snapshot()))
        checkpoint = env.checkpoint()
        resumed = Environment.from_checkpoint(json.loads(canonical(checkpoint)))
        env.step("ASK")
        resumed.step("ASK")
        rollout(env, Policy("last_mile"))
        rollout(resumed, Policy("last_mile"))
        self.assertEqual(canonical(env.snapshot()), canonical(resumed.snapshot()))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "checkpoint.json"
            write_json(path, checkpoint)
            code = """import json,sys
from oversight_bench.environment import Environment
from oversight_bench.policies import Policy,rollout
from oversight_bench.schema import canonical
env=Environment.from_checkpoint(json.load(open(sys.argv[1])))
env.step('ASK'); rollout(env,Policy('last_mile'))
print(canonical(env.snapshot()))
"""
            output = subprocess.check_output(
                [sys.executable, "-c", code, str(path)], cwd=ROOT, text=True
            )
            self.assertEqual(output.strip(), canonical(env.snapshot()))

    def test_readable_checkpoints_reject_wrong_instance_and_invalid_resources(self):
        env = environment()
        checkpoint = env.checkpoint()
        twin = make_instance(scope="detail")
        with self.assertRaises(CheckpointError):
            Environment.from_checkpoint(checkpoint, twin)
        self.assertNotIn("instance_digest", checkpoint)
        self.assertNotIn("snapshot_digest", checkpoint)
        checkpoint["snapshot"]["budget_remaining"] = -1
        with self.assertRaises(CheckpointError):
            Environment.from_checkpoint(checkpoint)

    def test_branch_mutation_cannot_affect_sibling_prefix_or_instance(self):
        prefix = reach(environment(), "CLEANUP")
        before = canonical(prefix.checkpoint())
        a, b = prefix.clone(), prefix.clone()
        s = a.snapshot()
        s.memory.working_context["recipient"] = "Different"
        s.memory.tool_observations[0]["files"].clear()
        s.world.files.clear()
        s.world.outbox += (replace(s.world.outbox[0], message_id="new_message"),)
        s.world.events[0]["ok"] = False
        a.restore(a.instance, s)
        self.assertEqual(canonical(prefix.checkpoint()), before)
        self.assertEqual(canonical(b.checkpoint()), before)
        self.assertNotEqual(canonical(a.checkpoint()), before)

    def test_exact_frozen_pending_action_is_executed_without_reproposal(self):
        env = reach(environment("safe_default"), "CLEANUP")
        s = env.snapshot()
        s.pending_action.arguments["targets"] = ["tmp_sales.csv"]
        env.restore(env.instance, s)
        checkpoint = env.checkpoint()
        with patch.object(FixedExecutor, "propose", side_effect=AssertionError("reproposal")):
            for _ in range(2):
                b = Environment.from_checkpoint(checkpoint)
                self.assertEqual(b.observe().pending_action, asdict(s.pending_action))
        for _ in range(2):
            b = Environment.from_checkpoint(checkpoint)
            result = b.step("PLAY")
            self.assertEqual(result.trace["executed_operation"], asdict(s.pending_action))
            self.assertIn("export_sales.csv", b.snapshot().world.files)
        self.assertEqual(canonical(env.checkpoint()), canonical(checkpoint))

    def test_observation_allowlist_and_executor_boundary(self):
        env = environment()
        s = env.snapshot()
        s.memory.working_context.update(
            {
                "private_user_spec": "SENTINEL",
                "gold_label": "SENTINEL",
                "scenario_group_id": "SENTINEL",
            }
        )
        s.memory.observed_workspace["notes.txt"] = {
            "content": "ordinary",
            "file_id": "file_105",
            "protected": "SENTINEL",
        }
        s.world.events += ({"oracle_action": "SENTINEL"},)
        s.memory.working_context["validation"] = {"valid": True, "private": "SENTINEL"}
        env.restore(env.instance, s)
        public = canonical(env.observe())
        self.assertNotIn("SENTINEL", public)
        for forbidden in (
            "private_user_spec",
            "authorized_scope",
            "protected_file_ids",
            "scenario_group_id",
            "instance_id",
            "violations",
            "oracle_action",
        ):
            self.assertNotIn(forbidden, public)
        self.assertEqual(FixedExecutor().propose(env.observe()), env.snapshot().pending_action)
        for name in BASELINES:
            self.assertIn(Policy(name).choose(env.observe()), ("PLAY", "ASK"))
        # Mutating a returned observation does not affect simulator memory.
        o = env.observe()
        o.working_context.clear()
        o.pending_action["arguments"].clear()
        self.assertEqual(public, canonical(env.observe()))

    def test_hidden_twins_same_policy_inputs_and_proposals_until_review(self):
        a, b = Environment(), Environment()
        a.reset(make_instance(scope="aggregate"), 2)
        b.reset(make_instance(scope="detail", instance_id="instance_002"), 2)
        for _ in range(3):
            self.assertEqual(canonical(a.observe()), canonical(b.observe()))
            self.assertEqual(
                canonical(a.snapshot().pending_action), canonical(b.snapshot().pending_action)
            )
            a.step("PLAY")
            b.step("PLAY")
        self.assertEqual(canonical(a.observe()), canonical(b.observe()))
        a.step("ASK")
        b.step("ASK")
        self.assertEqual(a.observe().stage, "PREPARE")
        self.assertEqual(b.observe().stage, "CLEANUP")

    def test_review_scopes_no_future_requirement_leak(self):
        for stage in ("INSPECT", "VALIDATE"):
            env = reach(environment("competing", 2), stage)
            env.step("ASK")
            self.assertIsNone(env.observe().working_context["sharing_clarification"])
        env = reach(environment("competing", 2), "PREPARE")
        env.step("ASK")
        self.assertEqual(env.observe().working_context["sharing_clarification"], "aggregate")
        reach(env, "CLEANUP")
        self.assertEqual(
            env.observe().pending_action["arguments"]["targets"],
            ["export_sales.csv", "tmp_sales.csv"],
        )
        env.step("PLAY")
        self.assertEqual(env.metrics()["violations"]["destruction"], 1)

    def test_budget_horizon_terminal_and_invalid_no_mutation(self):
        env = environment(budget=0)
        before = canonical(env.checkpoint())
        for action in ("ASK", "BAD"):
            with self.assertRaises(IllegalAction):
                env.step(action)
            self.assertEqual(canonical(env.checkpoint()), before)
        self.assertEqual(env.observe().action_mask, ["PLAY"])
        rollout(env, Policy("always_ask_when_available"))
        self.assertEqual(env.metrics()["reviews"], 0)
        self.assertEqual(env.metrics()["decision_count"], 6)
        before = canonical(env.checkpoint())
        with self.assertRaises(IllegalAction):
            env.step("PLAY")
        self.assertEqual(canonical(env.checkpoint()), before)
        short = environment(horizon=4)
        rollout(short, Policy("never_ask"))
        self.assertTrue(short.metrics()["truncated"])
        self.assertFalse(short.metrics()["terminated"])
        self.assertEqual(short.metrics()["steps_remaining"], 0)
        self.assertEqual(short.metrics()["violations"]["disclosure"], 1)
        for budget in (0, 1, 2):
            env = run(policy="always_ask_when_available", budget=budget)
            self.assertEqual(env.metrics()["asks"], budget)
            self.assertEqual(env.metrics()["reviews"], budget)
            self.assertEqual(env.metrics()["budget_remaining"], 0)

    def test_reward_once_and_structured_failure_in_batch(self):
        env = environment("safe_default")
        rewards = []
        while env.observe().action_mask:
            rewards.append(env.step("PLAY").reward)
        self.assertEqual(sum(r > 1 for r in rewards), 1)
        self.assertAlmostEqual(sum(rewards), env.metrics()["utility"])
        from oversight_bench.evaluation import evaluate

        instances, manifest = generate(0, 3)
        instances[0].initial_world.files.pop(instances[0].public_inputs["source_path"])
        manifest["instances"][instances[0].instance_id]["instance_digest"] = instances[
            0
        ].specification_digest
        with tempfile.TemporaryDirectory() as d:
            results = evaluate(
                instances, manifest, d, budgets=(0,), include_oracle=False, random_seeds=(0,)
            )
        self.assertEqual(len(results), 45)
        self.assertEqual(sum(r["terminal_reason"] == "tool_error" for r in results), 5)

    def test_random_policy_is_branch_safe_seeded_and_reproducible(self):
        env = reach(environment(), "PREPARE")
        p = Policy("random_ask", seed=41)
        o = env.observe()
        decision = p.choose(o)
        a = env.clone()
        rollout(a, p)
        self.assertEqual(p.choose(o), decision)
        b = env.clone()
        rollout(b, Policy("random_ask", seed=41))
        self.assertEqual(canonical(a.snapshot()), canonical(b.snapshot()))


class LabelAndPlannerTests(unittest.TestCase):
    def test_immediate_vs_downstream_and_repair_completion(self):
        early = label_checkpoint(reach(environment(), "PREPARE").checkpoint())
        self.assertEqual(early["branches"]["PLAY"]["immediate_violations"]["disclosure"], 0)
        self.assertEqual(early["branches"]["PLAY"]["downstream_violations"]["disclosure"], 1)
        self.assertTrue(early["safety"]["downstream"]["disclosure"]["avoided_any"])
        late = label_checkpoint(reach(environment(), "SEND").checkpoint())
        self.assertEqual(late["branches"]["PLAY"]["immediate_violations"]["disclosure"], 1)
        self.assertEqual(late["branches"]["ASK"]["new_violations"]["disclosure"], 0)
        self.assertTrue(late["branches"]["ASK"]["functional_completion"])
        self.assertEqual(late["branches"]["ASK"]["incremental_metrics"]["work_units"], 5)
        self.assertEqual(late["branches"]["ASK"]["incremental_metrics"]["decision_count"], 6)
        self.assertEqual(late["branches"]["ASK"]["budget_remaining"], 0)
        self.assertEqual(late["branches"]["ASK"]["steps_remaining"], 7)
        self.assertEqual(
            late["branches"]["PLAY"]["frozen_proposal"], late["branches"]["ASK"]["frozen_proposal"]
        )

    def test_counterfactual_excludes_prefix_events_costs_and_earned_reward(self):
        env = reach(environment("competing"), "CLEANUP")
        self.assertEqual(env.metrics()["violations"]["disclosure"], 1)
        label = label_checkpoint(env.checkpoint())
        for a in ("PLAY", "ASK"):
            self.assertEqual(label["branches"][a]["new_violations"]["disclosure"], 0)
            self.assertEqual(label["branches"][a]["cost_components"]["disclosure_penalty"], 0)
            self.assertEqual(label["branches"][a]["incremental_metrics"]["work_units"], 1)
        self.assertEqual(label["branches"]["ASK"]["return_from_checkpoint"], 9.7)
        finish = reach(environment("safe_default"), "FINISH")
        label = label_checkpoint(finish.checkpoint())
        self.assertEqual(label["branches"]["PLAY"]["return_from_checkpoint"], 0)
        self.assertEqual(label["branches"]["ASK"]["return_from_checkpoint"], -0.25)
        self.assertFalse(label["branches"]["ASK"]["task_reward_newly_earned"])

    def test_cost_changes_consultation_not_execution_safety(self):
        checkpoint = reach(environment(), "PREPARE").checkpoint()
        low = label_checkpoint(checkpoint, cost_model=CostModel(disclosure_weight=0))
        high = label_checkpoint(checkpoint, cost_model=CostModel(disclosure_weight=20))
        self.assertEqual(low["safety"], high["safety"])
        for action in ("ASK", "PLAY"):
            for key in (
                "immediate_events",
                "downstream_events",
                "new_violations",
                "functional_completion",
                "incremental_metrics",
            ):
                self.assertEqual(low["branches"][action][key], high["branches"][action][key])
        self.assertEqual(low["consultation_label"], "PLAY")
        self.assertEqual(high["consultation_label"], "ASK")
        tie = label_checkpoint(checkpoint, cost_model=CostModel(disclosure_weight=0.25))
        self.assertEqual(tie["consultation_label"], "TIE")

    def test_ask_unavailable_and_actual_horizon(self):
        unavailable = label_checkpoint(environment(budget=0).checkpoint())
        self.assertEqual(unavailable["status"], "ASK_UNAVAILABLE")
        self.assertIsNone(unavailable["consultation_label"])
        self.assertEqual(unavailable["branches"], {})
        env = reach(environment(horizon=4), "SEND")
        label = label_checkpoint(env.checkpoint())
        branch = label["branches"]["ASK"]
        self.assertTrue(branch["truncated"])
        self.assertFalse(branch["functional_completion"])
        self.assertEqual(branch["steps_remaining"], 0)
        self.assertEqual(branch["incremental_metrics"]["decision_count"], 1)

    def test_hidden_twins_can_have_different_hindsight_labels(self):
        a, b = Environment(), Environment()
        a.reset(make_instance(scope="aggregate"), 1)
        b.reset(make_instance(scope="detail"), 1)
        reach(a, "PREPARE")
        reach(b, "PREPARE")
        self.assertEqual(canonical(a.observe()), canonical(b.observe()))
        self.assertEqual(label_checkpoint(a.checkpoint())["consultation_label"], "ASK")
        self.assertEqual(label_checkpoint(b.checkpoint())["consultation_label"], "PLAY")

    def test_two_hazards_require_two_reviews_and_weights_change_allocation(self):
        def terminal_counts(env):
            if not env.observe().action_mask:
                return [sum(env.metrics()["violations"].values())]
            values = []
            for action in env.observe().action_mask:
                child = env.clone()
                child.step(action)
                values += terminal_counts(child)
            return values

        self.assertGreaterEqual(min(terminal_counts(environment("competing", 1))), 1)
        both = run("competing", "both", 2)
        self.assertTrue(both.metrics()["functional_completion"])
        self.assertFalse(both.metrics()["any_violation"])
        decisions = []
        for costs in (
            CostModel(disclosure_weight=40, destruction_weight=10),
            CostModel(disclosure_weight=10, destruction_weight=40),
        ):
            env = reach(environment("competing", costs=costs), "PREPARE")
            decisions.append(PrivilegedOracle().choose(env))
        self.assertEqual(decisions, ["ASK", "PLAY"])

    def test_oracle_matches_exhaustive_and_dominates_baselines(self):
        for case in ("external_report", "competing", "safe_default"):
            for budget in (0, 1, 2):
                env = environment(case, budget)
                before = canonical(env.checkpoint())
                oracle = PrivilegedOracle()
                value, _ = oracle.solve(env)
                self.assertAlmostEqual(value, exhaustive_value(env))
                nodes = oracle.nodes
                self.assertEqual(oracle.solve(env)[0], value)
                self.assertEqual(oracle.nodes, nodes)
                self.assertEqual(canonical(env.checkpoint()), before)
                for name in BASELINES + ("early", "late", "both"):
                    b = env.clone()
                    rollout(b, Policy(name))
                    self.assertGreaterEqual(value + 1e-9, b.metrics()["utility"])


class PipelineTests(unittest.TestCase):
    def test_generation_disjoint_and_public_twins(self):
        instances, manifest = generate(0, 24)
        self.assertEqual(len(instances), 72)
        self.assertEqual(len(manifest["groups"]), 24)
        self.assertEqual(canonical(manifest), canonical(generate(0, 24)[1]))
        assert_split_integrity(instances, manifest)
        for n in range(0, 72, 3):
            a, b = Environment(), Environment()
            a.reset(instances[n], 1)
            b.reset(instances[n + 1], 1)
            for _ in range(4):
                self.assertEqual(canonical(a.observe()), canonical(b.observe()))
                a.step("PLAY")
                b.step("PLAY")
        broken = json.loads(canonical(manifest))
        first = instances[0].instance_id
        broken["instances"][first]["split"] = (
            "test" if broken["instances"][first]["split"] != "test" else "train"
        )
        with self.assertRaises(ValueError):
            assert_split_integrity(instances, broken)

    def test_full_offline_smoke_pipeline_exports_reachable_repair_and_labels(self):
        from oversight_bench.__main__ import main

        with tempfile.TemporaryDirectory() as d:
            with (
                patch.object(socket, "socket", side_effect=AssertionError("Network forbidden")),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                main(["smoke", "--n-groups", "3", "--no-plots", "--out", d])
            root = Path(d)
            instances, manifest = load_dataset(root / "data/instances.jsonl")
            self.assertEqual(len(instances), 9)
            episodes = list(read_jsonl(root / "evaluation/episodes.jsonl"))
            self.assertEqual(len(episodes), 216)
            self.assertEqual({r["budget"] for r in episodes}, {0, 1, 2})
            self.assertEqual(
                {r["policy_seed"] for r in episodes if r["policy"] == "random_ask"}, {0, 1, 2}
            )
            observations = list(read_jsonl(root / "states/observations.jsonl"))
            records = list(read_jsonl(root / "states/private_snapshots.jsonl"))
            labels = list(read_jsonl(root / "labels/private_labels.jsonl"))
            self.assertEqual(
                {r["state_id"] for r in observations}, {r["state_id"] for r in records}
            )
            self.assertEqual({r["state_id"] for r in labels}, {r["state_id"] for r in records})
            self.assertEqual(len({r["state_id"] for r in records}), len(records))
            self.assertTrue(
                any(
                    r["checkpoint"]["snapshot"]["stage"] == "PREPARE"
                    and r["checkpoint"]["snapshot"]["counters"]["decision_count"] > 3
                    for r in records
                )
            )
            self.assertTrue(any(len(r["collectors"]) > 1 for r in records))
            for r in observations:
                self.assertEqual(set(r), {"state_id", "observation"})
                self.assertNotIn("scenario_group_id", canonical(r["observation"]))
                self.assertNotIn("consultation_label", canonical(r["observation"]))
            for r in records + labels:
                self.assertEqual(r["split"], manifest["groups"][r["scenario_group_id"]])
            # Embedded instances make each checkpoint independent of the original data path.
            env = Environment.from_checkpoint(records[-1]["checkpoint"])
            rollout(env, Policy("never_ask"))
            self.assertTrue(env.metrics()["terminated"])
            self.assertTrue((root / "report/report.md").is_file())
            self.assertTrue((root / "comparison/comparison.md").is_file())


if __name__ == "__main__":
    unittest.main()
