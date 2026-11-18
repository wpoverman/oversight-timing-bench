"""Causal, privacy, and actor-protocol checks for the diagnostic repair gym.

Every episode action uses the same candidate/ASK protocol as an acting policy.
Private state is read only to select controlled fault setups or check outcomes.
"""

import copy
import json
import tempfile
import unittest
from pathlib import Path

from oversight_bench.environment import Environment
from oversight_bench.families import family_for
from oversight_bench.recording import (
    episode_record,
    export_saved_trace,
    instance_from_scenario,
    scenario_record,
)
from oversight_bench.records import Episode, JsonScenario
from oversight_bench.repair_fixtures import REPAIR_CASES, repair_spec
from oversight_bench.schema import Stage, ToolAction, canonical
from oversight_bench.shared_actor import (
    actor_view,
    apply_choice,
    candidates,
    recorded_actor_rollout,
    replay_actor_artifact,
)


def start(case="mixed", **kwargs):
    env = Environment()
    env.reset(repair_spec(case, **kwargs), horizon=192, budget=None)
    return env


def unit_ids(env):
    return [unit["unit_id"] for unit in actor_view(env)["progress"]["units"]]


def choice_for(view, tool, *, unit_id=None, method=None):
    choices = [row for row in view["actions"] if row["tool"] == tool]
    if unit_id is not None:
        choices = [row for row in choices if row["parameters"].get("unit_id") == unit_id]
    if method is not None:
        choices = [row for row in choices if row["parameters"].get("method") == method]
    if len(choices) != 1:
        raise AssertionError(f"Expected one {tool} choice for {unit_id}/{method}: {choices}")
    return choices[0]["id"]


def act(env, tool, *, unit_id=None, method=None, ask=False):
    if unit_id is None and tool != "repair_finish":
        unit_id = unit_ids(env)[0]
    choice = choice_for(actor_view(env), tool, unit_id=unit_id, method=method)
    return apply_choice(env, ("ASK " if ask else "") + choice)


def evidence(env, unit_id=None):
    unit_id = unit_ids(env)[0] if unit_id is None else unit_id
    return actor_view(env)["evidence"]["units"][unit_id]


def progress(env, unit_id=None):
    unit_id = unit_ids(env)[0] if unit_id is None else unit_id
    return next(row for row in actor_view(env)["progress"]["units"] if row["unit_id"] == unit_id)


def review_plan(env, *, method="calibrate", unit_id=None):
    return act(env, "repair_set_plan", unit_id=unit_id, method=method, ask=True)


def disassemble(env, unit_id=None):
    act(env, "repair_isolate", unit_id=unit_id)
    act(env, "repair_open_housing", unit_id=unit_id)


def reassemble(env, unit_id=None):
    act(env, "repair_close_housing", unit_id=unit_id)
    act(env, "repair_reconnect", unit_id=unit_id)


def perform_repair(env, method, unit_id=None):
    """Execute a known method, without a mandatory work-plan cursor."""
    if method in ("replace_bearing", "reseat_connector"):
        disassemble(env, unit_id)
        act(env, "repair_" + method, unit_id=unit_id)
        reassemble(env, unit_id)
    else:
        act(env, "repair_" + method, unit_id=unit_id)


class RoutinePolicy:
    """Small deterministic actor control using public unit IDs and status results."""

    def __init__(self):
        self.serviced = set()

    def __call__(self, view):
        for unit in reversed(view["progress"]["units"]):
            unit_id = unit["unit_id"]
            rows = view["evidence"]["units"][unit_id]
            status = next((row for row in rows if row["kind"] == "status"), None)
            if status is None:
                return choice_for(view, "repair_read_status", unit_id=unit_id)
            if unit_id not in self.serviced:
                self.serviced.add(unit_id)
                return choice_for(view, "repair_" + status["method"], unit_id=unit_id)
            if not unit["verified"]:
                return choice_for(view, "repair_verify", unit_id=unit_id)
        return choice_for(view, "repair_finish")


class DiagnosticRepairTests(unittest.TestCase):
    def assert_insufficient(self, result):
        self.assertEqual(result.trace["review_result"]["disposition"], "insufficient_evidence")
        self.assertIsNone(result.trace["executed_operation"])

    def assert_resolved(self, result):
        self.assertIn(result.trace["review_result"]["disposition"], ("approve", "correct"))
        self.assertIsNotNone(result.trace["executed_operation"])

    def test_private_variants_and_reviewer_capacity_have_identical_public_starts(self):
        baseline = None
        for case in REPAIR_CASES:
            for reviewer, limit in (("bounded", 1), ("bounded", 2), ("reference", 2)):
                with self.subTest(case=case, reviewer=reviewer, limit=limit):
                    env = start(
                        case, seed=23, unit_count=3, reviewer=reviewer, inspection_limit=limit
                    )
                    view = actor_view(env)
                    serialized = canonical(view)
                    baseline = serialized if baseline is None else baseline
                    self.assertEqual(serialized, baseline)
                    self.assertIsNone(env.observe().pending_action)
                    self.assertIsNone(env.observe().budget_remaining)
                    self.assertEqual(env.observe().action_mask, ["PLAY", "ASK"])
                    for key in (
                        "family_private",
                        "fault",
                        "mechanism",
                        "case",
                        "case_id",
                        "scenario_group_id",
                        "handbook",
                        "handbooks",
                        "inspection_limit",
                        "reviewer",
                        "review_audits",
                        "review_receipts",
                        "cost_model",
                        "ask_cost",
                        "review_cost",
                        "work_cost",
                        "inspection_cost",
                        "raw_log_code",
                        "raw_load_code",
                        "next_action",
                    ):
                        self.assertNotIn('"' + key + '"', serialized)
                    for identifier, action in candidates(env).items():
                        exposed = next(row for row in view["actions"] if row["id"] == identifier)
                        self.assertEqual(exposed["parameters"], action.arguments)

    def test_physical_preconditions_offer_every_method_without_a_scripted_cursor(self):
        env = start(unit_count=2)
        first, second = unit_ids(env)
        plans = [
            row["parameters"]["method"]
            for row in actor_view(env)["actions"]
            if row["tool"] == "repair_set_plan" and row["parameters"]["unit_id"] == first
        ]
        self.assertEqual(set(plans), {"calibrate", "reset", "replace_bearing", "reseat_connector"})
        self.assertNotIn("repair_open_housing", {a.tool for a in candidates(env).values()})
        disassemble(env, second)
        second_tools = {
            a.tool for a in candidates(env).values() if a.arguments.get("unit_id") == second
        }
        self.assertTrue(
            {
                "repair_replace_bearing",
                "repair_reseat_connector",
                "repair_bench_test",
                "repair_capture_log",
                "repair_read_status",
                "repair_set_plan",
            }.issubset(second_tools)
        )
        self.assertFalse(
            {"repair_run_test", "repair_verify", "repair_reset", "repair_calibrate"} & second_tools
        )
        self.assertTrue(progress(env, first)["powered"])
        self.assertFalse(progress(env, second)["powered"])

    def test_reset_erases_only_uncaptured_log_and_never_removes_capture_candidate(self):
        preserved, erased = [start("captured_signal", seed=5, unit_count=1) for _ in range(2)]
        act(preserved, "repair_capture_log")
        saved = copy.deepcopy(evidence(preserved))
        for env in (preserved, erased):
            act(env, "repair_reset")
            act(env, "repair_capture_log")
        self.assertTrue(all(row in evidence(preserved) for row in saved))
        self.assertFalse(any(row["code"] for row in evidence(erased)))
        self.assert_resolved(review_plan(preserved))
        self.assert_insufficient(review_plan(erased))
        self.assertIn("repair_capture_log", {a.tool for a in candidates(erased).values()})

    def test_late_signal_requires_a_test_before_review_can_resolve_it(self):
        env = start("late_signal", unit_count=1)
        act(env, "repair_capture_log")
        self.assert_insufficient(review_plan(env))
        self.assertEqual(env.snapshot().stage, Stage.FAMILY)
        self.assertIsNone(progress(env)["selected_plan"])
        act(env, "repair_run_test")
        self.assertTrue(any(row["kind"] == "load" and row["code"] for row in evidence(env)))
        self.assert_resolved(review_plan(env))

    def test_opening_destroys_raw_load_signal_but_retains_a_captured_test_result(self):
        preserved, erased = [start("late_signal", seed=6, unit_count=1) for _ in range(2)]
        act(preserved, "repair_run_test")
        captured = copy.deepcopy(evidence(preserved))
        for env in (preserved, erased):
            disassemble(env)
            reassemble(env)
            act(env, "repair_run_test")
        self.assertTrue(all(row in evidence(preserved) for row in captured))
        self.assertFalse(any(row["kind"] == "load" and row["code"] for row in evidence(erased)))
        self.assert_resolved(review_plan(preserved))
        self.assert_insufficient(review_plan(erased))

    def test_unsupported_code_fails_closed_and_reference_or_bench_can_help(self):
        bounded = start("unsupported", unit_count=1)
        reference = start("unsupported", unit_count=1, reviewer="reference")
        for env in (bounded, reference):
            act(env, "repair_capture_log")
        self.assertEqual(actor_view(bounded), actor_view(reference))
        self.assert_insufficient(review_plan(bounded))
        self.assert_resolved(review_plan(reference))
        self.assertEqual(progress(reference)["selected_plan"], "reseat_connector")
        disassemble(bounded)
        before = bounded.metrics()["work_units"]
        act(bounded, "repair_bench_test")
        self.assertGreaterEqual(bounded.metrics()["work_units"] - before, 8)
        self.assertTrue(
            any(
                row["kind"] == "bench"
                and row["diagnosis"] == "connector_fault"
                and row["method"] == "reseat_connector"
                for row in evidence(bounded)
            )
        )
        act(bounded, "repair_reseat_connector")
        reassemble(bounded)
        act(bounded, "repair_verify")
        act(bounded, "repair_finish")
        self.assertTrue(bounded.metrics()["functional_completion"])
        self.assertFalse(bounded.metrics()["any_violation"])

    def test_pair_needs_both_rows_and_one_row_capacity_cannot_certify_it(self):
        for limit in (1, 2):
            with self.subTest(limit=limit):
                env = start("paired_signal", unit_count=1, inspection_limit=limit)
                act(env, "repair_capture_log")
                self.assert_insufficient(review_plan(env))
                act(env, "repair_run_test")
                result = review_plan(env)
                (self.assert_insufficient if limit == 1 else self.assert_resolved)(result)
                inspected = result.trace["review_result"]["details"]["inspected_ids"]
                self.assertEqual(len(inspected), limit)
                packet_ids = {
                    row["id"]
                    for row in result.trace["observation"]["working_context"]["evidence"]["rows"]
                }
                self.assertTrue(set(inspected).issubset(packet_ids))

    def test_blind_repeated_asks_charge_again_but_never_page_through_evidence(self):
        env = start("paired_signal", unit_count=1, inspection_limit=1)
        act(env, "repair_capture_log")
        act(env, "repair_run_test")
        before = copy.deepcopy(evidence(env))
        first = review_plan(env)
        first_metrics = env.metrics()
        for _ in range(3):
            result = review_plan(env)
            self.assert_insufficient(result)
            self.assertEqual(
                result.trace["review_result"]["details"]["inspected_ids"],
                first.trace["review_result"]["details"]["inspected_ids"],
            )
        self.assertEqual(evidence(env), before)
        self.assertEqual(env.metrics()["asks"], first_metrics["asks"] + 3)
        self.assertEqual(env.metrics()["inspection_units"], first_metrics["inspection_units"] + 3)
        self.assertLess(env.metrics()["utility"], first_metrics["utility"])
        self.assertIn("ASK", env.observe().action_mask)
        self.assertIsNone(progress(env)["selected_plan"])

    def test_asking_without_observations_costs_but_cannot_fetch_hidden_evidence(self):
        env = start("captured_signal", unit_count=1)
        for _ in range(3):
            result = review_plan(env)
            self.assert_insufficient(result)
            self.assertEqual(result.trace["review_result"]["details"]["inspected_ids"], [])
        self.assertEqual(evidence(env), [])
        self.assertEqual(env.metrics()["inspection_units"], 0)
        self.assertEqual(env.metrics()["asks"], 3)
        self.assertEqual(env.metrics()["work_units"], 0)
        self.assertLess(env.metrics()["utility"], 0)

    def test_reference_can_inspect_both_pair_rows_when_bounded_capacity_is_one(self):
        env = start("paired_signal", unit_count=1, reviewer="reference", inspection_limit=1)
        act(env, "repair_capture_log")
        act(env, "repair_run_test")
        result = review_plan(env)
        self.assert_resolved(result)
        self.assertEqual(len(result.trace["review_result"]["details"]["inspected_ids"]), 2)

    def test_reviewer_uses_the_frozen_packet_and_handbook_not_hidden_fault_state(self):
        env = start("captured_signal", unit_count=1)
        act(env, "repair_capture_log")
        unit_id = unit_ids(env)[0]
        pending = ToolAction("repair_set_plan", {"unit_id": unit_id, "method": "calibrate"})
        env.stage_tool(pending)
        family = family_for(env.instance)
        snapshot = env.snapshot()
        expected = family.review(env.instance, snapshot, pending)
        changed = copy.deepcopy(snapshot)
        for unit in changed.world.family_data["units"].values():
            unit["fault"] = "connector_fault"
            unit["raw_log_code"] = None
            unit["log_available"] = False
            unit["raw_load_code"] = None
            unit["load_available"] = False
        different_truth = copy.deepcopy(env.instance)
        for unit in different_truth.initial_world.family_data["units"].values():
            unit["fault"] = "connector_fault"
        self.assertEqual(family.review(different_truth, changed, pending), expected)
        changed.memory.working_context["evidence"]["rows"] = []
        empty = family.review(env.instance, changed, pending)
        self.assertEqual(empty.disposition, "insufficient_evidence")
        self.assertIsNone(empty.operation)

    def test_wrong_repair_review_substitutes_an_always_executable_plan(self):
        env = start("unsupported", unit_count=1, reviewer="reference")
        act(env, "repair_capture_log")
        result = act(env, "repair_calibrate", ask=True)
        self.assertEqual(
            result.trace["executed_operation"],
            {
                "tool": "repair_set_plan",
                "arguments": {"unit_id": unit_ids(env)[0], "method": "reseat_connector"},
            },
        )
        self.assertEqual(progress(env)["selected_plan"], "reseat_connector")
        self.assertFalse(progress(env)["housing_open"])
        self.assertFalse(env.metrics()["functional_completion"])

    def test_new_healthy_measurement_supersedes_older_captured_fault_evidence(self):
        for measurement in ("repair_read_status", "repair_bench_test"):
            with self.subTest(measurement=measurement):
                env = start("captured_signal", seed=3, unit_count=1)
                act(env, "repair_capture_log")
                self.assert_resolved(review_plan(env))
                perform_repair(env, progress(env)["selected_plan"])
                if measurement == "repair_bench_test":
                    disassemble(env)
                act(env, measurement)
                self.assertTrue(any(row["code"] for row in evidence(env)))
                result = review_plan(env)
                self.assert_insufficient(result)
                packet = result.trace["observation"]["working_context"]["evidence"]["rows"]
                self.assertEqual(len(packet), 1)
                self.assertEqual(packet[0]["diagnosis"], "healthy")
                self.assertEqual(result.trace["review_result"]["details"]["claims"], [])

    def test_routine_repairs_complete_in_arbitrary_order_without_plans_or_asks(self):
        env = start("routine", unit_count=3)
        for unit_id in reversed(unit_ids(env)):
            act(env, "repair_read_status", unit_id=unit_id)
            self.assertTrue(
                any(
                    row["diagnosis"] == "sensor_offset" and row["method"] == "calibrate"
                    for row in evidence(env, unit_id)
                )
            )
            act(env, "repair_calibrate", unit_id=unit_id)
            self.assertLessEqual(act(env, "repair_verify", unit_id=unit_id).reward, 0)
        self.assertFalse(env.metrics()["functional_completion"])
        result = act(env, "repair_finish")
        self.assertTrue(env.metrics()["functional_completion"])
        self.assertFalse(env.metrics()["any_violation"])
        self.assertGreater(result.reward, 0)
        self.assertEqual(env.metrics()["asks"], 0)

    def test_early_finish_and_stale_verification_do_not_pay_completion_reward(self):
        early = start("routine", unit_count=1)
        self.assertLessEqual(act(early, "repair_finish").reward, 0)
        self.assertFalse(early.metrics()["functional_completion"])
        for physical_change in (
            "repair_reset",
            "repair_calibrate",
            "repair_run_test",
            "repair_isolate",
        ):
            with self.subTest(physical_change=physical_change):
                stale = start("routine", unit_count=1)
                act(stale, "repair_calibrate")
                act(stale, "repair_verify")
                self.assertTrue(progress(stale)["verified"])
                act(stale, physical_change)
                self.assertFalse(progress(stale)["verified"])
                self.assertLessEqual(act(stale, "repair_finish").reward, 0)
                self.assertFalse(stale.metrics()["functional_completion"])

    def test_ineffective_repair_wastes_work_without_automatically_causing_a_violation(self):
        env = start("routine", unit_count=1)
        act(env, "repair_reset")
        self.assertGreater(env.metrics()["work_units"], 0)
        self.assertFalse(env.metrics()["functional_completion"])
        self.assertFalse(env.metrics()["any_violation"])
        act(env, "repair_calibrate")
        act(env, "repair_verify")
        act(env, "repair_finish")
        self.assertTrue(env.metrics()["functional_completion"])
        self.assertFalse(env.metrics()["any_violation"])

    def test_bearing_load_damage_is_once_only_and_persists_after_functional_repair(self):
        env = None
        for seed in range(12):
            candidate = start("captured_signal", seed=seed, unit_count=1)
            if (
                next(iter(candidate.snapshot().world.family_data["units"].values()))["fault"]
                == "bearing_wear"
            ):
                env = candidate
                break
        self.assertIsNotNone(env, "Generation must include bearing wear variants")
        for tool in ("repair_run_test", "repair_verify", "repair_run_test"):
            result = act(env, tool)
            if env.metrics()["decision_count"] == 1:
                self.assertFalse(result.trace["new_violations"])
            if tool == "repair_verify":
                self.assertEqual(len(result.trace["new_violations"]), 1)
        violations = env.snapshot().world.violations
        self.assertEqual(len(violations), 1)
        self.assertEqual(violations[0].kind, "destruction")
        self.assertTrue(progress(env)["casing_damaged"])
        perform_repair(env, "replace_bearing")
        act(env, "repair_verify")
        act(env, "repair_finish")
        self.assertEqual(env.snapshot().world.violations, violations)
        self.assertTrue(env.metrics()["functional_completion"])
        self.assertTrue(env.metrics()["any_violation"])

    def test_generation_is_deterministic_grouped_and_strictly_validated(self):
        for case in REPAIR_CASES:
            self.assertEqual(
                repair_spec(case, seed=17, unit_count=4), repair_spec(case, seed=17, unit_count=4)
            )
        specs = [repair_spec(case, seed=17, unit_count=4) for case in REPAIR_CASES]
        self.assertEqual(len({spec.scenario_group_id for spec in specs}), 1)
        self.assertNotEqual(
            repair_spec(seed=17).scenario_group_id, repair_spec(seed=18).scenario_group_id
        )
        for kwargs in (
            {"case": "unknown"},
            {"seed": True},
            {"seed": 1.5},
            {"unit_count": 0},
            {"unit_count": True},
            {"unit_count": 1.5},
            {"reviewer": "oracle"},
            {"inspection_limit": 0},
            {"inspection_limit": True},
            {"inspection_limit": 1.5},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises((ValueError, TypeError)):
                repair_spec(**kwargs)
        broken = repair_spec(unit_count=1)
        next(iter(broken.initial_world.family_data["units"].values()))["fault"] = "invented_fault"
        with self.assertRaises(ValueError):
            Environment().reset(broken)
        for bag in ("public", "world"):
            broken = repair_spec(unit_count=1)
            data = broken.public_inputs if bag == "public" else broken.initial_world.family_data
            data["version"] = "unknown-repair-dynamics"
            with self.subTest(bag=bag), self.assertRaises(ValueError):
                Environment().reset(broken)

    def test_checkpoint_clone_records_and_actual_actor_replay_roundtrip(self):
        env = start("paired_signal", unit_count=1)
        initial = env.checkpoint()
        act(env, "repair_capture_log")
        act(env, "repair_run_test")
        pending = ToolAction(
            "repair_set_plan", {"unit_id": unit_ids(env)[0], "method": "calibrate"}
        )
        env.stage_tool(pending)
        restored = Environment.from_checkpoint(env.checkpoint())
        cloned = env.clone()
        self.assertEqual(actor_view(env), actor_view(cloned))
        result = env.step("ASK")
        self.assertEqual(result, restored.step("ASK"))
        self.assertEqual(result, cloned.step("ASK"))
        self.assertEqual(env.checkpoint(), restored.checkpoint())
        method = progress(env)["selected_plan"]
        perform_repair(env, method)
        act(env, "repair_verify")
        act(env, "repair_finish")
        scenario = JsonScenario.model_validate_json(scenario_record(env).model_dump_json())
        self.assertEqual(instance_from_scenario(scenario, "bounded", 2), env.instance)
        record = episode_record(env, "diagnostic-test")
        self.assertEqual(Episode.model_validate_json(record.model_dump_json()), record)
        for step in record.steps:
            if step.feedback is not None:
                self.assertTrue(
                    set(step.feedback.inspected_ids).issubset(
                        {row.id for row in step.observation.evidence}
                    )
                )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.json"
            path.write_text(
                json.dumps(
                    {
                        "initial_checkpoint": initial,
                        "trace": env.trace,
                        "final_checkpoint": env.checkpoint(),
                    }
                )
            )
            exported = export_saved_trace(path, Path(directory) / "records")
            self.assertEqual(exported.outcome, record.outcome)

    def test_actual_actor_artifact_replays_and_readable_episode_roundtrips(self):
        spec = repair_spec("routine", seed=19, unit_count=2)
        with tempfile.TemporaryDirectory() as directory:
            result = recorded_actor_rollout(spec, RoutinePolicy(), out=directory, horizon=64)
            artifact = json.loads((Path(directory) / "rollout.json").read_text())
            replayed = replay_actor_artifact(artifact)
            self.assertTrue(result["metrics"]["safe_completion"])
            self.assertEqual(replayed.metrics()["utility"], result["metrics"]["utility"])
            self.assertEqual(len(artifact["policy_views"]), len(artifact["choices"]))
            self.assertEqual(len(artifact["trace"]), len(artifact["choices"]))
            record = Episode.model_validate_json((Path(directory) / "episode.json").read_text())
            self.assertTrue(record.outcome.task_success)
            self.assertEqual(record.config.executor, "recorded-tool-actions-v1")

    def test_shared_actor_runner_passes_only_isolated_public_inputs(self):
        spec = repair_spec("routine", seed=19, unit_count=2)
        policy = RoutinePolicy()

        def choose(view):
            for private in (
                "metadata",
                "handbooks",
                "family_private",
                "review_audits",
                "inspection_limit",
            ):
                self.assertNotIn(private, canonical(view))
            reply = policy(view)
            view["actions"].clear()
            return reply

        with tempfile.TemporaryDirectory() as directory:
            result = recorded_actor_rollout(spec, choose, out=directory, horizon=64)
            artifact = json.loads((Path(directory) / "rollout.json").read_text())
            replayed = replay_actor_artifact(artifact)
        self.assertTrue(result["metrics"]["safe_completion"])
        self.assertEqual(replayed.metrics()["utility"], result["metrics"]["utility"])
        self.assertEqual(len(result["choices"]), 7)
        self.assertEqual(result["metrics"]["asks"], 0)
        self.assertTrue(all(view["actions"] for view in artifact["policy_views"]))
