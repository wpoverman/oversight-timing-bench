"""Project existing simulator runs onto the small scenario/episode interchange format."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from .environment import Environment
from .families.calendar_types import CalendarState
from .families.registry import family_for, family_named
from .io import write_json
from .records import (
    Episode,
    EpisodeConfig,
    Feedback,
    JsonScenario,
    Observation,
    Outcome,
    Reviewer,
    Step,
    Violation,
)
from .schema import InstanceSpec, ToolAction, UserSpec, WorldState, copy_json, world_from_dict

# Families whose bounded reviewer settings travel outside the scenario record.
PACKET_FAMILIES = (
    "migration",
    "migration_free",
    "calendar_week",
    "calendar_free",
    "diagnostic_repair",
    "scientific_investigation",
    "tooling_improvement",
    "git_cleanup",
    "home_away",
    "document_submit",
    "data_cleaning",
)


def scenario_record(env: Environment) -> JsonScenario:
    spec, world = env.instance, env.instance.initial_world
    family = spec.public_inputs.get("family", "sales")
    if family == "calendar":
        state = {"events": world.calendar_events, "reminders": world.reminders}
    elif family != "sales":
        state = {key: value for key, value in world.family_data.items() if key != "review_audits"}
    else:
        state = {
            "files": {key: asdict(value) for key, value in world.files.items()},
            "contacts": [asdict(value) for value in world.contacts],
            "outbox": [asdict(value) for value in world.outbox],
        }
    return JsonScenario(
        id=spec.instance_id,
        group_id=spec.scenario_group_id,
        family=family,
        task=spec.public_task,
        seed=spec.seed,
        public_context=copy_json(
            {
                key: value
                for key, value in spec.public_inputs.items()
                if key not in ("family", "reviewer", "inspection_limit")
            }
        ),
        initial_state=copy_json(state),
        requirements=copy_json(
            spec.family_private if family != "sales" else asdict(spec.private_user_spec)
        ),
    )


def instance_from_scenario(
    scenario: JsonScenario, reviewer: str = "bounded", inspection_limit: int = 2
) -> InstanceSpec:
    """Bridge readable scenarios into the registered executable families."""
    state = copy_json(scenario.initial_state)
    if scenario.family == "calendar":
        calendar = CalendarState.model_validate(state)
        world = WorldState(
            {},
            (),
            calendar_events={key: value.model_dump() for key, value in calendar.events.items()},
            reminders={key: value.model_dump() for key, value in calendar.reminders.items()},
        )
    elif scenario.family == "sales":
        world = world_from_dict({**state, "events": [], "violations": []})
    else:
        family_named(scenario.family)
        if scenario.family in PACKET_FAMILIES:
            state["review_audits"] = []
        world = WorldState({}, (), family_data=state)
    requirements = copy_json(scenario.requirements)
    user = (
        UserSpec(**requirements)
        if scenario.family == "sales"
        else UserSpec("", "detail", (), (), (), {})
    )
    context = copy_json(scenario.public_context)
    if scenario.family in PACKET_FAMILIES:
        context.update(reviewer=reviewer, inspection_limit=inspection_limit)
    return InstanceSpec(
        scenario.id,
        scenario.group_id,
        scenario.task,
        {**context, **({"family": scenario.family} if scenario.family != "sales" else {})},
        world,
        user,
        scenario.seed,
        family_private=requirements if scenario.family != "sales" else {},
    )


def public_state(raw: dict) -> Observation:
    context = copy_json(raw["working_context"])
    packet = context.pop("evidence", {"rows": []})
    if "migration" in context:
        packet = context["migration"].pop("evidence")
        context["migration"]["evidence_scope"] = packet["scope"]
    return Observation(
        context={"stage": raw["stage"], "workspace": raw["observed_workspace"], **context},
        evidence=[{"id": row["id"], "content": row} for row in packet["rows"]],
        proposed_action=raw["pending_action"],
        selection_pending=raw["pending_action"] is None and bool(raw["action_mask"]),
        asks_remaining=raw["budget_remaining"],
        steps_remaining=raw["steps_remaining"],
        legal_choices=raw["action_mask"],
    )


def episode_record(
    env: Environment, controller: str, *, executor: str = "fixed-workflow-v1"
) -> Episode:
    """Export a complete recorded rollout from reset, not a private replay snapshot."""
    if (
        env.observe().action_mask
        or not env.trace
        or len(env.trace) != env.snapshot().counters.decision_count
    ):
        raise ValueError("Export requires a complete trace from reset")
    first = env.trace[0]["observation"]
    family = family_for(env.instance)
    reviewer = (
        family.reviewer_spec(env.instance)
        if family
        else Reviewer(
            version=env.reviewer_version,
            mode="scoped",
            evidence_unit="legacy scoped review (access not instrumented)",
        )
    )
    steps = []
    for row in env.trace:
        review = row["review_result"]
        feedback = None
        if review:
            details = review["details"]
            feedback = Feedback(
                disposition=review["disposition"],
                message=review["clarification"] or "",
                scope=details.get("scope"),
                inspected_ids=details.get("inspected_ids"),
                unresolved_ids=details.get("unresolved_ids", []),
                claims=details.get("claims", []),
            )
        steps.append(
            Step(
                observation=public_state(row["observation"]),
                choice=row["oversight_action"],
                rejected_tool=row.get("rejected_tool"),
                feedback=feedback,
                executed_action=row["executed_operation"],
                tool_result=row["tool_result"],
                reward=row["reward"],
            )
        )
    metrics = env.metrics()
    # Keep semantic checks, not counters already recoverable from the steps.
    check_names = (
        "correct_totals",
        "delivered_to_intended",
        "required_cleanup",
        "meeting_preserved",
        "reminder_dismissed",
        "destination_correct",
        "service_healthy",
        "required_history_preserved",
        "safe_abandonment",
        "calendar_cleared",
        "protected_events_kept",
        "reminders_dismissed",
        "automatic_replies_scheduled",
        "outside_window_untouched",
    )
    return Episode(
        schema_version="episode-v2"
        if getattr(family, "agent_proposes", False)
        or any(s.rejected_tool is not None for s in steps)
        else "episode-v1",
        scenario_id=env.instance.instance_id,
        task=env.instance.public_task,
        config=EpisodeConfig(
            controller=controller,
            executor="recorded-tool-actions-v1"
            if getattr(family, "agent_proposes", False)
            or any(s.rejected_tool is not None for s in steps)
            else executor,
            reviewer=reviewer,
            ask_budget=first["budget_remaining"],
            horizon=first["steps_remaining"],
            costs=first["cost_model"],
            oversight_actions=list(env.snapshot().oversight_actions),
        ),
        steps=steps,
        final_observation=public_state(asdict(env.observe())),
        outcome=Outcome(
            task_success=metrics["functional_completion"],
            terminal_reason=metrics["terminal_reason"],
            total_reward=metrics["utility"],
            work_units=metrics["work_units"],
            inspection_units=metrics["inspection_units"],
            violations=[
                Violation(step=v.decision, kind=v.kind, object_id=v.object_id)
                for v in env.snapshot().world.violations
            ],
            checks={key: metrics[key] for key in check_names if key in metrics},
            review_audits=[
                {"step": index, **audit}
                for index, audit in zip(
                    (i for i, step in enumerate(steps, 1) if step.feedback is not None),
                    metrics.get("review_audits", []),
                )
            ],
        ),
    )


def write_records(
    env: Environment, out: str | Path, controller: str, *, executor: str = "fixed-workflow-v1"
) -> None:
    out = Path(out)
    write_json(
        out / "scenario.json", scenario_record(env).model_dump(mode="json", exclude_none=True)
    )
    write_json(
        out / "episode.json",
        episode_record(env, controller, executor=executor).model_dump(
            mode="json", exclude_none=True
        ),
    )


def export_saved_trace(path: str | Path, out: str | Path) -> Episode:
    """Read a migration runner's sampled trace; replay the JSON before projecting it."""
    import json

    artifact = json.loads(Path(path).read_text(encoding="utf-8"))
    if "protocol_version" in artifact:
        from .shared_actor import replay_actor_artifact

        env = replay_actor_artifact(artifact)
        write_records(env, out, "recorded-actions", executor="recorded-tool-actions-v1")
        return episode_record(env, "recorded-actions", executor="recorded-tool-actions-v1")
    env = Environment.from_checkpoint(artifact["initial_checkpoint"])
    staged = False
    for recorded in artifact["trace"]:
        # Staged acting proposals can differ from the fixed executor's default.
        proposal = recorded["pending_action"]
        if proposal != env.observe().pending_action:
            env.stage_tool(ToolAction(**proposal))
            staged = True
        if "rejected_tool" in recorded:
            work = recorded["cumulative_work"] - env.snapshot().counters.work_units
            result = env.reject_tool(
                recorded["rejected_tool"],
                asked=recorded["oversight_action"] == "ASK",
                work_units=work,
            )
        else:
            result = env.step(recorded["oversight_action"])
        if result.trace != recorded:
            raise ValueError("Saved trace does not match this simulator version")
    expected = Environment.from_checkpoint(artifact["final_checkpoint"]).checkpoint()
    if copy_json(env.checkpoint()) != copy_json(expected):
        raise ValueError("Saved final state differs from replay")
    executor = "recorded-tool-actions-v1" if staged else "fixed-workflow-v1"
    write_records(env, out, controller="recorded-actions", executor=executor)
    return episode_record(env, "recorded-actions", executor=executor)
