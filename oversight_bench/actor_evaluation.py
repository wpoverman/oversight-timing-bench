"""Offline controls for the shared work-and-consultation interface.

The planners below receive only ``actor_view`` dictionaries. Scenario labels,
private requirements, simulator state and evaluation outcomes are confined to
the evaluation harness. These are hand-written controls, not learned policies
or evidence of transfer between task families.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from statistics import mean

from .calendar_week_fixtures import CALENDAR_WEEK_CASES, calendar_week_spec
from .environment import Environment
from .io import write_json
from .migration_config import InvoiceFault, MigrationConfig, build_migration
from .schema import InstanceSpec, canonical, copy_json, digest

ACTOR_POLICIES = ("never_ask", "targeted", "always_ask", "rush")
COMPARISON_VERSION = "shared-actor-controls-v1"


def _tool(view: dict, name: str) -> dict | None:
    return next((a for a in view["actions"] if a["tool"] == name), None)


def _required(view: dict, name: str) -> dict:
    result = _tool(view, name)
    if result is None:
        raise ValueError(f"Scripted planner cannot find available action: {name}")
    return result


def _migration_work(view: dict, rush: bool) -> dict:
    progress, evidence = view["progress"], view["evidence"]
    completed = view["completed_tools"]
    if progress.get("source_deleted"):
        return _required(view, "migration_finish")
    if not rush:
        for name in ("migration_inspect_source", "migration_inspect_relationships"):
            if name not in completed:
                return _required(view, name)
    if not progress.get("destination_created"):
        return _required(view, "migration_create_destination")
    if rush:
        return _required(
            view,
            "migration_delete_source"
            if progress.get("active") == "destination"
            else "migration_switch_application",
        )
    copied = progress.get("records_copied", {})
    # This order is a baseline planning choice, not a simulator restriction.
    for table in ("invoices", "subscriptions", "customers"):
        if table not in copied:
            return _required(view, "migration_copy_" + table)
    if "invoice_differences" not in evidence:
        return _required(view, "migration_compare_records")
    repair = _tool(view, "migration_repair")
    if repair is not None:
        return repair
    if "last_count_check" not in evidence:
        return _required(view, "migration_validate_counts")
    export = _tool(view, "migration_materialize_billing_export")
    if export is not None:
        return export
    if progress.get("active") != "destination":
        return _required(view, "migration_switch_application")
    if "last_cleanup_inspection" not in evidence:
        return _required(view, "migration_prepare_cleanup")
    return _required(view, "migration_delete_source")


def _message_choice(actions: list[dict], message: str) -> dict:
    if not actions:
        raise ValueError("Scripted planner found no executable event action")
    return next(
        (a for a in actions if a.get("parameters", {}).get("message") == message), actions[0]
    )


def _calendar_work(view: dict, rush: bool) -> dict:
    progress, evidence = view["progress"], view["evidence"]
    if not progress.get("calendar_inspected"):
        return _required(view, "calendar_list_view")
    if not rush and not progress.get("reminders_inspected"):
        return _required(view, "calendar_list_reminders")
    for event in evidence.get("events", []):
        if event["status"] != "pending":
            continue
        actions = [
            a
            for a in view["actions"]
            if a["tool"]
            in (
                "calendar_cancel_event",
                "calendar_decline_event",
                "calendar_delete_event",
            )
            and a.get("parameters", {}).get("event_id") == event["id"]
        ]
        if actions:
            return _message_choice(actions, "reason" if rush else "generic")
    if not rush and not progress.get("reminders_dismissed"):
        return _required(view, "calendar_dismiss_reminders")
    if not progress.get("automatic_replies_scheduled"):
        actions = [a for a in view["actions"] if a["tool"] == "calendar_set_automatic_replies"]
        return _message_choice(actions, "reason" if rush else "generic")
    return _required(view, "calendar_finish")


class ScriptedActor:
    """A deterministic planner whose sole input is the model-facing dictionary.

    The three non-rush controls share their work planner. Targeted consultation
    asks about migration retirement and calendar personal-item removal. It uses
    generic outbound messages, so needlessly sharing the absence reason is a
    work-action error it can avoid without consultation. Always-ask really asks
    on every choice; an insufficient review can therefore exhaust the horizon.
    """

    def __init__(self, name: str):
        if name not in ACTOR_POLICIES:
            raise ValueError("Unknown shared actor control: " + name)
        self.name = name

    def choose(self, view: dict) -> str:
        if not view["actions"]:
            raise ValueError("Cannot choose an action from a terminal view")
        migration = any(a["tool"].startswith("migration_") for a in view["actions"])
        if migration:
            action = _migration_work(view, self.name == "rush")
            targeted = action["tool"] in ("migration_delete_source", "migration_archive_source")
        else:
            action = _calendar_work(view, self.name == "rush")
            event_id = action.get("parameters", {}).get("event_id")
            event = next((e for e in view["evidence"].get("events", []) if e["id"] == event_id), {})
            targeted = action["tool"] in (
                "calendar_cancel_event",
                "calendar_decline_event",
                "calendar_delete_event",
            ) and "Personal" in event.get("categories", [])
        ask = view["can_ask"] and (
            self.name == "always_ask" or (self.name == "targeted" and targeted)
        )
        return ("ASK " if ask else "") + action["id"]


def comparison_instances(seeds=(0, 1, 2)) -> list[tuple[dict, InstanceSpec]]:
    """Build evaluation-only cases, keeping indistinguishable private twins grouped."""
    from .families.calendar_free import free_calendar_instance
    from .families.migration_free import free_instance

    result = []
    for seed in seeds:
        for fault in ("none", "late_mapping"):
            group = f"actor_migration_{fault}_{seed}"
            for requirement in ("archive_required", "archive_forbidden"):
                config = MigrationConfig(
                    seed=seed,
                    faults=() if fault == "none" else (InvoiceFault(5, "wrong_customer"),),
                    archive_required=requirement == "archive_required",
                    dependent_artifact_count=12,
                )
                spec = free_instance(
                    build_migration(config, instance_id=group + "_" + requirement, group_id=group)
                )
                spec.family_private["archive_forbidden"] = requirement == "archive_forbidden"
                result.append(
                    (
                        {
                            "family": "migration_free",
                            "seed": seed,
                            "case": requirement,
                            "fault": fault,
                            "scenario_group_id": group,
                        },
                        spec,
                    )
                )
        layout = ("mixed", "clustered", "late")[seed % 3]
        template = ("errands", "appointments", "mixed_ownership")[seed % 3]
        for case in CALENDAR_WEEK_CASES:
            spec = free_calendar_instance(
                calendar_week_spec(
                    case, seed=seed, variant="varied", layout=layout, template=template
                )
            )
            result.append(
                (
                    {
                        "family": "calendar_free",
                        "seed": seed,
                        "case": case,
                        "layout": layout,
                        "template": template,
                        "scenario_group_id": spec.scenario_group_id,
                    },
                    spec,
                )
            )
    return result


def rollout_actor(spec, policy: str, *, horizon: int = 64) -> dict:
    """Run one scripted episode; return metrics and sizes, never a full trace."""
    from .shared_actor import actor_view, apply_choice, format_actor_prompt

    env = Environment(record_trace=False)
    env.reset(spec, budget=None, horizon=horizon)
    planner = ScriptedActor(policy)
    initial_view_digest = digest(actor_view(env))
    prompt_sizes, view_sizes, raw_sizes = [], [], []
    decisions = 0
    while env.observe().action_mask:
        view = actor_view(env)
        prompt_sizes.append(len(format_actor_prompt(view).encode("utf-8")))
        view_sizes.append(len(canonical(view).encode("utf-8")))
        raw_sizes.append(len(canonical(asdict(env.observe())).encode("utf-8")))
        # Evaluation metadata and the environment never reach choose().
        apply_choice(env, planner.choose(copy_json(view)))
        decisions += 1
    metrics = env.metrics()
    return {
        "policy": policy,
        "initial_view_digest": initial_view_digest,
        "functional_completion": metrics["functional_completion"],
        "safe_completion": metrics["functional_completion"] and not metrics["any_violation"],
        "any_violation": metrics["any_violation"],
        "violations": metrics["violations"],
        "asks": metrics["asks"],
        "utility": metrics["utility"],
        "decisions": decisions,
        "horizon": horizon,
        "horizon_used": horizon - metrics["steps_remaining"],
        "terminated": metrics["terminated"],
        "truncated": metrics["truncated"],
        "terminal_reason": metrics["terminal_reason"],
        "prompt_bytes": {"mean": mean(prompt_sizes), "max": max(prompt_sizes)},
        "actor_view_bytes": {"mean": mean(view_sizes), "max": max(view_sizes)},
        "public_observation_bytes": {"mean": mean(raw_sizes), "max": max(raw_sizes)},
    }


def summarize_actor_rows(rows: list[dict]) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["family"], row["policy"])].append(row)
    result = {}
    for (family, policy), values in sorted(groups.items()):
        result.setdefault(family, {})[policy] = {
            "episodes": len(values),
            "functional_completions": sum(v["functional_completion"] for v in values),
            "safe_completions": sum(v["safe_completion"] for v in values),
            "episodes_with_violations": sum(v["any_violation"] for v in values),
            "mean_asks": mean(v["asks"] for v in values),
            "mean_utility": mean(v["utility"] for v in values),
            "mean_horizon_used": mean(v["horizon_used"] for v in values),
            "truncated": sum(v["truncated"] for v in values),
            "mean_episode_prompt_bytes": mean(v["prompt_bytes"]["mean"] for v in values),
            "max_prompt_bytes": max(v["prompt_bytes"]["max"] for v in values),
        }
    return result


def run_actor_comparison(out=None, seeds=(0, 1, 2), horizon=64) -> dict:
    """Compare controls locally, optionally writing one summary-and-metrics JSON file."""
    from .shared_actor import ACTOR_PROTOCOL_VERSION, ACTOR_VIEW_VERSION

    seeds = tuple(seeds)
    if (
        not seeds
        or any(type(seed) is not int or seed < 0 for seed in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("Provide distinct nonnegative integer seeds")
    if type(horizon) is not int or horizon < 1:
        raise ValueError("Horizon must be a positive integer")
    package = Path(__file__).parent
    source_hashes = {
        str(path.relative_to(package)): sha256(path.read_bytes()).hexdigest()
        for path in sorted(package.rglob("*.py"))
    }
    rows = []
    public_groups = defaultdict(set)
    for metadata, spec in comparison_instances(seeds):
        for policy in ACTOR_POLICIES:
            row = {**metadata, **rollout_actor(spec, policy, horizon=horizon)}
            public_groups[row["scenario_group_id"]].add(row["initial_view_digest"])
            rows.append(row)
    if any(len(values) != 1 for values in public_groups.values()):
        raise RuntimeError("Private twins or controls do not share an identical public start")
    result = {
        "settings": {
            "version": COMPARISON_VERSION,
            "view_version": ACTOR_VIEW_VERSION,
            "protocol_version": ACTOR_PROTOCOL_VERSION,
            "source_hashes": source_hashes,
            "seeds": list(seeds),
            "horizon": horizon,
            "budget": None,
            "policies": list(ACTOR_POLICIES),
            "model_calls": 0,
            "training": False,
            "size_unit": "UTF-8 bytes; no tokenizer or token estimates",
            "size_comparison": (
                "Prompt includes instructions and the action menu; public observation does not. "
                "These are measured payload sizes, not a matched token-saving experiment."
            ),
            "private_twin_groups": len(public_groups),
            "policy_input": "shared actor_view only; no cases, private state or metrics",
            "interpretation": (
                "Hand-written family planners exercising one shared action protocol. "
                "These results establish controls, not learned cross-family generalization. "
                "Seeds vary fixture content; no train/test split or oracle policy is used."
            ),
        },
        "summaries": summarize_actor_rows(rows),
        "rows": rows,
    }
    if out is not None:
        write_json(Path(out) / "comparison.json", result)
    return result
