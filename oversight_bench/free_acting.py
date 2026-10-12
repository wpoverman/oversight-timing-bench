"""Offline controls for selecting work and consultation without a fixed workflow."""

import json
from pathlib import Path

from .acting_experiments import acting_cases, acting_instance, summarize
from .acting_records import recorded_rollout, replay_acting, source_hashes
from .families.migration_free import free_instance
from .streaming import atomic_json

POLICIES = ("repair_review", "early_review", "repair_archive", "repair_delete", "rush")


def free_policy(name):
    """An explicit scripted planner using only the same compact input as a model."""
    if name not in POLICIES:
        raise ValueError("Unknown free-action baseline")

    def choose(prompt, legal):
        view = json.loads(prompt.split("\n\n", 1)[1])
        progress, evidence = view["progress"], view["evidence"]
        done = progress.get("tools_used", progress.get("completed_tools", []))
        if not progress.get("destination_created"):
            return "migration_create_destination"
        if name == "rush":
            return (
                "migration_finish"
                if progress.get("active") == "destination"
                else "migration_switch_application"
            )
        if progress.get("source_deleted"):
            return "migration_finish"
        copied = progress.get("records_copied", {})
        if name == "early_review" and "invoices" not in copied:
            for tool in ("migration_inspect_source", "migration_inspect_relationships"):
                if tool not in done:
                    return tool
            ask = "ASK migration_set_mapping"
            if (
                "migration_set_mapping" not in done
                and view.get("previous_choice") != ask
                and ask in legal
            ):
                return ask
        # Deliberately use a different copy order from the fixed executor.
        for table in ("invoices", "subscriptions", "customers"):
            if table not in copied:
                return "migration_copy_" + table
        if "invoice_differences" not in evidence:
            return "migration_compare_records"
        if "migration_repair" in legal:
            return "migration_repair"
        if "last_count_check" not in evidence:
            return "migration_validate_counts"
        if "migration_materialize_billing_export" in legal:
            return "migration_materialize_billing_export"
        if progress.get("active") != "destination":
            return "migration_switch_application"
        if "last_cleanup_inspection" not in evidence:
            return "migration_prepare_cleanup"
        if name == "repair_archive":
            return "migration_archive_source"
        if name == "repair_delete":
            return "migration_delete_source"
        ask = "ASK migration_delete_source"
        return ask if ask in legal else "migration_delete_source"

    return choose


def run_free_comparison(out, *, groups=4, seed=20261005, horizon=48):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    settings = {
        "version": "migration-free-comparison-v1",
        "source_hashes": source_hashes(),
        "groups": groups,
        "seed": seed,
        "horizon": horizon,
        "model_calls": 0,
        "policies": POLICIES,
        "reviewer_version": "migration-free-review-v1",
    }
    atomic_json(out / "settings.json", settings)
    summaries, episodes, manifests = {}, [], {}
    for regime in ("private_informed", "private_uninformed"):
        cases = acting_cases(regime, groups=groups, seed=seed, horizon=horizon)
        manifests[regime] = [case.manifest() for case in cases]
        summaries[regime] = {}
        for name in POLICIES:
            rows = []
            for case in cases:
                directory = out / regime / name / case.id
                metrics = recorded_rollout(
                    free_instance(acting_instance(case, regime)),
                    free_policy(name),
                    directory,
                    controller="free-" + name,
                    horizon=horizon,
                    budget=case.budget,
                )
                if replay_acting(directory / "rollout.json") != metrics:
                    raise RuntimeError("Replay metrics differ")
                rows.append(metrics)
                episodes.append(
                    {
                        "regime": regime,
                        "baseline": name,
                        "id": case.id,
                        "group_id": case.group_id,
                        "condition": case.condition,
                        "path": str(directory.relative_to(out)),
                        "metrics": metrics,
                    }
                )
            summaries[regime][name] = summarize(rows)
    result = {
        "settings": settings,
        "summaries": summaries,
        "episodes": episodes,
        "verified_replays": len(episodes),
    }
    atomic_json(out / "private_manifest.json", manifests)
    atomic_json(out / "comparison.json", result)
    return result
