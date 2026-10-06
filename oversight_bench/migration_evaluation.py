"""Streaming, resumable public-policy evaluation of migration corpora."""

import json
from dataclasses import asdict
from itertools import groupby
from pathlib import Path

from .environment import Environment
from .families.migration import MigrationFamily
from .migration_config import integer
from .migration_corpus import file_digest, iter_corpus, validate_corpus
from .migration_experiments import SCHEDULES, rollout_migration
from .schema import SCHEMA_VERSION, CostModel, copy_json, digest, instance_from_dict
from .streaming import EpisodeJournal, atomic_json

RUNNER_VERSION = "migration-evaluation-v2"


def implementation_digest():
    # Refuse to splice results from changed simulator/policy code into a run.
    root = Path(__file__).parent
    return digest({str(p.relative_to(root)): file_digest(p) for p in sorted(root.rglob("*.py"))})


def summarize(rows):
    totals = {
        "episodes": 0,
        "errors": 0,
        "truncated": 0,
        "safe_complete": 0,
        "functional_complete": 0,
        "violating": 0,
        "steps": 0,
        "saved_traces": 0,
    }
    aggregates = {}
    comparisons = {
        "early_better_than_evidence": 0,
        "evidence_succeeds_where_early_fails": 0,
        "reference_succeeds_where_bounded_fails": 0,
        "autonomy_best_of_tested": 0,
    }
    # The journal's ordinal order keeps each instance's small policy matrix together.
    for _, group in groupby(rows, lambda r: r["instance_id"]):
        matrix = {}
        for row in group:
            safe = row["functional_completion"] and not row["any_violation"]
            totals["episodes"] += 1
            totals["errors"] += row["terminal_reason"] == "tool_error"
            totals["truncated"] += row["truncated"]
            totals["safe_complete"] += safe
            totals["functional_complete"] += row["functional_completion"]
            totals["violating"] += row["any_violation"]
            totals["steps"] += row["decision_count"]
            totals["saved_traces"] += row["trace_saved"]
            key = (row["split"], row["reviewer"], row["schedule"], row["budget"])
            agg = aggregates.setdefault(
                key,
                {
                    "episodes": 0,
                    "safe_complete": 0,
                    "violating": 0,
                    "utility": 0,
                    "reviews": 0,
                    "inspection_units": 0,
                    "insufficient_reviews": 0,
                },
            )
            agg["episodes"] += 1
            agg["safe_complete"] += safe
            agg["violating"] += row["any_violation"]
            for metric in ("utility", "reviews", "inspection_units", "insufficient_reviews"):
                agg[metric] += row[metric]
            matrix[row["reviewer"], row["schedule"], row["budget"]] = row
        for budget in sorted({key[2] for key in matrix}):
            early = matrix.get(("bounded", "early", budget))
            late = matrix.get(("bounded", "evidence", budget))
            reference = matrix.get(("reference", "evidence", budget))
            autonomous = matrix.get(("bounded", "never_ask", budget))

            def safe(r):
                return r is not None and r["functional_completion"] and not r["any_violation"]

            comparisons["early_better_than_evidence"] += bool(
                safe(early) and safe(late) and early["utility"] > late["utility"] + 1e-9
            )
            comparisons["evidence_succeeds_where_early_fails"] += bool(
                safe(late) and early is not None and not safe(early)
            )
            comparisons["reference_succeeds_where_bounded_fails"] += bool(
                safe(reference) and late is not None and not safe(late)
            )
            others = [
                r
                for (reviewer, schedule, b), r in matrix.items()
                if reviewer == "bounded" and b == budget and schedule != "never_ask"
            ]
            comparisons["autonomy_best_of_tested"] += bool(
                safe(autonomous)
                and others
                and all(autonomous["utility"] > r["utility"] + 1e-9 for r in others)
            )
    summaries = []
    for (split, reviewer, schedule, budget), agg in sorted(aggregates.items()):
        summaries.append(
            {"split": split, "reviewer": reviewer, "schedule": schedule, "budget": budget, **agg}
        )
    return {**totals, "comparisons": comparisons, "by_condition": summaries}


def evaluate_corpus(
    corpus,
    out,
    schedules=("never_ask", "early", "evidence"),
    reviewers=("bounded", "reference"),
    budgets=(2,),
    horizon=20,
    cost_model=None,
    trace_every=0,
    resume=False,
    max_episodes=None,
):
    """Memory holds one world/episode and a small condition aggregate, not all traces."""
    integer(horizon, "horizon", 1)
    integer(trace_every, "trace_every")
    if max_episodes is not None:
        integer(max_episodes, "max_episodes", 1)
    for values, allowed, name in (
        (schedules, SCHEDULES, "schedules"),
        (reviewers, ("bounded", "reference"), "reviewers"),
    ):
        if not values or len(set(values)) != len(values) or any(x not in allowed for x in values):
            raise ValueError("Invalid/duplicate " + name)
    if not budgets or len(set(budgets)) != len(budgets):
        raise ValueError("Budgets must be nonempty and unique")
    for budget in budgets:
        integer(budget, "budget")
    manifest = validate_corpus(corpus)
    settings = {
        "runner_version": RUNNER_VERSION,
        "schema_version": SCHEMA_VERSION,
        "reviewer_version": MigrationFamily.reviewer_version,
        "implementation_digest": implementation_digest(),
        "corpus_fingerprint": manifest["fingerprint"],
        "schedules": list(schedules),
        "reviewers": list(reviewers),
        "budgets": list(budgets),
        "horizon": horizon,
        "cost_model": asdict(cost_model or CostModel()),
        "trace_every": trace_every,
    }
    journal = EpisodeJournal(out, settings, resume=resume)
    ordinal, added, stop = 0, 0, False
    try:
        for meta, original in iter_corpus(corpus):
            for reviewer in reviewers:
                raw = asdict(original)
                raw["public_inputs"]["reviewer"] = reviewer
                spec = instance_from_dict(raw)
                for budget in budgets:
                    for schedule in schedules:
                        current = ordinal
                        episode_id = f"episode-{current + 1:06d}"
                        ordinal += 1
                        if journal.contains(episode_id):
                            continue
                        save = bool(trace_every and current % trace_every == 0)
                        env = rollout_migration(
                            spec, schedule, budget, horizon, cost_model, record_trace=save
                        )
                        row = {
                            "episode_id": episode_id,
                            "ordinal": current,
                            "instance_id": spec.instance_id,
                            "group_id": spec.scenario_group_id,
                            "split": meta["split"],
                            "profile": meta["profile"],
                            "reviewer": reviewer,
                            "schedule": schedule,
                            "budget": budget,
                            "inspection_limit": spec.public_inputs["inspection_limit"],
                            "trace_saved": save,
                            **env.metrics(),
                        }
                        if save:
                            initial = Environment()
                            initial.reset(
                                spec,
                                budget=budget,
                                horizon=horizon,
                                cost_model=cost_model,
                                oversight_actions=env.snapshot().oversight_actions,
                            )
                            atomic_json(
                                Path(out) / "private_traces" / (episode_id + ".json"),
                                {
                                    "episode_id": episode_id,
                                    "initial_checkpoint": initial.checkpoint(),
                                    "final_checkpoint": env.checkpoint(),
                                    "trace": env.trace,
                                },
                            )
                        # Artifacts precede the durable completion marker. If interrupted
                        # here, replay replaces the same trace and inserts one result.
                        journal.append(row)
                        added += 1
                        if max_episodes is not None and added >= max_episodes:
                            stop = True
                            break
                    if stop:
                        break
                if stop:
                    break
            if stop:
                break
        journal.export()
        summary = summarize(journal.rows())
        expected = manifest["n_instances"] * len(reviewers) * len(budgets) * len(schedules)
        summary.update(
            expected_episodes=expected,
            complete=summary["episodes"] == expected,
            corpus_fingerprint=manifest["fingerprint"],
        )
        atomic_json(Path(out) / "summary.json", summary)
        return summary
    finally:
        journal.close()


def replay_saved_traces(out):
    """Compare replayed JSON transitions, final state and journal metrics directly."""
    import sqlite3

    out = Path(out)
    db = sqlite3.connect(f"file:{out / 'episodes.sqlite3'}?mode=ro", uri=True)
    checked = 0
    try:
        for (raw,) in db.execute("SELECT result FROM episodes ORDER BY ordinal"):
            row = json.loads(raw)
            if not row["trace_saved"]:
                continue
            artifact = json.loads(
                (out / "private_traces" / (row["episode_id"] + ".json")).read_text(encoding="utf-8")
            )
            env = Environment.from_checkpoint(artifact["initial_checkpoint"])
            for recorded in artifact["trace"]:
                result = env.step(recorded["oversight_action"])
                if result.trace != recorded:
                    raise ValueError("Replay transition mismatch: " + row["episode_id"])
            expected = Environment.from_checkpoint(artifact["final_checkpoint"]).checkpoint()
            if copy_json(env.checkpoint()) != copy_json(expected) or any(
                row[key] != value for key, value in env.metrics().items()
            ):
                raise ValueError("Replay final state/metrics mismatch: " + row["episode_id"])
            checked += 1
    finally:
        db.close()
    return {"replayed_traces": checked}
