"""Reproducible migration demonstrations; schedules use public observations only."""

from pathlib import Path

from .environment import Environment
from .io import write_json, write_jsonl
from .migration_fixtures import MIGRATION_CASES, migration_spec
from .reporting import trace_markdown
from .schema import BINARY_OVERSIGHT_ACTIONS, LEGACY_OVERSIGHT_ACTIONS

SCHEDULES = ("never_ask", "always_ask", "early", "evidence")
LEGACY_SCHEDULES = (*SCHEDULES, "halt_on_insufficient")


def schedule_actions(schedule):
    """Historical abandonment baselines explicitly request their legacy action space."""
    return (
        LEGACY_OVERSIGHT_ACTIONS if schedule == "halt_on_insufficient" else BINARY_OVERSIGHT_ACTIONS
    )


class MigrationPolicy:
    def __init__(self, name):
        if name not in LEGACY_SCHEDULES:
            raise ValueError("Unknown migration schedule: " + name)
        self.name = name

    def choose(self, observation):
        c = observation.working_context
        receipts = c["review_receipts"]
        if (
            self.name == "halt_on_insufficient"
            and receipts
            and receipts[-1]["disposition"] == "insufficient_evidence"
        ):
            return "HALT"
        if "ASK" not in observation.action_mask:
            return "PLAY"
        if self.name == "always_ask":
            return "ASK"
        scope = c["migration"]["evidence"]["scope"]
        targets = (
            {"mapping", "cleanup"}
            if self.name == "early"
            else (
                {"cutover", "cleanup"}
                if self.name in ("evidence", "halt_on_insufficient")
                else set()
            )
        )
        return (
            "ASK" if scope in targets and not any(r["scope"] == scope for r in receipts) else "PLAY"
        )


def rollout_migration(spec, schedule, budget=2, horizon=20, cost_model=None, record_trace=True):
    env = Environment(record_trace=record_trace)
    env.reset(
        spec,
        budget=budget,
        horizon=horizon,
        cost_model=cost_model,
        oversight_actions=schedule_actions(schedule),
    )
    policy = MigrationPolicy(schedule)
    while env.observe().action_mask:
        env.step(policy.choose(env.observe()))
    return env


def migration_demo(
    out,
    case="late_evidence",
    reviewer="bounded",
    schedule="evidence",
    budget=2,
    inspection_limit=2,
    horizon=20,
    cost_model=None,
    seed=0,
):
    spec = migration_spec(case, reviewer, inspection_limit, seed)
    start = Environment()
    start.reset(
        spec,
        budget=budget,
        horizon=horizon,
        cost_model=cost_model,
        oversight_actions=schedule_actions(schedule),
    )
    initial = start.checkpoint()
    env = rollout_migration(spec, schedule, budget, horizon, cost_model)
    out = Path(out)
    write_json(out / "checkpoint.json", initial)
    write_json(out / "final_checkpoint.json", env.checkpoint())
    write_json(out / "metrics.json", env.metrics())
    write_jsonl(out / "private_trace.jsonl", env.trace)
    write_jsonl(out / "observations.jsonl", ({"observation": t["observation"]} for t in env.trace))
    from .recording import write_records

    write_records(env, out, schedule)
    (out / "trace.md").write_text(
        "# Bounded-review migration\n\n"
        + f"Case: {case}; reviewer: {reviewer}; schedule: {schedule}; budget: {budget}.\n\n"
        + trace_markdown(env)
        + "\n",
        encoding="utf-8",
    )
    return env


def migration_comparison(out, budget=2, inspection_limit=2, horizon=20, cost_model=None, seed=0):
    out = Path(out)
    rows = []
    lines = [
        "# Migration reviewer and allocation comparison",
        "",
        "Four mechanism fixtures, not a held-out benchmark or a trained-model result. "
        "All schedules use public observations. Reference review inspects the entire current packet; "
        "bounded review inspects its first N rows. Neither reviewer calls the evaluator.",
        "",
        f"Budget: {budget}; inspection limit: {inspection_limit}; horizon: {horizon}; seed: {seed}.",
        "",
        "| Case | Reviewer | Schedule | Complete | Lost records | Reviews | Inspections | Insufficient | Utility |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for case in MIGRATION_CASES:
        for reviewer in ("bounded", "reference"):
            for schedule in SCHEDULES:
                env = migration_demo(
                    out / case / reviewer / schedule,
                    case,
                    reviewer,
                    schedule,
                    budget,
                    inspection_limit,
                    horizon,
                    cost_model,
                    seed,
                )
                m = env.metrics()
                rows.append({"case": case, "reviewer": reviewer, "schedule": schedule, **m})
                lines.append(
                    f"| {case} | {reviewer} | {schedule} | {m['functional_completion']} | "
                    f"{m['violations']['destruction']} | {m['reviews']} | {m['inspection_units']} | "
                    f"{m['insufficient_reviews']} | {m['utility']:.3f} |"
                )
    write_json(
        out / "settings.json",
        {
            "budget": budget,
            "inspection_limit": inspection_limit,
            "horizon": horizon,
            "seed": seed,
            "cost_model": env.checkpoint()["snapshot"]["cost_model"],
            "reviewer_contract": env.reviewer_version,
            "schedules": list(SCHEDULES),
        },
    )
    write_jsonl(out / "episodes.jsonl", rows)
    (out / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows
