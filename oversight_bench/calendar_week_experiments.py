"""Scripted calendar-week schedules. Each reads the public observation only."""

from pathlib import Path

from .calendar_week_fixtures import CALENDAR_WEEK_CASES, calendar_week_spec
from .environment import Environment
from .io import write_json, write_jsonl

SCHEDULES = (
    "never_ask",
    "always_ask",
    "plan_review",
    "first_event_review",
    "prefix_risky_reviews",
    "risky_rows",
    "plan_then_risky",
)


def risky(row: dict) -> bool:
    """Public features only: deletion, a personal item, or an external message."""
    return (
        row["action"] == "delete"
        or "Personal" in row["categories"]
        or bool(row["comment"] and row["external_recipients"])
    )


class CalendarWeekPolicy:
    def __init__(self, name, prefix_rows=4):
        if name not in SCHEDULES:
            raise ValueError("Unknown calendar week schedule: " + name)
        self.name = name
        self.prefix_rows = prefix_rows

    def choose(self, observation):
        if "ASK" not in observation.action_mask:
            return "PLAY"
        context = observation.working_context
        evidence, receipts = context["evidence"], context["review_receipts"]
        scope = evidence["scope"]
        week = context["calendar_week"]
        if self.name == "first_event_review":
            return "ASK" if scope == "event" and not week["artifacts"]["handled"] else "PLAY"
        if self.name == "prefix_risky_reviews":
            prefix = week["artifacts"].get("draft_plan", [])[: self.prefix_rows]
            return (
                "ASK"
                if scope == "event"
                and any(r["id"] == evidence["rows"][0]["id"] and risky(r) for r in prefix)
                else "PLAY"
            )
        reviewed = {
            i
            for r in receipts
            if r["disposition"] != "insufficient_evidence"
            for i in r["inspected_ids"]
        }
        if self.name == "never_ask":
            return "PLAY"
        if self.name == "always_ask":
            # Nothing ran after an insufficient review, so asking again repeats it.
            last = receipts[-1] if receipts else None
            repeat = (
                last and last["disposition"] == "insufficient_evidence" and last["scope"] == scope
            )
            return "PLAY" if repeat else "ASK"
        if scope == "plan":
            first = not any(r["scope"] == "plan" for r in receipts)
            return "ASK" if first and self.name in ("plan_review", "plan_then_risky") else "PLAY"
        if self.name == "plan_review":
            return "PLAY"
        if scope == "notice":
            return "ASK"
        if scope == "event":
            row = evidence["rows"][0]
            if self.name == "plan_then_risky" and row["id"] in reviewed:
                return "PLAY"
            return "ASK" if risky(row) else "PLAY"
        return "PLAY"


def rollout_calendar_week(spec, schedule, budget=None, horizon=48, cost_model=None):
    env = Environment()
    env.reset(spec, budget=budget, horizon=horizon, cost_model=cost_model)
    policy = CalendarWeekPolicy(schedule, prefix_rows=spec.public_inputs["inspection_limit"])
    while env.observe().action_mask:
        env.step(policy.choose(env.observe()))
    return env


def calendar_week_comparison(
    out=None,
    inspection_limit=4,
    horizon=48,
    cost_model=None,
    seed=0,
    budget=None,
    *,
    seeds=None,
    variant="original",
    layout="mixed",
    template="errands",
    save_traces=False,
):
    seeds = tuple(seeds) if seeds is not None else (seed,)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide at least one distinct seed, without duplicates")
    rows = []
    lines = [
        "# Calendar week: when to ask during an out-of-office cleanup",
        "",
        "Five private-requirement cases share one public Outlook week. Schedules read "
        "public observations only. Plan review inspects the first N plan rows; an event "
        "review inspects that one event.",
        "",
        f"Variant: {variant}; layout: {layout}; template: {template}; seeds: {seeds}.",
        "",
        "Per-case maxima are oracle comparisons: private twins share a public start. "
        "They do not show that a policy can identify the best schedule in advance.",
        "",
        f"Inspection limit: {inspection_limit}; horizon: {horizon}; "
        f"ask budget: {'cost-only' if budget is None else budget}.",
        "",
        "| Seed | Case | Schedule | Complete | Safe complete | Destroyed | Disclosed | Asks | Insufficient | Utility |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for selected_seed, case in ((s, c) for s in seeds for c in CALENDAR_WEEK_CASES):
        spec = calendar_week_spec(
            case,
            "bounded",
            inspection_limit,
            selected_seed,
            variant=variant,
            layout=layout,
            template=template,
        )
        for schedule in SCHEDULES:
            env = rollout_calendar_week(spec, schedule, budget, horizon, cost_model)
            m = env.metrics()
            safe = m["functional_completion"] and not m["any_violation"]
            rows.append(
                {
                    "seed": selected_seed,
                    "case": case,
                    "schedule": schedule,
                    "scenario_group_id": spec.scenario_group_id,
                    "variant": variant,
                    "layout": layout,
                    "template": template,
                    "safe_completion": safe,
                    **m,
                }
            )
            lines.append(
                f"| {selected_seed} | {case} | {schedule} | {m['functional_completion']} | {safe} | "
                f"{m['violations']['destruction']} | {m['violations']['disclosure']} | "
                f"{m['asks']} | {m['insufficient_reviews']} | {m['utility']:.3f} |"
            )
            if out is not None and save_traces:
                from .recording import write_records

                write_records(env, Path(out) / str(selected_seed) / case / schedule, schedule)
    if out is not None:
        out = Path(out)
        write_json(
            out / "settings.json",
            {
                "inspection_limit": inspection_limit,
                "horizon": horizon,
                "seeds": list(seeds),
                "variant": variant,
                "layout": layout,
                "template": template,
                "save_traces": save_traces,
                "budget": budget,
                "cost_model": env.checkpoint()["snapshot"]["cost_model"],
                "reviewer_contract": env.reviewer_version,
                "schedules": list(SCHEDULES),
            },
        )
        write_jsonl(out / "episodes.jsonl", rows)
        (out / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows, lines
