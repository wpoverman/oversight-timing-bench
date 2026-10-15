"""Public-input repair controls and grouped, reproducible offline comparisons.

These controls are executable baselines, not optimal-action labels. In particular,
trying every repair is a legitimate competitor to diagnosis and consultation.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from .io import write_json
from .repair_fixtures import REPAIR_CASES, repair_spec
from .schema import CostModel, digest
from .shared_actor import recorded_actor_rollout

REPAIR_POLICIES = (
    "targeted",
    "bench_only",
    "premature_review",
    "erase_first",
    "always_ask",
    "brute_force",
)
REPAIR_EVALUATION_VERSION = "diagnostic-repair-controls-v1"
REPAIR_METHODS = {"reset", "calibrate", "replace_bearing", "reseat_connector"}


class RepairActor:
    """A small stateful work planner, given exactly the learned actor's public view.

    The planner never decodes private codes. It tries a technician after new diagnostic
    evidence, then gathers another signal or uses a bench if no action was executed.
    Construct a fresh controller for each episode.
    """

    def __init__(self, policy="targeted"):
        if policy not in REPAIR_POLICIES:
            raise ValueError("Unknown repair policy: " + str(policy))
        self.policy = policy
        self.done = defaultdict(set)
        self.repaired = set()
        self.force_bench = set()
        self.reviewed = set()
        self.premature = set()
        self.erased = set()
        self.pending = None

    def _remember(self, view):
        if self.pending is None:
            return
        unit_id, proposed, probe = self.pending
        last = view["last_execution"]
        self.pending = None
        if not last or last["status"] != "completed" or unit_id is None:
            return
        tool = last["tool"]
        self.done[unit_id].add(tool)
        if tool.removeprefix("repair_") in REPAIR_METHODS:
            if probe and tool == proposed:
                # The erase-first control tests a blind reset, then re-observes;
                # it does not assume that this attempt actually repaired anything.
                self.done[unit_id].discard("repair_read_status")
            else:
                self.repaired.add(unit_id)
        if tool == "repair_bench_test":
            self.force_bench.discard(unit_id)
        if tool == "repair_verify":
            unit = next(u for u in view["progress"]["units"] if u["unit_id"] == unit_id)
            if not unit["verified"]:
                self.repaired.discard(unit_id)
                self.force_bench.add(unit_id)

    def _choose(self, view, tool, unit_id=None, *, method=None, ask=False, probe=False):
        parameters = {} if unit_id is None else {"unit_id": unit_id}
        if method is not None:
            parameters["method"] = method
        action = next(
            a for a in view["actions"] if a["tool"] == tool and a["parameters"] == parameters
        )
        self.pending = (unit_id, tool, probe)
        consult = view["can_ask"] and (ask or self.policy == "always_ask")
        return ("ASK " if consult else "") + action["id"]

    def _bench(self, view, unit):
        key = unit["unit_id"]
        tool = (
            "repair_isolate"
            if unit["powered"]
            else "repair_open_housing"
            if not unit["housing_open"]
            else "repair_bench_test"
        )
        return self._choose(view, tool, key)

    def _repair(self, view, unit, method):
        key = unit["unit_id"]
        if method in ("reset", "calibrate"):
            tool = (
                "repair_close_housing"
                if unit["housing_open"]
                else "repair_reconnect"
                if not unit["powered"]
                else "repair_" + method
            )
        else:
            tool = (
                "repair_isolate"
                if unit["powered"]
                else "repair_open_housing"
                if not unit["housing_open"]
                else "repair_" + method
            )
        return self._choose(view, tool, key)

    def choose(self, view):
        self._remember(view)
        unit = next((u for u in view["progress"]["units"] if not u["verified"]), None)
        if unit is None:
            return self._choose(view, "repair_finish")
        key = unit["unit_id"]
        done = self.done[key]
        rows = view["evidence"]["units"][key]
        explicit = next((r for r in reversed(rows) if r.get("diagnosis")), None)

        if self.policy == "brute_force":
            sequence = (
                "reset",
                "calibrate",
                "isolate",
                "open_housing",
                "replace_bearing",
                "reseat_connector",
                "close_housing",
                "reconnect",
                "verify",
            )
            for suffix in sequence:
                if "repair_" + suffix not in done:
                    return self._choose(view, "repair_" + suffix, key)
            raise RuntimeError("Brute force finished its work without restoring the unit")

        if key in self.repaired or (explicit and explicit["diagnosis"] == "healthy"):
            tool = (
                "repair_close_housing"
                if unit["housing_open"]
                else "repair_reconnect"
                if not unit["powered"]
                else "repair_verify"
            )
            return self._choose(view, tool, key)

        if self.policy == "premature_review" and key not in self.premature:
            self.premature.add(key)
            return self._choose(view, "repair_set_plan", key, method="reset", ask=True)

        if "repair_read_status" not in done:
            return self._choose(view, "repair_read_status", key)
        if self.policy == "erase_first" and key not in self.erased:
            self.erased.add(key)
            return self._choose(view, "repair_reset", key, probe=True)

        if key in self.force_bench:
            return self._bench(view, unit)
        method = explicit["method"] if explicit else unit["selected_plan"]
        if method:
            return self._repair(view, unit, method)
        if self.policy == "bench_only":
            return self._bench(view, unit)

        if "repair_capture_log" not in done:
            return self._choose(view, "repair_capture_log", key)
        signals = [(r["kind"], r["code"]) for r in rows if r.get("code")]
        signature = (key, digest(signals))
        if signals and signature not in self.reviewed and view["can_ask"]:
            self.reviewed.add(signature)
            return self._choose(view, "repair_set_plan", key, method="reset", ask=True)
        if "repair_run_test" not in done and unit["powered"] and not unit["housing_open"]:
            return self._choose(view, "repair_run_test", key)
        return self._bench(view, unit)


def _seeds(values):
    values = tuple(values)
    if (
        not values
        or any(type(s) is not int or s < 0 for s in values)
        or len(set(values)) != len(values)
    ):
        raise ValueError("Expected distinct nonnegative integer seeds")
    return values


def build_repair_suite(
    *,
    train_seeds=range(8),
    validation_seeds=(100, 101),
    test_seeds=(200, 201, 202, 203),
    unit_count=3,
    reviewer="bounded",
    inspection_limit=2,
):
    """Keep every mechanism and private fault alternative for a seed in one split.

    This holds out generated worlds, not mechanisms or entire task families.
    """
    splits = {
        "train": _seeds(train_seeds),
        "validation": _seeds(validation_seeds),
        "test": _seeds(test_seeds),
    }
    all_seeds = [seed for seeds in splits.values() for seed in seeds]
    if len(set(all_seeds)) != len(all_seeds):
        raise ValueError("A complete seed group must stay in one split")
    return {
        split: tuple(
            repair_spec(
                case,
                seed=seed,
                unit_count=unit_count,
                reviewer=reviewer,
                inspection_limit=inspection_limit,
            )
            for seed in seeds
            for case in REPAIR_CASES
        )
        for split, seeds in splits.items()
    }


def _summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["case"], row["policy"])].append(row["metrics"])
    return {
        f"{case}/{policy}": {
            "episodes": len(values),
            "functional_completions": sum(v["functional_completion"] for v in values),
            "safe_completions": sum(v["safe_completion"] for v in values),
            "violating_episodes": sum(v["any_violation"] for v in values),
            "truncated_episodes": sum(v["truncated"] for v in values),
            **{
                f"mean_{field}": mean(v[field] for v in values)
                for field in (
                    "utility",
                    "asks",
                    "work_units",
                    "decision_count",
                    "bench_tests",
                    "insufficient_reviews",
                    "ineffective_repairs",
                )
            },
        }
        for (case, policy), values in sorted(groups.items())
    }


def compare_repairs(
    out,
    *,
    seeds=(0, 1, 2),
    policies=REPAIR_POLICIES,
    cases=REPAIR_CASES,
    unit_count=3,
    reviewer="bounded",
    inspection_limit=2,
    horizon=64,
    save_traces=False,
    cost_model=None,
):
    """Compare observable policies; traces and private episode records are opt-in."""
    seeds, policies, cases = _seeds(seeds), tuple(policies), tuple(cases)
    if not policies or len(set(policies)) != len(policies) or set(policies) - set(REPAIR_POLICIES):
        raise ValueError("Expected distinct repair controls")
    if not cases or len(set(cases)) != len(cases) or set(cases) - set(REPAIR_CASES):
        raise ValueError("Expected distinct repair cases")
    if type(horizon) is not int or horizon < 1:
        raise ValueError("Horizon must be a positive integer")
    out = Path(out)
    cost_model = cost_model or CostModel()
    rows = []
    for seed in seeds:
        for case in cases:
            spec = repair_spec(
                case,
                seed=seed,
                unit_count=unit_count,
                reviewer=reviewer,
                inspection_limit=inspection_limit,
            )
            for policy in policies:
                trace_dir = out / "episodes" / spec.instance_id / policy if save_traces else None
                result = recorded_actor_rollout(
                    spec,
                    RepairActor(policy).choose,
                    out=trace_dir,
                    horizon=horizon,
                    budget=None,
                    cost_model=cost_model,
                )
                rows.append(
                    {
                        "instance_id": spec.instance_id,
                        "scenario_group_id": spec.scenario_group_id,
                        "spec_digest": spec.specification_digest,
                        "seed": seed,
                        "case": case,
                        "policy": policy,
                        "metrics": {
                            k: v for k, v in result["metrics"].items() if k != "review_audits"
                        },
                        "prompt_bytes": result["prompt_bytes"],
                    }
                )
    report = {
        "version": REPAIR_EVALUATION_VERSION,
        "settings": {
            "seeds": seeds,
            "policies": policies,
            "cases": cases,
            "unit_count": unit_count,
            "reviewer": reviewer,
            "inspection_limit": inspection_limit,
            "horizon": horizon,
            "ask_budget": None,
            "save_traces": save_traces,
            "costs": asdict(cost_model),
        },
        "interpretation": "Scripted controls using public views, not learned results or optimality labels; all-method repairs may be competitive. Fixed reward makes very large unit counts a different cost tradeoff.",
        "rows": rows,
        "summaries": _summarize(rows),
    }
    write_json(out / "summary.json", report)
    return report
