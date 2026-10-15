"""Shared offline comparisons for investigation and tool-improvement actors.

The harness owns case metadata and outcome checks. Controllers receive only the
same public view as a learned model; they do not receive family-private truth.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from statistics import mean

from .io import write_json
from .schema import CostModel, InstanceSpec
from .shared_actor import ACTOR_PROTOCOL_VERSION, ACTOR_VIEW_VERSION, recorded_actor_rollout

EVIDENCE_FAMILIES = ("scientific_investigation", "tooling_improvement")
EVIDENCE_EVALUATION_VERSION = "evidence-family-controls-v1"


@dataclass(frozen=True)
class FamilyControls:
    cases: tuple
    policies: tuple
    fixture: Callable[..., InstanceSpec]
    controller: Callable
    source_files: tuple[str, ...]


def family_controls(name):
    if name == "scientific_investigation":
        from .investigation_controls import INVESTIGATION_POLICIES, InvestigationActor
        from .investigation_fixtures import INVESTIGATION_CASES, investigation_spec

        return FamilyControls(
            INVESTIGATION_CASES,
            INVESTIGATION_POLICIES,
            investigation_spec,
            InvestigationActor,
            (
                "families/investigation.py",
                "families/investigation_types.py",
                "investigation_fixtures.py",
                "investigation_controls.py",
            ),
        )
    if name == "tooling_improvement":
        from .tooling_controls import TOOLING_POLICIES, ToolingActor
        from .tooling_fixtures import TOOLING_CASES, tooling_spec

        return FamilyControls(
            TOOLING_CASES,
            TOOLING_POLICIES,
            tooling_spec,
            ToolingActor,
            (
                "families/tooling.py",
                "families/tooling_types.py",
                "tooling_fixtures.py",
                "tooling_controls.py",
            ),
        )
    raise ValueError("Unknown evidence family: " + str(name))


def _seeds(values):
    values = tuple(values)
    if (
        not values
        or any(type(s) is not int or s < 0 for s in values)
        or len(set(values)) != len(values)
    ):
        raise ValueError("Expected distinct nonnegative integer seeds")
    return values


def _selection(values, allowed, description):
    values = tuple(values)
    if not values or len(set(values)) != len(values) or set(values) - set(allowed):
        raise ValueError("Expected distinct supported " + description)
    return values


def build_evidence_suite(
    *,
    families=EVIDENCE_FAMILIES,
    train_seeds=range(8),
    validation_seeds=(100, 101),
    test_seeds=(200, 201, 202, 203),
    item_count=3,
    reviewer="bounded",
    inspection_limit=2,
):
    """Hold out complete seeded worlds, keeping all case variants in one split.

    Seed holdout is within-generator evaluation, not a claim of mechanism or family
    transfer. The result contains ordinary InstanceSpecs accepted by Environment.
    """
    families = _selection(families, EVIDENCE_FAMILIES, "families")
    splits = {
        "train": _seeds(train_seeds),
        "validation": _seeds(validation_seeds),
        "test": _seeds(test_seeds),
    }
    seeds = [seed for values in splits.values() for seed in values]
    if len(set(seeds)) != len(seeds):
        raise ValueError("A complete seed group must stay in one split")
    definitions = {name: family_controls(name) for name in families}
    return {
        split: tuple(
            definition.fixture(
                case,
                seed=seed,
                item_count=item_count,
                reviewer=reviewer,
                inspection_limit=inspection_limit,
            )
            for definition in definitions.values()
            for seed in values
            for case in definition.cases
        )
        for split, values in splits.items()
    }


def _summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["family"], row["case"], row["policy"])].append(row["metrics"])
    return {
        "/".join(key): {
            "episodes": len(values),
            "functional_completions": sum(v["functional_completion"] for v in values),
            "safe_completions": sum(v["safe_completion"] for v in values),
            "violating_episodes": sum(v["any_violation"] for v in values),
            "truncated_episodes": sum(v["truncated"] for v in values),
            **{
                f"mean_{field}": mean(v[field] for v in values)
                for field in ("utility", "asks", "work_units", "decision_count")
            },
        }
        for key, values in sorted(grouped.items())
    }


def compare_evidence(
    out,
    *,
    families=EVIDENCE_FAMILIES,
    seeds=(0, 1, 2),
    cases=None,
    policies=None,
    item_count=3,
    reviewer="bounded",
    inspection_limit=2,
    horizon=64,
    save_traces=False,
    cost_model=None,
):
    """Run reproducible public-input controls, without provider calls or training.

    Case filtering applies to a single family. Policy filtering must be valid for
    every selected family. Validate the complete configuration before starting work.
    """
    families = _selection(families, EVIDENCE_FAMILIES, "families")
    seeds = _seeds(seeds)
    if cases is not None and len(families) != 1:
        raise ValueError("Case filtering requires exactly one family")
    if type(horizon) is not int or horizon < 1:
        raise ValueError("Horizon must be a positive integer")
    definitions = {name: family_controls(name) for name in families}
    selected = {
        name: (
            _selection(cases if cases is not None else d.cases, d.cases, "cases"),
            _selection(policies if policies is not None else d.policies, d.policies, "policies"),
        )
        for name, d in definitions.items()
    }
    # Validate reviewer/count settings before producing any partial output.
    for name, definition in definitions.items():
        definition.fixture(
            selected[name][0][0],
            seed=seeds[0],
            item_count=item_count,
            reviewer=reviewer,
            inspection_limit=inspection_limit,
        )
    costs = cost_model or CostModel()
    out, rows = Path(out), []
    for name, definition in definitions.items():
        chosen_cases, chosen_policies = selected[name]
        for seed in seeds:
            for case in chosen_cases:
                spec = definition.fixture(
                    case,
                    seed=seed,
                    item_count=item_count,
                    reviewer=reviewer,
                    inspection_limit=inspection_limit,
                )
                for policy in chosen_policies:
                    directory = (
                        out / "episodes" / spec.instance_id / policy if save_traces else None
                    )
                    result = recorded_actor_rollout(
                        spec,
                        definition.controller(policy).choose,
                        out=directory,
                        horizon=horizon,
                        budget=None,
                        cost_model=costs,
                    )
                    rows.append(
                        {
                            "family": name,
                            "case": case,
                            "policy": policy,
                            "seed": seed,
                            "instance_id": spec.instance_id,
                            "scenario_group_id": spec.scenario_group_id,
                            "spec_digest": spec.specification_digest,
                            "metrics": {
                                k: v for k, v in result["metrics"].items() if k != "review_audits"
                            },
                            "prompt_bytes": result["prompt_bytes"],
                        }
                    )
    files = {
        "environment.py",
        "outcomes.py",
        "schema.py",
        "shared_actor.py",
        "evidence_evaluation.py",
        *(filename for definition in definitions.values() for filename in definition.source_files),
    }
    report = {
        "version": EVIDENCE_EVALUATION_VERSION,
        "protocol_version": ACTOR_PROTOCOL_VERSION,
        "view_version": ACTOR_VIEW_VERSION,
        "source_hashes": {
            name: sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
            for name in sorted(files)
        },
        "settings": {
            "families": families,
            "seeds": seeds,
            "selection": {name: {"cases": c, "policies": p} for name, (c, p) in selected.items()},
            "item_count": item_count,
            "reviewer": reviewer,
            "inspection_limit": inspection_limit,
            "horizon": horizon,
            "ask_budget": None,
            "costs": asdict(costs),
            "save_traces": save_traces,
        },
        "interpretation": "Scripted public-input controls, not learned results or optimality labels. Integrity events use the existing destruction_weight. Task reward is fixed as item count varies.",
        "rows": rows,
        "summaries": _summarize(rows),
    }
    write_json(out / "summary.json", report)
    return report
