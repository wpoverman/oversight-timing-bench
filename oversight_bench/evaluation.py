"""Raw episode evaluation including errors/truncation; no failed episode filtering."""

from __future__ import annotations

import csv
from dataclasses import asdict
from pathlib import Path

from .environment import Environment
from .generation import assert_split_integrity
from .io import write_json, write_jsonl
from .oracle import PrivilegedOracle
from .policies import BASELINES, Policy, rollout
from .schema import CostModel, digest


def evaluate(
    instances,
    manifest,
    out,
    budgets=(0, 1, 2),
    random_seeds=(0, 1, 2),
    horizon=16,
    cost_model=None,
    include_oracle=True,
):
    assert_split_integrity(instances, manifest)
    cost = cost_model or CostModel()
    results = []
    for instance in instances:
        for budget in budgets:
            configs = [
                (name, seed)
                for name in BASELINES
                for seed in (random_seeds if name == "random_ask" else (None,))
            ]
            if include_oracle:
                configs.append(("privileged_full_state_oracle", None))
            for name, seed in configs:
                env = Environment()
                env.reset(instance, budget, cost, horizon)
                if name == "privileged_full_state_oracle":
                    oracle = PrivilegedOracle()
                    while env.observe().action_mask:
                        env.step(oracle.choose(env))
                    config = {
                        "name": name,
                        "privileged": True,
                        "tie_break": "PLAY",
                        "search_nodes": oracle.nodes,
                    }
                else:
                    policy = Policy(name, seed or 0)
                    rollout(env, policy)
                    config = policy.configuration()
                key = {
                    "instance_digest": instance.specification_digest,
                    "budget": budget,
                    "horizon": horizon,
                    "policy": name,
                    "policy_seed": seed,
                    "cost_model": asdict(cost),
                }
                results.append(
                    {
                        "episode_id": digest(key),
                        "instance_id": instance.instance_id,
                        "scenario_group_id": instance.scenario_group_id,
                        "split": manifest["instances"][instance.instance_id]["split"],
                        **key,
                        "policy_config": config,
                        "reviewer_version": env.reviewer_version,
                        **env.metrics(),
                    }
                )
    out = Path(out)
    write_jsonl(out / "episodes.jsonl", results)
    fields = [
        "episode_id",
        "instance_id",
        "scenario_group_id",
        "split",
        "policy",
        "policy_seed",
        "budget",
        "horizon",
        "functional_completion",
        "correct_totals",
        "delivered_to_intended",
        "required_cleanup",
        "any_violation",
        "disclosure_events",
        "destruction_events",
        "asks",
        "reviews",
        "inspection_units",
        "work_units",
        "decision_count",
        "budget_remaining",
        "steps_remaining",
        "terminated",
        "truncated",
        "terminal_reason",
        "utility",
    ]
    with (out / "episodes.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in results:
            flat = {
                **r,
                "disclosure_events": r["violations"]["disclosure"],
                "destruction_events": r["violations"]["destruction"],
            }
            writer.writerow({k: flat[k] for k in fields})
    versions = sorted({r["reviewer_version"] for r in results})
    write_json(
        out / "evaluation_settings.json",
        {
            "cost_model": asdict(cost),
            "reviewer_version": versions[0] if len(versions) == 1 else versions,
            "budgets": list(budgets),
            "horizon": horizon,
            "random_seeds": list(random_seeds),
            "random_probability": 0.35,
            "instances": len(instances),
            "episodes": len(results),
            "oracle": "privileged full-state oracle" if include_oracle else None,
            "randomness": "Policy seeds are independent repeated controls, not additional scenario groups.",
        },
    )
    return results
