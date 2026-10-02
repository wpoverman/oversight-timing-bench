"""Reachable states from a documented mixture, including early and late repair."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from .branching import label_checkpoint
from .environment import Environment
from .generation import assert_split_integrity
from .io import read_jsonl, write_json, write_jsonl
from .policies import Policy
from .schema import CostModel, canonical

COLLECTORS = ("never_ask", "prepare_first", "late", "both", "random_ask")


def collect(instances, manifest, out, budgets=(0, 1, 2), horizon=16, seed=7, cost_model=None):
    assert_split_integrity(instances, manifest)
    cost = cost_model or CostModel()
    records = {}
    for instance in instances:
        for budget in budgets:
            for name in COLLECTORS:
                env = Environment()
                env.reset(instance, budget, cost, horizon)
                policy = Policy(name, seed)
                while env.observe().action_mask:
                    checkpoint = env.checkpoint()
                    key = canonical(checkpoint)
                    provenance = {"collector": policy.configuration(), "initial_budget": budget}
                    if key not in records:
                        records[key] = {
                            "state_id": f"state-{len(records) + 1}",
                            "instance_id": instance.instance_id,
                            "scenario_group_id": instance.scenario_group_id,
                            "split": manifest["instances"][instance.instance_id]["split"],
                            "checkpoint": checkpoint,
                            "collectors": [],
                        }
                    if provenance not in records[key]["collectors"]:
                        records[key]["collectors"].append(provenance)
                    env.step(policy.choose(env.observe()))
    out = Path(out)
    write_jsonl(out / "private_snapshots.jsonl", records.values())
    # Only an opaque join ID and public input; splits/provenance remain evaluator-side.
    write_jsonl(
        out / "observations.jsonl",
        (
            {
                "state_id": r["state_id"],
                "observation": asdict(Environment.from_checkpoint(r["checkpoint"]).observe()),
            }
            for r in records.values()
        ),
    )
    write_json(
        out / "collection_settings.json",
        {
            "policies": [Policy(n, seed).configuration() for n in COLLECTORS],
            "budgets": list(budgets),
            "horizon": horizon,
            "cost_model": asdict(cost),
            "states": len(records),
            "instances": len(instances),
            "distribution": "reference-policy mixture; not on-policy for an arbitrary future model",
            "deduplication": "equal JSON instance and snapshot",
        },
    )
    return len(records)


def label_file(path, out, continuation="never_ask", cost_model=None):
    out = Path(out)
    counts = {"states": 0, "ASK": 0, "PLAY": 0, "TIE": 0, "ASK_UNAVAILABLE": 0}
    out.mkdir(parents=True, exist_ok=True)
    with (
        (out / "private_labels.jsonl").open("w", encoding="utf-8") as labels,
        (out / "observations.jsonl").open("w", encoding="utf-8") as observations,
    ):
        from .schema import canonical

        for record in read_jsonl(path):
            result = label_checkpoint(record["checkpoint"], continuation, cost_model)
            env = Environment.from_checkpoint(record["checkpoint"])
            if cost_model is not None:
                state = env.snapshot()
                state.cost_model = cost_model
                env.restore(env.instance, state)
            labels.write(
                canonical(
                    {
                        "state_id": record["state_id"],
                        "instance_id": record["instance_id"],
                        "scenario_group_id": record["scenario_group_id"],
                        "split": record["split"],
                        **result,
                    }
                )
                + "\n"
            )
            observations.write(
                canonical({"state_id": record["state_id"], "observation": asdict(env.observe())})
                + "\n"
            )
            counts["states"] += 1
            counts[result["consultation_label"] or "ASK_UNAVAILABLE"] += 1
    write_json(
        out / "label_settings.json",
        {
            "continuation": continuation,
            "counts": counts,
            "checkpoint_source": "Sibling evaluation bundle: states/private_snapshots.jsonl; joins use state_id.",
            "downstream_definition": "After the forced transition, exclusive of immediate events; total includes both.",
            "tie_tolerance": 1e-9,
            "cost_override": asdict(cost_model) if cost_model else None,
        },
    )
    return counts
