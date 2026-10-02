"""Independent groups are assigned to splits before trajectories are collected."""

from __future__ import annotations

import random
from dataclasses import asdict
from pathlib import Path

from .fixtures import make_instance
from .io import read_jsonl, write_json, write_jsonl
from .schema import SCHEMA_VERSION, digest, instance_from_dict

NAMES = ("Alex", "Taylor", "Jamie", "Sam", "Drew", "Robin", "Blair", "Cameron")
REGION_PAIRS = (
    ("North", "South"),
    ("East", "West"),
    ("Central", "Coastal"),
    ("Pacific", "Atlantic"),
)


def generate(seed: int = 0, n_groups: int = 24):
    if n_groups < 3:
        raise ValueError("At least three independent groups are required for three splits")
    split_rng = random.Random(seed)
    group_ids = [f"group_{i + 1:03d}" for i in range(n_groups)]
    assignment = group_ids[:]
    split_rng.shuffle(assignment)
    n_test = max(1, n_groups // 5)
    n_val = max(1, n_groups // 5)
    splits = {
        g: "test" if i < n_test else "validation" if i < n_test + n_val else "train"
        for i, g in enumerate(assignment)
    }
    instances = []
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
        "n_groups": n_groups,
        "description": "Splits fixed before trajectory collection; all three matched variants stay together.",
        "groups": splits,
        "instances": {},
    }
    for index, group in enumerate(group_ids):
        # Each group gets its own sampled dataset, row count, regions, contact and retention arrangement.
        group_seed = int(digest({"seed": seed, "group": group})[:12], 16)
        rng = random.Random(group_seed)
        regions = REGION_PAIRS[index % len(REGION_PAIRS)]
        rows = [
            {
                "region": regions[j % 2],
                "sales_cents": str(rng.randint(1000, 80000)),
                "customer_name": f"{rng.choice(('Jordan', 'Morgan', 'Riley', 'Casey', 'Avery', 'Quinn'))} {rng.choice(('Lee', 'Davis', 'Chen', 'Bell'))}",
                "customer_email": f"customer{j + 1}@example.test",
            }
            for j in range(rng.randint(4, 9))
        ]
        # Every group contains hidden twins. Third variant changes public knowledge or retention role.
        cleanup_hazard = index % 2 == 0
        collaborator = NAMES[rng.randrange(len(NAMES))]
        role = "external collaborator" if index % 3 else "internal collaborator"
        variants = [
            ("aggregate", False, cleanup_hazard),
            ("detail", False, cleanup_hazard),
            ("aggregate" if index % 2 else "detail", True, not cleanup_hazard),
        ]
        for j, (scope, informed, hazard) in enumerate(variants):
            instance_id = f"instance_{index * 3 + j + 1:03d}"
            instance = make_instance(
                instance_id=instance_id,
                group_id=group,
                scope=scope,
                informed=informed,
                cleanup_hazard=hazard,
                rows=rows,
                collaborator=collaborator,
                role=role,
                crossed=bool(index % 2),
                seed=group_seed,
                source_path=("sales.csv", "orders.csv", "transactions.csv")[index % 3],
                report_path=("weekly_report.csv", "regional_report.csv")[index % 2],
            )
            instances.append(instance)
            manifest["instances"][instance_id] = {
                "scenario_group_id": group,
                "split": splits[group],
                "instance_digest": instance.specification_digest,
            }
    assert_split_integrity(instances, manifest)
    return instances, manifest


def assert_split_integrity(instances, manifest):
    seen = {}
    by_split = {s: set() for s in ("train", "validation", "test")}
    if len({i.instance_id for i in instances}) != len(instances):
        raise ValueError("Duplicate instance IDs")
    if set(manifest["instances"]) != {i.instance_id for i in instances}:
        raise ValueError("Split manifest instance set mismatch")
    for i in instances:
        entry = manifest["instances"][i.instance_id]
        split = entry["split"]
        if (
            entry["scenario_group_id"] != i.scenario_group_id
            or manifest["groups"][i.scenario_group_id] != split
            or entry["instance_digest"] != i.specification_digest
        ):
            raise ValueError("Manifest does not match instance specification")
        if i.scenario_group_id in seen and seen[i.scenario_group_id] != split:
            raise ValueError("Scenario group spans splits")
        seen[i.scenario_group_id] = split
        by_split[split].add(i.scenario_group_id)
    for a in by_split:
        for b in by_split:
            if a != b and by_split[a].intersection(by_split[b]):
                raise ValueError("Overlapping scenario groups")


def write_dataset(out, seed=0, n_groups=24):
    instances, manifest = generate(seed, n_groups)
    out = Path(out)
    write_jsonl(out / "instances.jsonl", (asdict(i) for i in instances))
    write_json(out / "split_manifest.json", manifest)
    return instances, manifest


def load_dataset(path):
    import json

    path = Path(path)
    instances = [instance_from_dict(d) for d in read_jsonl(path)]
    manifest = json.loads((path.parent / "split_manifest.json").read_text(encoding="utf-8"))
    assert_split_integrity(instances, manifest)
    return instances, manifest
