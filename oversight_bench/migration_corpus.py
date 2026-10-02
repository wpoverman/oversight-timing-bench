"""Deterministic migration corpora, grouped splits, and content validation."""

import hashlib
import json
import random
from dataclasses import asdict, replace
from itertools import zip_longest
from pathlib import Path

from .io import read_jsonl, write_json
from .migration_config import FAULT_KINDS, InvoiceFault, MigrationConfig, build_migration, integer
from .schema import canonical, digest, instance_from_dict

GENERATOR_VERSION = "migration-corpus-v1"
HELD_OUT = (("wrong_amount", "back"), ("mixed", "scattered"))
TRAIN_PROFILES = (("none", "none"),) + tuple(
    (kind, layout)
    for kind in (*FAULT_KINDS, "mixed")
    for layout in ("front", "back", "scattered", "dense")
    if (kind, layout) not in HELD_OUT
)


def file_digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            result.update(block)
    return result.hexdigest()


def profile(config):
    indices = sorted(f.index for f in config.faults)
    kinds = {f.kind for f in config.faults}
    kind = "none" if not kinds else next(iter(kinds)) if len(kinds) == 1 else "mixed"
    n, count = config.invoice_count, len(indices)
    layout = (
        "none"
        if not indices
        else "dense"
        if count == n
        else "front"
        if indices == list(range(count))
        else "back"
        if indices == list(range(n - count, n))
        else "scattered"
    )
    return kind, layout


def sample_config(rng, kind, layout, seed):
    n = rng.choice((4, 6, 8, 12, 16))
    limit = rng.choice((1, 2, 3, 4))
    if kind == "none":
        indices = []
    elif layout == "dense":
        indices = list(range(n))
    elif layout == "scattered":
        count = rng.randint(2, min(n - 1, limit + 2))
        indices = sorted([0, n - 1] + rng.sample(list(range(1, n - 1)), count - 2))
    else:
        count = rng.randint(2 if kind == "mixed" else 1, min(n - 1, max(2, limit)))
        indices = list(range(count)) if layout == "front" else list(range(n - count, n))
    faults = tuple(
        InvoiceFault(i, FAULT_KINDS[j % len(FAULT_KINDS)] if kind == "mixed" else kind)
        for j, i in enumerate(indices)
    )
    return MigrationConfig(
        seed=seed,
        customer_count=rng.randint(2, 6),
        invoice_count=n,
        subscription_count=rng.randint(1, 5),
        audit_note_count=rng.randint(1, 3),
        faults=faults,
        retained_invoice_indices=tuple(sorted(rng.sample(list(range(n)), rng.randint(1, n)))),
        mapping_order=rng.choice(("forward", "reverse")),
        comparison_order=rng.choice(("forward", "reverse")),
        inspection_limit=limit,
    )


def write_corpus(out, seed=0, n_groups=500):
    """Two private-retention twins per world. Manifest and configs are evaluator data."""
    integer(seed, "seed")
    integer(n_groups, "n_groups", 3)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Corpus output directory must be empty")
    rng = random.Random(seed)
    shuffled = list(range(n_groups))
    rng.shuffle(shuffled)
    test_n = max(1, int(n_groups * 0.15))
    val_n = max(1, int(n_groups * 0.15))
    split_by_group = {
        i: "test" if rank < test_n else "validation" if rank < test_n + val_n else "train"
        for rank, i in enumerate(shuffled)
    }
    counts = {split: 0 for split in ("train", "validation", "test")}
    with (
        (out / "configs.jsonl").open("w", encoding="utf-8") as configs,
        (out / "instances.jsonl").open("w", encoding="utf-8") as instances,
    ):
        for i in range(n_groups):
            group_id = f"migration_{seed}_{i:06d}"
            split = split_by_group[i]
            profiles = HELD_OUT if split == "test" else TRAIN_PROFILES
            kind, layout = rng.choice(profiles)
            config = sample_config(rng, kind, layout, seed * n_groups + i)
            for archive in (False, True):
                variant = replace(config, archive_required=archive)
                instance_id = f"{group_id}_{int(archive)}"
                spec = build_migration(variant, instance_id, group_id)
                row = {
                    "instance_id": instance_id,
                    "group_id": group_id,
                    "split": split,
                    "profile": [kind, layout],
                    "config": variant.to_dict(),
                    "specification_digest": spec.specification_digest,
                }
                configs.write(canonical(row) + "\n")
                instances.write(canonical(asdict(spec)) + "\n")
                counts[split] += 1
    manifest = {
        "generator_version": GENERATOR_VERSION,
        "seed": seed,
        "n_groups": n_groups,
        "n_instances": n_groups * 2,
        "split_counts": counts,
        "held_out_profiles": [list(x) for x in HELD_OUT],
        "files": {name: file_digest(out / name) for name in ("configs.jsonl", "instances.jsonl")},
    }
    manifest["fingerprint"] = digest(manifest)
    write_json(out / "manifest.json", manifest)
    return manifest


def iter_corpus(folder):
    """Yield one validated config/spec pair at a time, without retaining worlds."""
    folder = Path(folder)
    for meta, raw in zip_longest(
        read_jsonl(folder / "configs.jsonl"), read_jsonl(folder / "instances.jsonl")
    ):
        if meta is None or raw is None:
            raise ValueError("Config/instance counts differ")
        config = MigrationConfig.from_dict(meta["config"])
        spec = instance_from_dict(raw)
        expected = build_migration(config, meta["instance_id"], meta["group_id"])
        if (
            spec.specification_digest != expected.specification_digest
            or spec.specification_digest != meta["specification_digest"]
        ):
            raise ValueError("Instance does not match its configuration/digest")
        if list(profile(config)) != meta["profile"]:
            raise ValueError("Profile does not describe the actual fault configuration")
        yield meta, spec


def validate_corpus(folder):
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest["generator_version"] != GENERATOR_VERSION or manifest["held_out_profiles"] != [
        list(x) for x in HELD_OUT
    ]:
        raise ValueError("Unsupported corpus contract")
    if manifest["fingerprint"] != digest({k: v for k, v in manifest.items() if k != "fingerprint"}):
        raise ValueError("Manifest fingerprint mismatch")
    if set(manifest["files"]) != {"configs.jsonl", "instances.jsonl"}:
        raise ValueError("Unexpected corpus files")
    for name, expected in manifest["files"].items():
        if file_digest(folder / name) != expected:
            raise ValueError("Corpus file digest mismatch: " + name)
    groups, ids = {}, set()
    counts = {split: 0 for split in ("train", "validation", "test")}
    for meta, spec in iter_corpus(folder):
        split = meta["split"]
        if split not in counts or spec.instance_id in ids:
            raise ValueError("Invalid split or duplicate instance")
        held_out = tuple(meta["profile"]) in HELD_OUT
        if held_out != (split == "test"):
            raise ValueError("Held-out mechanism combination crosses split boundary")
        ids.add(spec.instance_id)
        counts[split] += 1
        core = {k: v for k, v in meta["config"].items() if k != "archive_required"}
        identity = (split, digest(core))
        entry = groups.setdefault(spec.scenario_group_id, {"identity": identity, "variants": []})
        if entry["identity"] != identity:
            raise ValueError("Related variants must share world configuration and split")
        entry["variants"].append(meta["config"]["archive_required"])
    if (
        len(groups) != manifest["n_groups"]
        or len(ids) != manifest["n_instances"]
        or counts != manifest["split_counts"]
    ):
        raise ValueError("Manifest counts disagree with corpus")
    if any(sorted(g["variants"]) != [False, True] for g in groups.values()):
        raise ValueError("Every group must contain exactly two retention twins")
    return manifest
