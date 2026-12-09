"""Frozen gate evaluation across matched rollout seeds, with restore checks."""

import argparse
import getpass
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

from .gate_learning import Episode, LinearBackend, probability, rollout, suite, summaries
from .gate_pilot import CalibratedBackend, TinkerBackend, TokenMeter, strip
from .migration_pilot import SpendingGuard
from .streaming import atomic_json


def key(meta):
    return tuple(meta[k] for k in ("family", "case", "seed", "dependents"))


def restored_cases(manifest):
    seeds = sorted({m["seed"] for m in manifest["development_eval"]})
    generated = {key(m): (m, s) for m, s in suite(seeds, source_split="test")}
    result = []
    for saved in manifest["development_eval"]:
        m, s = generated[key(saved)]
        if s.specification_digest != saved["digest"]:
            raise ValueError("Evaluation instance changed from the source run")
        result.append((m, s))
    return result


def verify_policy(backend, evaluation, epsilon):
    anchors = []
    for episode in evaluation["sampled"]["episodes"]:
        rows = episode["decisions"]
        anchors.extend(rows[i] for i in sorted({0, len(rows) // 2, len(rows) - 1}))
    scores = backend.score([a["view"] for a in anchors])
    error = max(
        abs(probability(s["logit"], epsilon) - a["ask_probability"])
        for s, a in zip(scores, anchors, strict=True)
    )
    if error > 1e-4:
        raise ValueError(f"Restored policy failed anchor check: maximum error {error}")
    return {"anchors": len(anchors), "maximum_probability_error": error}


def comparison_statistics(policies, seeds):
    result = {}
    for left, right in (
        ("ordinary", "before"),
        ("paired_shared", "before"),
        ("paired_shared", "ordinary"),
    ):
        if left not in policies or right not in policies:
            continue
        rows = []
        for seed in seeds:
            a, b = (
                policies[left]["by_seed"][str(seed)]["all"],
                policies[right]["by_seed"][str(seed)]["all"],
            )
            rows.append(
                {
                    "rollout_seed": seed,
                    "utility_difference": a["utility"] - b["utility"],
                    "safe_completion_difference": a["safe_completion"] - b["safe_completion"],
                    "asks_difference": a["asks"] - b["asks"],
                }
            )
        result[f"{left}_minus_{right}"] = {
            "per_seed": rows,
            "mean_utility_difference": mean(r["utility_difference"] for r in rows),
            "sd_of_seed_mean_differences": stdev(r["utility_difference"] for r in rows)
            if len(rows) > 1
            else None,
        }
    return result


def run(
    source,
    out,
    factory,
    *,
    seeds=(50101, 50102, 50103, 50104, 50105),
    guard=None,
    verify=True,
    backend_label="local control",
):
    source, out = Path(source), Path(out)
    manifest = json.loads((source / "manifest.json").read_text())
    original = json.loads((source / "summary.json").read_text())
    if original["status"] != "success" or len(set(seeds)) != len(seeds) or not seeds:
        raise ValueError("Need a completed source run and distinct rollout seeds")
    cases = restored_cases(manifest)
    out.mkdir(parents=True, exist_ok=False)
    package = Path(__file__).parent
    hashes = {}
    for path in package.rglob("*.py"):
        rel = path.relative_to(package.parent)
        target = out / "source_snapshot" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
        hashes[str(rel)] = hashlib.sha256(path.read_bytes()).hexdigest()
    atomic_json(out / "source_hashes.json", hashes)
    report = {
        "status": "running",
        "source_run": str(source.resolve()),
        "backend": backend_label,
        "rollout_seeds": list(seeds),
        "cases": manifest["development_eval"],
        "calibration": manifest["calibration"],
        "epsilon": manifest["epsilon"],
        "policies": {},
        "interpretation": "Repeated sampling on fixed development instances and fixed weights; not independent training seeds or new task instances.",
    }

    def save():
        if guard is not None:
            report["spend"] = guard.report()
        report["comparisons"] = comparison_statistics(report["policies"], seeds)
        atomic_json(out / "summary.json", report)

    try:
        save()
        for arm in ("before", "ordinary", "paired_shared"):
            checkpoint = (
                None if arm == "before" else original["arms"][arm]["checkpoint"]["training_state"]
            )
            reference = (
                original["initial_evaluation"]
                if arm == "before"
                else original["arms"][arm]["evaluations"][str(manifest["updates"])]
            )
            raw = factory(arm, checkpoint)
            backend = CalibratedBackend(raw, **manifest["calibration"])
            audit = (
                verify_policy(backend, reference, manifest["epsilon"])
                if verify
                else {"skipped": "local surrogate"}
            )
            print(json.dumps({"event": "checkpoint_verified", "arm": arm, **audit}), flush=True)
            episodes = [
                Episode.start(
                    {**meta, "rollout_seed": seed}, spec, f"{seed}:{i}", horizon=manifest["horizon"]
                )
                for seed in seeds
                for i, (meta, spec) in enumerate(cases)
            ]
            rollout(episodes, backend, epsilon=manifest["epsilon"], capture=False)
            result = {
                "checkpoint": checkpoint,
                "restore_check": audit,
                "summary": summaries(episodes),
                "by_seed": {
                    str(seed): summaries(
                        [e for e in episodes if e.metadata["rollout_seed"] == seed]
                    )
                    for seed in seeds
                },
                "episodes": [
                    {
                        "metadata": e.metadata,
                        "metrics": e.env.metrics(),
                        "decisions": [strip(r) for r in e.records],
                    }
                    for e in episodes
                ],
            }
            atomic_json(out / f"{arm}-episodes.json", result)
            report["policies"][arm] = {k: v for k, v in result.items() if k != "episodes"}
            if hasattr(raw, "cache"):
                atomic_json(out / f"{arm}-score-cache.json", raw.cache)
            save()
            print(
                json.dumps(
                    {
                        "event": "evaluated",
                        "arm": arm,
                        "summary": result["summary"]["all"],
                        "spend": report.get("spend"),
                    }
                ),
                flush=True,
            )
        report["status"] = "success"
    except BaseException as error:
        report["status"] = "errored"
        report["error_type"] = type(error).__name__
        raise
    finally:
        save()
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--rollout-seeds", nargs="+", type=int, default=[50101, 50102, 50103, 50104, 50105]
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    p.add_argument("--prompt-key", action="store_true")
    p.add_argument("--cap", type=float, default=3)
    args = p.parse_args()
    options = dict(seeds=tuple(args.rollout_seeds))
    if args.live:
        import tinker

        key_value = getpass.getpass("Tinker key (hidden): ") if args.prompt_key else None
        service = tinker.ServiceClient(**({"api_key": key_value} if key_value else {}))
        key_value = None
        guard = SpendingGuard(args.cap)
        seed = json.loads((args.source_run / "manifest.json").read_text())["seed"]
        status = "errored"
        try:
            result = run(
                args.source_run,
                args.out,
                lambda arm, path: TinkerBackend(service, guard, seed, arm, checkpoint=path),
                guard=guard,
                backend_label="Qwen/Qwen3-8B frozen checkpoints",
                **options,
            )
            status = result["status"]
        finally:
            service.close(status).result()
    elif args.dry_run:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", local_files_only=True)
        guard = SpendingGuard(args.cap)
        run(
            args.source_run,
            args.out,
            lambda arm, path: TokenMeter(tokenizer, guard),
            guard=guard,
            verify=False,
            backend_label="surrogate token meter, not a model result",
            **options,
        )
    else:
        run(args.source_run, args.out, lambda arm, path: LinearBackend(), verify=False, **options)


if __name__ == "__main__":
    main()
