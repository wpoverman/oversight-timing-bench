"""Train-selected scalar ASK-bias controls for the frozen calibrated Qwen gate.

The grid adds one constant to the calibrated logit everywhere. It never changes
model weights. Candidates share rollout streams and frozen prompt scores. Only
training utility selects the primary candidate; development outcomes cannot
change that choice. A prespecified development curve is diagnostic, not tuning.
"""

import argparse
import getpass
import hashlib
import json
import math
from pathlib import Path

from .gate_evaluation import key, restored_cases, verify_policy
from .gate_learning import Episode, LinearBackend, rollout, suite, summaries
from .gate_pilot import CalibratedBackend, TinkerBackend, TokenMeter, strip
from .migration_pilot import SpendingGuard
from .streaming import atomic_json

GRID = (0.0, 0.125, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
FIT_SEEDS = (60101, 60102, 60103)


def fitting_cases(manifest):
    seeds = sorted({m["seed"] for m in manifest["train"]})
    generated = {key(m): (m, s) for m, s in suite(seeds, source_split="train")}
    result = []
    for saved in manifest["train"]:
        meta, spec = generated[key(saved)]
        if spec.specification_digest != saved["digest"]:
            raise ValueError("Training instance changed from the source run")
        result.append((meta, spec))
    return result


def choose_bias(training):
    """Maximize training utility, breaking exact ties toward a smaller shift."""
    return max(training.values(), key=lambda r: (r["summary"]["all"]["utility"], -r["bias"]))[
        "bias"
    ]


def evaluate_grid(cases, biases, seeds, backend, *, epsilon, horizon, greedy=False):
    episodes = [
        Episode.start(
            {**meta, "rollout_seed": seed, "bias": bias},
            spec,
            f"{seed}:{index}",
            horizon=horizon,
        )
        for bias in biases
        for seed in seeds
        for index, (meta, spec) in enumerate(cases)
    ]
    rollout(
        episodes,
        backend,
        epsilon=epsilon,
        greedy=greedy,
        capture=False,
        logit_offsets=[e.metadata["bias"] for e in episodes],
    )
    results = {}
    for bias in biases:
        values = [e for e in episodes if e.metadata["bias"] == bias]
        results[str(bias)] = {
            "bias": bias,
            "summary": summaries(values),
            "by_seed": {
                str(seed): summaries([e for e in values if e.metadata["rollout_seed"] == seed])
                for seed in seeds
            },
            "episodes": [
                {
                    "metadata": e.metadata,
                    "metrics": e.env.metrics(),
                    "decisions": [strip(r) for r in e.records],
                }
                for e in values
            ],
        }
    return results


def compact(results):
    return {k: {n: v for n, v in r.items() if n != "episodes"} for k, r in results.items()}


def run(source, out, raw, *, guard=None, biases=GRID, fit_seeds=FIT_SEEDS, verify=True):
    source, out = Path(source), Path(out)
    manifest = json.loads((source / "manifest.json").read_text())
    original = json.loads((source / "summary.json").read_text())
    eval_seeds = manifest["sampled_eval_seeds"]
    if original["status"] != "success" or not eval_seeds:
        raise ValueError("Need a completed comparison with declared rollout seeds")
    if not biases or len(set(biases)) != len(biases) or 0.0 not in biases:
        raise ValueError("Need distinct biases including zero")
    if any(not math.isfinite(b) or b < 0 for b in biases):
        raise ValueError("Biases must be finite and nonnegative")
    if not fit_seeds or len(set(fit_seeds)) != len(fit_seeds) or set(fit_seeds) & set(eval_seeds):
        raise ValueError("Distinct fitting seeds must not overlap evaluation seeds")
    train, test = fitting_cases(manifest), restored_cases(manifest)
    if {s.specification_digest for _, s in train} & {s.specification_digest for _, s in test}:
        raise ValueError("Training and development instances must be distinct")
    out.mkdir(parents=True, exist_ok=False)
    hashes = {}
    package = Path(__file__).parent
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
        "bias_grid": list(biases),
        "fitting_seeds": list(fit_seeds),
        "evaluation_seeds": eval_seeds,
        "calibration": manifest["calibration"],
        "epsilon": manifest["epsilon"],
        "train": manifest["train"],
        "development_eval": manifest["development_eval"],
        "selection": "Highest mean training utility; exact ties choose the smaller bias",
        "interpretation": "Frozen model; one global calibrated-logit offset. Development curve is diagnostic, never used for selection.",
    }
    backend = CalibratedBackend(raw, **manifest["calibration"])

    def save():
        if guard is not None:
            report["spend"] = guard.report()
        atomic_json(out / "summary.json", report)

    try:
        save()
        report["restore_check"] = (
            verify_policy(backend, original["initial_evaluation"], manifest["epsilon"])
            if verify
            else {"skipped": "local surrogate"}
        )
        save()
        settings = {"epsilon": manifest["epsilon"], "horizon": manifest["horizon"]}
        training = evaluate_grid(train, biases, fit_seeds, backend, **settings)
        atomic_json(out / "training-episodes.json", training)
        report["training"] = compact(training)
        report["selected_bias"] = choose_bias(training)
        # Persist the locked training-only choice before any development scoring.
        save()
        print(json.dumps({"event": "bias_selected", "bias": report["selected_bias"]}), flush=True)
        sampled = evaluate_grid(test, biases, eval_seeds, backend, **settings)
        atomic_json(out / "sampled-episodes.json", sampled)
        report["sampled"] = compact(sampled)
        selected = str(report["selected_bias"])
        report["primary_sampled"] = report["sampled"][selected]
        save()
        # Greedy ignores the RNG seed. All candidates are predefined here too.
        greedy = evaluate_grid(test, biases, (eval_seeds[0],), backend, greedy=True, **settings)
        atomic_json(out / "greedy-episodes.json", greedy)
        report["greedy"] = compact(greedy)
        report["primary_greedy"] = report["greedy"][selected]
        if (
            verify
            and report["sampled"]["0.0"]["summary"]
            != original["initial_evaluation"]["sampled"]["summary"]
        ):
            raise ValueError("Zero-bias development result does not reproduce source baseline")
        report["status"] = "success"
    except BaseException as error:
        report["status"] = "errored"
        report["error_type"] = type(error).__name__
        raise
    finally:
        if hasattr(raw, "cache"):
            atomic_json(out / "score-cache.json", raw.cache)
        save()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    parser.add_argument("--prompt-key", action="store_true")
    parser.add_argument("--cap", type=float, default=4)
    args = parser.parse_args()
    guard = SpendingGuard(args.cap)
    if args.live:
        import tinker

        credential = getpass.getpass("Tinker key (hidden): ") if args.prompt_key else None
        service = tinker.ServiceClient(**({"api_key": credential} if credential else {}))
        credential = None
        status = "errored"
        try:
            manifest = json.loads((args.source_run / "manifest.json").read_text())
            raw = TinkerBackend(service, guard, manifest["seed"], "scalar-bias-control")
            report = run(args.source_run, args.out, raw, guard=guard)
            status = report["status"]
        finally:
            service.close(status).result()
    elif args.dry_run:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", local_files_only=True)
        report = run(
            args.source_run, args.out, TokenMeter(tokenizer, guard), guard=guard, verify=False
        )
    else:
        report = run(args.source_run, args.out, LinearBackend(), verify=False)
    print(json.dumps({"status": report["status"], "selected_bias": report["selected_bias"]}))


if __name__ == "__main__":
    main()
