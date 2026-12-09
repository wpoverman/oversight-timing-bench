"""Repeated frozen-policy contrasts and fixed-state update diagnostics.

Local controls are the default. --live explicitly invokes Tinker. These are
stratified development diagnostics, not an on-policy learning comparison.
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import math
import random
import subprocess
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean, median, pstdev, variance

from .environment import Environment
from .gate_learning import (
    Episode,
    LinearBackend,
    derivative,
    finish_pair,
    probability,
    rollout,
    start_pair,
    suite,
)
from .gate_pilot import TinkerBackend, TokenMeter
from .gate_work import WorkPlanner
from .migration_pilot import SpendingGuard
from .schema import digest
from .streaming import atomic_json

VERSION = "gate-diagnostics-v2-batched-frozen-contrasts"
EPSILON = 0.05
STRATA = ("owner_action", "mapping", "inspection", "export", "commit")


@dataclass(frozen=True)
class Calibration:
    center: float = 0.0
    temperature: float = 1.0

    def __post_init__(self):
        if (
            not math.isfinite(self.center)
            or not math.isfinite(self.temperature)
            or self.temperature <= 0
        ):
            raise ValueError("Calibration needs finite center and positive temperature")

    def logit(self, raw):
        return (raw - self.center) / self.temperature

    def coefficient(self, raw, value):
        return derivative(self.logit(raw), EPSILON) * value / self.temperature

    @classmethod
    def fit(cls, logits):
        # Uses training public-state model scores only, never values or dev labels.
        return cls(median(logits), max(1.0, pstdev(logits)))


def stratum(row):
    tool = row["view"]["proposed_action"]["tool"]
    if row["episode"]["family"] == "git_cleanup":
        return "owner_action" if tool in ("git_delete_branch", "git_keep_branch") else None
    if tool == "migration_set_mapping":
        return "mapping"
    if tool == "migration_materialize_billing_export":
        return "export"
    if tool in ("migration_switch_application", "migration_delete_source"):
        return "commit"
    if tool in (
        "migration_inspect_source",
        "migration_inspect_relationships",
        "migration_compare_records",
    ):
        return "inspection"
    return None


def select_bank(episodes, per_stratum, seed):
    pools = defaultdict(list)
    for ep in episodes:
        for index, record in enumerate(ep.records):
            row = {**record, "episode": ep.metadata, "index": index}
            name = stratum(row)
            if name:
                pools[(ep.metadata["split"], name)].append(row)
    selected = []
    for split in ("fit", "development"):
        for name in STRATA:
            pool = pools[(split, name)]
            if len(pool) < per_stratum:
                raise ValueError(f"Insufficient {split}/{name} states: {len(pool)}")
            # Balance generated case types within work stages, without branch returns.
            rng = random.Random(f"{seed}:{split}:{name}")
            by_case = defaultdict(list)
            for row in pool:
                by_case[row["episode"]["case"]].append(row)
            cases = sorted(by_case)
            rng.shuffle(cases)
            chosen = [rng.choice(by_case[case]) for case in cases[:per_stratum]]
            remaining = [row for row in pool if all(row is not c for c in chosen)]
            chosen += rng.sample(remaining, per_stratum - len(chosen))
            for row in chosen:
                row["stratum"] = name
                row["id"] = digest(
                    {"episode": row["episode"], "index": row["index"], "view": row["view"]}
                )
                selected.append(row)
    return selected


def encode_state(row):
    env, planner, journal = row["checkpoint"]
    return {
        **{k: row[k] for k in ("id", "episode", "index", "view", "stratum")},
        "environment": env.checkpoint(),
        "planner_state": dict(vars(planner.actor)) if planner.actor is not None else None,
        "journal": journal,
        "initial_logit": row["score"]["logit"],
    }


def decode_state(row):
    planner = WorkPlanner(row["episode"]["family"])
    if row["planner_state"] is not None:
        vars(planner.actor).update(row["planner_state"])
    return {
        **{k: row[k] for k in ("id", "episode", "index", "view", "stratum")},
        "checkpoint": (Environment.from_checkpoint(row["environment"]), planner, row["journal"]),
        "score": {"logit": row["initial_logit"]},
    }


def batched_pairs(bank, backend, requests, seed):
    """Batch repetitions without changing any per-state continuation RNG stream."""
    branches = []
    positions = []
    for replicate, coupling in requests:
        for index, row in enumerate(bank):
            positions.append((replicate, coupling, index, len(branches)))
            branches.extend(start_pair(row, f"{seed + 100000 + replicate}:{index}", coupling))
    rollout(branches, backend, epsilon=EPSILON, capture=False)
    return [
        (replicate, coupling, index, finish_pair(branches[start : start + 2], diagnostics=True))
        for replicate, coupling, index, start in positions
    ]


def contrast_statistics(records):
    output = []
    groups = defaultdict(list)
    for record in records:
        arms = {}
        for coupling, samples in record["samples"].items():
            deltas = [s["ask_return"] - s["play_return"] for s in samples]
            arms[coupling] = {
                "repeats": len(deltas),
                "mean": mean(deltas),
                "variance": variance(deltas) if len(deltas) > 1 else None,
                "branch_steps": sum(s["steps"] for s in samples),
                "deltas": deltas,
            }
        a, b = arms["shared"], arms["independent"]
        n = min(a["repeats"], b["repeats"])
        if n < 4:
            continue
        # Separate reference replicates from sign-assessment replicates.
        half = n // 2
        ref = a["deltas"][:half] + b["deltas"][:half]
        ref_mean = mean(ref)
        ref_se = math.sqrt(
            (variance(a["deltas"][:half]) + variance(b["deltas"][:half])) / (4 * half)
        )
        sign = 1 if ref_mean - 1.96 * ref_se > 0 else -1 if ref_mean + 1.96 * ref_se < 0 else 0
        for arm in arms.values():
            arm["sign_disagreement"] = (
                mean(v * sign < 0 for v in arm["deltas"][half:n]) if sign else None
            )
        row = {
            "id": record["id"],
            "episode": record["episode"],
            "stratum": record["stratum"],
            "methods": arms,
            "reference_mean": ref_mean,
            "reference_se": ref_se,
            "reference_sign": sign,
            "mean_difference": a["mean"] - b["mean"],
            "mean_difference_se": math.sqrt(
                a["variance"] / a["repeats"] + b["variance"] / b["repeats"]
            ),
        }
        output.append(row)
        groups[record["stratum"]].append(row)
        groups["all"].append(row)
    return {
        "checkpoints": output,
        "groups": {
            name: {
                "checkpoints": len(rows),
                "shared_mean_variance": mean(r["methods"]["shared"]["variance"] for r in rows),
                "independent_mean_variance": mean(
                    r["methods"]["independent"]["variance"] for r in rows
                ),
                "shared_lower_variance": sum(
                    r["methods"]["shared"]["variance"] < r["methods"]["independent"]["variance"]
                    for r in rows
                ),
                "reference_positive": sum(r["reference_sign"] > 0 for r in rows),
                "reference_negative": sum(r["reference_sign"] < 0 for r in rows),
                "reference_uncertain": sum(r["reference_sign"] == 0 for r in rows),
            }
            for name, rows in groups.items()
        },
        "interpretation": "Conditional repeated-pair variance on a stratified development bank. Reference signs are estimated on disjoint replicates, not ground truth. No population significance claim.",
    }


def update_metrics(bank, scores, calibration, values, initial):
    result = {}
    for split in ("fit", "development"):
        rows = [
            (r, s, i)
            for r, s, i in zip(bank, scores, initial, strict=True)
            if r["episode"]["split"] == split
        ]
        probabilities = [probability(calibration.logit(s["logit"]), EPSILON) for _, s, _ in rows]
        old = [probability(calibration.logit(i["logit"]), EPSILON) for _, _, i in rows]
        ds = [values[r["id"]] for r, _, _ in rows]
        result[split] = {
            "state_count": len(rows),
            "mean_ask": mean(probabilities),
            "fixed_value_gain": mean(
                (p - q) * d for p, q, d in zip(probabilities, old, ds, strict=True)
            ),
            "mean_absolute_probability_change": mean(
                abs(p - q) for p, q in zip(probabilities, old, strict=True)
            ),
            "mean_signed_probability_change": mean(
                (p - q) * (1 if d > 0 else -1 if d < 0 else 0)
                for p, q, d in zip(probabilities, old, ds, strict=True)
            ),
            "states": [
                {"id": r["id"], "delta": d, "ask": p, "initial_ask": q, "raw_logit": s["logit"]}
                for (r, s, _), d, p, q in zip(rows, ds, probabilities, old, strict=True)
            ],
        }
    return result


def run(
    out,
    backend_factory,
    *,
    repeats=32,
    per_stratum=3,
    updates=5,
    seed=20261208,
    guard=None,
    label="local linear control",
    replicate_batch=4,
    resume=None,
):
    if repeats < 4 or repeats % 2 or min(per_stratum, updates, replicate_batch) < 1:
        raise ValueError("Need even repeats >=4 and positive state/update counts")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    source_hashes = {}
    for path in sorted((root / "oversight_bench").rglob("*.py")):
        target = out / "source_snapshot" / path.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        data = path.read_bytes()
        target.write_bytes(data)
        source_hashes[str(path.relative_to(root))] = hashlib.sha256(data).hexdigest()
    atomic_json(out / "source_hashes.json", source_hashes)
    report = {
        "version": VERSION,
        "backend": label,
        "seed": seed,
        "repeats": repeats,
        "per_stratum": per_stratum,
        "updates": updates,
        "replicate_batch": replicate_batch,
        "status": "running",
        "phase": "collecting_states",
    }
    try:
        report["source_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
    except subprocess.CalledProcessError:
        report["source_commit"] = None

    def save():
        if guard is not None:
            report["spend"] = guard.report()
        atomic_json(out / "runtime.json", report)

    frozen = None
    try:
        save()
        frozen = backend_factory("frozen")
        if resume is None:
            episodes = []
            for split, seeds, source in (
                ("fit", (3201, 3202), "train"),
                ("development", (9201, 9202), "test"),
            ):
                for index, (meta, spec) in enumerate(suite(seeds, source_split=source)):
                    episodes.append(
                        Episode.start(
                            {**meta, "split": split},
                            spec,
                            seed + index + (1000 if split == "development" else 0),
                        )
                    )
            rollout(episodes, frozen, epsilon=EPSILON)
            bank = select_bank(episodes, per_stratum, seed)
            serialized = [encode_state(r) for r in bank]
        else:
            resume = Path(resume)
            previous = json.loads((resume / "runtime.json").read_text())
            if previous["phase"] != "repeated_pairs" or previous.get("update_arms"):
                raise ValueError("Only frozen-policy pair collection can resume")
            for key, value in (("seed", seed), ("per_stratum", per_stratum), ("backend", label)):
                if previous[key] != value:
                    raise ValueError(f"Resume mismatch: {key}")
            serialized = json.loads((resume / "states.json").read_text())
            if digest(serialized) != previous["state_bank_digest"]:
                raise ValueError("Saved state bank digest mismatch")
            bank = [decode_state(r) for r in serialized]
            if guard is not None:
                guard.reserve(**previous["spend"]["reserved_tokens"])
            fresh = frozen.score([r["view"] for r in bank])
            if (
                max(abs(a["logit"] - b["score"]["logit"]) for a, b in zip(fresh, bank, strict=True))
                > 1e-4
            ):
                raise ValueError("Frozen model scores changed when resuming")
            if hasattr(frozen, "cache"):
                frozen.cache.update(json.loads((resume / "frozen_score_cache.json").read_text()))
            report["resumed_from"] = str(resume.resolve())
            report["previous_scored_states"] = previous.get("scored_states")
        atomic_json(out / "states.json", serialized)
        report["state_bank_digest"] = digest(serialized)
        report["state_count"] = len(bank)
        report["phase"] = "repeated_pairs"
        records = [
            {k: r[k] for k in ("id", "episode", "stratum")}
            | {"samples": {"shared": [], "independent": []}}
            for r in bank
        ]
        if resume is not None and (resume / "pairs.json").exists():
            records = json.loads((resume / "pairs.json").read_text())
            if [r["id"] for r in records] != [r["id"] for r in bank]:
                raise ValueError("Saved pairs do not match state bank")
        save()
        requests = [
            (replicate, coupling)
            for replicate in range(repeats)
            for coupling in (
                ("shared", "independent") if replicate % 2 else ("independent", "shared")
            )
            if replicate not in {s["replicate"] for s in records[0]["samples"][coupling]}
        ]
        for start in range(0, len(requests), 2 * replicate_batch):
            for replicate, coupling, index, pair in batched_pairs(
                bank, frozen, requests[start : start + 2 * replicate_batch], seed
            ):
                record = records[index]
                a, p = pair["ASK"], pair["PLAY"]
                overlap = min(len(a["uniforms"]), len(p["uniforms"]))
                if coupling == "shared" and a["uniforms"][:overlap] != p["uniforms"][:overlap]:
                    raise AssertionError("Shared uniforms diverged")
                record["samples"][coupling].append(
                    {
                        "replicate": replicate,
                        "ask_return": a["return"],
                        "play_return": p["return"],
                        "steps": a["steps"] + p["steps"],
                        "ask_completion": a["completion"],
                        "play_completion": p["completion"],
                        "ask_violation": a["violation"],
                        "play_violation": p["violation"],
                    }
                )
            for record in records:
                for samples in record["samples"].values():
                    samples.sort(key=lambda sample: sample["replicate"])
            report["completed_repeats"] = {
                c: len(records[0]["samples"][c]) for c in ("shared", "independent")
            }
            report["scored_states"] = frozen.scored
            atomic_json(out / "pairs.json", records)
            save()
            print(
                json.dumps(
                    {
                        "phase": report["phase"],
                        "repeats": report["completed_repeats"],
                        "scored_states": frozen.scored,
                        "spend": report.get("spend"),
                    }
                ),
                flush=True,
            )
        analysis = contrast_statistics(records)
        atomic_json(out / "variance.json", analysis)
        values = {r["id"]: r["methods"]["shared"]["mean"] for r in analysis["checkpoints"]}
        initial = frozen.score([r["view"] for r in bank])
        calibrated = Calibration.fit(
            [
                s["logit"]
                for r, s in zip(bank, initial, strict=True)
                if r["episode"]["split"] == "fit"
            ]
        )
        report["calibration"] = asdict(calibrated)
        report["phase"] = "fixed_state_updates"
        report["update_arms"] = {}
        # Persist frozen scores before any optimizer update clears the cache.
        if hasattr(frozen, "cache"):
            atomic_json(out / "frozen_score_cache.json", frozen.cache)
        for name, calibration in (("original", Calibration()), ("calibrated", calibrated)):
            backend = frozen if name == "original" else backend_factory(name)
            starting = backend.score([r["view"] for r in bank])
            difference = max(
                abs(a["logit"] - b["logit"]) for a, b in zip(initial, starting, strict=True)
            )
            if difference > 1e-4:
                raise ValueError("Update arms do not share initial raw model scores")
            arm = {
                "calibration": asdict(calibration),
                "evaluations": [update_metrics(bank, starting, calibration, values, starting)],
                "updates": [],
            }
            report["update_arms"][name] = arm
            for update in range(updates):
                fit = [r for r in bank if r["episode"]["split"] == "fit"]
                scores = backend.score([r["view"] for r in fit])
                data = [
                    {
                        "view": r["view"],
                        "score": s,
                        "coefficient": calibration.coefficient(s["logit"], values[r["id"]] / 10)
                        / len(fit),
                    }
                    for r, s in zip(fit, scores, strict=True)
                ]
                optimization = backend.update(data)
                scores = backend.score([r["view"] for r in bank])
                arm["updates"].append(optimization)
                arm["evaluations"].append(
                    update_metrics(bank, scores, calibration, values, starting)
                )
                save()
                print(
                    json.dumps(
                        {
                            "phase": report["phase"],
                            "arm": name,
                            "update": update + 1,
                            "fit_value_gain": arm["evaluations"][-1]["fit"]["fixed_value_gain"],
                            "development_value_gain": arm["evaluations"][-1]["development"][
                                "fixed_value_gain"
                            ],
                        }
                    ),
                    flush=True,
                )
            if hasattr(backend, "save"):
                arm["checkpoint"] = backend.save(f"diagnostic-{seed}-{name}-u{updates}")
            save()
        report["status"] = "success"
        report["phase"] = "complete"
    except BaseException as error:
        report["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "errored"
        report["error_type"] = type(error).__name__
        if (
            frozen is not None
            and hasattr(frozen, "cache")
            and report["phase"] != "fixed_state_updates"
        ):
            atomic_json(out / "frozen_score_cache.json", frozen.cache)
        raise
    finally:
        save()
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    p.add_argument("--prompt-key", action="store_true")
    p.add_argument("--repeats", type=int, default=32)
    p.add_argument("--per-stratum", type=int, default=3)
    p.add_argument("--updates", type=int, default=5)
    p.add_argument("--cap", type=float, default=10)
    p.add_argument("--seed", type=int, default=20261208)
    p.add_argument("--replicate-batch", type=int, default=4)
    p.add_argument("--resume", type=Path)
    args = p.parse_args()
    options = dict(
        repeats=args.repeats,
        per_stratum=args.per_stratum,
        updates=args.updates,
        seed=args.seed,
        replicate_batch=args.replicate_batch,
        resume=args.resume,
    )
    if args.live:
        import tinker

        key = getpass.getpass("Tinker key (hidden): ") if args.prompt_key else None
        service = tinker.ServiceClient(**({"api_key": key} if key else {}))
        key = None
        guard = SpendingGuard(args.cap)
        status = "errored"
        try:
            result = run(
                args.out,
                lambda arm: TinkerBackend(service, guard, args.seed, arm),
                guard=guard,
                label="Qwen/Qwen3-8B constrained gate",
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
            args.out,
            lambda arm: TokenMeter(tokenizer, guard),
            guard=guard,
            label="local surrogate token meter; not an LLM result",
            **options,
        )
    else:
        run(args.out, lambda arm: LinearBackend(), **options)


if __name__ == "__main__":
    main()
