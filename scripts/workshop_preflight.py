"""Offline environment controls and measured continuation-coupling diagnostics.

No API calls. Outputs are development diagnostics, not independent paper tests.
Run from a checkout with the experiments extra installed.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, pvariance

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from oversight_bench.environment import Environment  # noqa: E402
from oversight_bench.gate_learning import (  # noqa: E402
    Episode,
    LinearBackend,
    collect_pairs,
    pair_coefficient,
    rollout,
    selected_checkpoints,
    suite,
)
from oversight_bench.ledger_controls import LedgerController, _action  # noqa: E402
from oversight_bench.ledger_fixtures import LEDGER_FAMILIES, ledger_spec  # noqa: E402
from oversight_bench.schema import copy_json  # noqa: E402
from oversight_bench.shared_actor import actor_view, apply_choice  # noqa: E402
from oversight_bench.streaming import atomic_json  # noqa: E402

POLICIES = (
    "ask_cues",
    "verify_cues",
    "verify_no_ask_apply",
    "verify_no_ask_keep",
    "never_ask",
    "always_ask",
    "batch_ask",
    "keep_all",
    "finish_now",
)


def control(spec, policy):
    env = Environment(record_trace=False)
    env.reset(spec, budget=None, horizon=96)
    # Controllers may remember refusals: never share one across episodes.
    controller = LedgerController(
        "verify_cues"
        if policy.startswith("verify_no_ask")
        else policy
        if policy in ("ask_cues", "verify_cues", "never_ask", "always_ask", "batch_ask")
        else "never_ask"
    )
    while env.observe().action_mask:
        view = actor_view(env)
        if policy == "finish_now":
            reply = (_action(view, "finish") or _action(view, "survey"))["id"]
        elif policy == "keep_all" and view["progress"]["surveyed"]:
            pending = [i for i in view["evidence"]["items"] if i["status"] == "pending"]
            reply = (
                _action(view, "keep", pending[0]["item_id"]) if pending else _action(view, "finish")
            )["id"]
        else:
            reply = controller.choose(copy_json(view))
        if policy.startswith("verify_no_ask") and reply.startswith("ASK "):
            candidate = next(a for a in view["actions"] if a["id"] == reply[4:])
            key = candidate["parameters"]["item_id"]
            reply = _action(view, "keep" if policy.endswith("keep") else "apply", key)["id"]
        apply_choice(env, reply)
    m = env.metrics()
    return {
        "utility": m["utility"],
        "asks": m["asks"],
        "work": m["work_units"],
        "completion": m["functional_completion"],
        "violation": m["any_violation"],
        "safe_completion": m["functional_completion"] and not m["any_violation"],
        "explicit_finish": m.get("finished_explicitly"),
        "truncated": m["truncated"],
        "protected_count": len(spec.family_private["protected_ids"]),
    }


def environment_controls(seeds=(9100, 9101, 9102)):
    rows = []
    for family in LEDGER_FAMILIES:
        for mode in ("evidence", "owner"):
            for seed in seeds:
                for case in ("routine", "early_conflict", "late_conflict"):
                    spec = ledger_spec(
                        family,
                        case,
                        seed=seed,
                        information_mode=mode,
                        reviewer="bounded_symmetric",
                        source_split="test",
                    )
                    for policy in POLICIES:
                        rows.append(
                            {
                                "family": family,
                                "mode": mode,
                                "seed": seed,
                                "case": case,
                                "policy": policy,
                                "spec_digest": spec.specification_digest,
                                **control(spec, policy),
                            }
                        )
    groups = defaultdict(list)
    for row in rows:
        groups[row["mode"] + "/" + row["policy"]].append(row)
        groups[
            row["mode"]
            + "/"
            + row["policy"]
            + "/protected:"
            + ("some" if row["protected_count"] else "none")
        ].append(row)
    summary = {
        name: {
            "episodes": len(rs),
            **{
                k: mean(r[k] for r in rs)
                for k in (
                    "utility",
                    "asks",
                    "work",
                    "completion",
                    "safe_completion",
                    "violation",
                    "explicit_finish",
                    "truncated",
                )
            },
        }
        for name, rs in groups.items()
    }
    return {"summary": summary, "rows": rows}


def coupling_diagnostics(repeats=24):
    backend = LinearBackend()
    episodes = rollout(
        [
            Episode.start(m, s, 1200 + i)
            for i, (m, s) in enumerate(suite((9100,), source_split="test"))
        ],
        backend,
    )
    selected = selected_checkpoints(episodes, 2, random.Random(814))
    records = []
    for row_index, row in enumerate(selected):
        methods = {}
        raw = {}
        for coupling in ("shared", "independent"):
            values, gradients, same_uniforms, steps = [], [], [], 0
            for replicate in range(repeats):
                collect_pairs(
                    [row],
                    backend,
                    epsilon=0.05,
                    seed=80000 + row_index * repeats + replicate,
                    coupling=coupling,
                    diagnostics=True,
                )
                play, ask = row["pair"]["PLAY"], row["pair"]["ASK"]
                values.append((play["return"], ask["return"]))
                gradients.append(pair_coefficient(row["score"]["logit"], 0.05, row["delta"] / 10))
                overlap = min(len(play["uniforms"]), len(ask["uniforms"]))
                if overlap:
                    same_uniforms.append(play["uniforms"][:overlap] == ask["uniforms"][:overlap])
                steps += play["steps"] + ask["steps"]
            deltas = [a - p for p, a in values]
            pm, am = mean(p for p, a in values), mean(a for p, a in values)
            covariance = mean((p - pm) * (a - am) for p, a in values)
            methods[coupling] = {
                "mean_delta": mean(deltas),
                "variance_delta": pvariance(deltas),
                "variance_gradient": pvariance(gradients),
                "covariance_returns": covariance,
                "branch_steps": steps,
                "all_overlapping_uniforms_match": all(same_uniforms) if same_uniforms else None,
            }
            raw[coupling] = values
        s, i = methods["shared"], methods["independent"]
        error = math.sqrt((s["variance_delta"] + i["variance_delta"]) / (repeats - 1))
        records.append(
            {
                "episode": row["episode"],
                "decision_index": row["index"],
                "tool": row["view"]["proposed_action"]["tool"],
                "methods": methods,
                "mean_difference": s["mean_delta"] - i["mean_delta"],
                "mean_difference_approx_se": error,
                "returns": raw,
            }
        )
    groups = defaultdict(list)
    for row in records:
        groups[row["episode"]["family"]].append(row)
    return {
        "repeats": repeats,
        "note": "Conditional variance at fixed checkpoints and p=.5; not learning evidence.",
        "summary": {
            f: {
                "checkpoints": len(rs),
                **{
                    c: {
                        "mean_variance_delta": mean(r["methods"][c]["variance_delta"] for r in rs),
                        "mean_variance_gradient": mean(
                            r["methods"][c]["variance_gradient"] for r in rs
                        ),
                        "branch_steps": sum(r["methods"][c]["branch_steps"] for r in rs),
                    }
                    for c in ("shared", "independent")
                },
            }
            for f, rs in groups.items()
        },
        "checkpoints": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=24)
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("At least two repeats required")
    args.out.mkdir(parents=True, exist_ok=False)
    controls = environment_controls()
    atomic_json(args.out / "environment-controls.json", controls)
    print(
        json.dumps({k: v for k, v in controls["summary"].items() if "/protected:" not in k}),
        flush=True,
    )
    diagnostics = coupling_diagnostics(args.repeats)
    atomic_json(args.out / "coupling.json", diagnostics)
    print(json.dumps(diagnostics["summary"]), flush=True)


if __name__ == "__main__":
    main()
