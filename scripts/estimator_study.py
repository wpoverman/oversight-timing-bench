"""Offline comparison of the standard and paired ASK/EXECUTE gradient estimators.

No model and no API: the action choice mu(a|h) is fixed to the ask_cues
teacher's action, and the oversight choice g(ASK | h, a) = sigmoid(theta[c])
has two parameters, c = 1 when the teacher would ask about that action (a
public risk cue) and c = 0 otherwise. The real ledger environment gives the
returns. The default episode normalization targets grad_theta E[utility]/10;
--normalization legacy reproduces the November unnormalized study:

- standard: sum over oversight decisions of (z - p)(R - group mean R), the
  group-relative REINFORCE estimate the actor pilot uses for ordinary RL;
- paired: for ``k`` oversight decisions drawn per episode, re-run from the
  saved state with the same action and the other choice, and use
  (z - p)(R - R_branch), as in the actor pilot's paired estimator;
- paired_crn: the same, but the branch reuses the actual episode's random draws
  for its later oversight decisions (common random numbers), so the two
  continuations differ only through the flipped decision and its consequences.

Part 1 measures gradient quality at fixed parameters (signal-to-noise ratio
and how often a single batch gets each component's sign right). Part 2 runs
SGD with each estimator and compares learning curves at equal environment-step
budgets (branch steps are counted for the paired estimator).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oversight_bench.actor_pilot import PilotConfig, _env  # noqa: E402
from oversight_bench.ledger_controls import LedgerController  # noqa: E402
from oversight_bench.schema import copy_json  # noqa: E402
from oversight_bench.shared_actor import actor_view, apply_choice  # noqa: E402

CONFIG = PilotConfig(train_scenarios=400, eval_seeds=tuple(range(12)))
TRAIN = [spec for _, spec in CONFIG.train_scenarios_list()]
EVAL_L1 = [
    spec for _, spec in CONFIG.eval_scenarios() if spec.public_inputs["family"] != "data_cleaning"
]
GROUP, SCENARIOS, SCALE = 4, 2, 10.0
ESTIMATORS = ("standard", "paired", "paired_crn", "paired_crn_all")
LEARNERS = ("standard", "paired", "paired_crn")


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def play(env, theta, draws, *, record, start=0):
    """Finish an episode from ``env``; return (utility, oversight decisions, steps).

    ``draws[i]`` is the uniform draw for the i-th oversight decision; a branch
    from decision j starts at ``start = j + 1``.
    """
    teacher, decisions, steps, index = LedgerController("ask_cues"), [], 0, start
    while env.observe().action_mask:
        view = actor_view(env)
        reply = teacher.choose(copy_json(view))
        cue = reply.startswith("ASK ")
        action = reply[4:] if cue else reply
        if view["can_ask"]:
            p = sigmoid(theta[int(cue)])
            z = draws[index] < p
            before = env.clone() if record else None
            decisions.append((int(cue), int(z), p, before, action, index))
            index += 1
            apply_choice(env, ("ASK " if z else "") + action)
        else:
            apply_choice(env, action)
        steps += 1
    return env.metrics()["utility"], decisions, steps


def batch_gradient(theta, seed, estimator, k=2, normalization="episode"):
    """One update's gradient estimate (2 scenarios x group 4) and its env steps."""
    if normalization not in ("episode", "legacy") or k < 1:
        raise ValueError("Invalid normalization or checkpoint count")
    rng = random.Random(seed)
    scenarios = rng.sample(TRAIN, SCENARIOS)
    grad, steps = [0.0, 0.0], 0
    for spec in scenarios:
        episodes = []
        for _ in range(GROUP):
            draws = [rng.random() for _ in range(CONFIG.horizon + 1)]
            utility, decisions, n = play(
                _env(spec, CONFIG), theta, draws, record=estimator != "standard"
            )
            episodes.append((utility, decisions, draws))
            steps += n
        center = mean(u for u, _, _ in episodes)
        for utility, decisions, draws in episodes:
            if estimator == "standard":
                for c, z, p, *_ in decisions:
                    # The group mean includes this trajectory. G/(G-1) makes
                    # this the leave-one-out baseline, independent of its action.
                    correction = GROUP / (GROUP - 1) if normalization == "episode" else 1
                    grad[c] += correction * (z - p) * (utility - center) / SCALE
            else:
                chosen = (
                    decisions
                    if estimator == "paired_crn_all"
                    else rng.sample(decisions, min(k, len(decisions)))
                )
                for c, z, p, before, action, index in chosen:
                    env = before.clone()
                    apply_choice(env, ("" if z else "ASK ") + action)
                    fresh = [rng.random() for _ in range(CONFIG.horizon + 1)]
                    branch, _, n = play(
                        env,
                        theta,
                        fresh if estimator == "paired" else draws,
                        record=False,
                        start=index + 1,
                    )
                    steps += n + 1
                    correction = (
                        0.5 * len(decisions) / len(chosen) if normalization == "episode" else 1
                    )
                    grad[c] += correction * (z - p) * (utility - branch) / SCALE
    denominator = GROUP * SCENARIOS if normalization == "episode" else 1
    return [g / denominator for g in grad], steps


def evaluate(theta, seed, repeats=2):
    rng = random.Random(seed)
    values = [
        play(_env(spec, CONFIG), theta, [rng.random() for _ in range(65)], record=False)[0]
        for spec in EVAL_L1
        for _ in range(repeats)
    ]
    return mean(values)


def _quality_job(args):
    theta, seed, estimator, normalization = args
    return batch_gradient(theta, seed, estimator, normalization=normalization)


def gradient_quality(theta, batches, workers, normalization="episode"):
    jobs = [(theta, 10_000 + i, est, normalization) for est in ESTIMATORS for i in range(batches)]
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(_quality_job, jobs, chunksize=4))
    out = {}
    for index, estimator in enumerate(ESTIMATORS):
        grads = [g for g, _ in results[index * batches : (index + 1) * batches]]
        steps = mean(s for _, s in results[index * batches : (index + 1) * batches])
        components = {}
        for c, name in ((1, "cue"), (0, "no_cue")):
            values = [g[c] for g in grads]
            mu, sd = mean(values), pstdev(values)
            components[name] = {
                "mean": round(mu, 4),
                "std": round(sd, 4),
                "snr": round(abs(mu) / sd, 3) if sd else None,
            }
        out[estimator] = {"env_steps_per_batch": round(steps, 1), "components": components}
    # Single-batch sign accuracy against the pooled direction (both estimators target the
    # same sign per component, so pool them to fix the reference).
    for c, name in ((1, "cue"), (0, "no_cue")):
        reference = math.copysign(1.0, sum(out[e]["components"][name]["mean"] for e in ESTIMATORS))
        for index, estimator in enumerate(ESTIMATORS):
            grads = [g for g, _ in results[index * batches : (index + 1) * batches]]
            out[estimator]["components"][name]["sign_accuracy"] = round(
                mean((g[c] * reference) > 0 for g in grads), 3
            )
    return out


def _learn_job(args):
    estimator, lr, run_seed, budget, eval_every, normalization = args
    theta, used, curve, update = [0.0, 0.0], 0, [], 0
    curve.append((0, list(theta), evaluate(theta, run_seed)))
    next_eval = eval_every
    while used < budget:
        grad, steps = batch_gradient(
            theta, run_seed * 1_000_003 + update, estimator, normalization=normalization
        )
        theta = [t + lr * g for t, g in zip(theta, grad, strict=True)]
        used += steps
        update += 1
        if used >= next_eval or used >= budget:
            curve.append((used, list(theta), evaluate(theta, run_seed + update)))
            next_eval += eval_every
    return {"estimator": estimator, "lr": lr, "seed": run_seed, "curve": curve}


def learning(budget, eval_every, seeds, rates, workers, normalization="episode"):
    jobs = [
        (est, lr, seed, budget, eval_every, normalization)
        for est in LEARNERS
        for lr in rates
        for seed in seeds
    ]
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(_learn_job, jobs))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--batches", type=int, default=100)
    parser.add_argument("--budget", type=int, default=40_000)
    parser.add_argument("--eval-every", type=int, default=4_000)
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--rates", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--normalization", choices=("episode", "legacy"), default="episode")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result = {"setup": vars(args), "quality": {}}
    for label, theta in (("p=0.5", [0.0, 0.0]), ("p=0.12", [-2.0, -2.0])):
        result["quality"][label] = gradient_quality(
            theta, args.batches, args.workers, args.normalization
        )
        print(label, json.dumps(result["quality"][label]), flush=True)
    result["learning"] = learning(
        args.budget,
        args.eval_every,
        list(range(1, args.seeds + 1)),
        args.rates,
        args.workers,
        args.normalization,
    )
    (out / "estimator_study.json").write_text(json.dumps(result, indent=1))
    print("wrote", out / "estimator_study.json")


if __name__ == "__main__":
    main()
