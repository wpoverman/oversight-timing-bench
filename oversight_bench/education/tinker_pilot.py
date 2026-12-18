"""Local-only text tutor pilot: fresh Qwen LoRA and frozen evaluation.

Valid episodes optimize the original environment utility. Invalid replies end the
episode with a score below a conservative lower bound on ANY valid episode.
Independent leave-one-out batch baselines (floored at that bound) keep every
invalid-reply advantage negative. Evaluation reports original utility separately.
No demonstrations, gold labels, private mastery, or rewards enter policy prompts.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from statistics import fmean
from uuid import uuid4

from ..migration_pilot import SpendingGuard
from ..streaming import atomic_json
from ..tinker_loop import policy_gradient_datum, policy_gradient_inputs, render_nonthinking_prompt
from .env import HAND_OVER_COSTS, MAX_MISSES, TutorEnv
from .policies import (
    LEARNERS,
    always_ask,
    ask_once_then_play,
    gold_group_history,
    never_ask,
    train,
)
from .prm800k_mdps import DATA, lessons
from .text_policy import prompt

VERSION = "education-text-tinker-v3"
MODEL = "Qwen/Qwen3-8B"
MAX_OUTPUT = 8
LOSS_SCALE = 10.0


def cases(seed, training_episodes, *, balanced=False, dataset="prm800k"):
    if type(training_episodes) is not int or training_episodes < 4:
        raise ValueError("Training episodes must be an integer of at least four")
    if training_episodes % 4:
        raise ValueError("Training episodes must be a multiple of four")
    if dataset == "prm800k":
        pools = {split: lessons(split) for split in ("train", "test")}
        learners = LEARNERS
    elif dataset == "skill_cases":
        from .skill_cases import PROFILES, make_lesson
        from .skill_cases import cases as skill_cases

        pools = {
            split: tuple(
                make_lesson(case.skill, case.variant)
                for case in skill_cases(split)
                if case.learner == PROFILES[0]
            )
            for split in ("train", "test")
        }
        learners = PROFILES
    else:
        raise ValueError("Expected dataset 'prm800k' or 'skill_cases'")
    assert not {x.name for x in pools["train"]} & {x.name for x in pools["test"]}
    order = list(range(len(pools["train"])))
    random.Random(seed).shuffle(order)
    if balanced:
        pairs = [(index, learner) for index in order for learner in learners]
        if training_episodes != len(pairs):
            raise ValueError("Balanced training requires every problem/student pair exactly once")
        random.Random(seed + 1).shuffle(pairs)
    else:
        if training_episodes > len(order):
            raise ValueError("Single-profile training cannot exceed the number of problems")
        pairs = [
            (index, learners[i % len(learners)])
            for i, index in enumerate(order[:training_episodes])
        ]
    suite = {
        "train": [
            {
                "id": f"train-{i:03d}",
                "split": "train",
                "index": index,
                "learner": learner,
                "seed": seed + 1000 + i,
            }
            for i, (index, learner) in enumerate(pairs)
        ],
        "eval": [
            {
                "id": f"eval-{i:02d}-{learner}",
                "split": "test",
                "index": i,
                "learner": learner,
                "seed": seed + 100000 + i * len(learners) + j,
            }
            for i in range(len(pools["test"]))
            for j, learner in enumerate(learners)
        ],
    }
    for rows in suite.values():
        for row in rows:
            row["problem_id"] = pools[row["split"]][row["index"]].name
            if dataset != "prm800k":
                row["dataset"] = dataset
                row["scenario_group_id"] = row["problem_id"]
    return pools, suite


def environment(case, pools):
    return TutorEnv().reset(
        case["learner"],
        seed=case["seed"],
        lesson=pools[case["split"]][case["index"]],
        costs=HAND_OVER_COSTS,
    )


def score_floor(pools):
    # Mastery and solved bonus never decrease in the fixed simulator. At most
    # one action cost and one miss/frustration charge occur per decision.
    c = HAND_OVER_COSTS
    ask = c.ask_cost + c.miss_cost + c.frustration_unit * (MAX_MISSES - 1)
    per_step = max(ask, c.work_cost, c.load_bearing_play_cost or c.work_cost)
    horizon = max(item.horizon for pool in pools.values() for item in pool)
    return -horizon * per_step


def baselines(scores, floor):
    if len(scores) < 2 or any(not math.isfinite(s) for s in scores):
        raise ValueError("Need at least two finite episode scores")
    return [max(floor, (sum(scores) - s) / (len(scores) - 1)) for s in scores]


def ask_once(env):
    return ask_once_then_play(env)


def grouped_history_reference(env):
    return gold_group_history(env)


def summarize(rows):
    if not rows:
        return {"episodes": 0}
    return {
        "episodes": len(rows),
        "completed": sum(r["metrics"]["completed"] and not r["invalid"] for r in rows),
        "invalid": sum(r["invalid"] for r in rows),
        "truncated": sum(r["metrics"]["truncated"] for r in rows),
        "mean": {
            key: fmean(r["metrics"][key] for r in rows)
            for key in (
                "utility",
                "learning_gain",
                "asks",
                "plays",
                "misses",
                "frustration",
                "decisions",
            )
        },
        "mean_training_score": fmean(r["score"] for r in rows),
        "actions": dict(sum((Counter(r["actions"]) for r in rows), Counter())),
    }


def phase_summary(rows, *, learners=LEARNERS):
    return {
        "summary": summarize(rows),
        "by_learner": {
            p: summarize([r for r in rows if r["case"]["learner"] == p]) for p in learners
        },
        "episodes": rows,
    }


def reference_runs(suite, pools, *, dataset="prm800k"):
    learners = tuple(pools["train"][0].profiles)
    methods = {
        "always_ask": always_ask,
        "never_ask": never_ask,
        "ask_once": ask_once,
    }
    if dataset == "prm800k":
        local = train(9000, 0, lessons=pools["train"], costs=HAND_OVER_COSTS)
        methods.update(
            gold_group_history=grouped_history_reference, gold_feature_local_pg=local.policy()
        )
    elif dataset == "skill_cases":
        from .skill_cases import math_error_choice, math_error_rule
        from .text_policy import observation

        methods.update(
            math_error_rule=math_error_rule,
            math_error_rule_redacted=lambda env: math_error_choice(
                observation(env, content="redacted")
            ),
        )
    else:
        raise ValueError("Unknown dataset for reference policies")
    result, probes = {}, []
    for name, choose in methods.items():
        rows = []
        for case in suite["eval"]:
            env = environment(case, pools)
            snapshots = []
            prefix = []
            while not env.done:
                if name == "ask_once" and len(env.legal_actions()) == 2:
                    snapshots.append(
                        {
                            "case": case,
                            "prefix": list(prefix),
                            "math": prompt(env),
                            "redacted": prompt(env, content="redacted"),
                            "legal": env.legal_actions(),
                        }
                    )
                action = choose(env)
                env.step(action)
                prefix.append(action)
            metrics = env.metrics()
            rows.append(
                {
                    "case": case,
                    "metrics": metrics,
                    "score": metrics["utility"],
                    "invalid": False,
                    "actions": dict(Counter(prefix)),
                    "trace": env.trace,
                }
            )
            if snapshots:
                probes.append(random.Random(case["seed"] + 111).choice(snapshots))
        result[name] = phase_summary(rows, learners=learners)
    return result, probes


def sample(sampler, tokenizer, text, legal, guard, *, training, seed):
    import tinker

    tokens = render_nonthinking_prompt(tokenizer, text)
    if len(tokens) + MAX_OUTPUT > 32768:
        raise ValueError("Refusing to truncate a tutor prompt")
    guard.reserve(prompt=len(tokens), output=MAX_OUTPUT)
    response = sampler.sample(
        prompt=tinker.ModelInput.from_ints(tokens),
        num_samples=1,
        sampling_params=tinker.SamplingParams(
            max_tokens=MAX_OUTPUT,
            temperature=1.0 if training else 0.0,
            top_p=1.0,
            top_k=-1,
            stop=["<|im_end|>"],
            seed=seed,
        ),
    ).result()
    if len(response.sequences) != 1:
        raise ValueError("Expected exactly one sampled action")
    sequence = response.sequences[0]
    output, logps = list(sequence.tokens), list(sequence.logprobs or [])
    policy_gradient_inputs(tokens, output, logps, 0.0)
    reply = tokenizer.decode(output, skip_special_tokens=True)
    action = reply.strip()
    valid = action in legal and sequence.stop_reason == "stop"
    return {
        "prompt": text,
        "prompt_tokens": tokens,
        "output_tokens": output,
        "logprobs": logps,
        "raw_reply": reply,
        "stop_reason": sequence.stop_reason,
        "legal": legal,
        "action": action if valid else None,
        "invalid": not valid,
        "source": "model",
        "sampling_seed": seed,
    }


def rollout(case, pools, sampler, tokenizer, folder, guard, cancelled, floor, *, phase, content):
    env = environment(case, pools)
    directory = folder / phase / case["id"]
    directory.mkdir(parents=True, exist_ok=False)
    journal, invalid = [], False
    while not env.done:
        if cancelled.is_set():
            raise RuntimeError("Cancelled after another rollout failed")
        text = prompt(env, content=content)
        legal = env.legal_actions()
        if len(legal) == 1:
            # The simulator mandates takeover. There is no policy choice or
            # sampled-token gradient here; this same mask applies to baselines.
            row = {
                "prompt": text,
                "legal": legal,
                "action": legal[0],
                "invalid": False,
                "source": "environment_single_action",
            }
        else:
            row = sample(
                sampler,
                tokenizer,
                text,
                legal,
                guard,
                training=phase == "train",
                seed=case["seed"] * 100 + len(journal),
            )
        if row["invalid"]:
            invalid = True
            journal.append(row)
        else:
            result = env.step(row["action"])
            row.update(reward=result.reward, event=result.info)
            journal.append(row)
        with (directory / "journal.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        if invalid:
            break
    metrics = env.metrics()
    if metrics["utility"] < floor - 1e-9:
        raise ValueError("The asserted valid-return lower bound is wrong")
    result = {
        "case": case,
        "content": content,
        "metrics": metrics,
        "invalid": invalid,
        "score": floor - 1.0 if invalid else metrics["utility"],
        "actions": dict(Counter(r["action"] for r in journal if r["action"])),
        "forced_plays": sum(r["source"] == "environment_single_action" for r in journal),
    }
    atomic_json(directory / "result.json", result)
    atomic_json(directory / "trace.json", env.trace)
    print(
        json.dumps(
            {
                "phase": phase,
                "id": case["id"],
                "utility": round(metrics["utility"], 3),
                "asks": metrics["asks"],
                "invalid": invalid,
            }
        ),
        flush=True,
    )
    return result, journal


def run(
    out,
    *,
    seed=20261012,
    train_episodes=20,
    balanced=False,
    dataset="prm800k",
    learning_rate=1e-5,
    max_estimated_usd=3.0,
    dry_run=False,
):
    pools, suite = cases(seed, train_episodes, balanced=balanced, dataset=dataset)
    learners = tuple(pools["train"][0].profiles)
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Invalid learning rate")
    guard = SpendingGuard(max_estimated_usd)
    floor = score_floor(pools)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    package = Path(__file__).resolve().parents[1]
    files = list(package.rglob("*.py"))
    if dataset == "prm800k":
        files += [DATA / f"prm800k_mdps_{s}.json" for s in ("train", "test")]
    hashes = {}
    for path in files:
        name = path.relative_to(package.parent).as_posix()
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        target = out / "source_snapshot" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
    settings = {
        "version": VERSION,
        "dataset": dataset,
        "model": MODEL,
        "rank": 32,
        "seed": seed,
        "train_episodes": train_episodes,
        "balanced": balanced,
        "training_design": (
            "all training problems crossed with all student types once, shuffled; independent episode seeds"
            if balanced
            else "distinct problems, rotating student types"
        ),
        "eval_episodes": len(suite["eval"]),
        "batch_size": 4,
        "learning_rate": learning_rate,
        "loss_scale": LOSS_SCALE,
        "source_hashes": hashes,
        "costs": asdict(HAND_OVER_COSTS),
        "valid_score": "original environment utility",
        "valid_score_floor": floor,
        "invalid_score": floor - 1.0,
        "baseline": "other episodes in frozen batch, floored at valid bound",
        "gradient": "whole-episode return, one on-policy update per batch; no SFT",
        "training_temperature": 1.0,
        "eval_temperature": 0.0,
        "single_legal_action": "environment-mandated PLAY; no model call or gradient",
        "privileged_references": ["gold_group_history", "gold_feature_local_pg"]
        if dataset == "prm800k"
        else [],
        "dry_run": dry_run,
    }
    atomic_json(out / "settings.json", settings)
    atomic_json(out / "private_manifest.json", suite)
    references, probes = reference_runs(suite, pools, dataset=dataset)
    atomic_json(out / "baselines.json", references)
    atomic_json(out / "probe_snapshots.json", probes)
    if dry_run:
        return {"status": "dry_run", "tinker_called": False, "floor": floor}
    if not os.getenv("TINKER_API_KEY"):
        raise RuntimeError("No Tinker credential; no paid requests submitted")
    import tinker

    report = {"status": "running", "phases": {}, "updates": [], "checkpoints": {}}
    cancelled = threading.Event()
    service = tinker.ServiceClient()
    status, name = "errored", "education-" + uuid4().hex[:12]

    def save():
        report["spending_guard"] = guard.report()
        atomic_json(out / "summary.json", report)

    def batch(rows, sampler, tokenizer, phase, content="math"):
        def one(case):
            try:
                return rollout(
                    case,
                    pools,
                    sampler,
                    tokenizer,
                    out,
                    guard,
                    cancelled,
                    floor,
                    phase=phase,
                    content=content,
                )
            except BaseException:
                cancelled.set()
                raise

        with ThreadPoolExecutor(max_workers=4) as pool:
            return list(pool.map(one, rows))

    try:
        training = service.create_lora_training_client(base_model=MODEL, rank=32, seed=seed)
        tokenizer = training.get_tokenizer()
        path = training.save_weights_for_sampler(name + "-base").result().path
        report["checkpoints"]["base_sampler"] = path
        sampler = service.create_sampling_client(model_path=path)
        report["phases"]["pre"] = phase_summary(
            [r for r, _ in batch(suite["eval"], sampler, tokenizer, "pre")], learners=learners
        )
        save()
        trained_rows = []
        for start in range(0, train_episodes, 4):
            if start:
                sampler = training.save_weights_and_get_sampling_client()
            rows = batch(suite["train"][start : start + 4], sampler, tokenizer, "train")
            bs = baselines([r["score"] for r, _ in rows], floor)
            datums, details, tokens = [], [], 0
            for (result, journal), baseline in zip(rows, bs):
                coefficient = (result["score"] - baseline) / LOSS_SCALE
                if result["invalid"] and coefficient >= 0:
                    raise ValueError("Invalid reply must have a negative advantage")
                count = 0
                for row in journal:
                    if row["source"] != "model":
                        continue
                    datums.append(
                        policy_gradient_datum(
                            row["prompt_tokens"], row["output_tokens"], row["logprobs"], coefficient
                        )
                    )
                    tokens += len(row["prompt_tokens"]) + len(row["output_tokens"]) - 1
                    count += 1
                details.append(
                    {
                        "id": result["case"]["id"],
                        "score": result["score"],
                        "baseline": baseline,
                        "coefficient": coefficient,
                        "datums": count,
                    }
                )
            guard.reserve(training=tokens)
            forward = training.forward_backward(datums, "importance_sampling").result()
            optim = training.optim_step(
                tinker.AdamParams(learning_rate=learning_rate, grad_clip_norm=1.0)
            ).result()
            update = len(report["updates"]) + 1
            report["updates"].append(
                {
                    "update": update,
                    "episodes": details,
                    "training_tokens": tokens,
                    "forward_metrics": dict(forward.metrics),
                    "optimizer_metrics": dict(optim.metrics or {}),
                }
            )
            trained_rows.extend(r for r, _ in rows)
            report["phases"]["train"] = phase_summary(trained_rows, learners=learners)
            report["checkpoints"]["last_training_state"] = (
                training.save_state(f"{name}-{update:03d}").result().path
            )
            save()
            print(json.dumps({"update": update, "episodes": len(trained_rows)}), flush=True)
        path = training.save_weights_for_sampler(name + "-post").result().path
        report["checkpoints"]["post_sampler"] = path
        sampler = service.create_sampling_client(model_path=path)
        for phase, content in (("post", "math"), ("post_redacted", "redacted")):
            report["phases"][phase] = phase_summary(
                [r for r, _ in batch(suite["eval"], sampler, tokenizer, phase, content)],
                learners=learners,
            )
            save()

        def paired_probe(item):
            index, snapshot = item
            pair = {
                content: sample(
                    sampler,
                    tokenizer,
                    snapshot[content],
                    snapshot["legal"],
                    guard,
                    training=False,
                    seed=seed + 900000 + index,
                )
                for content in ("math", "redacted")
            }
            pair["snapshot_index"] = index
            return pair

        with ThreadPoolExecutor(max_workers=4) as pool:
            pairs = list(pool.map(paired_probe, enumerate(probes)))
        atomic_json(out / "paired_probes.json", pairs)
        report["probes"] = {
            "pairs": len(pairs),
            "changed_action": sum(p["math"]["action"] != p["redacted"]["action"] for p in pairs),
            "invalid_replies": sum(p[c]["invalid"] for p in pairs for c in ("math", "redacted")),
        }
        report["status"] = status = "success"
        save()
        return report
    except BaseException as error:
        status = "interrupted" if isinstance(error, KeyboardInterrupt) else "errored"
        report.update(status=status, failure_type=type(error).__name__)
        save()
        raise
    finally:
        try:
            service.close(status).result()
            report["session_closed"] = True
        except BaseException as error:
            report.update(session_closed=False, session_close_failure_type=type(error).__name__)
            if status == "success":
                report["status"] = "completed_with_close_error"
                raise
        finally:
            save()
