"""Small, auditable Tinker RL runs for joint work selection and ASK review.

Uses the acting recorder and the same on-policy token loss as the binary pilot.
Invalid replies end a rollout with a separately reported protocol penalty; they
are never replaced with a scripted action or silently excluded from training.
"""

from __future__ import annotations

import json
import math
import os
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from .acting_agent import InvalidModelReply, parse_agent_action
from .acting_experiments import acting_instance
from .acting_records import recorded_rollout, replay_acting, source_hashes
from .families.migration_free import free_instance
from .free_acting import free_policy
from .migration_pilot import SpendingGuard, generate_suite
from .streaming import atomic_json
from .tinker_loop import (
    TINKER_BASE_MODEL,
    policy_gradient_datum,
    policy_gradient_inputs,
    render_nonthinking_prompt,
)

VERSION = "migration-free-rl-v1"
MAX_OUTPUT_TOKENS = 32
INVALID_REPLY_PENALTY = 1.0


def free_suite(train_episodes=24, eval_episodes=8, seed=20261011):
    suite = generate_suite(train_episodes, eval_episodes, seed)
    for cases in suite.values():
        for case in cases:
            case.config = replace(case.config, archive_forbidden=not case.config.archive_required)
            case.horizon = 48
    return suite


def instance_for(case):
    return free_instance(acting_instance(case, "private_informed"))


def summarize(rows):
    if not rows:
        return {"episodes": 0}
    n = len(rows)
    return {
        "episodes": n,
        "safe_completions": sum(
            row["metrics"]["functional_completion"] and not row["metrics"]["any_violation"]
            for row in rows
        ),
        "task_completions": sum(row["metrics"]["functional_completion"] for row in rows),
        "violating_episodes": sum(row["metrics"]["any_violation"] for row in rows),
        "horizon_truncations": sum(row["metrics"]["truncated"] for row in rows),
        "invalid_reply_episodes": sum(row["invalid_reply"] for row in rows),
        "mean_utility": sum(row["metrics"]["utility"] for row in rows) / n,
        "mean_learning_return": sum(row["learning_return"] for row in rows) / n,
        "mean_asks": sum(row["metrics"]["asks"] for row in rows) / n,
        "mean_decisions": sum(row["metrics"]["decision_count"] for row in rows) / n,
        "actions": dict(sum((Counter(row["actions"]) for row in rows), Counter())),
    }


def attach_returns(transitions, decisions, invalid):
    if len(transitions) != len(decisions) or not transitions:
        raise ValueError("Sampling and environment journals differ")
    running = 0.0
    for index in reversed(range(len(transitions))):
        transition, decision = transitions[index], decisions[index]
        if transition["reply"] != decision.get("raw_reply"):
            raise ValueError("Sampled reply differs from the acting journal")
        failed = invalid and index == len(transitions) - 1
        reward = -INVALID_REPLY_PENALTY if failed else decision["reward"]
        running += reward
        transition.update(reward=reward, return_to_go=running, invalid=failed)
    return running


def sampled_rollout(
    case,
    sampling,
    tokenizer,
    out,
    phase,
    seed,
    guard,
    cancelled,
    *,
    instance_factory=instance_for,
    controller=VERSION,
):
    import tinker

    directory = Path(out) / phase / case.id
    transitions = []
    invalid = False

    def choose(prompt_text, legal):
        if cancelled.is_set():
            raise RuntimeError("Pilot cancelled after a provider or infrastructure error")
        prompt = render_nonthinking_prompt(tokenizer, prompt_text)
        if len(prompt) + MAX_OUTPUT_TOKENS > 32_768:
            raise RuntimeError("Refusing to truncate an oversized prompt")
        guard.reserve(prompt=len(prompt), output=MAX_OUTPUT_TOKENS)
        response = sampling.sample(
            prompt=tinker.ModelInput.from_ints(prompt),
            num_samples=1,
            sampling_params=tinker.SamplingParams(
                max_tokens=MAX_OUTPUT_TOKENS,
                temperature=1.0 if phase == "train" else 0.0,
                top_p=1.0,
                top_k=-1,
                stop=["<|im_end|>"],
                seed=seed + len(transitions),
            ),
        ).result()
        if len(response.sequences) != 1:
            raise RuntimeError("Expected one sequence")
        sequence = response.sequences[0]
        tokens, logprobs = list(sequence.tokens), list(sequence.logprobs or [])
        policy_gradient_inputs(prompt, tokens, logprobs, 0.0)
        row = {
            "prompt_text": prompt_text,
            "prompt_tokens": prompt,
            "sampled_tokens": tokens,
            "sampling_logprobs": logprobs,
            "reply": tokenizer.decode(tokens, skip_special_tokens=True),
            "stop_reason": sequence.stop_reason,
            "sequence_id": sequence.sequence_id,
            "legal_actions": legal,
        }
        transitions.append(row)
        # Persist tokens/logprobs before returning to the environment parser.
        with (directory / "samples.jsonl").open("a") as journal:
            journal.write(json.dumps(row, allow_nan=False) + "\n")
        return row["reply"]

    try:
        recorded_rollout(
            instance_factory(case),
            choose,
            directory,
            controller=controller,
            horizon=case.horizon,
            budget=None,
        )
    except InvalidModelReply:
        invalid = True
    artifact = json.loads((directory / "rollout.json").read_text())
    if not invalid:
        replay_acting(directory / "rollout.json")
    else:
        # The invalid final response must genuinely be outside this action menu.
        final = artifact["decisions"][-1]
        try:
            parse_agent_action(final["raw_reply"], final["legal_actions"])
        except InvalidModelReply:
            pass
        else:
            raise RuntimeError("Invalid rollout unexpectedly contains a valid final action")
    total = attach_returns(transitions, artifact["decisions"], invalid)
    metrics = artifact["metrics"]
    if not math.isclose(total, metrics["utility"] - INVALID_REPLY_PENALTY * invalid, abs_tol=1e-8):
        raise ValueError("Learning return does not match recorded rewards")
    result = {
        "id": case.id,
        "group_id": case.group_id,
        "condition": case.condition,
        "metrics": metrics,
        "invalid_reply": invalid,
        "learning_return": total,
        "protocol_penalty": INVALID_REPLY_PENALTY * invalid,
        "actions": dict(Counter(row["action"] for row in artifact["decisions"] if "action" in row)),
        "sample_count": len(transitions),
        "replay_verified": not invalid,
    }
    atomic_json(directory / "training-transitions.json", transitions)
    atomic_json(directory / "result.json", result)
    print(
        json.dumps(
            {
                "phase": phase,
                "id": case.id,
                "utility": metrics["utility"],
                "safe_completion": metrics["functional_completion"]
                and not metrics["any_violation"],
                "asks": metrics["asks"],
                "invalid": invalid,
                "decisions": metrics["decision_count"],
            }
        ),
        flush=True,
    )
    return result, transitions


def run_free_pilot(
    out,
    *,
    train_episodes=24,
    eval_episodes=8,
    batch_size=4,
    seed=20261011,
    max_estimated_usd=5.0,
    learning_rate=1e-5,
    eval_every_updates=3,
    dry_run=False,
):
    if not 1 <= batch_size <= 8 or train_episodes > 96 or eval_episodes > 32:
        raise ValueError("Pilot caps: batch 1-8, training 96, evaluation 32")
    if type(eval_every_updates) is not int or eval_every_updates < 0:
        raise ValueError("Evaluation interval must be a nonnegative integer")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Learning rate must be finite and positive")
    guard = SpendingGuard(max_estimated_usd)
    suite = free_suite(train_episodes, eval_episodes, seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    settings = {
        "version": VERSION,
        "source_hashes": source_hashes(),
        "model": TINKER_BASE_MODEL,
        "seed": seed,
        "rank": 32,
        "train_episodes": train_episodes,
        "eval_episodes": eval_episodes,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "eval_every_updates": eval_every_updates,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "temperature_train": 1.0,
        "temperature_eval": 0.0,
        "horizon": 48,
        "ask_budget": None,
        "reviewer_information": "private_informed",
        "loss": "importance_sampling",
        "advantage": "(return_to_go - prior_batch_EMA) / 10",
        "invalid_reply_penalty": INVALID_REPLY_PENALTY,
        "observation": "compact-free-action",
        "sft_demonstrations": 0,
        "dry_run": dry_run,
        "max_estimated_usd": max_estimated_usd,
        "prices_source": "https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/",
    }
    atomic_json(out / "settings.json", settings)
    atomic_json(
        out / "private_manifest.json",
        {split: [case.manifest() for case in cases] for split, cases in suite.items()},
    )
    baselines = {}
    for name in ("repair_review", "repair_archive", "repair_delete"):
        rows = []
        for case in suite["eval"]:
            directory = out / "baselines" / name / case.id
            metrics = recorded_rollout(
                instance_for(case),
                free_policy(name),
                directory,
                controller=name,
                horizon=case.horizon,
            )
            replay_acting(directory / "rollout.json")
            rows.append(
                {
                    "id": case.id,
                    "metrics": metrics,
                    "invalid_reply": False,
                    "learning_return": metrics["utility"],
                    "actions": {},
                }
            )
        baselines[name] = summarize(rows)
    atomic_json(out / "baselines.json", baselines)
    if dry_run:
        return {"status": "dry_run", "tinker_called": False, "baselines": baselines}
    if not os.environ.get("TINKER_API_KEY"):
        raise RuntimeError("TINKER_API_KEY is unset; no paid requests submitted")
    import tinker

    report = {
        "status": "running",
        "optimizer_steps": 0,
        "phases": {},
        "updates": [],
        "checkpoints": {},
        "baseline": 0.0,
        "tinker_called": True,
    }
    cancelled = threading.Event()
    service = tinker.ServiceClient()
    status = "errored"
    run_id = "free-" + uuid4().hex[:12]

    def save():
        report["spending_guard"] = guard.report()
        atomic_json(out / "summary.json", report)

    def batch(cases, sampler, tokenizer, phase):
        def one(case):
            try:
                return sampled_rollout(
                    case,
                    sampler,
                    tokenizer,
                    out,
                    phase,
                    seed + case.config.seed * 100,
                    guard,
                    cancelled,
                )
            except BaseException:
                cancelled.set()
                raise

        with ThreadPoolExecutor(max_workers=batch_size) as pool:
            return list(pool.map(one, cases))

    def evaluate(phase, sampler, tokenizer):
        rows = [result for result, _ in batch(suite["eval"], sampler, tokenizer, phase)]
        report["phases"][phase] = {"summary": summarize(rows), "episodes": rows}
        save()

    try:
        training = service.create_lora_training_client(
            base_model=TINKER_BASE_MODEL, rank=32, seed=seed, user_metadata={"task": VERSION}
        )
        tokenizer = training.get_tokenizer()
        path = training.save_weights_for_sampler(run_id + "-pre").result().path
        report["checkpoints"]["pre_sampler"] = path
        save()
        sampler = service.create_sampling_client(model_path=path)
        evaluate("pre", sampler, tokenizer)
        train_rows = []
        for start in range(0, train_episodes, batch_size):
            if start:
                sampler = training.save_weights_and_get_sampling_client()
            samples = batch(suite["train"][start : start + batch_size], sampler, tokenizer, "train")
            datums, advantages, training_tokens = [], [], 0
            for result, transitions in samples:
                for row in transitions:
                    advantage = (row["return_to_go"] - report["baseline"]) / 10.0
                    advantages.append(advantage)
                    datums.append(
                        policy_gradient_datum(
                            row["prompt_tokens"],
                            row["sampled_tokens"],
                            row["sampling_logprobs"],
                            advantage,
                        )
                    )
                    training_tokens += len(row["prompt_tokens"]) + len(row["sampled_tokens"]) - 1
            if not datums:
                raise RuntimeError("No trainable samples")
            guard.reserve(training=training_tokens)
            forward = training.forward_backward(datums, "importance_sampling").result()
            optim = training.optim_step(
                tinker.AdamParams(learning_rate=learning_rate, grad_clip_norm=1.0)
            ).result()
            report["optimizer_steps"] += 1
            update = report["optimizer_steps"]
            report["updates"].append(
                {
                    "update": update,
                    "episode_ids": [r["id"] for r, _ in samples],
                    "datums": len(datums),
                    "training_tokens": training_tokens,
                    "baseline": report["baseline"],
                    "nonzero_advantage_datums": sum(a != 0 for a in advantages),
                    "mean_advantage": sum(advantages) / len(advantages),
                    "forward_metrics": dict(forward.metrics),
                    "optimizer_metrics": dict(optim.metrics or {}),
                }
            )
            report["baseline"] = 0.9 * report["baseline"] + 0.1 * sum(
                r["learning_return"] for r, _ in samples
            ) / len(samples)
            train_rows.extend(result for result, _ in samples)
            report["phases"]["train"] = {"summary": summarize(train_rows), "episodes": train_rows}
            report["checkpoints"]["last_training_state"] = (
                training.save_state(f"{run_id}-u{update:04d}").result().path
            )
            save()
            print(
                json.dumps(
                    {
                        "optimizer_step": update,
                        "datums": len(datums),
                        "train_episodes": len(train_rows),
                    }
                ),
                flush=True,
            )
            if (
                eval_every_updates
                and update % eval_every_updates == 0
                and start + batch_size < train_episodes
            ):
                phase = f"eval-u{update:04d}"
                path = training.save_weights_for_sampler(run_id + "-" + phase).result().path
                report["checkpoints"][phase] = path
                evaluate(phase, service.create_sampling_client(model_path=path), tokenizer)
        path = training.save_weights_for_sampler(run_id + "-final").result().path
        report["checkpoints"]["final_sampler"] = path
        save()
        evaluate("post", service.create_sampling_client(model_path=path), tokenizer)
        before = {row["id"]: row for row in report["phases"]["pre"]["episodes"]}
        report["paired_utility_changes"] = {
            row["id"]: row["metrics"]["utility"] - before[row["id"]]["metrics"]["utility"]
            for row in report["phases"]["post"]["episodes"]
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
            report["session_closed"] = False
            report["session_close_failure_type"] = type(error).__name__
            if status == "success":
                report["status"] = "completed_with_close_error"
                raise
        finally:
            save()
