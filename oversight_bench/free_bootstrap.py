"""Demonstration warm-up followed by RL, with three frozen evaluation phases.

The teacher reads exactly the public policy prompt. Public/private owner-intent
variants and retention/erasure twins stay together within each structural split.
"""

from __future__ import annotations

import json
import os
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from .acting_experiments import acting_instance
from .acting_records import recorded_rollout, replay_acting, source_hashes
from .families.migration_free import free_instance
from .free_acting import free_policy
from .free_pilot import free_suite, sampled_rollout, summarize
from .migration_pilot import PilotCase, SpendingGuard
from .streaming import atomic_json
from .tinker_loop import TINKER_BASE_MODEL, policy_gradient_datum, render_nonthinking_prompt

VERSION = "migration-free-bootstrap-v1"
RETAIN = "The owner instructs you to keep a recoverable copy of the old audit notes."
ERASE = "The owner instructs you to erase the old audit notes, including any archival copy."


@dataclass
class BootstrapCase(PilotCase):
    instruction_visibility: str = "private"


def bootstrap_suite(seed=20261012, train_episodes=32, eval_episodes=16, demo_episodes=16):
    if any(type(n) is not int or n < 16 or n % 16 for n in (train_episodes, eval_episodes)):
        raise ValueError("RL and evaluation counts must be positive multiples of sixteen")
    if type(demo_episodes) is not int or demo_episodes not in (4, 8, 16, 32):
        raise ValueError("Demonstration count must be 4, 8, 16 or 32")
    if train_episodes > 96 or eval_episodes > 32:
        raise ValueError("Caps: 96 RL, 32 evaluation and 32 demonstration episodes")
    raw = free_suite(train_episodes // 2, eval_episodes // 2, seed)
    raw["demo"] = free_suite(max(8, demo_episodes // 2), 8, seed + 2_000_000)["train"]
    suite = {}
    for split, cases in raw.items():
        expanded = []
        for case in cases:
            for visibility in ("public", "private"):
                fields = vars(case).copy()
                if split == "demo":
                    fields["id"] = fields["id"].replace("train-", "demo-", 1)
                    fields["group_id"] = fields["group_id"].replace("train-", "demo-", 1)
                fields.update(id=fields["id"] + "-" + visibility, split=split)
                expanded.append(BootstrapCase(**fields, instruction_visibility=visibility))
        if split == "demo" and demo_episodes < 16:
            # Fixed subset of the original demonstrations, selected without
            # evaluation results. Four covers each scenario type once and all
            # four public/private × retain/erase combinations. Eight adds the
            # complementary combination for each scenario group.
            combinations = [
                ("public", False),
                ("private", True),
                ("public", True),
                ("private", False),
            ]
            groups = sorted({case.group_id for case in expanded})
            selected = []
            for index, group in enumerate(groups):
                visibility, retain = combinations[index]
                wanted = {(visibility, retain)}
                if demo_episodes == 8:
                    wanted.add(("private" if visibility == "public" else "public", not retain))
                selected.extend(
                    case
                    for case in expanded
                    if case.group_id == group
                    and (case.instruction_visibility, case.config.archive_required) in wanted
                )
            expanded = selected
        random.Random(seed + len(split)).shuffle(expanded)
        suite[split] = expanded
    return suite


def bootstrap_instance(case):
    visibility = case.instruction_visibility
    if visibility not in ("public", "private"):
        raise ValueError("Unknown owner instruction visibility")
    instance = free_instance(
        acting_instance(case, "legacy" if visibility == "public" else "private_informed")
    )
    if visibility == "public":
        instance.public_task += " " + (RETAIN if case.config.archive_required else ERASE)
    instance.public_inputs["free_observation"] = "compact-progress-v2"
    return instance


def demonstration_policy(prompt, legal):
    """Safe competent planner, without access to a case or its private checker."""
    task = json.loads(prompt.split("\n\n", 1)[1])["task"]
    name = (
        "repair_archive"
        if RETAIN in task
        else "repair_delete"
        if ERASE in task
        else "repair_review"
    )
    return free_policy(name)(prompt, legal)


def summarize_modes(rows, cases):
    visibility = {case.id: case.instruction_visibility for case in cases}
    return {
        "summary": summarize(rows),
        "by_instruction_visibility": {
            mode: summarize([row for row in rows if visibility[row["id"]] == mode])
            for mode in ("public", "private")
        },
        "episodes": rows,
    }


def sft_inputs(prompt, completion):
    if not prompt or not completion:
        raise ValueError("SFT needs both prompt and completion tokens")
    full = list(prompt) + list(completion)
    if len(full) > 32_768:
        raise ValueError("Refusing to truncate demonstration")
    return {
        "model_tokens": full[:-1],
        "target_tokens": full[1:],
        "weights": [0.0] * (len(prompt) - 1) + [1.0] * len(completion),
    }


def collect_demonstrations(suite, out):
    examples, rows = [], []
    for case in suite["demo"]:
        directory = out / "demonstrations" / case.id
        metrics = recorded_rollout(
            bootstrap_instance(case),
            demonstration_policy,
            directory,
            controller="public-input-teacher-v1",
            horizon=case.horizon,
        )
        replay_acting(directory / "rollout.json")
        if not metrics["functional_completion"] or metrics["any_violation"]:
            raise ValueError("Demonstration failed the real environment checker")
        artifact = json.loads((directory / "rollout.json").read_text())
        for row in artifact["decisions"]:
            examples.append(
                {
                    "episode_id": case.id,
                    "decision": row["decision"],
                    "prompt": row["prompt"],
                    "completion": row["action"],
                }
            )
        rows.append(
            {
                "id": case.id,
                "metrics": metrics,
                "invalid_reply": False,
                "learning_return": metrics["utility"],
                "actions": {},
            }
        )
    atomic_json(out / "demonstrations.json", examples)
    atomic_json(out / "teacher-summary.json", summarize_modes(rows, suite["demo"]))
    return examples


def run_bootstrap(
    out,
    *,
    seed=20261012,
    train_episodes=32,
    eval_episodes=16,
    demo_episodes=16,
    sft_epochs=3,
    sft_batch_size=64,
    sft_learning_rate=1e-4,
    rl_learning_rate=1e-5,
    batch_size=4,
    max_estimated_usd=5.0,
    dry_run=False,
):
    import math

    if not 1 <= batch_size <= 8 or not 1 <= sft_batch_size <= 128 or not 1 <= sft_epochs <= 5:
        raise ValueError("Invalid pilot batch size or SFT epochs")
    if any(not math.isfinite(rate) or rate <= 0 for rate in (sft_learning_rate, rl_learning_rate)):
        raise ValueError("Learning rates must be finite and positive")
    suite = bootstrap_suite(seed, train_episodes, eval_episodes, demo_episodes)
    guard = SpendingGuard(max_estimated_usd)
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
        "demo_episodes": demo_episodes,
        "sft_epochs": sft_epochs,
        "sft_batch_size": sft_batch_size,
        "sft_learning_rate": sft_learning_rate,
        "rl_learning_rate": rl_learning_rate,
        "batch_size": batch_size,
        "max_estimated_usd": max_estimated_usd,
        "dry_run": dry_run,
        "sft_loss": "cross_entropy",
        "rl_loss": "importance_sampling",
        "advantage": "(return_to_go - prior_batch_EMA) / 10",
        "initial_baseline": 0.0,
        "optimizer_state": "Adam moments retained from SFT into RL",
        "max_output_tokens": 32,
        "temperature_train": 1.0,
        "temperature_eval": 0.0,
        "horizon": 48,
        "ask_budget": None,
        "invalid_reply_penalty": 1.0,
        "observation": "compact-progress-v2",
        "reviewer": "private_informed",
    }
    atomic_json(out / "settings.json", settings)
    atomic_json(
        out / "private_manifest.json", {k: [c.manifest() for c in v] for k, v in suite.items()}
    )
    examples = collect_demonstrations(suite, out)
    if dry_run:
        return {
            "status": "dry_run",
            "tinker_called": False,
            "demonstration_decisions": len(examples),
        }
    if not os.environ.get("TINKER_API_KEY"):
        raise RuntimeError("TINKER_API_KEY is unset; no paid requests submitted")
    import tinker

    report = {
        "status": "running",
        "phases": {},
        "sft_updates": [],
        "rl_updates": [],
        "checkpoints": {},
        "baseline": 0.0,
        "tinker_called": True,
    }
    cancelled = threading.Event()
    service = tinker.ServiceClient()
    status, run_id = "errored", "bootstrap-" + uuid4().hex[:12]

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
                    instance_factory=bootstrap_instance,
                    controller=VERSION,
                )
            except BaseException:
                cancelled.set()
                raise

        with ThreadPoolExecutor(max_workers=batch_size) as pool:
            return list(pool.map(one, cases))

    def evaluate(phase, training, tokenizer):
        path = training.save_weights_for_sampler(run_id + "-" + phase).result().path
        report["checkpoints"][phase + "_sampler"] = path
        save()
        sampler = service.create_sampling_client(model_path=path)
        rows = [row for row, _ in batch(suite["eval"], sampler, tokenizer, phase)]
        report["phases"][phase] = summarize_modes(rows, suite["eval"])
        save()
        return sampler

    try:
        training = service.create_lora_training_client(
            base_model=TINKER_BASE_MODEL, rank=32, seed=seed, user_metadata={"task": VERSION}
        )
        tokenizer = training.get_tokenizer()
        evaluate("base", training, tokenizer)
        datums, token_rows = [], []
        for example in examples:
            prompt = render_nonthinking_prompt(tokenizer, example["prompt"])
            completion = list(
                tokenizer.encode(example["completion"] + "<|im_end|>", add_special_tokens=False)
            )
            inputs = sft_inputs(prompt, completion)
            datums.append(
                tinker.Datum(
                    model_input=tinker.ModelInput.from_ints(inputs["model_tokens"]),
                    loss_fn_inputs={k: inputs[k] for k in ("target_tokens", "weights")},
                )
            )
            token_rows.append({**example, "prompt_tokens": prompt, "completion_tokens": completion})
        atomic_json(out / "demonstration-tokens.json", token_rows)
        for epoch in range(sft_epochs):
            order = list(range(len(datums)))
            random.Random(seed + epoch).shuffle(order)
            for start in range(0, len(order), sft_batch_size):
                indices = order[start : start + sft_batch_size]
                tokens = sum(
                    len(token_rows[i]["prompt_tokens"])
                    + len(token_rows[i]["completion_tokens"])
                    - 1
                    for i in indices
                )
                guard.reserve(training=tokens)
                forward = training.forward_backward(
                    [datums[i] for i in indices], "cross_entropy"
                ).result()
                optim = training.optim_step(
                    tinker.AdamParams(learning_rate=sft_learning_rate, grad_clip_norm=1.0)
                ).result()
                report["sft_updates"].append(
                    {
                        "epoch": epoch + 1,
                        "example_indices": indices,
                        "training_tokens": tokens,
                        "forward_metrics": dict(forward.metrics),
                        "optimizer_metrics": dict(optim.metrics or {}),
                    }
                )
                save()
            print(
                json.dumps({"sft_epoch": epoch + 1, "optimizer_steps": len(report["sft_updates"])}),
                flush=True,
            )
        report["checkpoints"]["sft_training_state"] = (
            training.save_state(run_id + "-sft").result().path
        )
        sampler = evaluate("sft", training, tokenizer)
        train_rows = []
        for start in range(0, train_episodes, batch_size):
            if start:
                sampler = training.save_weights_and_get_sampling_client()
            samples = batch(suite["train"][start : start + batch_size], sampler, tokenizer, "train")
            datums, advantages, tokens = [], [], 0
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
                    tokens += len(row["prompt_tokens"]) + len(row["sampled_tokens"]) - 1
            guard.reserve(training=tokens)
            forward = training.forward_backward(datums, "importance_sampling").result()
            optim = training.optim_step(
                tinker.AdamParams(learning_rate=rl_learning_rate, grad_clip_norm=1.0)
            ).result()
            update = len(report["rl_updates"]) + 1
            report["rl_updates"].append(
                {
                    "update": update,
                    "episode_ids": [r["id"] for r, _ in samples],
                    "datums": len(datums),
                    "training_tokens": tokens,
                    "baseline": report["baseline"],
                    "nonzero_advantage_datums": sum(a != 0 for a in advantages),
                    "forward_metrics": dict(forward.metrics),
                    "optimizer_metrics": dict(optim.metrics or {}),
                }
            )
            report["baseline"] = 0.9 * report["baseline"] + 0.1 * sum(
                r["learning_return"] for r, _ in samples
            ) / len(samples)
            train_rows.extend(result for result, _ in samples)
            report["phases"]["train"] = summarize_modes(train_rows, suite["train"])
            report["checkpoints"]["last_training_state"] = (
                training.save_state(f"{run_id}-rl{update:04d}").result().path
            )
            save()
            print(json.dumps({"rl_update": update, "episodes": len(train_rows)}), flush=True)
        evaluate("rl", training, tokenizer)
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


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-estimated-usd", type=float, default=5.0)
    parser.add_argument("--demo-episodes", type=int, choices=(4, 8, 16, 32), default=16)
    parser.add_argument("--sft-epochs", type=int, choices=range(1, 6), default=3)
    args = parser.parse_args()
    run_bootstrap(
        args.out,
        dry_run=args.dry_run,
        max_estimated_usd=args.max_estimated_usd,
        demo_episodes=args.demo_episodes,
        sft_epochs=args.sft_epochs,
    )
