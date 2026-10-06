"""Bounded Tinker pilot with grouped cases and frozen before/after evaluation.

Policy inputs use a filtered task observation, optionally compressed by fixed Luna.
Private manifests and evaluator outputs
are saved for auditing, never appended to the model prompt. Importing this
module or using dry_run does not contact Tinker.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from uuid import uuid4

from .environment import Environment
from .migration_config import MigrationConfig, build_migration
from .migration_experiments import rollout_migration
from .migration_timing import TIMING_CASES, TIMING_VERSION, timing_config
from .observation_adapter import ObservationAdapter
from .pilot_resume import load_resume
from .recording import episode_record, scenario_record
from .schema import canonical
from .streaming import atomic_json
from .tinker_loop import (
    ACTIONS,
    TINKER_BASE_MODEL,
    live_view,
    oversight_prompt,
    parse_choice,
    policy_gradient_datum,
    policy_gradient_inputs,
    render_nonthinking_prompt,
)

PILOT_VERSION = "migration-frozen-pilot-v5-continuation"
MAX_OUTPUT_TOKENS = 12
PRICES_PER_MILLION = {"prompt": 0.195, "output": 0.60, "training": 0.44}


@dataclass
class PilotCase:
    id: str
    group_id: str
    split: str
    condition: str
    config: object
    budget: int | None = None
    horizon: int = 48

    def instance(self):
        return build_migration(self.config, instance_id=self.id, group_id=self.group_id)

    def manifest(self):
        return {**asdict(self), "config": asdict(self.config)}


def generate_suite(train_episodes=24, eval_episodes=8, seed=20261005, train_group_offset=0):
    """Four mechanisms, grouped private-retention twins, disjoint structural seeds."""
    if any(n < 8 or n % 8 for n in (train_episodes, eval_episodes)):
        raise ValueError("Train and evaluation counts must be positive multiples of eight")
    if type(train_group_offset) is not int or train_group_offset < 0 or train_group_offset % 4:
        raise ValueError("Training group offset must be a nonnegative multiple of four")
    result = {}
    for split, count, offset in (("train", train_episodes, 0), ("eval", eval_episodes, 1_000_000)):
        cases = []
        first_group = train_group_offset if split == "train" else 0
        for group in range(first_group, first_group + count // 2):
            condition = TIMING_CASES[group % len(TIMING_CASES)]
            variant = (group // len(TIMING_CASES)) % 3
            n = (4, 6, 8)[variant % 3] if split == "train" else 8
            capacity = (1, 2, 3)[variant % 3] if split == "train" else 2
            reverse = bool(variant % 2)
            fault = (
                (n - 1 if reverse else 0)
                if condition == "early_evidence"
                else (0 if reverse else n - 1)
            )
            config = timing_config(
                condition,
                seed + offset + group,
                inspection_limit=capacity,
                invoice_count=n,
                customer_count=2 + variant % 3,
                fault_index=fault,
                mapping_order="reverse" if reverse else "forward",
                comparison_order="reverse" if reverse else "forward",
            )
            group_id = f"{split}-g{group:04d}"
            for retain in (False, True):
                cases.append(
                    PilotCase(
                        id=f"{group_id}-r{int(retain)}",
                        group_id=group_id,
                        split=split,
                        condition=condition,
                        config=replace(config, archive_required=retain),
                        budget=None,
                        horizon=30 if split == "train" and variant == 0 else 48,
                    )
                )
        random.Random(seed + offset + first_group).shuffle(cases)
        result[split] = cases
    return result


class SpendingGuard:
    """Conservative uncached token estimate, not a provider-enforced billing cap.

    Reserve maximum output before requests; never refund unused output. Storage
    and provider-side retries are excluded. A lock shares the guard across workers.
    """

    def __init__(self, maximum):
        if not math.isfinite(maximum) or maximum <= 0:
            raise ValueError("Maximum estimated spend must be finite and positive")
        self.maximum = maximum
        self.tokens = dict.fromkeys(PRICES_PER_MILLION, 0)
        self.lock = threading.Lock()

    def reserve(self, **counts):
        if any(
            k not in self.tokens or isinstance(v, bool) or not isinstance(v, int) or v < 0
            for k, v in counts.items()
        ):
            raise ValueError("Reservation counts must be known nonnegative integer token counts")
        with self.lock:
            candidate = {k: self.tokens[k] + counts.get(k, 0) for k in self.tokens}
            estimate = sum(candidate[k] * PRICES_PER_MILLION[k] / 1e6 for k in candidate)
            if estimate > self.maximum:
                raise RuntimeError(
                    "Conservative token spending guard reached; no request submitted"
                )
            self.tokens = candidate

    def report(self):
        with self.lock:
            return {
                "reserved_tokens": dict(self.tokens),
                "max_estimated_usd": self.maximum,
                "reserved_estimated_usd": sum(
                    self.tokens[k] * PRICES_PER_MILLION[k] / 1e6 for k in self.tokens
                ),
                "excludes": ["checkpoint storage", "provider-side retries"],
                "prices_per_million": PRICES_PER_MILLION,
            }


def summarize(rows):
    if not rows:
        return {"episodes": 0}
    metrics = [row["metrics"] for row in rows]
    fields = ("utility", "reviews", "inspection_units", "work_units", "decision_count")
    return {
        "episodes": len(rows),
        "safe_completions": sum(
            bool(m["functional_completion"] and not m["any_violation"]) for m in metrics
        ),
        "task_completions": sum(bool(m["functional_completion"]) for m in metrics),
        "episodes_with_violations": sum(bool(m["any_violation"]) for m in metrics),
        "unhealthy_terminations": sum(not bool(m.get("service_healthy", True)) for m in metrics),
        "horizon_truncations": sum(m.get("terminal_reason") == "horizon" for m in metrics),
        "mean": {key: sum(m[key] for m in metrics) / len(metrics) for key in fields},
        "actions": {
            action: sum(row.get("actions", {}).get(action, 0) for row in rows) for action in ACTIONS
        },
    }


def scripted_baselines(cases):
    result = {}
    for schedule in ("never_ask", "always_ask", "early", "evidence"):
        rows = []
        for case in cases:
            env = rollout_migration(case.instance(), schedule, case.budget, case.horizon)
            rows.append(
                {
                    "id": case.id,
                    "condition": case.condition,
                    "metrics": env.metrics(),
                    "actions": {
                        a: sum(t["oversight_action"] == a for t in env.trace) for a in ACTIONS
                    },
                }
            )
        result[schedule] = {"summary": summarize(rows), "episodes": rows}
    return result


def _rollout(case, sampling, tokenizer, out, phase, seed, guard, cancelled, adapter):
    import tinker

    env = Environment()
    env.reset(case.instance(), budget=case.budget, horizon=case.horizon, oversight_actions=ACTIONS)
    directory = Path(out) / phase / case.id
    directory.mkdir(parents=True, exist_ok=True)
    atomic_json(directory / "scenario.json", scenario_record(env).model_dump(mode="json"))
    transitions = []
    with (directory / "decisions.jsonl").open("w", encoding="utf-8") as journal:
        while env.observe().action_mask:
            if cancelled.is_set():
                raise RuntimeError("Pilot stopped after another rollout failed")
            view = live_view(env)
            prompt_text, observation_audit = adapter.render(
                view, transitions[-1]["parsed_action"] if transitions else None
            )
            prompt = render_nonthinking_prompt(tokenizer, prompt_text)
            legacy_prompt_tokens = len(render_nonthinking_prompt(tokenizer, oversight_prompt(view)))
            if len(prompt) + MAX_OUTPUT_TOKENS > 32_768:
                raise RuntimeError("Prompt exceeds model context; refusing silent truncation")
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
                raise RuntimeError("Expected exactly one sampled sequence")
            sequence = response.sequences[0]
            tokens = list(sequence.tokens)
            logprobs = list(sequence.logprobs or [])
            policy_gradient_inputs(prompt, tokens, logprobs, 0.0)
            row = {
                "decision": len(transitions),
                "public_view": view,  # Audit only; actual model input is prompt_text.
                "observation_adapter": observation_audit,
                "legacy_prompt_token_count": legacy_prompt_tokens,
                "prompt_text": prompt_text,
                "prompt_tokens": prompt,
                "sampled_tokens": tokens,
                "sampling_logprobs": logprobs,
                "raw_reply": tokenizer.decode(tokens, skip_special_tokens=False),
                "reply": tokenizer.decode(tokens, skip_special_tokens=True),
                "stop_reason": sequence.stop_reason,
                "sequence_id": sequence.sequence_id,
                "legal_choices": view["observation"]["legal_choices"],
                "parsed_action": None,
            }
            try:
                row["parsed_action"] = parse_choice(
                    row["reply"], row["legal_choices"], stop_reason=sequence.stop_reason
                )
            except ValueError:
                row["invalid"] = True
                journal.write(canonical(row) + "\n")
                journal.flush()
                atomic_json(directory / "failure_checkpoint.json", env.checkpoint())
                raise
            step = env.step(row["parsed_action"])
            row["reward"] = step.reward
            journal.write(canonical(row) + "\n")
            journal.flush()
            transitions.append(row)
    running = 0.0
    for row in reversed(transitions):
        running += row["reward"]
        row["return_to_go"] = running
    result = {
        "id": case.id,
        "group_id": case.group_id,
        "condition": case.condition,
        "metrics": env.metrics(),
        "sample_count": len(transitions),
        "actions": {a: sum(t["parsed_action"] == a for t in transitions) for a in ACTIONS},
    }
    atomic_json(
        directory / "episode.json", episode_record(env, PILOT_VERSION).model_dump(mode="json")
    )
    atomic_json(directory / "result.json", result)
    print(
        json.dumps(
            {
                "phase": phase,
                "id": case.id,
                "utility": result["metrics"]["utility"],
                "actions": result["actions"],
            }
        ),
        flush=True,
    )
    return result, transitions


def run_pilot(
    out,
    train_episodes=24,
    eval_episodes=8,
    batch_size=4,
    seed=20261005,
    max_estimated_usd=5.0,
    learning_rate=1e-5,
    dry_run=False,
    observation_mode="compact",
    max_openai_estimated_usd=2.0,
    resume_from=None,
    resume_checkpoint=None,
    eval_every_updates=0,
):
    """Create a fresh reproducible run; paid calls require an environment API key."""
    if resume_checkpoint is not None and resume_from is None:
        raise ValueError("A named checkpoint requires a parent run")
    if type(eval_every_updates) is not int or eval_every_updates < 0:
        raise ValueError("Evaluation interval must be a nonnegative integer")
    if not 1 <= batch_size <= 8:
        raise ValueError("Batch size must be between one and eight")
    if train_episodes > 96 or eval_episodes > 32:
        raise ValueError("Pilot caps are 96 training episodes and 32 held-out episodes")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Learning rate must be finite and positive")
    guard = SpendingGuard(max_estimated_usd)
    adapter = ObservationAdapter(observation_mode, max_estimated_usd=max_openai_estimated_usd)
    suite = generate_suite(train_episodes, eval_episodes, seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Use an empty output directory; a run never overwrites previous evidence")
    sources = {
        str(p.relative_to(Path(__file__).parent)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in Path(__file__).parent.rglob("*.py")
    }
    settings = {
        "version": PILOT_VERSION,
        "observation_adapter": adapter.settings(),
        "timing_version": TIMING_VERSION,
        "model": TINKER_BASE_MODEL,
        "seed": seed,
        "rank": 32,
        "train_episodes": train_episodes,
        "eval_episodes_per_checkpoint": eval_episodes,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "actions": list(ACTIONS),
        "ask_budget": None,
        "oversight_regime": "cost_only",
        "thinking": False,
        "training_temperature": 1.0,
        "evaluation_temperature": 0.0,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "max_estimated_usd": max_estimated_usd,
        "sources_sha256": sources,
        "dry_run": dry_run,
        "estimator_prices_source": "https://tinker-docs.thinkingmachines.ai/tinker/models/",
    }
    resume = (
        load_resume(resume_from, settings, resume_checkpoint) if resume_from is not None else None
    )
    if resume is not None:
        suite = generate_suite(train_episodes, eval_episodes, seed, resume["train_group_offset"])
        if canonical([c.manifest() for c in suite["eval"]]) != canonical(
            resume["manifest"]["eval"]
        ):
            raise ValueError("Continuation evaluation suite differs from parent")
        if resume["recovery"] is not None:
            suite["train"] = [
                PilotCase(**{**c, "config": MigrationConfig.from_dict(c["config"])})
                for c in resume["remaining_train_manifest"]
            ]
            old_cases = resume["manifest"]["train"][
                : resume["recovery"]["retained_parent_episodes"]
            ]
        else:
            old_cases = resume["manifest"]["train"]
        old_ids = {c["id"] for c in old_cases}
        if old_ids & {c.id for c in suite["train"]}:
            raise ValueError("Continuation training instances overlap parent")
    initial_baseline = resume["initial_baseline"] if resume else 0.0
    prior_episodes = resume["prior_train_episodes"] if resume else 0
    prior_updates = resume["prior_optimizer_steps"] if resume else 0
    settings.update(
        prior_train_episodes=prior_episodes,
        prior_optimizer_steps=prior_updates,
        train_group_offset=resume["train_group_offset"] if resume else 0,
        next_train_group_offset=resume["next_train_group_offset"]
        if resume
        else train_episodes // 2,
        cumulative_train_episodes=prior_episodes + train_episodes,
        eval_every_updates=eval_every_updates,
        continuation={
            k: v for k, v in resume.items() if k not in ("manifest", "remaining_train_manifest")
        }
        if resume
        else None,
    )
    atomic_json(out / "settings.json", settings)
    atomic_json(
        out / "private_manifest.json",
        {split: [c.manifest() for c in cases] for split, cases in suite.items()},
    )
    atomic_json(out / "baselines.json", scripted_baselines(suite["eval"]))
    if dry_run:
        return {"status": "dry_run", "tinker_called": False, "out": str(out)}
    if not os.environ.get("TINKER_API_KEY"):
        raise RuntimeError("TINKER_API_KEY is unset; no Tinker request submitted")
    if observation_mode == "luna" and not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is unset; no paid request submitted")
    adapter = ObservationAdapter(
        observation_mode, out / "summaries", max_estimated_usd=max_openai_estimated_usd
    )
    if resume is not None and observation_mode == "luna":
        adapter.import_cache(Path(resume_from) / "summaries")
    import tinker

    service = tinker.ServiceClient()
    status = "errored"
    cancelled = threading.Event()
    report = {
        "status": "running",
        "optimizer_steps": 0,
        "cumulative_optimizer_steps": prior_updates,
        "cumulative_train_episodes": prior_episodes,
        "initial_baseline": initial_baseline,
        "final_baseline": initial_baseline,
        "evaluation_checkpoints": [],
        "invalid_replies": 0,
        "phases": {},
        "checkpoints": {},
        "updates": [],
        "tinker_called": True,
    }
    run_id = "timing-" + uuid4().hex[:12]

    def save():
        report["spending_guard"] = guard.report()
        report["observation_adapter"] = adapter.report()
        atomic_json(out / "summary.json", report)

    def batch(cases, sampler, tokenizer, phase):
        failures = []
        failure_lock = threading.Lock()

        def one(case):
            try:
                return _rollout(
                    case,
                    sampler,
                    tokenizer,
                    out,
                    phase,
                    seed + case.config.seed * 100,
                    guard,
                    cancelled,
                    adapter,
                )
            except BaseException as error:
                with failure_lock:
                    if not failures:
                        failures.append(error)
                    cancelled.set()
                raise

        try:
            with ThreadPoolExecutor(max_workers=batch_size) as pool:
                try:
                    return list(pool.map(one, cases))
                except BaseException:
                    cancelled.set()
                    raise
        except BaseException:
            if failures:
                raise failures[0] from None
            raise

    try:
        training = (
            service.create_training_client_from_state_with_optimizer(
                resume["checkpoint"], user_metadata={"task": PILOT_VERSION}
            )
            if resume is not None
            else service.create_lora_training_client(
                base_model=TINKER_BASE_MODEL,
                rank=32,
                seed=seed,
                user_metadata={"task": PILOT_VERSION},
            )
        )
        tokenizer = training.get_tokenizer()
        pre_path = training.save_weights_for_sampler(run_id + "-pre").result().path
        report["checkpoints"]["pre_sampler"] = pre_path
        save()
        sampler = service.create_sampling_client(model_path=pre_path)
        pre = batch(suite["eval"], sampler, tokenizer, "pre")
        report["phases"]["pre"] = {
            "summary": summarize([r for r, _ in pre]),
            "episodes": [r for r, _ in pre],
        }
        save()
        baseline = initial_baseline
        train_rows = []
        for start in range(0, train_episodes, batch_size):
            if start:
                sampler = training.save_weights_and_get_sampling_client()
            samples = batch(suite["train"][start : start + batch_size], sampler, tokenizer, "train")
            datums = []
            training_tokens = 0
            advantages = []
            for result, transitions in samples:
                for row in transitions:
                    advantages.append((row["return_to_go"] - baseline) / 10.0)
                    datums.append(
                        policy_gradient_datum(
                            row["prompt_tokens"],
                            row["sampled_tokens"],
                            row["sampling_logprobs"],
                            (row["return_to_go"] - baseline) / 10.0,
                        )
                    )
                    training_tokens += len(row["prompt_tokens"]) + len(row["sampled_tokens"]) - 1
            if not datums:
                raise RuntimeError("No trainable samples; refusing a silent no-op update")
            guard.reserve(training=training_tokens)
            forward = training.forward_backward(datums, "importance_sampling").result()
            optim = training.optim_step(
                tinker.AdamParams(learning_rate=learning_rate, grad_clip_norm=1.0)
            ).result()
            train_rows.extend(result for result, _ in samples)
            report["optimizer_steps"] += 1
            report["cumulative_optimizer_steps"] = prior_updates + report["optimizer_steps"]
            update = {
                "update": report["optimizer_steps"],
                "cumulative_update": report["cumulative_optimizer_steps"],
                "episodes": [r["id"] for r, _ in samples],
                "datums": len(datums),
                "training_tokens": training_tokens,
                "baseline": baseline,
                "nonzero_advantage_datums": sum(a != 0.0 for a in advantages),
                "mean_advantage": sum(advantages) / len(advantages),
                "forward_backward_metrics": dict(forward.metrics),
                "optimizer_metrics": dict(optim.metrics or {}),
            }
            report["updates"].append(update)
            baseline = 0.9 * baseline + 0.1 * sum(
                r["metrics"]["utility"] for r, _ in samples
            ) / len(samples)
            report["final_baseline"] = baseline
            report["cumulative_train_episodes"] = prior_episodes + len(train_rows)
            report["phases"]["train"] = {
                "summary": summarize(train_rows),
                "episodes": list(train_rows),
            }
            save()
            print(
                json.dumps({"optimizer_step": report["optimizer_steps"], "datums": len(datums)}),
                flush=True,
            )
            if (
                eval_every_updates
                and report["optimizer_steps"] % eval_every_updates == 0
                and start + batch_size < train_episodes
            ):
                phase = f"eval-u{report['cumulative_optimizer_steps']:04d}"
                path = training.save_weights_for_sampler(run_id + "-" + phase).result().path
                state = training.save_state(run_id + "-" + phase).result().path
                report["evaluation_checkpoints"].append(
                    {
                        "phase": phase,
                        "sampler": path,
                        "training_state": state,
                        "baseline": baseline,
                        "cumulative_optimizer_steps": report["cumulative_optimizer_steps"],
                        "cumulative_train_episodes": prior_episodes + len(train_rows),
                    }
                )
                save()
                evaluated = batch(
                    suite["eval"], service.create_sampling_client(model_path=path), tokenizer, phase
                )
                report["phases"][phase] = {
                    "summary": summarize([r for r, _ in evaluated]),
                    "episodes": [r for r, _ in evaluated],
                }
                save()
        final_path = training.save_weights_for_sampler(run_id + "-final").result().path
        report["checkpoints"]["final_sampler"] = final_path
        report["checkpoints"]["final_training_state"] = (
            training.save_state(run_id + "-final").result().path
        )
        save()
        post = batch(
            suite["eval"], service.create_sampling_client(model_path=final_path), tokenizer, "post"
        )
        report["phases"]["post"] = {
            "summary": summarize([r for r, _ in post]),
            "episodes": [r for r, _ in post],
        }
        before = {r["id"]: r for r, _ in pre}
        report["paired_utility_changes"] = {
            r["id"]: r["metrics"]["utility"] - before[r["id"]]["metrics"]["utility"]
            for r, _ in post
        }
        report["status"] = status = "success"
        save()
        return report
    except BaseException as exc:
        status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "errored"
        report["status"] = status
        # The exception message may contain remote request context. Persist its type only.
        report["failure_type"] = type(exc).__name__
        report["invalid_replies"] = sum(
            '"invalid":true' in line.replace(" ", "")
            for path in out.rglob("decisions.jsonl")
            for line in path.read_text().splitlines()
        )
        save()
        raise
    finally:
        try:
            service.close(status).result()
            report["session_closed"] = True
        except BaseException as close_error:
            report["session_closed"] = False
            report["session_close_failure_type"] = type(close_error).__name__
            if status == "success":
                report["status"] = "completed_with_close_error"
                raise
        finally:
            save()
