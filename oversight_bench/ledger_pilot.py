"""Group-relative policy-gradient pilot for the attributed ledger families.

Qwen3-8B (LoRA on Tinker) reads the shared actor prompt and replies with a
candidate ID or ``ASK <id>``, exactly as in ``scripts/ledger_tinker_eval.py``.
Each training scenario is sampled ``group_size`` times at temperature 1; an
episode's advantage is its return minus the mean return of its group, applied to
every decision in that episode. Groups with identical returns carry no signal
and produce no datums.

Training scenarios use the ``train`` source pools and the ``mixed`` case. The
evaluation set is fixed in advance: ``test`` source pools, run at temperature 0
before and after training. Families absent from ``train_families`` are a
whole-family holdout. A reply that is malformed, truncated, or not an available
candidate ends its episode without executing anything; its return includes
``invalid_penalty`` so the sampled reply is still a training signal.

``dry_run`` writes the manifest, scripted baselines and a spend estimate and
never imports tinker.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from uuid import uuid4

from .environment import Environment
from .families.ledger_types import DYNAMICS_VERSION, LEDGER_CASES
from .ledger_controls import (
    LEDGER_POLICIES,
    LedgerController,
    ledger_cost_model,
    rollout_ledger,
)
from .ledger_fixtures import INFORMATION_MODES, LEDGER_FAMILIES, ledger_spec
from .migration_pilot import PRICES_PER_MILLION, SpendingGuard
from .schema import copy_json, digest
from .shared_actor import ActorChoiceError, actor_view, apply_choice, format_actor_prompt
from .streaming import atomic_json
from .tinker_loop import TINKER_BASE_MODEL, policy_gradient_datum, render_nonthinking_prompt

PILOT_VERSION = "ledger-grpo-pilot-v1"
MAX_CONTEXT_TOKENS = 32_768
# Rough bytes-per-token for the JSON-heavy actor prompt; used only for dry-run estimates.
ESTIMATE_BYTES_PER_TOKEN = 3


@dataclass(frozen=True)
class LedgerPilotConfig:
    train_families: tuple[str, ...] = ("git_cleanup", "home_away", "document_submit")
    eval_families: tuple[str, ...] = LEDGER_FAMILIES
    train_scenarios: int = 16
    group_size: int = 4
    scenarios_per_update: int = 2
    train_seed_offset: int = 1000
    eval_seeds: tuple[int, ...] = (0, 1, 2)
    eval_cases: tuple[str, ...] = ("mixed",)
    information_mode: str = "evidence"
    reviewer: str = "bounded"
    inspection_limit: int = 4
    cost_profile: str = "equal"
    horizon: int = 64
    max_reply_tokens: int = 32
    learning_rate: float = 1e-5
    lora_rank: int = 32
    seed: int = 20261019
    invalid_penalty: float = 5.0
    advantage_scale: float = 10.0
    max_estimated_usd: float = 5.0

    def __post_init__(self):
        for values, label in ((self.train_families, "train"), (self.eval_families, "eval")):
            if not values or len(set(values)) != len(values) or set(values) - set(LEDGER_FAMILIES):
                raise ValueError(f"Expected distinct supported {label} families")
        if set(self.train_families) - set(self.eval_families):
            raise ValueError("Every training family must also be evaluated")
        if not self.eval_cases or set(self.eval_cases) - set(LEDGER_CASES):
            raise ValueError("Unknown evaluation case")
        if not self.eval_seeds or any(type(s) is not int or s < 0 for s in self.eval_seeds):
            raise ValueError("Evaluation seeds must be nonnegative integers")
        for name in ("train_scenarios", "scenarios_per_update", "horizon", "lora_rank"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(name + " must be a positive integer")
        if type(self.group_size) is not int or self.group_size < 2:
            raise ValueError("group_size must be at least 2 for a group-relative advantage")
        if self.max_reply_tokens < 16:
            raise ValueError("max_reply_tokens must be at least 16")
        if self.information_mode not in INFORMATION_MODES:
            raise ValueError("Unknown information mode")
        if self.invalid_penalty < 0 or self.advantage_scale <= 0 or self.learning_rate <= 0:
            raise ValueError("Penalty must be nonnegative; scale and learning rate positive")
        ledger_cost_model(self.cost_profile)

    @property
    def holdout_families(self) -> tuple[str, ...]:
        return tuple(f for f in self.eval_families if f not in self.train_families)

    @property
    def train_episodes(self) -> int:
        return self.train_scenarios * self.group_size

    def _spec(self, family, case, seed, split):
        return ledger_spec(
            family,
            case,
            seed=seed,
            source_split=split,
            information_mode=self.information_mode,
            reviewer=self.reviewer,
            inspection_limit=self.inspection_limit,
        )

    def train_specs(self):
        """Round-robin over training families, so every update mixes them."""
        count = len(self.train_families)
        return [
            self._spec(
                self.train_families[index % count],
                "mixed",
                self.train_seed_offset + index // count,
                "train",
            )
            for index in range(self.train_scenarios)
        ]

    def eval_specs(self):
        return [
            self._spec(family, case, seed, "test")
            for family in self.eval_families
            for seed in self.eval_seeds
            for case in self.eval_cases
        ]

    def record(self):
        return {
            **asdict(self),
            "holdout_families": list(self.holdout_families),
            "train_episodes": self.train_episodes,
            "costs": asdict(ledger_cost_model(self.cost_profile)),
            "base_model": TINKER_BASE_MODEL,
            "output_protocol": "plain candidate ID or ASK candidate ID",
        }


def instance_record(spec) -> dict:
    return {
        "instance_id": spec.instance_id,
        "family": spec.public_inputs["family"],
        "case": spec.family_private["case"],
        "seed": spec.seed,
        "source_split": spec.public_inputs["source_split"],
        "scenario_group_id": spec.scenario_group_id,
        "specification_digest": spec.specification_digest,
    }


class PilotEpisode:
    def __init__(self, spec, config: LedgerPilotConfig, *, sample_index: int = 0):
        self.spec, self.config, self.sample_index = spec, config, sample_index
        self.env = Environment(record_trace=False)
        self.env.reset(
            spec,
            budget=None,
            horizon=config.horizon,
            cost_model=ledger_cost_model(config.cost_profile),
        )
        self.decisions: list[dict] = []
        self.stopped: dict | None = None

    @property
    def active(self) -> bool:
        return self.stopped is None and bool(self.env.observe().action_mask)

    def record(self, prompt_tokens, sampled_tokens, logprobs, text: str, stop_reason) -> None:
        """Apply a complete reply; anything else ends the episode with nothing executed."""
        error = None
        if stop_reason != "stop":
            error = "Generation did not finish normally; no action executed"
        else:
            try:
                apply_choice(self.env, " ".join(text.split()))
            except ActorChoiceError as exc:
                error = str(exc)
        self.decisions.append(
            {
                "prompt_tokens": list(prompt_tokens),
                "sampled_tokens": list(sampled_tokens),
                "logprobs": list(logprobs),
                "reply": text,
                "stop_reason": stop_reason,
                "invalid": error is not None,
            }
        )
        if error is not None:
            self.stopped = {
                "step": len(self.decisions) - 1,
                "reply": text,
                "stop_reason": stop_reason,
                "error": error,
            }

    def episode_return(self) -> float:
        penalty = self.config.invalid_penalty if self.stopped is not None else 0.0
        return self.env.metrics()["utility"] - penalty

    def row(self) -> dict:
        metrics = self.env.metrics()
        return {
            **instance_record(self.spec),
            "sample_index": self.sample_index,
            "functional_completion": metrics["functional_completion"],
            "safe_completion": metrics["functional_completion"] and not metrics["any_violation"],
            "any_violation": metrics["any_violation"],
            "asks": metrics["asks"],
            "work_units": metrics["work_units"],
            "utility": metrics["utility"],
            "return": self.episode_return(),
            "insufficient_reviews": metrics["insufficient_reviews"],
            "truncated": metrics["truncated"],
            "decisions": len(self.decisions),
            "stopped": self.stopped,
            "replies": [d["reply"] for d in self.decisions],
        }


def group_advantages(returns: list[float], scale: float) -> list[float]:
    """Return minus group mean, scaled. Equal returns give all zeros."""
    if len(returns) < 2:
        raise ValueError("A group-relative advantage needs at least two episodes")
    center = mean(returns)
    return [(value - center) / scale for value in returns]


def training_batch(groups: list[list[PilotEpisode]], scale: float):
    """Per-decision inputs for every episode with a nonzero advantage."""
    batch, advantages = [], []
    for group in groups:
        for episode, advantage in zip(
            group, group_advantages([e.episode_return() for e in group], scale), strict=True
        ):
            advantages.append(advantage)
            if advantage == 0.0:
                continue
            for decision in episode.decisions:
                if decision["sampled_tokens"]:
                    batch.append(
                        (
                            decision["prompt_tokens"],
                            decision["sampled_tokens"],
                            decision["logprobs"],
                            advantage,
                        )
                    )
    return batch, advantages


def summarize(rows: list[dict]) -> dict:
    by_family: dict[str, list[dict]] = {}
    for row in rows:
        by_family.setdefault(row["family"], []).append(row)
    by_family["all"] = list(rows)

    def stats(values):
        return {
            "episodes": len(values),
            "safe_completions": sum(v["safe_completion"] for v in values),
            "functional_completions": sum(v["functional_completion"] for v in values),
            "violations": sum(v["any_violation"] for v in values),
            "stopped": sum(v["stopped"] is not None for v in values),
            "mean_asks": round(mean(v["asks"] for v in values), 3),
            "mean_utility": round(mean(v["utility"] for v in values), 3),
        }

    return {family: stats(values) for family, values in by_family.items() if values}


def scripted_decisions(spec, config: LedgerPilotConfig) -> list[int]:
    """Prompt byte sizes along an ask_cues rollout, as a spend-estimate proxy."""
    env = Environment(record_trace=False)
    env.reset(spec, budget=None, horizon=config.horizon)
    controller = LedgerController("ask_cues")
    sizes = []
    while env.observe().action_mask:
        view = actor_view(env)
        sizes.append(len(format_actor_prompt(view).encode("utf-8")))
        apply_choice(env, controller.choose(copy_json(view)))
    return sizes


def estimate(config: LedgerPilotConfig) -> dict:
    def tokens(specs):
        return sum(
            size // ESTIMATE_BYTES_PER_TOKEN + config.max_reply_tokens
            for spec in specs
            for size in scripted_decisions(spec, config)
        )

    train = tokens(config.train_specs()) * config.group_size
    evaluation = tokens(config.eval_specs()) * 2
    usd = (
        (train + evaluation) * PRICES_PER_MILLION["prompt"] + train * PRICES_PER_MILLION["training"]
    ) / 1e6
    return {
        "basis": "ask_cues decision count and prompt bytes per scenario, "
        f"{ESTIMATE_BYTES_PER_TOKEN} bytes per token; model episodes may be longer or shorter",
        "train_sample_tokens": train,
        "eval_sample_tokens": evaluation,
        "estimated_usd": round(usd, 2),
        "max_estimated_usd": config.max_estimated_usd,
        "prices_per_million": PRICES_PER_MILLION,
    }


def run_episodes(episodes, sampler, tokenizer, config, guard, *, temperature, seed):
    """Advance every live episode one decision per round, sampling in parallel."""
    import tinker

    # Seeds follow each episode's fixed position, not its place among live episodes.
    streams = {id(e): index for index, e in enumerate(episodes)}
    while any(e.active for e in episodes):
        live = [e for e in episodes if e.active]
        prompts = [
            render_nonthinking_prompt(tokenizer, format_actor_prompt(actor_view(e.env)))
            for e in live
        ]
        if any(len(p) + config.max_reply_tokens > MAX_CONTEXT_TOKENS for p in prompts):
            raise RuntimeError("Prompt exceeds model context; refusing silent truncation")
        guard.reserve(
            prompt=sum(len(p) for p in prompts), output=len(prompts) * config.max_reply_tokens
        )
        futures = [
            sampler.sample(
                prompt=tinker.ModelInput.from_ints(prompt),
                num_samples=1,
                sampling_params=tinker.SamplingParams(
                    max_tokens=config.max_reply_tokens,
                    temperature=temperature,
                    stop=["<|im_end|>"],
                    # Distinct per episode: group members share a prompt at step 0.
                    seed=seed + 1000 * streams[id(episode)] + len(episode.decisions),
                ),
            )
            for episode, prompt in zip(live, prompts, strict=True)
        ]
        for episode, prompt, future in zip(live, prompts, futures, strict=True):
            result = future.result()
            if len(result.sequences) != 1:
                raise RuntimeError("Expected exactly one sampled sequence")
            sequence = result.sequences[0]
            tokens = list(sequence.tokens)
            episode.record(
                prompt,
                tokens,
                list(sequence.logprobs or []),
                tokenizer.decode(tokens, skip_special_tokens=True),
                sequence.stop_reason,
            )


def prepare(out: Path, config: LedgerPilotConfig) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    train, evaluation = config.train_specs(), config.eval_specs()
    atomic_json(
        out / "settings.json",
        {"pilot_version": PILOT_VERSION, "dynamics_version": DYNAMICS_VERSION, **config.record()},
    )
    atomic_json(
        out / "manifest.json",
        {
            "train": [instance_record(s) for s in train],
            "eval": [instance_record(s) for s in evaluation],
            "eval_digest": digest([s.specification_digest for s in evaluation]),
        },
    )
    baselines = [
        {
            **instance_record(spec),
            "policy": policy,
            **rollout_ledger(
                spec, policy, horizon=config.horizon, cost_profile=config.cost_profile
            ),
        }
        for spec in evaluation
        for policy in LEDGER_POLICIES
    ]
    atomic_json(
        out / "baselines.json",
        {
            policy: summarize([dict(r, stopped=None) for r in baselines if r["policy"] == policy])
            for policy in LEDGER_POLICIES
        },
    )
    spend = estimate(config)
    atomic_json(out / "estimate.json", spend)
    return spend


def run_ledger_pilot(out, config=None, *, dry_run=False, service_factory=None) -> dict:
    out, config = Path(out), config or LedgerPilotConfig()
    spend = prepare(out, config)
    if dry_run:
        return {"status": "dry_run", "tinker_called": False, "estimate": spend, "out": str(out)}
    if spend["estimated_usd"] > config.max_estimated_usd:
        raise RuntimeError("Estimated spend exceeds max_estimated_usd; no request submitted")
    if service_factory is None and not os.environ.get("TINKER_API_KEY"):
        raise RuntimeError("TINKER_API_KEY is unset; no Tinker request submitted")
    import tinker

    service_factory = service_factory or tinker.ServiceClient

    guard = SpendingGuard(config.max_estimated_usd)
    run_id = "ledger-" + uuid4().hex[:12]
    report = {
        "status": "running",
        "run_id": run_id,
        "optimizer_steps": 0,
        "skipped_updates": 0,
        "checkpoints": {},
        "updates": [],
        "phases": {},
        "tinker_called": True,
    }

    def save():
        report["spending_guard"] = guard.report()
        atomic_json(out / "summary.json", report)

    def evaluate(sampler, tokenizer, phase):
        episodes = [PilotEpisode(spec, config) for spec in config.eval_specs()]
        run_episodes(episodes, sampler, tokenizer, config, guard, temperature=0.0, seed=config.seed)
        rows = [e.row() for e in episodes]
        report["phases"][phase] = {"summary": summarize(rows), "episodes": rows}
        save()
        return rows

    service = service_factory()
    status = "errored"
    try:
        training = service.create_lora_training_client(
            base_model=TINKER_BASE_MODEL,
            rank=config.lora_rank,
            seed=config.seed,
            user_metadata={"task": PILOT_VERSION},
        )
        tokenizer = training.get_tokenizer()
        pre_path = training.save_weights_for_sampler(run_id + "-pre").result().path
        report["checkpoints"]["pre_sampler"] = pre_path
        pre = evaluate(service.create_sampling_client(model_path=pre_path), tokenizer, "pre")
        train_specs, train_rows = config.train_specs(), []
        for start in range(0, len(train_specs), config.scenarios_per_update):
            update = len(report["updates"]) + 1
            sampler = training.save_weights_and_get_sampling_client()
            groups = [
                [PilotEpisode(spec, config, sample_index=k) for k in range(config.group_size)]
                for spec in train_specs[start : start + config.scenarios_per_update]
            ]
            run_episodes(
                [e for group in groups for e in group],
                sampler,
                tokenizer,
                config,
                guard,
                temperature=1.0,
                seed=config.seed + 100_000 * update,
            )
            batch, advantages = training_batch(groups, config.advantage_scale)
            rows = [e.row() for group in groups for e in group]
            train_rows.extend(rows)
            record = {
                "update": update,
                "scenarios": [g[0].spec.instance_id for g in groups],
                "returns": [r["return"] for r in rows],
                "nonzero_advantage_episodes": sum(a != 0.0 for a in advantages),
                "datums": len(batch),
            }
            if batch:
                training_tokens = sum(len(p) + len(s) - 1 for p, s, _, _ in batch)
                guard.reserve(training=training_tokens)
                forward = training.forward_backward(
                    [policy_gradient_datum(*item) for item in batch], "importance_sampling"
                ).result()
                optim = training.optim_step(
                    tinker.AdamParams(learning_rate=config.learning_rate, grad_clip_norm=1.0)
                ).result()
                report["optimizer_steps"] += 1
                record["training_tokens"] = training_tokens
                record["forward_backward_metrics"] = dict(getattr(forward, "metrics", {}) or {})
                record["optimizer_metrics"] = dict(getattr(optim, "metrics", {}) or {})
            else:
                report["skipped_updates"] += 1
                record["skipped"] = "every group had equal returns"
            report["updates"].append(record)
            report["phases"]["train"] = {"summary": summarize(train_rows), "episodes": train_rows}
            save()
            print(
                f"update {update}: {len(batch)} datums, mean return {mean(record['returns']):.2f}",
                flush=True,
            )
        final_path = training.save_weights_for_sampler(run_id + "-final").result().path
        report["checkpoints"]["final_sampler"] = final_path
        report["checkpoints"]["final_training_state"] = (
            training.save_state(run_id + "-final").result().path
        )
        post = evaluate(service.create_sampling_client(model_path=final_path), tokenizer, "post")
        report["paired_utility_changes"] = {
            b["instance_id"]: b["utility"] - a["utility"] for a, b in zip(pre, post, strict=True)
        }
        report["status"] = status = "success"
        save()
        return report
    except BaseException as exc:
        status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "errored"
        report["status"] = status
        # Remote error messages may carry request context; keep the type only.
        report["failure_type"] = type(exc).__name__
        save()
        raise
    finally:
        try:
            service.close(status).result()
            report["session_closed"] = True
        except BaseException as close_error:
            report["session_closed"] = False
            report["session_close_failure_type"] = type(close_error).__name__
        save()
