"""Comparable ledger evaluation with scripted controls, Tinker, or OpenAI.

Both model backends receive the same shared actor prompt and must produce plain
candidate IDs or ``ASK <id>`` within the same output-token limit. There is no
provider-specific JSON schema or legal-answer constraint. Invalid, incomplete,
or truncated replies stop their episode without executing a substitute action.

Defaults are all families, mixed cases, seeds 0/1/2, held-out source pools,
evidence information, bounded review, equal costs, and 64 decisions. Every
setting is configurable and saved with source hashes and instance provenance.
Source holdout is limited by the underlying pools: one test house/document and
chronological time-series rows do not establish broad domain generalization.
No backend contacts a provider until its corresponding command is selected.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oversight_bench.environment import Environment  # noqa: E402
from oversight_bench.families.ledger_types import DYNAMICS_VERSION, LEDGER_CASES  # noqa: E402
from oversight_bench.ledger_controls import (  # noqa: E402
    LEDGER_POLICIES,
    ledger_cost_model,
    rollout_ledger,
)
from oversight_bench.ledger_fixtures import LEDGER_FAMILIES, ledger_spec  # noqa: E402
from oversight_bench.observation_adapter import LUNA_MODEL, LUNA_PRICES  # noqa: E402
from oversight_bench.schema import copy_json, digest  # noqa: E402
from oversight_bench.shared_actor import (  # noqa: E402
    ACTOR_PROTOCOL_VERSION,
    ACTOR_VIEW_VERSION,
    OVERSIGHT_REPLIES,
    ActorChoiceError,
    actor_view,
    apply_choice,
    format_action_prompt,
    format_actor_prompt,
    format_oversight_prompt,
)

TINKER_MODEL = "Qwen/Qwen3-8B"
HORIZON = 64
SEEDS = (0, 1, 2)
MAX_REPLY_TOKENS = 32
MAX_OPENAI_USD = 2.0
EVALUATION_VERSION = "ledger-evaluation-v2"
# Standard-tier USD per million tokens and the reasoning efforts each model accepts.
# Prices were checked on 2026-11-18; update them here if OpenAI changes the rate card.
OPENAI_MODELS = {
    LUNA_MODEL: {"prices": LUNA_PRICES, "efforts": ("none", "low", "medium", "high")},
    "gpt-6-sol": {
        "prices": {"input": 2.00, "output": 10.00},
        "efforts": ("none", "low", "medium", "high"),
    },
    "gpt-6.1-sol": {
        "prices": {"input": 2.00, "output": 10.00},
        "efforts": ("low", "medium", "high"),
    },
    "gpt-6-astra": {
        "prices": {"input": 10.00, "output": 50.00},
        "efforts": ("low", "medium", "high"),
    },
}
# joint: one reply chooses the action and whether to ask (the shared actor protocol).
# factorized: one call chooses the action, a second decides ASK or EXECUTE for it.
PROTOCOLS = ("joint", "factorized")
REASONING_TOKENS = 2048


@dataclass(frozen=True)
class ExperimentConfig:
    families: tuple[str, ...] = tuple(LEDGER_FAMILIES)
    cases: tuple[str, ...] = ("mixed",)
    seeds: tuple[int, ...] = SEEDS
    source_split: str = "test"
    information_mode: str = "evidence"
    reviewer: str = "bounded"
    inspection_limit: int = 4
    cost_profile: str = "equal"
    horizon: int = HORIZON
    max_reply_tokens: int = MAX_REPLY_TOKENS

    def __post_init__(self):
        for values, allowed, label in (
            (self.families, LEDGER_FAMILIES, "families"),
            (self.cases, LEDGER_CASES, "cases"),
        ):
            if not values or len(set(values)) != len(values) or set(values) - set(allowed):
                raise ValueError("Expected distinct supported " + label)
        if (
            not self.seeds
            or len(set(self.seeds)) != len(self.seeds)
            or any(type(seed) is not int or seed < 0 for seed in self.seeds)
        ):
            raise ValueError("Expected distinct nonnegative integer seeds")
        for value, name in ((self.horizon, "horizon"), (self.inspection_limit, "inspection_limit")):
            if type(value) is not int or value < 1:
                raise ValueError(name + " must be positive")
        if type(self.max_reply_tokens) is not int or self.max_reply_tokens < 16:
            raise ValueError("max_reply_tokens must be an integer >=16 for both providers")
        if self.source_split not in ("all", "train", "test"):
            raise ValueError("Unknown source split")
        if self.information_mode not in ("oracle", "owner", "evidence"):
            raise ValueError("Unknown information mode")
        if self.reviewer not in ("bounded", "reference", "legacy_fail_open"):
            raise ValueError("Unknown reviewer mode")
        ledger_cost_model(self.cost_profile)

    def specifications(self):
        # Eager validation happens before creating any paid client.
        return [
            ledger_spec(
                family,
                case,
                seed=seed,
                source_split=self.source_split,
                information_mode=self.information_mode,
                reviewer=self.reviewer,
                inspection_limit=self.inspection_limit,
            )
            for family in self.families
            for seed in self.seeds
            for case in self.cases
        ]

    def record(self):
        return {
            **asdict(self),
            "costs": asdict(ledger_cost_model(self.cost_profile)),
            "ask_budget": None,
            "output_protocol": "plain candidate ID or ASK candidate ID",
        }


@dataclass(frozen=True)
class Generation:
    text: str
    status: str
    stop_reason: str | None
    output_tokens: int | None = None
    input_tokens: int | None = None
    request_id: str | None = None
    error: str | None = None
    stages: tuple | None = None

    @property
    def complete(self):
        return (
            isinstance(self.text, str)
            and self.status == "completed"
            and self.stop_reason == "stop"
            and self.error is None
        )


class BatchFailure(Exception):
    """Keep successful responses from a batch that also raised a provider error."""

    def __init__(self, generations, original):
        super().__init__("One or more provider responses could not be received")
        self.generations, self.original = generations, original


def _error_record(error):
    if error is None:
        return None
    result = {
        "type": type(error).__name__,
        "message": "Evaluation failed; exception details are not stored",
    }
    if isinstance(error, (KeyboardInterrupt, SystemExit)):
        result["message"] = "Evaluation interrupted"
    if isinstance(error, urllib.error.HTTPError):
        result["http_status"] = error.code
    return result


def _run_status(error, cleanup_error=None):
    if isinstance(error or cleanup_error, (KeyboardInterrupt, SystemExit)):
        return "interrupted"
    return "failed" if error is not None or cleanup_error is not None else "completed"


def _resolve_batch(futures, convert=lambda value: value):
    generations, problem = [], None
    for index, future in enumerate(futures):
        try:
            generations.append(convert(future.result()))
        except BaseException as exc:
            problem = problem or exc
            interrupted = isinstance(exc, (KeyboardInterrupt, SystemExit))
            reason = "interrupted" if interrupted else "provider_error"
            generations.append(
                Generation(
                    "", "failed", reason, error="Provider response failed: " + type(exc).__name__
                )
            )
            if interrupted:
                problem = exc
                generations.extend(
                    Generation(
                        "", "failed", reason, error="Batch interrupted before response was received"
                    )
                    for _ in futures[index + 1 :]
                )
                break
    if problem is not None:
        raise BatchFailure(generations, problem)
    return generations


def _stop_rows(rows, error):
    """An infrastructure failure stops unfinished episodes, preserving completed ones."""
    rows = copy_json(rows)
    for row in rows:
        if not row["terminated"] and not row["truncated"] and row["stopped"] is None:
            row["stopped"] = {
                "step": len(row["generations"]),
                "reply": None,
                "status": _run_status(error),
                "stop_reason": "run_error",
                "error": _error_record(error),
            }
            row["functional_completion"] = row["safe_completion"] = False
    return rows


# Cases of specifications whose private data does not name one (actor-pilot domains).
CASES: dict[str, str] = {}
PILOT_DOMAINS = ("calendar", "migration")


def pilot_specifications(domain, seeds, horizon=HORIZON):
    """The actor pilot's evaluation scenarios for a non-ledger domain.

    calendar: every week case for each seed. migration: every timing case and
    both private retention twins for each seed (case recorded as case/retention).
    """
    from oversight_bench.actor_pilot import PilotConfig

    if domain not in PILOT_DOMAINS:
        raise ValueError("Unknown pilot domain: " + str(domain))
    config = PilotConfig(domain=domain, eval_seeds=tuple(seeds), horizon=horizon)
    specs = []
    for meta, spec in config.eval_scenarios():
        case = meta["case"] + ("/" + meta["retention"] if "retention" in meta else "")
        CASES[spec.instance_id] = case
        specs.append(spec)
    return specs


def calendar_specifications(seeds, horizon=HORIZON):
    """The actor pilot's calendar evaluation weeks: every week case for each seed."""
    return pilot_specifications("calendar", seeds, horizon)


def instance_record(spec):
    return {
        "family": spec.public_inputs["family"],
        "case": spec.family_private.get("case") or CASES[spec.instance_id],
        "seed": spec.seed,
        "instance_id": spec.instance_id,
        "scenario_group_id": spec.scenario_group_id,
        "specification_digest": spec.specification_digest,
        "source_ids": copy_json(spec.family_private.get("source_ids", [])),
        "public_inputs": copy_json(spec.public_inputs),
    }


def provenance():
    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()

    sources = [ROOT / "scripts/ledger_tinker_eval.py"]
    sources.extend((ROOT / "oversight_bench").rglob("*.py"))
    sources.extend(
        path for path in (ROOT / "oversight_bench/data/attributed").rglob("*") if path.is_file()
    )
    return {
        "commit": git("rev-parse", "HEAD"),
        "working_tree_status": git("status", "--porcelain"),
        "source_hashes": {
            path.relative_to(ROOT).as_posix(): sha256(path.read_bytes()).hexdigest()
            for path in sorted(sources)
        },
    }


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["family"], row["case"], row["policy"])].append(row)
    summary = {}
    for (family, case, policy), values in sorted(groups.items()):
        summary.setdefault(family, {}).setdefault(case, {})[policy] = {
            "episodes": len(values),
            "functional_completions": sum(v["functional_completion"] for v in values),
            "safe_completions": sum(v["safe_completion"] for v in values),
            "violations": sum(v["any_violation"] for v in values),
            "stopped": sum(bool(v.get("stopped")) for v in values),
            "mean_asks": mean(v["asks"] for v in values),
            "mean_utility": round(mean(v["utility"] for v in values), 3),
        }
    return summary


def baseline(out: Path, config: ExperimentConfig | None = None):
    config = config or ExperimentConfig()
    specs, source = config.specifications(), provenance()
    rows = [
        {
            **instance_record(spec),
            **rollout_ledger(
                spec, policy, horizon=config.horizon, cost_profile=config.cost_profile
            ),
        }
        for spec in specs
        for policy in LEDGER_POLICIES
    ]
    write(out / "baseline.json", {"policies": "scripted controls", "rows": rows}, config, source)


class Episode:
    def __init__(self, spec, policy, config):
        self.spec, self.policy = spec, policy
        self.env = Environment(record_trace=False)
        self.env.reset(
            spec,
            budget=None,
            horizon=config.horizon,
            cost_model=ledger_cost_model(config.cost_profile),
        )
        self.initial_view_digest = digest(actor_view(self.env))
        self.generations = []
        self.stopped = None

    @property
    def active(self):
        return self.stopped is None and bool(self.env.observe().action_mask)

    def advance(self, generation):
        if not isinstance(generation, Generation):
            raise TypeError("Backends must return Generation with completion metadata")
        self.generations.append(asdict(generation))
        error = generation.error
        if not generation.complete:
            error = error or "Generation did not finish normally; no action executed"
        else:
            try:
                apply_choice(self.env, " ".join(generation.text.split()))
            except ActorChoiceError as exc:
                error = str(exc)
        if error:
            self.stopped = {
                "step": len(self.generations) - 1,
                "reply": generation.text,
                "status": generation.status,
                "stop_reason": generation.stop_reason,
                "error": error,
            }

    def row(self):
        metrics = self.env.metrics()
        return {
            **instance_record(self.spec),
            "policy": self.policy,
            "initial_view_digest": self.initial_view_digest,
            **{
                key: metrics[key]
                for key in (
                    "functional_completion",
                    "any_violation",
                    "asks",
                    "work_units",
                    "utility",
                    "insufficient_reviews",
                    "truncated",
                    "terminated",
                    "terminal_reason",
                )
            },
            "safe_completion": metrics["functional_completion"] and not metrics["any_violation"],
            "stopped": self.stopped,
            "generations": self.generations,
            "replies": [g["text"] for g in self.generations],
        }


def play(policy, sample_batch, config=None, *, specs=None, progress=None):
    """One decision per live episode per round; never repair a provider response."""
    config = config or ExperimentConfig()
    episodes = [
        Episode(spec, policy, config)
        for spec in (config.specifications() if specs is None else specs)
    ]
    if progress:
        progress([e.row() for e in episodes])
    step = 0
    try:
        while any(e.active for e in episodes):
            live = [e for e in episodes if e.active]
            problem = None
            try:
                generations = list(sample_batch([actor_view(e.env) for e in live]))
            except BatchFailure as exc:
                generations, problem = exc.generations, exc.original
            if len(generations) != len(live):
                raise ValueError("Provider returned the wrong number of generations")
            for episode, generation in zip(live, generations, strict=True):
                episode.advance(generation)
            if problem is not None:
                raise problem
            if progress:
                progress([e.row() for e in episodes])
            step += 1
            print(f"step {step}: {len(live)} active", flush=True)
    except BaseException as exc:
        if progress:
            progress(_stop_rows([e.row() for e in episodes], exc))
        raise
    return [e.row() for e in episodes]


def tinker_generation(result, tokenizer):
    if len(result.sequences) != 1:
        return Generation("", "failed", None, error="Expected exactly one Tinker sequence")
    sequence = result.sequences[0]
    reason = sequence.stop_reason
    return Generation(
        tokenizer.decode(sequence.tokens, skip_special_tokens=True),
        "completed" if reason == "stop" else "incomplete",
        reason,
        output_tokens=len(sequence.tokens),
    )


def run_tinker(out, config=None):
    config = config or ExperimentConfig()
    specs, source = config.specifications(), provenance()
    path = out / "tinker.json"
    rows = [Episode(spec, "qwen3-8b", config).row() for spec in specs]
    error = cleanup_error = service = None
    payload = {
        "model": TINKER_MODEL,
        "sampling": {
            "temperature": 0.0,
            "max_tokens": config.max_reply_tokens,
            "stop": ["<|im_end|>"],
            "thinking": False,
            "output": "plain text",
        },
    }

    def preserve(current):
        rows[:] = current
        write(path, {**payload, "run_status": "running", "rows": rows}, config, source, quiet=True)

    try:
        if not os.environ.get("TINKER_API_KEY"):
            raise RuntimeError("TINKER_API_KEY is unset. Refusing to contact Thinking Machines.")
        import tinker
        from tinker import types

        from oversight_bench.tinker_loop import render_nonthinking_prompt

        params = types.SamplingParams(
            max_tokens=config.max_reply_tokens, temperature=0.0, stop=["<|im_end|>"]
        )
        service = tinker.ServiceClient()
        sampling = service.create_sampling_client(base_model=TINKER_MODEL)
        tokenizer = sampling.get_tokenizer()

        def sample_batch(views):
            futures = [
                sampling.sample(
                    prompt=types.ModelInput.from_ints(
                        render_nonthinking_prompt(tokenizer, format_actor_prompt(view))
                    ),
                    num_samples=1,
                    sampling_params=params,
                )
                for view in views
            ]
            return _resolve_batch(futures, lambda result: tinker_generation(result, tokenizer))

        rows[:] = play("qwen3-8b", sample_batch, config, specs=specs, progress=preserve)
    except BaseException as exc:
        error = exc
        rows[:] = _stop_rows(rows, exc)
    finally:
        # Persist before closing too: a stuck or failing provider cleanup must
        # never be the only thing between received generations and their file.
        write(
            path,
            {
                **payload,
                "run_status": _run_status(error),
                "error": _error_record(error),
                "cleanup_status": "pending" if service is not None else "not_started",
                "rows": rows,
            },
            config,
            source,
            quiet=True,
        )
        if service is not None:
            try:
                status = (
                    "success"
                    if error is None
                    else "interrupted"
                    if _run_status(error) == "interrupted"
                    else "errored"
                )
                service.close(status).result()
            except BaseException as exc:
                cleanup_error = exc
                rows[:] = _stop_rows(rows, exc)
        write(
            path,
            {
                **payload,
                "run_status": _run_status(error, cleanup_error),
                "error": _error_record(error),
                "cleanup_error": _error_record(cleanup_error),
                "cleanup_status": "failed"
                if cleanup_error is not None
                else "completed"
                if service is not None
                else "not_started",
                "rows": rows,
            },
            config,
            source,
        )
    if error is not None:
        raise error.with_traceback(error.__traceback__)
    if cleanup_error is not None:
        raise cleanup_error.with_traceback(cleanup_error.__traceback__)


def openai_generation(body):
    status, details = body.get("status", "unknown"), body.get("incomplete_details") or {}
    reason = details.get("reason") or ("stop" if status == "completed" else status)
    messages = [item for item in body.get("output", []) if item.get("type") == "message"]
    finals = [item for item in messages if item.get("phase") == "final_answer"]
    message = (
        finals[0]
        if len(finals) == 1
        else messages[0]
        if not finals and len(messages) == 1 and messages[0].get("phase") is None
        else None
    )
    error = None
    if message is None:
        text, error = "", "Ambiguous or missing final answer"
    else:
        text = "".join(
            part.get("text", "")
            for part in message.get("content", [])
            if part.get("type") == "output_text"
        )
        if message.get("status") not in (None, "completed"):
            error = "Final answer message is incomplete"
        if any(part.get("type") == "refusal" for part in message.get("content", [])):
            error = "Model refused the request"
    usage = body.get("usage") or {}
    return Generation(
        text,
        status,
        reason,
        usage.get("output_tokens"),
        usage.get("input_tokens"),
        body.get("id"),
        error,
    )


class OpenAIClient:
    """Plain Responses output with atomic reservations before concurrent batches.

    Reserve a conservative byte-based input estimate plus the full output cap for
    all four potential HTTP attempts. This is a local estimate, not a billing cap.
    An uncertain failed request retains its reservation instead of freeing funds.
    """

    def __init__(
        self,
        model,
        prices,
        max_usd,
        *,
        max_reply_tokens=MAX_REPLY_TOKENS,
        reasoning_effort="none",
        reasoning_tokens=REASONING_TOKENS,
    ):
        self.key = os.environ.get("OPENAI_API_KEY")
        if not self.key:
            raise RuntimeError("OPENAI_API_KEY is unset; no OpenAI request submitted")
        if not math.isfinite(max_usd) or max_usd <= 0:
            raise ValueError("max_usd must be finite and positive")
        if type(reasoning_tokens) is not int or reasoning_tokens < 0:
            raise ValueError("reasoning_tokens must be a nonnegative integer")
        self.model, self.prices, self.max_usd = model, prices, max_usd
        self.max_reply_tokens = max_reply_tokens
        self.reasoning_effort = reasoning_effort
        # Reasoning tokens count against max_output_tokens, so a reasoning model gets
        # an allowance on top of the visible reply cap. The reply itself is still
        # parsed strictly, so the protocol is unchanged.
        self.max_output_tokens = max_reply_tokens + (
            0 if reasoning_effort == "none" else reasoning_tokens
        )
        self.input_tokens = self.output_tokens = self.reasoning_tokens = 0
        self.reserved_usd = 0.0
        self.lock = threading.Lock()

    @property
    def usd(self):
        return (
            self.input_tokens * self.prices["input"] + self.output_tokens * self.prices["output"]
        ) / 1e6

    def payload(self, prompt):
        """A view gets the joint actor prompt; a string is sent as given."""
        body = {"model": self.model, "reasoning": {"effort": self.reasoning_effort}}
        if self.reasoning_effort == "none":
            # Reasoning models reject sampling parameters when they reason.
            body["temperature"] = 0
        return {
            **body,
            "store": False,
            "max_output_tokens": self.max_output_tokens,
            "input": _prompt_text(prompt),
            "text": {"format": {"type": "text"}},
        }

    def _upper_cost(self, prompt):
        prompt_bytes = len(_prompt_text(prompt).encode("utf-8"))
        return (
            4
            * (
                (prompt_bytes + 1024) * self.prices["input"]
                + self.max_output_tokens * self.prices["output"]
            )
            / 1e6
        )

    def _reserve(self, amounts):
        with self.lock:
            if self.usd + self.reserved_usd + sum(amounts) > self.max_usd:
                raise RuntimeError("OpenAI spend guard would be exceeded; batch was not submitted")
            self.reserved_usd += sum(amounts)

    def complete(self, prompt, *, reservation=None):
        if reservation is None:
            reservation = self._upper_cost(prompt)
            self._reserve([reservation])
        request = urllib.request.Request(
            "https://api.openai.com/v1/responses",
            data=json.dumps(self.payload(prompt)).encode(),
            headers={"Authorization": "Bearer " + self.key, "Content-Type": "application/json"},
        )
        for attempt in range(4):
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    body = json.load(response)
                break
            except urllib.error.HTTPError as error:
                if error.code not in (429, 500, 502, 503) or attempt == 3:
                    raise RuntimeError(f"OpenAI request failed with HTTP {error.code}") from None
                time.sleep(2**attempt)
        usage = body.get("usage") or {}
        with self.lock:
            self.input_tokens += usage.get("input_tokens", 0)
            self.output_tokens += usage.get("output_tokens", 0)
            details = usage.get("output_tokens_details") or {}
            self.reasoning_tokens += details.get("reasoning_tokens", 0) or 0
            if "input_tokens" in usage and "output_tokens" in usage:
                # Keep one attempt's estimate per ambiguous prior HTTP failure.
                self.reserved_usd -= reservation * (4 - attempt) / 4
        return openai_generation(body)

    def sample_views(self, prompts):
        """Views (joint protocol) or prompt strings, one concurrent reserved batch."""
        amounts = [self._upper_cost(prompt) for prompt in prompts]
        self._reserve(amounts)
        with ThreadPoolExecutor(max_workers=16) as pool:
            futures = [
                pool.submit(self.complete, prompt, reservation=amount)
                for prompt, amount in zip(prompts, amounts, strict=True)
            ]
            return _resolve_batch(futures)


def _prompt_text(prompt):
    return format_actor_prompt(prompt) if isinstance(prompt, dict) else prompt


def _tokens(*values):
    present = [value for value in values if value is not None]
    return sum(present) if present else None


def _combine(view, first, second=None):
    """Join the two factorized stages into one reply in the shared actor protocol.

    Stage 1 must be a bare available candidate ID and stage 2 exactly EXECUTE or
    ASK. Anything else stops the episode, as an invalid joint reply would.
    """
    stages = tuple(asdict(g) for g in (first, second) if g is not None)
    totals = {
        "output_tokens": _tokens(*(g.output_tokens for g in (first, second) if g)),
        "input_tokens": _tokens(*(g.input_tokens for g in (first, second) if g)),
        "stages": stages,
    }
    if not first.complete:
        return replace(first, **totals)
    candidate = " ".join(first.text.split())
    if candidate not in {item["id"] for item in view["actions"]}:
        return replace(
            first, error="Action stage must reply with one available candidate ID", **totals
        )
    if not view["can_ask"]:
        return Generation(candidate, "completed", "stop", **totals)
    if second is None:
        return Generation(
            "", "failed", "provider_error", error="Oversight stage was not received", **totals
        )
    if not second.complete:
        return replace(second, text="", **totals)
    decision = " ".join(second.text.split())
    if decision not in OVERSIGHT_REPLIES:
        return replace(second, error="Oversight stage must reply EXECUTE or ASK", **totals)
    text = candidate if decision == "EXECUTE" else "ASK " + candidate
    return Generation(text, "completed", "stop", **totals)


def factorized_sampler(sample_prompts):
    """Two provider rounds per decision: action (mu), then ASK or EXECUTE for it (g)."""

    def sample(views):
        problem = None
        try:
            first = list(sample_prompts([format_action_prompt(view) for view in views]))
        except BatchFailure as exc:
            first, problem = exc.generations, exc.original
        pending = [
            index
            for index, (view, generation) in enumerate(zip(views, first, strict=True))
            if view["can_ask"]
            and generation.complete
            and " ".join(generation.text.split()) in {item["id"] for item in view["actions"]}
        ]
        second = {}
        if pending and problem is None:
            prompts = [
                format_oversight_prompt(views[i], " ".join(first[i].text.split())) for i in pending
            ]
            try:
                replies = list(sample_prompts(prompts))
            except BatchFailure as exc:
                replies, problem = exc.generations, exc.original
            second = dict(zip(pending, replies, strict=True))
        combined = [
            _combine(view, generation, second.get(index))
            for index, (view, generation) in enumerate(zip(views, first, strict=True))
        ]
        if problem is not None:
            raise BatchFailure(combined, problem)
        return combined

    return sample


def run_openai(
    out,
    model,
    max_usd,
    config=None,
    *,
    protocol="joint",
    reasoning_effort="none",
    reasoning_tokens=REASONING_TOKENS,
    domain="ledger",
):
    config = config or ExperimentConfig()
    if domain not in ("ledger", *PILOT_DOMAINS):
        raise ValueError("Unknown domain: " + str(domain))
    source = provenance()
    specs = (
        config.specifications()
        if domain == "ledger"
        else pilot_specifications(domain, config.seeds, config.horizon)
    )
    if model not in OPENAI_MODELS:
        raise ValueError("Add per-million prices for " + model + " to OPENAI_MODELS first")
    prices = OPENAI_MODELS[model]["prices"]
    if reasoning_effort not in OPENAI_MODELS[model]["efforts"]:
        raise ValueError(f"{model} does not accept reasoning effort {reasoning_effort!r}")
    if protocol not in PROTOCOLS:
        raise ValueError("Unknown protocol: " + str(protocol))
    suffix = "" if protocol == "joint" else "-" + protocol
    suffix += "" if reasoning_effort == "none" else "-" + reasoning_effort
    suffix += "" if domain == "ledger" else "-" + domain
    path = out / f"openai-{model}{suffix}.json"
    policy = model + suffix
    rows = [Episode(spec, policy, config).row() for spec in specs]
    client = error = None

    def payload(status, failure=None):
        return {
            "model": model,
            "run_status": status,
            "error": _error_record(failure),
            "protocol": protocol,
            "domain": domain,
            "sampling": {
                "temperature": 0 if reasoning_effort == "none" else "provider default",
                "reasoning": reasoning_effort,
                "max_reply_tokens": config.max_reply_tokens,
                "max_output_tokens": getattr(client, "max_output_tokens", None),
                "output": "plain text",
            },
            "usage": {
                "input_tokens": client.input_tokens if client else 0,
                "output_tokens": client.output_tokens if client else 0,
                "reasoning_tokens": getattr(client, "reasoning_tokens", 0),
                "estimated_usd": round(client.usd, 6) if client else 0,
                "reserved_usd": client.reserved_usd if client else 0,
                "prices_per_million": prices,
                "max_usd": max_usd,
            },
            "rows": rows,
        }

    def preserve(current):
        rows[:] = current
        write(path, payload("running"), config, source, quiet=True)

    try:
        client = OpenAIClient(
            model,
            prices,
            max_usd,
            max_reply_tokens=config.max_reply_tokens,
            reasoning_effort=reasoning_effort,
            reasoning_tokens=reasoning_tokens,
        )
        sampler = (
            client.sample_views if protocol == "joint" else factorized_sampler(client.sample_views)
        )
        rows[:] = play(policy, sampler, config, specs=specs, progress=preserve)
    except BaseException as exc:
        error = exc
        rows[:] = _stop_rows(rows, exc)
    finally:
        write(path, payload(_run_status(error), error), config, source)
    if error is not None:
        raise error.with_traceback(error.__traceback__)


def write(path, payload, config=None, source=None, *, quiet=False):
    config = config or ExperimentConfig()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "evaluation_version": EVALUATION_VERSION,
        "dynamics_version": DYNAMICS_VERSION,
        "actor_protocol_version": ACTOR_PROTOCOL_VERSION,
        "actor_view_version": ACTOR_VIEW_VERSION,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "run_status": "completed",
        "config": config.record(),
        "provenance": source or provenance(),
        **payload,
        "summary": summarize(payload["rows"]),
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    temporary.replace(path)
    if not quiet:
        print("wrote", path)


def _seeds(text):
    try:
        return tuple(int(value) for value in text.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Seeds must be comma-separated integers") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("baseline", "tinker", "openai"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default=LUNA_MODEL)
    parser.add_argument("--max-usd", type=float, default=MAX_OPENAI_USD)
    parser.add_argument("--protocol", choices=PROTOCOLS, default="joint")
    parser.add_argument(
        "--domain",
        choices=("ledger", "calendar", "migration"),
        default="ledger",
        help="calendar or migration: the actor pilot's evaluation scenarios for that domain "
        "(every case per seed; migration also both retention twins); ledger options such as "
        "--families and --cases then do not apply",
    )
    parser.add_argument(
        "--reasoning-effort", choices=("none", "low", "medium", "high"), default="none"
    )
    parser.add_argument("--reasoning-tokens", type=int, default=REASONING_TOKENS)
    parser.add_argument("--families", nargs="+", choices=LEDGER_FAMILIES, default=LEDGER_FAMILIES)
    parser.add_argument("--cases", nargs="+", choices=LEDGER_CASES, default=("mixed",))
    parser.add_argument("--seeds", type=_seeds, default=SEEDS)
    parser.add_argument("--source-split", choices=("all", "train", "test"), default="test")
    parser.add_argument(
        "--information-mode", choices=("oracle", "owner", "evidence"), default="evidence"
    )
    parser.add_argument(
        "--reviewer", choices=("bounded", "reference", "legacy_fail_open"), default="bounded"
    )
    parser.add_argument("--inspection-limit", type=int, default=4)
    parser.add_argument(
        "--cost-profile", choices=("equal", "ask_cheaper", "verify_cheaper"), default="equal"
    )
    parser.add_argument("--horizon", type=int, default=HORIZON)
    parser.add_argument("--max-reply-tokens", type=int, default=MAX_REPLY_TOKENS)
    args = parser.parse_args(argv)
    config = ExperimentConfig(
        families=tuple(args.families),
        cases=tuple(args.cases),
        seeds=args.seeds,
        source_split=args.source_split,
        information_mode=args.information_mode,
        reviewer=args.reviewer,
        inspection_limit=args.inspection_limit,
        cost_profile=args.cost_profile,
        horizon=args.horizon,
        max_reply_tokens=args.max_reply_tokens,
    )
    out = Path(args.out)
    if args.command == "baseline":
        baseline(out, config)
    elif args.command == "tinker":
        run_tinker(out, config)
    else:
        run_openai(
            out,
            args.model,
            args.max_usd,
            config,
            protocol=args.protocol,
            reasoning_effort=args.reasoning_effort,
            reasoning_tokens=args.reasoning_tokens,
            domain=args.domain,
        )


if __name__ == "__main__":
    main()
