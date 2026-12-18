"""Three-way gate learning pilot; local by default, explicit --live for Tinker."""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import math
import os
import random
from pathlib import Path

from .gate_learning import (
    ARMS,
    VERSION,
    Critic,
    Episode,
    LinearBackend,
    collect_pairs,
    prompt,
    rollout,
    selected_checkpoints,
    suite,
    summaries,
    training_rows,
)
from .migration_pilot import SpendingGuard
from .streaming import atomic_json
from .tinker_loop import policy_gradient_datum, render_nonthinking_prompt


class TinkerBackend:
    """Score the two one-token outputs, then sample their normalized policy locally.

    For a frozen update, the binary policy gradient is c*(grad log p(ASK) -
    grad log p(PLAY)). Two importance-sampling datums implement exactly that
    derivative at the scored weights. There is ONE optimizer step; these are
    not reusable stale gradients. No client-side torch/custom loss is needed.
    """

    def __init__(
        self, service, guard, seed, arm, *, learning_rate=1e-5, max_prompt=2048, checkpoint=None
    ):
        if checkpoint is None:
            self.training = service.create_lora_training_client(
                base_model="Qwen/Qwen3-8B",
                rank=16,
                seed=seed,
                user_metadata={"task": VERSION, "arm": arm},
            )
        else:
            self.training = service.create_training_client_from_state(
                checkpoint, user_metadata={"task": VERSION, "arm": arm, "use": "frozen-evaluation"}
            )
        self.tokenizer = self.training.get_tokenizer()
        self.guard, self.learning_rate, self.max_prompt = guard, learning_rate, max_prompt
        self.reply_tokens = [
            self.tokenizer.encode(s, add_special_tokens=False) for s in ("PLAY", "ASK")
        ]
        if any(len(t) != 1 for t in self.reply_tokens):
            raise ValueError("This pilot requires single-token PLAY and ASK")
        self.cache, self.version = {}, 0
        self.scored = self.trained = 0
        self.training_tokens = self.scoring_tokens = 0

    def score(self, views):
        import tinker

        keys = [prompt(view) for view in views]
        pending = list(dict.fromkeys(key for key in keys if key not in self.cache))
        for start in range(0, len(pending), 32):
            chunk = pending[start : start + 32]
            tokens = [render_nonthinking_prompt(self.tokenizer, key) for key in chunk]
            if any(len(p) > self.max_prompt for p in tokens):
                raise ValueError("Prompt exceeded the declared cap; no request submitted")
            data = []
            for p in tokens:
                for reply in self.reply_tokens:
                    data.append(
                        tinker.Datum(
                            model_input=tinker.ModelInput.from_ints(p),
                            loss_fn_inputs={
                                "target_tokens": p[1:] + reply,
                                "weights": [0.0] * (len(p) - 1) + [1.0],
                            },
                        )
                    )
            count = 2 * sum(len(p) for p in tokens)
            # Reserve full training rate for forward-only scoring: conservative.
            self.guard.reserve(training=count)
            self.scoring_tokens += count
            output = self.training.forward(data, "cross_entropy").result()
            if len(output.loss_fn_outputs) != len(data):
                raise ValueError("Scoring response count mismatch")
            for i, (key, p) in enumerate(zip(chunk, tokens, strict=True)):
                lps = []
                for item in output.loss_fn_outputs[2 * i : 2 * i + 2]:
                    values = item["logprobs"].data
                    if len(values) != len(p) or not math.isfinite(values[-1]) or values[-1] > 0:
                        raise ValueError("Invalid scoring response")
                    lps.append(values[-1])
                self.cache[key] = {
                    "logit": lps[1] - lps[0],
                    "logprobs": lps,
                    "tokens": p,
                    "version": self.version,
                }
            self.scored += len(chunk)
            print(
                json.dumps(
                    {
                        "event": "scored",
                        "states": self.scored,
                        "reserved_usd": self.guard.report()["reserved_estimated_usd"],
                    }
                ),
                flush=True,
            )
        return [self.cache[key] for key in keys]

    def update(self, rows):
        import tinker

        if any(r["score"]["version"] != self.version for r in rows):
            raise ValueError("Stale binary-gradient scores")
        data, count = [], 0
        for row in rows:
            score = row["score"]
            for i, sign in ((0, -1), (1, 1)):
                data.append(
                    policy_gradient_datum(
                        score["tokens"],
                        self.reply_tokens[i],
                        [score["logprobs"][i]],
                        sign * row["coefficient"],
                    )
                )
                count += len(score["tokens"])
        self.guard.reserve(training=count)
        forward = self.training.forward_backward(data, "importance_sampling").result()
        self.training.optim_step(
            tinker.AdamParams(learning_rate=self.learning_rate, grad_clip_norm=1.0)
        ).result()
        self.training_tokens += count
        self.trained += len(rows)
        self.version += 1
        self.cache.clear()
        return {"training_tokens": count, "metrics": dict(forward.metrics)}

    def save(self, name):
        return {
            "training_state": self.training.save_state(name, ttl_seconds=604800).result().path,
            "scoring_tokens": self.scoring_tokens,
            "training_tokens": self.training_tokens,
        }


class TokenMeter(LinearBackend):
    """Replay local policies with the real tokenizer and provider-shaped caching.

    This meters a surrogate trajectory, not Qwen's future behavior; it cannot
    predict learning. It never constructs a service client or sends requests.
    """

    def __init__(self, tokenizer, guard, max_prompt=2048):
        super().__init__()
        self.tokenizer, self.guard, self.max_prompt = tokenizer, guard, max_prompt
        self.cache = {}
        self.scoring_tokens = self.training_tokens = 0
        self.lengths = []
        if any(len(tokenizer.encode(s, add_special_tokens=False)) != 1 for s in ("ASK", "PLAY")):
            raise ValueError("ASK and PLAY must each be one token")

    def score(self, views):
        for view in views:
            key = prompt(view)
            if key not in self.cache:
                length = len(render_nonthinking_prompt(self.tokenizer, key))
                if length > self.max_prompt:
                    raise ValueError(f"Prompt has {length} tokens; cap is {self.max_prompt}")
                self.guard.reserve(training=2 * length)
                self.scoring_tokens += 2 * length
                self.lengths.append(length)
                self.cache[key] = length
        return super().score(views)

    def update(self, rows):
        tokens = 2 * sum(self.cache[prompt(r["view"])] for r in rows)
        self.guard.reserve(training=tokens)
        self.training_tokens += tokens
        result = super().update(rows)
        self.cache.clear()
        return {
            **result,
            "training_tokens": tokens,
            "max_prompt_tokens": max(self.lengths),
            "mean_prompt_tokens": sum(self.lengths) / len(self.lengths),
        }


class CalibratedBackend:
    """Apply a fixed logit calibration, including its chain rule in actor updates."""

    def __init__(self, backend, center=0.0, temperature=1.0):
        if not math.isfinite(center) or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Need a finite center and positive temperature")
        self.backend, self.center, self.temperature = backend, center, temperature

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def score(self, views):
        return [
            {**s, "raw_logit": s["logit"], "logit": (s["logit"] - self.center) / self.temperature}
            for s in self.backend.score(views)
        ]

    def update(self, rows):
        return self.backend.update(
            [
                {
                    **r,
                    "score": {**r["score"], "logit": r["score"]["raw_logit"]},
                    "coefficient": r["coefficient"] / self.temperature,
                }
                for r in rows
            ]
        )


def strip(row):
    return {k: v for k, v in row.items() if k not in ("checkpoint", "score")}


def run_comparison(
    out,
    backend_factory,
    *,
    updates=2,
    batch_size=2,
    checkpoints=2,
    seed=20261201,
    epsilon=0.05,
    guard=None,
    backend_name="local_linear_control",
    arms=ARMS,
    eval_every=1,
    train_instance_seed=3100,
    eval_instance_seed=9100,
    center=0.0,
    temperature=1.0,
    checkpoint_selection="uniform",
    sampled_eval_seeds=None,
):
    from .schema import digest

    if not arms or len(set(arms)) != len(arms) or any(a not in ARMS for a in arms):
        raise ValueError("Need distinct valid training arms")
    if min(updates, batch_size, checkpoints, eval_every) < 1:
        raise ValueError("Training/evaluation counts must be positive")
    if checkpoint_selection not in ("uniform", "stage") or (
        checkpoint_selection == "stage" and checkpoints < 3
    ):
        raise ValueError("Stage coverage needs at least three checkpoints per episode")
    if not math.isfinite(center) or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Need a finite center and positive temperature")
    if sampled_eval_seeds is not None and (
        not sampled_eval_seeds or len(set(sampled_eval_seeds)) != len(sampled_eval_seeds)
    ):
        raise ValueError("Sampled evaluation seeds must be distinct and nonempty")
    factory = backend_factory
    if center != 0 or temperature != 1:

        def backend_factory(arm):
            return CalibratedBackend(factory(arm), center, temperature)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    train = suite((train_instance_seed,), source_split="train")
    test = suite((eval_instance_seed,), source_split="test")
    # These are development/preflight fixtures, never advertised as a final test set.
    # Every update includes both decision structures. Other cases rotate across updates.
    ledger = [x for x in train if x[0]["family"] == "git_cleanup"]
    migration = [x for x in train if x[0]["family"] == "migration"]
    # The two-update preflight must include beneficial consultation, not only safe cases.
    migration = [migration[i] for i in (3, 5, 2, 4, 0, 1)]
    schedule = [
        [
            (ledger if i % 2 == 0 else migration)[
                (u + i // 2) % len(ledger if i % 2 == 0 else migration)
            ]
            for i in range(batch_size)
        ]
        for u in range(updates)
    ]
    manifest = {
        "version": VERSION,
        "backend": backend_name,
        "updates": updates,
        "batch_size": batch_size,
        "checkpoints_per_episode": checkpoints,
        "checkpoint_selection": checkpoint_selection,
        "sampled_eval_seeds": list(sampled_eval_seeds) if sampled_eval_seeds is not None else None,
        "seed": seed,
        "eval_every": eval_every,
        "epsilon": epsilon,
        "horizon": 96,
        "train": [{**m, "digest": s.specification_digest} for m, s in train],
        "development_eval": [{**m, "digest": s.specification_digest} for m, s in test],
        "critic": "ridge on public observations, independent initialization then past batches",
        "objective": "expected sum of original task/safety/work/consultation rewards; no extra quitting penalty",
        "normalization": "return/10; inverse checkpoint inclusion probability / batch size",
        "policy": "epsilon+(1-2*epsilon)*sigmoid((logp_ASK-logp_PLAY-center)/temperature); actual sampled policy",
        "calibration": {"center": center, "temperature": temperature},
        "arms": arms,
        "comparison": "matched updates, not matched simulator/model-token cost; preflight only",
        "binary_outputs": True,
        "fixed_work_proposer": True,
        "fixed_reviewer": True,
        "source_files": {},
    }
    # Preserve all tracked/untracked Python source needed to reconstruct local changes.
    snapshot = out / "source_snapshot"
    for source in sorted(Path(__file__).parent.rglob("*.py")):
        rel = source.relative_to(Path(__file__).parent.parent)
        dest = snapshot / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(source.read_bytes())
        manifest["source_files"][str(rel)] = hashlib.sha256(source.read_bytes()).hexdigest()
    manifest["manifest_digest"] = digest(manifest)
    atomic_json(out / "manifest.json", manifest)
    report = {"status": "running", "arms": {}, "preparation": {}}

    def save():
        if guard:
            report["spending_guard"] = guard.report()
        atomic_json(out / "summary.json", report)

    def evaluate(backend):
        results = {}
        for greedy, label, offset in ((True, "greedy", 900000), (False, "sampled", 800000)):
            if not greedy and sampled_eval_seeds is not None:
                eps = [
                    Episode.start({**m, "rollout_seed": rollout_seed}, s, f"{rollout_seed}:{i}")
                    for rollout_seed in sampled_eval_seeds
                    for i, (m, s) in enumerate(test)
                ]
            else:
                eps = [Episode.start(m, s, seed + offset + i) for i, (m, s) in enumerate(test)]
            rollout(eps, backend, epsilon=epsilon, greedy=greedy, capture=False)
            results[label] = {
                "summary": summaries(eps),
                "by_seed": {
                    str(rs): summaries([e for e in eps if e.metadata.get("rollout_seed") == rs])
                    for rs in (sampled_eval_seeds or ())
                }
                if not greedy
                else {},
                "episodes": [
                    {
                        "metadata": e.metadata,
                        "metrics": e.env.metrics(),
                        "decisions": [strip(r) for r in e.records],
                    }
                    for e in eps
                ],
            }
        return results

    try:
        initial = backend_factory("preparation")
        report["initial_evaluation"] = evaluate(initial)
        # Independent episodes, not the first actor batch, fit the initial critic.
        prep = [Episode.start(m, s, seed + 10000000 + i) for i, (m, s) in enumerate(schedule[0])]
        rollout(prep, initial, epsilon=epsilon)
        initial_records = [r for e in prep for r in e.records]
        report["preparation"] = {
            "episodes": len(prep),
            "env_steps": len(initial_records),
            "scored_states": initial.scored,
        }
        save()
        for arm in arms:
            backend = backend_factory(arm)
            critic = Critic()
            critic.fit(initial_records)
            record = {"updates": [], "evaluations": {"0": report["initial_evaluation"]}}
            report["arms"][arm] = record
            for u, cohort in enumerate(schedule):
                episodes = [
                    Episode.start(m, s, seed + 1000 * u + i) for i, (m, s) in enumerate(cohort)
                ]
                rollout(episodes, backend, epsilon=epsilon)
                selected = selected_checkpoints(
                    episodes,
                    checkpoints,
                    random.Random(seed + 2000 * u),
                    strategy=checkpoint_selection,
                )
                if arm != "ordinary":
                    collect_pairs(
                        selected,
                        backend,
                        epsilon=epsilon,
                        seed=seed + 3000 * u,
                        coupling="shared" if arm == "paired_shared" else "independent",
                    )
                data = training_rows(selected, backend, critic, arm, epsilon)
                metrics = backend.update(data)
                critic.fit([r for e in episodes for r in e.records])
                atomic_json(
                    out / f"{arm}-update-{u + 1}.json",
                    {
                        "selected": [strip(r) for r in selected],
                        "coefficients": [r["coefficient"] for r in data],
                    },
                )
                branch_steps = sum(o["steps"] for r in selected for o in r.get("pair", {}).values())
                probabilities = [r["ask_probability"] for e in episodes for r in e.records]
                returns = [e.env.metrics()["utility"] for e in episodes]
                record["updates"].append(
                    {
                        "update": u + 1,
                        "rollout": summaries(episodes),
                        "optimizer": metrics,
                        "env_steps": sum(len(e.records) for e in episodes),
                        "branch_steps": branch_steps,
                        "mean_ask_probability": sum(probabilities) / len(probabilities),
                        "min_ask_probability": min(probabilities),
                        "max_ask_probability": max(probabilities),
                        "nonzero_coefficients": sum(abs(r["coefficient"]) > 1e-12 for r in data),
                        "episode_returns": returns,
                    }
                )
                if u + 1 == updates and hasattr(backend, "save"):
                    record["checkpoint"] = backend.save(f"gate-{seed}-{arm}-u{updates}")
                    save()
                if (u + 1) % eval_every == 0 or u + 1 == updates:
                    record["evaluations"][str(u + 1)] = evaluate(backend)
                record["scored_states"], record["trained_states"] = backend.scored, backend.trained
                if hasattr(backend, "scoring_tokens"):
                    record["scoring_tokens"] = backend.scoring_tokens
                    record["training_tokens"] = backend.training_tokens
                print(
                    json.dumps(
                        {
                            "arm": arm,
                            "update": u + 1,
                            "sampled": record["evaluations"]
                            .get(str(u + 1), {})
                            .get("sampled", {})
                            .get("summary", {})
                            .get("all"),
                            "rollout": record["updates"][-1]["rollout"]["all"],
                        }
                    ),
                    flush=True,
                )
                save()
            save()
        report["status"] = "success"
    except BaseException as error:
        report["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "errored"
        report["error_type"] = type(error).__name__
        save()
        raise
    save()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Local trajectories and cached Qwen tokenizer; no API",
    )
    parser.add_argument("--prompt-key", action="store_true")
    parser.add_argument("--updates", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--checkpoints", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--cap", type=float, default=6)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--train-instance-seed", type=int, default=3100)
    parser.add_argument("--eval-instance-seed", type=int, default=9100)
    parser.add_argument("--center", type=float, default=0)
    parser.add_argument("--temperature", type=float, default=1)
    parser.add_argument("--checkpoint-selection", choices=("uniform", "stage"), default="uniform")
    parser.add_argument("--sampled-eval-seeds", nargs="+", type=int)
    args = parser.parse_args()
    options = dict(
        updates=args.updates,
        batch_size=args.batch_size,
        checkpoints=args.checkpoints,
        seed=args.seed,
        arms=tuple(args.arms),
        eval_every=args.eval_every,
        train_instance_seed=args.train_instance_seed,
        eval_instance_seed=args.eval_instance_seed,
        center=args.center,
        temperature=args.temperature,
        checkpoint_selection=args.checkpoint_selection,
        sampled_eval_seeds=tuple(args.sampled_eval_seeds) if args.sampled_eval_seeds else None,
    )
    if min(args.updates, args.batch_size, args.checkpoints) < 1:
        parser.error("Training counts must be positive")
    if args.dry_run:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", local_files_only=True)
        guard = SpendingGuard(args.cap)
        report = run_comparison(
            args.out,
            lambda arm: TokenMeter(tokenizer, guard),
            guard=guard,
            backend_name="local_linear_token_meter",
            **options,
        )
    elif not args.live:
        report = run_comparison(args.out, lambda arm: LinearBackend(), **options)
    else:
        import tinker

        credential = (
            getpass.getpass("Tinker key (hidden): ")
            if args.prompt_key
            else os.environ.get("TINKER_API_KEY")
        )
        guard = SpendingGuard(args.cap)
        service = tinker.ServiceClient(**({"api_key": credential} if credential else {}))
        status = "errored"
        try:
            report = run_comparison(
                args.out,
                lambda arm: TinkerBackend(service, guard, args.seed, arm),
                guard=guard,
                backend_name="Qwen/Qwen3-8B (LoRA, constrained gate)",
                **options,
            )
            status = report["status"]
        finally:
            service.close(status).result()
            credential = None
    print(json.dumps({"status": report["status"], "arms": list(report["arms"])}))


if __name__ == "__main__":
    main()
