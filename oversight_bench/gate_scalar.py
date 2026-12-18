"""Rollout-matched scalar ASK-bias learning with frozen language-model weights."""

import argparse
import getpass
import json
import math
from pathlib import Path

from .gate_evaluation import verify_policy
from .gate_learning import LinearBackend
from .gate_pilot import CalibratedBackend, TinkerBackend, TokenMeter, run_comparison
from .migration_pilot import SpendingGuard
from .streaming import atomic_json


class ScalarBiasBackend:
    """Add temperature*b to raw logits so the calibrated policy adds exactly b.

    The existing calibration wrapper divides actor coefficients by temperature;
    multiplying them back here gives dJ/db. Adam changes this one scalar locally,
    never calling the frozen backend's optimizer. Each wrapper has independent
    parameters; wrappers may share the immutable base-score cache.
    """

    def __init__(self, frozen, *, temperature, learning_rate=0.1):
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Need a positive finite calibration temperature")
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("Need a positive finite scalar learning rate")
        self.frozen, self.temperature, self.learning_rate = frozen, temperature, learning_rate
        self.bias = self.first_moment = self.second_moment = 0.0
        self.version = self.scored = self.trained = self.scoring_tokens = self.training_tokens = 0

    def score(self, views):
        before_states = self.frozen.scored
        before_tokens = getattr(self.frozen, "scoring_tokens", 0)
        scores = self.frozen.score(views)
        self.scored += self.frozen.scored - before_states
        self.scoring_tokens += getattr(self.frozen, "scoring_tokens", 0) - before_tokens
        return [
            {
                **score,
                "logit": score["logit"] + self.temperature * self.bias,
                "version": self.version,
            }
            for score in scores
        ]

    def update(self, rows):
        if not rows or any(r["score"]["version"] != self.version for r in rows):
            raise ValueError("Scalar update needs current, nonempty gradient rows")
        gradient = self.temperature * sum(r["coefficient"] for r in rows)
        if not math.isfinite(gradient):
            raise ValueError("Nonfinite scalar gradient")
        # Match the existing Tinker optimizer's beta1, beta2, epsilon, and clip
        # norm. The learning rate is declared in calibrated-logit units.
        clipped = max(-1.0, min(1.0, gradient))
        self.first_moment = 0.9 * self.first_moment + 0.1 * clipped
        self.second_moment = 0.95 * self.second_moment + 0.05 * clipped * clipped
        self.version += 1
        m = self.first_moment / (1 - 0.9**self.version)
        v = self.second_moment / (1 - 0.95**self.version)
        self.bias += self.learning_rate * m / (math.sqrt(v) + 1e-12)
        self.trained += len(rows)
        return {
            "gradient": gradient,
            "clipped_gradient": clipped,
            "bias": self.bias,
            "learning_rate": self.learning_rate,
            "optimizer": "local scalar Adam ascent; frozen model weights",
            "training_tokens": 0,
        }

    def save(self, name):
        return {
            "kind": "scalar_bias_state",
            "name": name,
            "base_model": "Qwen/Qwen3-8B",
            "bias": self.bias,
            "version": self.version,
            "first_moment": self.first_moment,
            "second_moment": self.second_moment,
            "learning_rate": self.learning_rate,
            "temperature": self.temperature,
        }


def run(source, out, frozen, *, seeds, guard=None, learning_rate=0.1, verify=True):
    source, out = Path(source), Path(out)
    manifest = json.loads((source / "manifest.json").read_text())
    original = json.loads((source / "summary.json").read_text())
    if original["status"] != "success" or manifest["checkpoint_selection"] != "stage":
        raise ValueError("Need a completed stage-coverage reference")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Need distinct training seeds")
    train_seeds = {r["seed"] for r in manifest["train"]}
    test_seeds = {r["seed"] for r in manifest["development_eval"]}
    if len(train_seeds) != 1 or len(test_seeds) != 1:
        raise ValueError("This pilot expects one instance-generator seed per split")
    out.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running",
        "source_run": str(source.resolve()),
        "seeds": list(seeds),
        "parameterization": "frozen calibrated base logit + one trainable scalar bias",
        "optimizer": {
            "name": "Adam ascent",
            "learning_rate": learning_rate,
            "beta1": 0.9,
            "beta2": 0.95,
            "eps": 1e-12,
            "gradient_clip_norm": 1.0,
            "initial_bias": 0.0,
            "constraint": "unrestricted signed bias; no post-hoc grid selection",
        },
        "budget": "Same updates, episodes, checkpoints, and continuation rule per estimator; actual transition and model-token counts differ.",
        "cache": "Shared immutable frozen-model scores across arms and seeds; report incremental API scoring cost.",
        "runs": {},
    }

    def save():
        if guard is not None:
            report["spend"] = guard.report()
        atomic_json(out / "summary.json", report)

    try:
        save()
        report["restore_check"] = (
            verify_policy(
                CalibratedBackend(frozen, **manifest["calibration"]),
                original["initial_evaluation"],
                manifest["epsilon"],
            )
            if verify
            else {"skipped": "local surrogate"}
        )
        save()
        for seed in seeds:
            target = out / f"seed-{seed}"
            result = run_comparison(
                target,
                lambda arm: ScalarBiasBackend(
                    frozen,
                    temperature=manifest["calibration"]["temperature"],
                    learning_rate=learning_rate,
                ),
                updates=manifest["updates"],
                batch_size=manifest["batch_size"],
                checkpoints=manifest["checkpoints_per_episode"],
                seed=seed,
                epsilon=manifest["epsilon"],
                guard=guard,
                backend_name="Frozen Qwen plus local scalar Adam; no model-weight updates"
                if verify
                else "Local surrogate scalar-bias control",
                arms=("ordinary", "paired_shared"),
                eval_every=manifest["updates"],
                train_instance_seed=next(iter(train_seeds)),
                eval_instance_seed=next(iter(test_seeds)),
                checkpoint_selection="stage",
                sampled_eval_seeds=tuple(manifest["sampled_eval_seeds"]),
                **manifest["calibration"],
            )
            child = json.loads((target / "manifest.json").read_text())
            for field in ("train", "development_eval"):
                if child[field] != manifest[field]:
                    raise ValueError("Scalar control must use identical task instances")
            if verify:
                # Episode metadata/RNG values in greedy evaluation depend on the
                # training seed; compare outcomes, not full trace serialization.
                for mode in ("sampled", "greedy"):
                    if (
                        result["initial_evaluation"][mode]["summary"]
                        != original["initial_evaluation"][mode]["summary"]
                    ):
                        raise ValueError("Initial scalar policy differs from the RL reference")
            report["runs"][str(seed)] = {
                "path": str(target.resolve()),
                "status": result["status"],
                "biases": {a: r["checkpoint"]["bias"] for a, r in result["arms"].items()},
            }
            save()
        report["status"] = "success"
    except BaseException as error:
        report["status"] = "errored"
        report["error_type"] = type(error).__name__
        raise
    finally:
        if hasattr(frozen, "cache"):
            atomic_json(out / "frozen-score-cache.json", frozen.cache)
        save()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[20261209, 20261309, 20261409])
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--cap", type=float, default=4)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    parser.add_argument("--prompt-key", action="store_true")
    args = parser.parse_args()
    guard = SpendingGuard(args.cap)
    options = dict(seeds=tuple(args.seeds), learning_rate=args.learning_rate)
    if args.live:
        import tinker

        credential = getpass.getpass("Tinker key (hidden): ") if args.prompt_key else None
        service = tinker.ServiceClient(**({"api_key": credential} if credential else {}))
        credential = None
        status = "errored"
        try:
            manifest = json.loads((args.source_run / "manifest.json").read_text())
            raw = TinkerBackend(service, guard, manifest["seed"], "frozen-scalar-control")
            report = run(args.source_run, args.out, raw, guard=guard, **options)
            status = report["status"]
        finally:
            service.close(status).result()
    elif args.dry_run:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", local_files_only=True)
        report = run(
            args.source_run,
            args.out,
            TokenMeter(tokenizer, guard),
            guard=guard,
            verify=False,
            **options,
        )
    else:
        report = run(args.source_run, args.out, LinearBackend(), verify=False, **options)
    print(json.dumps({"status": report["status"], "seeds": report["seeds"]}))


if __name__ == "__main__":
    main()
