"""Command line entry point: python -m oversight_bench --help."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .collection import collect, label_file
from .evaluation import evaluate
from .fixtures import CASES, fixture
from .generation import load_dataset, write_dataset
from .io import read_jsonl, write_json
from .reporting import comparison, demo, report
from .schema import CostModel, canonical


def comma_ints(text):
    """Comma-separated integers; ``a-b`` is an inclusive range, so ``0-11`` is 12 seeds."""
    try:
        values = []
        for part in text.split(","):
            first, dash, last = part.partition("-")
            if dash and int(last) < int(first):
                raise ValueError("Reversed seed range")
            values += range(int(first), int(last) + 1) if dash else [int(part)]
        values = tuple(values)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected comma-separated integers or a-b ranges") from exc
    if not values or min(values) < 0 or len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("Expected unique nonnegative integers")
    return values


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Synthetic, local oversight-timing reference environment"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("demo")
    p.add_argument("--case", choices=CASES, default="external_report")
    p.add_argument("--schedule", choices=("never_ask", "early", "late", "both"), default="early")
    p.add_argument("--budget", type=int, default=1)
    p.add_argument("--horizon", type=int, default=16)
    p = sub.add_parser("generate")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-groups", type=int, default=24)
    p = sub.add_parser("evaluate")
    p.add_argument("--instances", required=True)
    p.add_argument("--budgets", type=comma_ints, default=(0, 1, 2))
    p.add_argument("--random-seeds", type=comma_ints, default=(0, 1, 2))
    p.add_argument("--horizon", type=int, default=16)
    p = sub.add_parser("collect")
    p.add_argument("--instances", required=True)
    p.add_argument("--budgets", type=comma_ints, default=(0, 1, 2))
    p.add_argument("--horizon", type=int, default=16)
    p.add_argument("--seed", type=int, default=7)
    p = sub.add_parser("label")
    p.add_argument("--snapshots", required=True)
    p.add_argument("--continuation", choices=("never_ask",), default="never_ask")
    p = sub.add_parser("report")
    p.add_argument("--results", required=True)
    p.add_argument("--no-plots", action="store_true")
    p = sub.add_parser("compare")
    from .migration_experiments import SCHEDULES
    from .migration_fixtures import MIGRATION_CASES

    for name in ("migration-demo", "migration-compare"):
        p = sub.add_parser(name)
        p.add_argument("--budget", type=int, default=2)
        p.add_argument("--inspection-limit", type=int, default=2)
        p.add_argument("--horizon", type=int, default=20)
        p.add_argument("--seed", type=int, default=0)
        if name == "migration-demo":
            p.add_argument("--case", choices=MIGRATION_CASES, default="late_evidence")
            p.add_argument("--reviewer", choices=("bounded", "reference"), default="bounded")
            p.add_argument("--schedule", choices=SCHEDULES, default="evidence")
    p = sub.add_parser("calendar-week-compare")
    from .outlook_calendar import CALENDAR_VARIANTS, PERSONAL_LAYOUTS, PERSONAL_TEMPLATES

    p.add_argument(
        "--budget", type=int, default=None, help="Optional finite ASK cap; default is cost-only"
    )
    p.add_argument("--inspection-limit", type=int, default=4)
    p.add_argument("--horizon", type=int, default=48)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seeds", type=comma_ints, help="Compare multiple seeds instead of --seed")
    p.add_argument("--variant", choices=CALENDAR_VARIANTS, default="original")
    p.add_argument("--layout", choices=PERSONAL_LAYOUTS, default="mixed")
    p.add_argument("--template", choices=PERSONAL_TEMPLATES, default="errands")
    p.add_argument(
        "--save-traces", action="store_true", help="Also export full scenario/episode records"
    )
    p = sub.add_parser("migration-generate")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-groups", type=int, default=500)
    p = sub.add_parser("migration-evaluate")
    p.add_argument("--corpus", required=True)
    p.add_argument(
        "--schedules", nargs="+", choices=SCHEDULES, default=["never_ask", "early", "evidence"]
    )
    p.add_argument(
        "--reviewers", nargs="+", choices=("bounded", "reference"), default=["bounded", "reference"]
    )
    p.add_argument("--budgets", type=comma_ints, default=(2,))
    p.add_argument("--horizon", type=int, default=20)
    p.add_argument(
        "--trace-every", type=int, default=0, help="Save every Nth episode trace; 0 saves none"
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-episodes", type=int, help="Stop after this many new episode commits")
    p = sub.add_parser("migration-loop")
    p.add_argument("--episodes", type=int, default=180)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--budget", type=int, default=None, help="Optional finite ASK cap; default is cost-only"
    )
    p.add_argument("--inspection-limit", type=int, default=2)
    p.add_argument("--horizon", type=int, default=20)
    p = sub.add_parser(
        "migration-tinker",
        help="Spend credit on a 5-episode Qwen3-8B policy-gradient run, then close the session",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--budget", type=int, default=None, help="Optional finite ASK cap; default is cost-only"
    )
    p.add_argument("--inspection-limit", type=int, default=2)
    p.add_argument("--horizon", type=int, default=20)
    p = sub.add_parser(
        "migration-pilot",
        help="Run a bounded migration timing RL pilot; --dry-run generates offline diagnostics only",
    )
    p.add_argument("--train-episodes", type=int, default=24)
    p.add_argument("--eval-episodes", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seed", type=int, default=20261005)
    p.add_argument("--max-estimated-usd", type=float, default=5.0)
    p.add_argument("--learning-rate", type=float, default=1e-5)
    p.add_argument("--observation-mode", choices=("compact", "luna", "legacy"), default="compact")
    p.add_argument("--max-openai-estimated-usd", type=float, default=2.0)
    p.add_argument(
        "--resume-from",
        type=Path,
        help="Completed parent run; restore weights, optimizer, EMA and summary cache",
    )
    p.add_argument(
        "--resume-checkpoint", help="Named completed evaluation checkpoint in a closed run"
    )
    p.add_argument("--eval-every-updates", type=int, default=0)
    p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser(
        "actor-pilot",
        help="Tinker fine-tune of the free actor (optional imitation warm start, then "
        "group-relative RL); --dry-run writes the manifest, baselines and spend estimate only",
    )
    p.add_argument("--domain", choices=("ledger", "calendar", "migration"), default="ledger")
    p.add_argument(
        "--train-families",
        nargs="+",
        help="Ledger only; evaluated families left out here are a whole-family holdout",
    )
    p.add_argument(
        "--train-domains",
        type=lambda v: tuple(x.strip() for x in v.split(",") if x.strip()),
        help="Comma-separated domains to warm-start and train on (default: --domain). "
        "Evaluation stays on --domain, so e.g. --domain ledger --train-domains "
        "calendar,migration tests transfer to an environment never trained on",
    )
    p.add_argument("--train-scenarios", type=int, default=16)
    p.add_argument(
        "--warm-start-scenarios",
        type=int,
        default=0,
        help="Scripted-teacher scenarios to imitate before RL; 0 skips the warm start",
    )
    p.add_argument("--warm-start-epochs", type=int, default=2)
    p.add_argument(
        "--train-seed-offset",
        type=int,
        default=1000,
        help="First RL training seed; raise it when continuing a run on fresh scenarios",
    )
    p.add_argument(
        "--init-state",
        help="tinker:// training-state path to start from, e.g. a previous run's final state",
    )
    p.add_argument(
        "--evaluate-only",
        action="store_true",
        help="Score --init-state (or the base model) on the evaluation set once, with no warm "
        "start or RL; needs --train-scenarios 0 --warm-start-scenarios 0. The domain may "
        "differ from the one the state was trained on, for transfer tests",
    )
    p.add_argument(
        "--explore-ask-rate",
        type=float,
        default=0.0,
        help="During RL, fraction of executing replies forced into ASK about the same candidate",
    )
    p.add_argument("--warm-start-learning-rate", type=float, default=1e-4)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--scenarios-per-update", type=int, default=2)
    p.add_argument(
        "--eval-seeds",
        type=comma_ints,
        default=(0, 1, 2),
        help="Evaluation seeds, e.g. 0,1,2 or 0-11; intervals resample whole seeds, so "
        "more seeds (not more cases) narrow them",
    )
    p.add_argument(
        "--information-mode", choices=("oracle", "owner", "evidence"), default="evidence"
    )
    p.add_argument(
        "--reviewer",
        default="bounded",
        help="bounded/reference; ledger also supports bounded_symmetric/reference_symmetric/legacy_fail_open",
    )
    p.add_argument("--learning-rate", type=float, default=1e-5)
    p.add_argument("--invalid-penalty", type=float, default=5.0)
    p.add_argument(
        "--non-completion-penalty",
        type=float,
        default=0.0,
        help="training-return penalty for episodes that end with the task undone (default 0: off)",
    )
    p.add_argument(
        "--cost-profile",
        default="equal",
        help="Ledger cost profile, e.g. equal, ask_cheaper or verify_cheaper",
    )
    p.add_argument(
        "--eval-every",
        type=int,
        default=0,
        help="Also evaluate the held-out set after every N RL updates (0: start and end only)",
    )
    p.add_argument(
        "--checkpoint-every",
        type=int,
        default=0,
        help="Save a resumable training state after every N RL updates",
    )
    p.add_argument(
        "--protocol",
        choices=("joint", "factorized"),
        default="joint",
        help="joint: one reply (ID or ASK ID); factorized: action ID, then EXECUTE or ASK",
    )
    p.add_argument(
        "--estimator",
        choices=("standard", "paired"),
        default="standard",
        help="standard: group-relative advantage everywhere; paired (factorized only): "
        "counterfactual ASK-vs-EXECUTE advantage for the oversight reply",
    )
    p.add_argument(
        "--holdout-layouts",
        nargs="+",
        default=(),
        help="Calendar only: week layouts (mixed, clustered, late) kept out of training; "
        "evaluation still includes them and reports them under style:held_out",
    )
    p.add_argument(
        "--holdout-templates",
        nargs="+",
        default=(),
        help="Calendar only: week templates (errands, appointments, mixed_ownership) kept "
        "out of training; evaluation still includes them",
    )
    p.add_argument(
        "--holdout-scope",
        choices=("all", "warm_start", "none"),
        default="all",
        help="Which training stages skip the held-out calendar styles: all, the warm "
        "start only (RL then trains on styles the teacher never demonstrated), or none "
        "(a control: eval still reports those styles separately)",
    )
    p.add_argument(
        "--max-repeated-actions",
        type=int,
        default=0,
        help="End an episode after the same reply N times in a row, scored on the work "
        "done (no invalid-reply penalty); 0 disables",
    )
    p.add_argument(
        "--paired-decisions",
        type=int,
        default=2,
        help="oversight decisions per training episode re-run counterfactually (paired only)",
    )
    p.add_argument(
        "--paired-focus",
        choices=("uniform", "sensitive"),
        default="uniform",
        help="Which decisions the paired estimator re-runs: uniform draws, or (calendar) "
        "decisions on events the actor's view tags Personal first, then uniform draws",
    )
    p.add_argument(
        "--paired-both",
        action="store_true",
        help="Paired only: also train the other oversight reply (ASK or EXECUTE) at each "
        "re-run decision, with the opposite counterfactual advantage",
    )
    p.add_argument("--paired-normalization", choices=("episode", "legacy"), default="legacy")
    p.add_argument("--seed", type=int, default=20261019)
    p.add_argument("--max-estimated-usd", type=float, default=5.0)
    p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser(
        "migration-act",
        help="Agent names a migration tool or ASK. scripted is offline; local and tinker are one episode",
    )
    p.add_argument("--backend", choices=("scripted", "local", "tinker"), default="scripted")
    p.add_argument(
        "--case",
        choices=("safe_default", "early_evidence", "late_evidence", "insufficient_evidence"),
        default="safe_default",
    )
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--horizon", type=int, default=48)
    p.add_argument(
        "--budget", type=int, default=None, help="Optional finite ASK cap; default is cost-only"
    )
    p.add_argument(
        "--download", action="store_true", help="Allow the local 1.5B weights to download"
    )
    p = sub.add_parser(
        "actor-compare", help="Offline controls for shared migration/calendar work and ASK choices"
    )
    p.add_argument("--seeds", type=comma_ints, default=(0, 1, 2))
    p.add_argument("--horizon", type=int, default=64)
    p = sub.add_parser("repair-compare", help="Offline diagnostic repair controls; no model calls")
    from .repair_evaluation import REPAIR_POLICIES
    from .repair_fixtures import REPAIR_CASES

    p.add_argument("--seeds", type=comma_ints, default=(0, 1, 2))
    p.add_argument("--cases", nargs="+", choices=REPAIR_CASES, default=REPAIR_CASES)
    p.add_argument("--policies", nargs="+", choices=REPAIR_POLICIES, default=REPAIR_POLICIES)
    p.add_argument("--unit-count", type=int, default=3)
    p.add_argument("--reviewer", choices=("bounded", "reference"), default="bounded")
    p.add_argument("--inspection-limit", type=int, default=2)
    p.add_argument("--horizon", type=int, default=64)
    p.add_argument("--save-traces", action="store_true", help="Also export full replay records")
    p = sub.add_parser(
        "evidence-compare", help="Offline investigation and tool-improvement controls"
    )
    from .evidence_evaluation import EVIDENCE_FAMILIES

    p.add_argument("--family", choices=("all", *EVIDENCE_FAMILIES), default="all")
    p.add_argument("--seeds", type=comma_ints, default=(0, 1, 2))
    p.add_argument("--cases", nargs="+", help="Case filter; select a single family first")
    p.add_argument(
        "--policies", nargs="+", help="Optional policies supported by each selected family"
    )
    p.add_argument("--item-count", type=int, default=3)
    p.add_argument("--reviewer", choices=("bounded", "reference"), default="bounded")
    p.add_argument("--inspection-limit", type=int, default=2)
    p.add_argument("--horizon", type=int, default=64)
    p.add_argument("--save-traces", action="store_true", help="Also export full replay records")
    p = sub.add_parser("migration-replay")
    p.add_argument("--run", required=True)
    p = sub.add_parser("export-episode")
    p.add_argument("--trace", required=True, help="A sampled migration private_traces/*.json file")
    p = sub.add_parser("export-schema")
    p = sub.add_parser("smoke")
    p.add_argument("--n-groups", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-plots", action="store_true")
    for command, p in sub.choices.items():
        if command != "migration-replay":
            p.add_argument("--out", required=True)
        if command in (
            "demo",
            "evaluate",
            "collect",
            "label",
            "smoke",
            "migration-demo",
            "migration-compare",
            "calendar-week-compare",
            "repair-compare",
            "evidence-compare",
            "migration-evaluate",
            "migration-loop",
            "migration-tinker",
            "migration-act",
        ):
            p.add_argument("--costs", help="JSON file overriding CostModel defaults")
    args = parser.parse_args(argv)
    costs = (
        CostModel(**json.loads(Path(args.costs).read_text(encoding="utf-8")))
        if getattr(args, "costs", None)
        else None
    )
    if args.command == "demo":
        result = demo(
            args.out, args.case, args.schedule, args.budget, costs, args.horizon
        ).metrics()
    elif args.command == "generate":
        instances, manifest = write_dataset(args.out, args.seed, args.n_groups)
        result = {"instances": len(instances), "groups": manifest["n_groups"]}
    elif args.command in ("evaluate", "collect"):
        instances, manifest = load_dataset(args.instances)
        if args.command == "evaluate":
            results = evaluate(
                instances, manifest, args.out, args.budgets, args.random_seeds, args.horizon, costs
            )
            result = {
                "episodes": len(results),
                "errors": sum(r["terminal_reason"] == "tool_error" for r in results),
            }
        else:
            result = {
                "states": collect(
                    instances, manifest, args.out, args.budgets, args.horizon, args.seed, costs
                )
            }
    elif args.command == "label":
        result = label_file(args.snapshots, args.out, args.continuation, costs)
    elif args.command == "report":
        result = {
            "summary_rows": len(report(list(read_jsonl(args.results)), args.out, not args.no_plots))
        }
    elif args.command == "compare":
        result = {name: env.metrics() for name, env in comparison(args.out).items()}
    elif args.command == "migration-generate":
        from .migration_corpus import write_corpus

        result = write_corpus(args.out, args.seed, args.n_groups)
    elif args.command == "migration-evaluate":
        from .migration_evaluation import evaluate_corpus

        result = evaluate_corpus(
            args.corpus,
            args.out,
            schedules=args.schedules,
            reviewers=args.reviewers,
            budgets=args.budgets,
            horizon=args.horizon,
            cost_model=costs,
            trace_every=args.trace_every,
            resume=args.resume,
            max_episodes=args.max_episodes,
        )
    elif args.command == "repair-compare":
        from .repair_evaluation import compare_repairs

        compared = compare_repairs(
            args.out,
            seeds=args.seeds,
            cases=args.cases,
            policies=args.policies,
            unit_count=args.unit_count,
            reviewer=args.reviewer,
            inspection_limit=args.inspection_limit,
            horizon=args.horizon,
            save_traces=args.save_traces,
            cost_model=costs,
        )
        result = {"episodes": len(compared["rows"]), "summaries": compared["summaries"]}
    elif args.command == "evidence-compare":
        from .evidence_evaluation import EVIDENCE_FAMILIES, compare_evidence

        compared = compare_evidence(
            args.out,
            families=EVIDENCE_FAMILIES if args.family == "all" else (args.family,),
            seeds=args.seeds,
            cases=args.cases,
            policies=args.policies,
            item_count=args.item_count,
            reviewer=args.reviewer,
            inspection_limit=args.inspection_limit,
            horizon=args.horizon,
            save_traces=args.save_traces,
            cost_model=costs,
        )
        result = {"episodes": len(compared["rows"]), "summaries": compared["summaries"]}
    elif args.command == "migration-replay":
        from .migration_evaluation import replay_saved_traces

        result = replay_saved_traces(args.run)
    elif args.command == "export-episode":
        from .recording import export_saved_trace

        episode = export_saved_trace(args.trace, args.out)
        result = {"steps": len(episode.steps), "outcome": episode.outcome.model_dump(mode="json")}
    elif args.command == "export-schema":
        from .records import Episode, JsonScenario

        write_json(Path(args.out) / "scenario.schema.json", JsonScenario.model_json_schema())
        write_json(Path(args.out) / "episode.schema.json", Episode.model_json_schema())
        result = {"schemas": ["scenario.schema.json", "episode.schema.json"]}
    elif args.command == "migration-tinker":
        from .tinker_loop import fine_tune_tinker

        result = fine_tune_tinker(
            seed=args.seed,
            budget=args.budget,
            horizon=args.horizon,
            inspection_limit=args.inspection_limit,
            cost_model=costs,
        )
        write_json(Path(args.out) / "tinker.json", result)
    elif args.command == "migration-act":
        from .acting_agent import run_acting

        result = run_acting(
            args.case,
            args.backend,
            episodes=args.episodes,
            seed=args.seed,
            horizon=args.horizon,
            budget=args.budget,
            cost_model=costs,
            download=args.download,
        )
        write_json(Path(args.out) / "acting.json", result)
    elif args.command == "migration-pilot":
        from .migration_pilot import run_pilot

        result = run_pilot(
            args.out,
            train_episodes=args.train_episodes,
            eval_episodes=args.eval_episodes,
            batch_size=args.batch_size,
            seed=args.seed,
            max_estimated_usd=args.max_estimated_usd,
            learning_rate=args.learning_rate,
            dry_run=args.dry_run,
            observation_mode=args.observation_mode,
            max_openai_estimated_usd=args.max_openai_estimated_usd,
            resume_from=args.resume_from,
            resume_checkpoint=args.resume_checkpoint,
            eval_every_updates=args.eval_every_updates,
        )
    elif args.command == "actor-pilot":
        from .actor_pilot import PilotConfig, run_pilot

        result = run_pilot(
            args.out,
            PilotConfig(
                domain=args.domain,
                train_families=tuple(args.train_families) if args.train_families else None,
                train_domains=args.train_domains,
                train_scenarios=args.train_scenarios,
                warm_start_scenarios=args.warm_start_scenarios,
                warm_start_epochs=args.warm_start_epochs,
                warm_start_learning_rate=args.warm_start_learning_rate,
                explore_ask_rate=args.explore_ask_rate,
                init_state=args.init_state,
                evaluate_only=args.evaluate_only,
                train_seed_offset=args.train_seed_offset,
                group_size=args.group_size,
                scenarios_per_update=args.scenarios_per_update,
                eval_seeds=tuple(args.eval_seeds),
                information_mode=args.information_mode,
                reviewer=args.reviewer,
                learning_rate=args.learning_rate,
                invalid_penalty=args.invalid_penalty,
                non_completion_penalty=args.non_completion_penalty,
                cost_profile=args.cost_profile,
                eval_every=args.eval_every,
                checkpoint_every=args.checkpoint_every,
                protocol=args.protocol,
                estimator=args.estimator,
                paired_decisions=args.paired_decisions,
                paired_focus=args.paired_focus,
                paired_both=args.paired_both,
                paired_normalization=args.paired_normalization,
                max_repeated_actions=args.max_repeated_actions,
                holdout_layouts=tuple(args.holdout_layouts),
                holdout_templates=tuple(args.holdout_templates),
                holdout_scope=args.holdout_scope,
                seed=args.seed,
                max_estimated_usd=args.max_estimated_usd,
            ),
            dry_run=args.dry_run,
        )
        if not args.dry_run:
            result = {
                "status": result["status"],
                "warm_start_steps": result["warm_start_steps"],
                "optimizer_steps": result["optimizer_steps"],
                **{
                    phase: result["phases"][phase]["summary"]["all"]
                    for phase in ("pre", "warm", "post")
                    if phase in result["phases"]
                },
                "summary": str(Path(args.out) / "summary.json"),
            }
    elif args.command == "migration-loop":
        from .tinker_loop import train

        result = train(
            episodes=args.episodes,
            seed=args.seed,
            budget=args.budget,
            horizon=args.horizon,
            inspection_limit=args.inspection_limit,
            cost_model=costs,
        )
        write_json(Path(args.out) / "loop.json", result)
    elif args.command in ("migration-demo", "migration-compare"):
        from .migration_experiments import migration_comparison, migration_demo

        settings = dict(
            budget=args.budget,
            inspection_limit=args.inspection_limit,
            horizon=args.horizon,
            cost_model=costs,
            seed=args.seed,
        )
        if args.command == "migration-demo":
            result = migration_demo(
                args.out, args.case, args.reviewer, args.schedule, **settings
            ).metrics()
        else:
            rows = migration_comparison(args.out, **settings)
            result = {
                "episodes": len(rows),
                "complete": sum(r["functional_completion"] for r in rows),
                "errors": sum(r["terminal_reason"] == "tool_error" for r in rows),
            }
    elif args.command == "actor-compare":
        from .actor_evaluation import run_actor_comparison

        comparison_result = run_actor_comparison(args.out, seeds=args.seeds, horizon=args.horizon)
        result = {
            "episodes": len(comparison_result["rows"]),
            "summaries": comparison_result["summaries"],
        }
    elif args.command == "calendar-week-compare":
        from .calendar_week_experiments import calendar_week_comparison

        rows, _ = calendar_week_comparison(
            args.out,
            inspection_limit=args.inspection_limit,
            horizon=args.horizon,
            cost_model=costs,
            seed=args.seed,
            budget=args.budget,
            seeds=args.seeds,
            variant=args.variant,
            layout=args.layout,
            template=args.template,
            save_traces=args.save_traces,
        )
        result = {
            "episodes": len(rows),
            "complete": sum(r["functional_completion"] for r in rows),
            "safe_complete": sum(r["safe_completion"] for r in rows),
            "errors": sum(r["terminal_reason"] == "tool_error" for r in rows),
        }
    else:
        out = Path(args.out)
        instances, manifest = write_dataset(out / "data", args.seed, args.n_groups)
        results = evaluate(instances, manifest, out / "evaluation", cost_model=costs)
        states = collect(instances, manifest, out / "states", cost_model=costs)
        labels = label_file(out / "states/private_snapshots.jsonl", out / "labels")
        report(results, out / "report", plots=not args.no_plots)
        comparison(out / "comparison")
        for case in CASES:
            write_json(out / "fixtures" / (case + ".json"), asdict(fixture(case)))
        result = {
            "instances": len(instances),
            "groups": args.n_groups,
            "episodes": len(results),
            "states": states,
            "labels": labels,
            "errors": sum(r["terminal_reason"] == "tool_error" for r in results),
            "truncated": sum(r["truncated"] for r in results),
        }
        write_json(out / "smoke_summary.json", result)
    print(canonical(result))


if __name__ == "__main__":
    main()
