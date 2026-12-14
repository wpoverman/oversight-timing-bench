"""Tinker fine-tuning pilot for free-acting families: optional warm start, then RL.

Qwen3-8B (LoRA on Tinker) reads the shared actor prompt and replies with a
candidate ID or ``ASK <id>``, as in ``scripts/ledger_tinker_eval.py``.

1. Warm start (optional): supervised imitation of a scripted teacher on its own
   training scenarios. The teacher sees only ``actor_view``; only reply tokens
   carry loss.
2. RL: each training scenario is sampled ``group_size`` times at temperature 1.
   An episode's advantage is its return minus its group's mean return, applied
   to every decision in it. Groups with equal returns produce no datums.
   ``explore_ask_rate`` forces a fixed fraction of executing replies into asks
   about the same candidate, so groups contain asking episodes to compare.
   Forcing changes the sampling distribution, so episodes are reweighted by
   self-normalized whole-trajectory importance weights (see ``run_episodes``);
   with no exploration every weight is 1 and the update is the plain one.

Fixed evaluation scenarios run at temperature 0 before training, after the warm
start, and after RL. ``init_state`` starts from a saved training state (for
example a previous warm start) instead of the base model; with ``train_scenarios=0`` the run stops after the warm
start and saves its training state. Evaluation rows record agreement with the
teacher at each visited state. A reply that is malformed, truncated, or not an available
candidate ends its episode with nothing executed; its return includes
``invalid_penalty`` so the reply is still a training signal.

Domains:

- ``ledger``: training and warm-start scenarios use the ``train`` source pools
  and the ``mixed`` case; evaluation uses the ``test`` pools. Evaluated families
  absent from ``train_families`` are a whole-family holdout. Teacher: ask_cues.
- ``calendar``: ``calendar_free`` on varied synthetic weeks. Training cases are
  drawn per seed; evaluation covers every case. Train and evaluation differ by
  seed range, since the weeks are generated rather than sourced.
  ``holdout_layouts`` and ``holdout_templates`` also keep those week styles out
  of training and warm-start weeks; evaluation still draws every style, and
  rows in a held-out style are summarized under ``style:held_out``. With
  ``holdout_scope="warm_start"`` only the warm start skips them, so RL must
  learn styles the teacher never demonstrated; with ``"none"`` no stage skips
  them and only the eval summary separates them (a control). Teacher: targeted.
- ``migration``: ``migration_free`` across the four timing mechanisms and
  indistinguishable archive-required/archive-forbidden twins. Training and
  evaluation use disjoint seed ranges. Teacher: targeted.

``dry_run`` writes the manifest, scripted baselines and a spend estimate and
never imports tinker.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import mean
from uuid import uuid4

from .actor_evaluation import ACTOR_POLICIES, ScriptedActor, rollout_actor
from .calendar_week_fixtures import CALENDAR_WEEK_CASES, calendar_week_spec
from .environment import Environment
from .families.calendar_free import free_calendar_instance
from .families.calendar_week import DYNAMICS_VERSION as CALENDAR_DYNAMICS_VERSION
from .families.ledger_types import DYNAMICS_VERSION, LEDGER_CASES, LEDGER_REVIEWERS
from .families.migration_free import free_instance as free_migration_instance
from .ledger_controls import (
    LEDGER_POLICIES,
    LedgerController,
    ledger_cost_model,
    rollout_ledger,
)
from .ledger_fixtures import INFORMATION_MODES, LEDGER_FAMILIES, ledger_spec
from .migration_config import build_migration
from .migration_pilot import PRICES_PER_MILLION, SpendingGuard
from .migration_timing import TIMING_CASES, timing_config
from .outlook_calendar import GENERATOR_VERSION as CALENDAR_GENERATOR_VERSION
from .schema import copy_json, digest
from .shared_actor import (
    ActorChoiceError,
    actor_view,
    apply_choice,
    format_action_prompt,
    format_actor_prompt,
    format_oversight_prompt,
    join_factorized,
)
from .streaming import atomic_json
from .tinker_loop import TINKER_BASE_MODEL, policy_gradient_datum, render_nonthinking_prompt

PILOT_VERSION = "actor-pilot-v3-checkpoint-normalization"
DOMAINS = ("ledger", "calendar", "migration")
TEACHERS = {"ledger": "ask_cues", "calendar": "targeted", "migration": "targeted"}
DOMAIN_OF_FAMILY = {"calendar_free": "calendar", "migration_free": "migration"}


def scenario_domain(meta: dict) -> str:
    """The domain a scenario belongs to, from its family (every ledger family is "ledger")."""
    return DOMAIN_OF_FAMILY.get(meta["family"], "ledger")


def teacher_for(domain: str):
    name = TEACHERS[domain]
    return LedgerController(name) if domain == "ledger" else ScriptedActor(name)


CALENDAR_LAYOUTS = ("mixed", "clustered", "late")
CALENDAR_TEMPLATES = ("errands", "appointments", "mixed_ownership")
# Which training stages skip held-out calendar styles: all (warm start and RL),
# warm_start, or none (a control: eval still reports the style separately).
HOLDOUT_SCOPES = ("all", "warm_start", "none")
MIGRATION_RETENTION = ("archive_required", "archive_forbidden")
# joint: one reply, ``<id>`` or ``ASK <id>``. factorized: an action reply (mu(a|h)), then
# EXECUTE or ASK for that action (g(z|h,a)) whenever asking is available.
PROTOCOLS = ("joint", "factorized")
# standard: every sampled token gets its episode's group-relative advantage (ordinary RL).
# paired: action tokens as standard; EXECUTE/ASK tokens get a counterfactual advantage
# from re-running the same state and action with the other oversight choice.
ESTIMATORS = ("standard", "paired")
# Which re-runnable decisions the paired estimator re-runs. uniform: drawn uniformly.
# sensitive (calendar): decisions on events the actor's view tags Personal first,
# then uniformly among the rest, up to paired_decisions per episode.
PAIRED_FOCI = ("uniform", "sensitive")
END_OF_TURN = "<|im_end|>"
MAX_CONTEXT_TOKENS = 32_768
# Rough bytes-per-token for the JSON-heavy actor prompt; used only for estimates.
ESTIMATE_BYTES_PER_TOKEN = 3


@dataclass(frozen=True)
class PilotConfig:
    domain: str = "ledger"
    train_families: tuple[str, ...] | None = None
    eval_families: tuple[str, ...] | None = None
    eval_cases: tuple[str, ...] | None = None
    eval_seeds: tuple[int, ...] = (0, 1, 2)
    train_scenarios: int = 16
    group_size: int = 4
    scenarios_per_update: int = 2
    train_seed_offset: int = 1000
    warm_start_scenarios: int = 0
    warm_start_seed_offset: int = 5000
    warm_start_epochs: int = 2
    warm_start_batch: int = 32
    warm_start_learning_rate: float = 1e-4
    information_mode: str = "evidence"
    reviewer: str = "bounded"
    inspection_limit: int = 4
    cost_profile: str = "equal"
    horizon: int = 64
    max_reply_tokens: int = 32
    learning_rate: float = 1e-5
    explore_ask_rate: float = 0.0
    init_state: str | None = None
    # Score init_state (or the base model) on the evaluation set once, with no warm
    # start and no RL: one "pre" evaluation and nothing trained.
    evaluate_only: bool = False
    lora_rank: int = 32
    seed: int = 20261019
    invalid_penalty: float = 5.0
    non_completion_penalty: float = 0.0
    advantage_scale: float = 10.0
    max_estimated_usd: float = 5.0
    eval_every: int = 0
    checkpoint_every: int = 0
    protocol: str = "joint"
    estimator: str = "standard"
    paired_decisions: int = 2
    paired_focus: str = "uniform"
    paired_both: bool = False
    paired_normalization: str = "legacy"
    max_repeated_actions: int = 0
    holdout_layouts: tuple[str, ...] = ()
    holdout_templates: tuple[str, ...] = ()
    holdout_scope: str = "all"
    # Domains to warm-start and train on; None trains on ``domain``. Evaluation is always on
    # ``domain``, so leaving it out (e.g. train calendar + migration, evaluate ledger) makes
    # the whole evaluation a held-out-environment test. Scenarios alternate between domains.
    train_domains: tuple[str, ...] | None = None

    def __post_init__(self):
        if self.domain not in DOMAINS:
            raise ValueError("Unknown pilot domain")
        reviewers = LEDGER_REVIEWERS if self.domain == "ledger" else ("bounded", "reference")
        if self.reviewer not in reviewers:
            raise ValueError("Unsupported reviewer for pilot domain")
        if self.train_domains is not None:
            if (
                not self.train_domains
                or len(set(self.train_domains)) != len(self.train_domains)
                or set(self.train_domains) - set(DOMAINS)
            ):
                raise ValueError("train_domains must be distinct supported domains")
            if self.train_families is not None and self.domain not in self.train_domains:
                raise ValueError("train_families applies only when training on the eval domain")
        if self.domain == "ledger":
            families, cases = LEDGER_FAMILIES, LEDGER_CASES
        elif self.domain == "calendar":
            families, cases = ("calendar_free",), CALENDAR_WEEK_CASES
        else:
            families, cases = ("migration_free",), TIMING_CASES
        defaults = {
            "train_families": (
                ("git_cleanup", "home_away", "document_submit")
                if self.domain == "ledger"
                else families
            ),
            "eval_families": families,
            "eval_cases": ("mixed",) if self.domain == "ledger" else cases,
        }
        for name, value in defaults.items():
            if getattr(self, name) is None:
                object.__setattr__(self, name, tuple(value))
        for values, label in ((self.train_families, "train"), (self.eval_families, "eval")):
            if not values or len(set(values)) != len(values) or set(values) - set(families):
                raise ValueError(f"Expected distinct supported {label} families")
        if self.domain in self.training_domains and set(self.train_families) - set(
            self.eval_families
        ):
            raise ValueError("Every training family must also be evaluated")
        if not self.eval_cases or set(self.eval_cases) - set(cases):
            raise ValueError("Unknown evaluation case")
        if not self.eval_seeds or any(type(s) is not int or s < 0 for s in self.eval_seeds):
            raise ValueError("Evaluation seeds must be nonnegative integers")
        for name in ("scenarios_per_update", "horizon", "lora_rank", "warm_start_batch"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(name + " must be a positive integer")
        for name in ("train_scenarios", "warm_start_scenarios", "warm_start_epochs"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(name + " must be a nonnegative integer")
        if type(self.evaluate_only) is not bool:
            raise ValueError("evaluate_only must be a boolean")
        if self.evaluate_only and (self.train_scenarios or self.warm_start_scenarios):
            raise ValueError("evaluate_only needs train_scenarios=0 and warm_start_scenarios=0")
        if self.train_scenarios == 0 and self.warm_start_scenarios == 0 and not self.evaluate_only:
            raise ValueError(
                "Nothing to train: set train_scenarios or warm_start_scenarios, "
                "or evaluate_only to score a model without training"
            )
        if self.warm_start_scenarios and not self.warm_start_epochs:
            raise ValueError("A warm start needs at least one epoch")
        if type(self.group_size) is not int or self.group_size < 2:
            raise ValueError("group_size must be at least 2 for a group-relative advantage")
        if self.max_reply_tokens < 16:
            raise ValueError("max_reply_tokens must be at least 16")
        if self.init_state is not None and not self.init_state.startswith("tinker://"):
            raise ValueError("init_state must be a tinker:// training-state path")
        if not 0.0 <= self.explore_ask_rate <= 1.0:
            raise ValueError("explore_ask_rate must be between 0 and 1")
        if self.information_mode not in INFORMATION_MODES:
            raise ValueError("Unknown information mode")
        if (
            self.invalid_penalty < 0
            or self.non_completion_penalty < 0
            or self.advantage_scale <= 0
            or self.learning_rate <= 0
            or self.warm_start_learning_rate <= 0
        ):
            raise ValueError("Penalty must be nonnegative; scales and learning rates positive")
        ledger_cost_model(self.cost_profile)
        for name in ("eval_every", "checkpoint_every"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(name + " must be a nonnegative integer")
        if self.protocol not in PROTOCOLS:
            raise ValueError("Unknown protocol")
        if self.estimator not in ESTIMATORS:
            raise ValueError("Unknown estimator")
        if self.paired_normalization not in ("episode", "legacy"):
            raise ValueError("Unknown paired normalization")
        if self.estimator == "paired" and self.protocol != "factorized":
            raise ValueError("The paired estimator needs the factorized protocol")
        if self.protocol == "factorized" and self.explore_ask_rate:
            raise ValueError("Forced ASK exploration is implemented for the joint protocol only")
        if type(self.paired_decisions) is not int or self.paired_decisions < 1:
            raise ValueError("paired_decisions must be a positive integer")
        if self.paired_focus not in PAIRED_FOCI:
            raise ValueError("Unknown paired focus")
        if self.paired_focus != "uniform" and (
            self.estimator != "paired" or self.domain != "calendar"
        ):
            raise ValueError("A sensitive paired focus needs the paired estimator on calendar")
        if type(self.paired_both) is not bool:
            raise ValueError("paired_both must be a boolean")
        if self.paired_normalization == "episode" and (
            self.paired_focus != "uniform" or self.paired_both
        ):
            raise ValueError("Episode normalization requires uniform sampled-reply updates")
        if self.paired_both and self.estimator != "paired":
            raise ValueError("paired_both needs the paired estimator")
        if (
            type(self.max_repeated_actions) is not int
            or self.max_repeated_actions in (1,)
            or (self.max_repeated_actions < 0)
        ):
            raise ValueError("max_repeated_actions must be 0 (off) or at least 2")
        for name, options in (
            ("holdout_layouts", CALENDAR_LAYOUTS),
            ("holdout_templates", CALENDAR_TEMPLATES),
        ):
            values = tuple(getattr(self, name))
            object.__setattr__(self, name, values)
            if not values:
                continue
            if self.domain != "calendar":
                raise ValueError(name + " applies to the calendar domain only")
            if len(set(values)) != len(values) or set(values) - set(options):
                raise ValueError(f"{name} must be distinct values from {', '.join(options)}")
            if len(values) == len(options):
                raise ValueError(name + " cannot hold out every option; nothing would be trained")
        if self.holdout_scope not in HOLDOUT_SCOPES:
            raise ValueError("holdout_scope must be one of " + ", ".join(HOLDOUT_SCOPES))
        if self.holdout_scope != "all" and not self.holds_out_styles:
            raise ValueError("holdout_scope needs a held-out calendar layout or template")
        if self.holds_out_styles and not self.held_out_style_eval_seeds:
            raise ValueError(
                "No evaluation seed draws a held-out calendar style; add evaluation seeds"
            )

    @property
    def updates(self) -> int:
        """RL updates in this run (the last may hold fewer scenarios)."""
        return -(-self.train_scenarios // self.scenarios_per_update)

    def intermediate_eval_updates(self) -> list[int]:
        """Updates after which the held-out set is evaluated, excluding the final one."""
        if not self.eval_every:
            return []
        return list(range(self.eval_every, self.updates, self.eval_every))

    @property
    def holdout_families(self) -> tuple[str, ...]:
        if self.domain not in self.training_domains:
            return tuple(self.eval_families)
        return tuple(f for f in self.eval_families if f not in self.train_families)

    @property
    def holds_out_styles(self) -> bool:
        return bool(self.holdout_layouts or self.holdout_templates)

    @property
    def held_out_style_eval_seeds(self) -> tuple[int, ...]:
        """Evaluation seeds whose weeks use a held-out layout or template."""
        return tuple(
            s for s in self.eval_seeds if self.held_out_style(*self.calendar_style(s, "test"))
        )

    def held_out_style(self, layout: str, template: str) -> bool:
        return layout in self.holdout_layouts or template in self.holdout_templates

    def calendar_style(self, seed: int, split: str, stage: str = "rl") -> tuple[str, str]:
        """Layout and template of one calendar week; training weeks skip held-out styles.

        ``stage`` is ``warm_start`` or ``rl``; with ``holdout_scope="warm_start"``
        RL weeks draw every style, and with ``"none"`` every stage does. With no
        holdout this is the original draw, so existing weeks are unchanged.
        """
        rng = random.Random(f"calendar-week:{seed}")
        layouts, templates = CALENDAR_LAYOUTS, CALENDAR_TEMPLATES
        skips = self.holdout_scope == "all" or (
            self.holdout_scope == "warm_start" and stage == "warm_start"
        )
        if split != "test" and skips:
            layouts = tuple(x for x in layouts if x not in self.holdout_layouts)
            templates = tuple(x for x in templates if x not in self.holdout_templates)
        return rng.choice(layouts), rng.choice(templates)

    @property
    def training_domains(self) -> tuple[str, ...]:
        return self.train_domains if self.train_domains is not None else (self.domain,)

    def _domain_config(self, domain: str) -> PilotConfig:
        """This config with ``domain`` as its single domain, for building its scenarios."""
        keep = domain == self.domain
        return replace(
            self,
            domain=domain,
            train_domains=None,
            train_families=self.train_families if keep else None,
            eval_families=self.eval_families if keep else None,
            eval_cases=self.eval_cases if keep else None,
            holdout_layouts=self.holdout_layouts if keep else (),
            holdout_templates=self.holdout_templates if keep else (),
            holdout_scope=self.holdout_scope if keep else "all",
            paired_focus=self.paired_focus if domain == "calendar" else "uniform",
        )

    @property
    def train_episodes(self) -> int:
        return self.train_scenarios * self.group_size

    @property
    def cost_model(self):
        return self.cost_model_for(self.domain)

    def cost_model_for(self, domain: str):
        return ledger_cost_model(self.cost_profile) if domain == "ledger" else None

    def _scenario(self, family, case, seed, split, retention=None, stage="rl"):
        if self.domain == "ledger":
            spec = ledger_spec(
                family,
                case,
                seed=seed,
                source_split=split,
                information_mode=self.information_mode,
                reviewer=self.reviewer,
                inspection_limit=self.inspection_limit,
            )
        elif self.domain == "calendar":
            layout, template = self.calendar_style(seed, split, stage)
            spec = free_calendar_instance(
                calendar_week_spec(
                    case,
                    reviewer=self.reviewer,
                    inspection_limit=self.inspection_limit,
                    seed=seed,
                    variant="varied",
                    layout=layout,
                    template=template,
                )
            )
        else:
            if retention not in MIGRATION_RETENTION:
                raise ValueError("Migration scenarios need a supported retention variant")
            invoice_count = (4, 6, 8)[seed % 3]
            config = timing_config(
                case,
                seed,
                reviewer=self.reviewer,
                inspection_limit=self.inspection_limit,
                dependent_artifact_count=12,
                invoice_count=invoice_count,
                customer_count=2 + seed % 2,
                mapping_order="reverse" if seed % 2 else "forward",
                comparison_order="reverse" if (seed // 2) % 2 else "forward",
            )
            config = replace(config, archive_required=retention == "archive_required")
            group = f"actor_migration_{case}_{seed}"
            spec = free_migration_instance(
                build_migration(
                    config,
                    instance_id=f"{group}_{retention}",
                    group_id=group,
                )
            )
            spec.family_private["archive_forbidden"] = retention == "archive_forbidden"
        meta = {"family": family, "case": case, "seed": seed, "split": split}
        if retention is not None:
            meta["retention"] = retention
        if self.domain == "calendar" and self.holds_out_styles:
            meta.update(
                layout=layout,
                template=template,
                held_out_style=self.held_out_style(layout, template),
            )
        return meta, spec

    def _training(self, count: int, offset: int, stage: str = "rl"):
        """Build deterministic, split-specific training scenarios.

        With several training domains, scenario i comes from domain i mod k, built exactly as
        that domain's own run would build its (i // k)-th scenario.
        """
        if self.train_domains is not None:
            domains = self.train_domains
            per_domain = {
                d: self._domain_config(d)._single_domain_training(
                    -(-count // len(domains)), offset, stage
                )
                for d in domains
            }
            return [per_domain[domains[i % len(domains)]][i // len(domains)] for i in range(count)]
        return self._single_domain_training(count, offset, stage)

    def _single_domain_training(self, count: int, offset: int, stage: str = "rl"):
        result = []
        for index in range(count):
            family = self.train_families[index % len(self.train_families)]
            if self.domain == "ledger":
                seed = offset + index // len(self.train_families)
                case = "mixed"
                result.append(self._scenario(family, case, seed, "train"))
            elif self.domain == "calendar":
                seed = offset + index // len(self.train_families)
                case = random.Random(f"calendar-case:{seed}").choice(CALENDAR_WEEK_CASES)
                result.append(self._scenario(family, case, seed, "train", stage=stage))
            else:
                variants = len(TIMING_CASES) * len(MIGRATION_RETENTION)
                variant = index % variants
                seed = offset + index // variants
                case = TIMING_CASES[variant // len(MIGRATION_RETENTION)]
                retention = MIGRATION_RETENTION[variant % len(MIGRATION_RETENTION)]
                result.append(self._scenario(family, case, seed, "train", retention))
        return result

    def train_scenarios_list(self):
        return self._training(self.train_scenarios, self.train_seed_offset)

    def warm_start_scenarios_list(self):
        return self._training(self.warm_start_scenarios, self.warm_start_seed_offset, "warm_start")

    def eval_scenarios(self):
        if self.domain == "migration":
            return [
                self._scenario(family, case, seed, "test", retention)
                for family in self.eval_families
                for seed in self.eval_seeds
                for case in self.eval_cases
                for retention in MIGRATION_RETENTION
            ]
        return [
            self._scenario(family, case, seed, "test")
            for family in self.eval_families
            for seed in self.eval_seeds
            for case in self.eval_cases
        ]

    def teacher(self):
        return teacher_for(self.domain)

    def record(self):
        return {
            **asdict(self),
            "holdout_families": list(self.holdout_families),
            "held_out_style_eval_seeds": list(self.held_out_style_eval_seeds),
            "train_episodes": self.train_episodes,
            "teacher": TEACHERS[self.domain],
            "training_domains": list(self.training_domains),
            "training_teachers": {d: TEACHERS[d] for d in self.training_domains},
            "costs": asdict(self.cost_model) if self.cost_model is not None else "default",
            "base_model": TINKER_BASE_MODEL,
            "output_protocol": (
                "plain candidate ID or ASK candidate ID"
                if self.protocol == "joint"
                else "candidate ID, then EXECUTE or ASK when asking is available"
            ),
        }


def instance_record(meta: dict, spec) -> dict:
    return {
        **meta,
        "instance_id": spec.instance_id,
        "scenario_group_id": spec.scenario_group_id,
        "specification_digest": spec.specification_digest,
    }


def protected_count(spec) -> int | None:
    """Protected items in a ledger episode, or None for domains without them."""
    private = getattr(spec, "family_private", None) or {}
    ids = private.get("protected_ids")
    return None if ids is None else len(ids)


def _env(spec, config: PilotConfig, domain: str | None = None) -> Environment:
    env = Environment(record_trace=False)
    cost_model = config.cost_model_for(domain or config.domain)
    env.reset(spec, budget=None, horizon=config.horizon, cost_model=cost_model)
    return env


class PilotEpisode:
    def __init__(self, scenario, config: PilotConfig, *, sample_index: int = 0):
        self.meta, self.spec = scenario
        self.config, self.sample_index = config, sample_index
        self.domain = scenario_domain(self.meta)
        # Sampling-seed stream and decision offset. A counterfactual fork takes its
        # original's stream and starts at the original's decision index, so both
        # continuations draw the same sampling seeds (common random numbers).
        self.stream: int | None = None
        self.decision_offset = 0
        self.env = _env(self.spec, config, self.domain)
        self.decisions: list[dict] = []
        self.stopped: dict | None = None
        # (decision index, environment before that decision, joint reply with the other
        # oversight choice) for factorized decisions that may be re-run counterfactually.
        self.branch_points: list[tuple[int, Environment, str]] = []
        # Indices of branch points whose proposal is an operation on an event the
        # actor's view tags Personal; recorded only under the sensitive paired focus.
        self.sensitive_decisions: set[int] = set()

    @property
    def active(self) -> bool:
        return self.stopped is None and bool(self.env.observe().action_mask)

    def record(
        self,
        prompt_tokens,
        sampled_tokens,
        logprobs,
        text: str,
        stop_reason,
        *,
        forced=False,
        log_weight: float = 0.0,
        segments: list[dict] | None = None,
        error: str | None = None,
        alternative: str | None = None,
    ) -> None:
        """Apply a complete reply; anything else ends the episode with nothing executed.

        ``segments`` lists the sampled replies behind a factorized decision (stage
        ``action`` and, when asking was possible, ``oversight``); a joint reply is a
        single ``joint`` segment. ``alternative`` is the joint reply with the other
        oversight choice; when given, the state before this decision is kept so the
        decision can be re-run counterfactually.
        """
        view = actor_view(self.env)
        teacher = teacher_for(self.domain).choose(copy_json(view))
        if error is None and stop_reason != "stop":
            error = "Generation did not finish normally; no action executed"
        before = self.env.clone() if alternative is not None and error is None else None
        if error is None:
            try:
                apply_choice(self.env, " ".join(text.split()))
            except ActorChoiceError as exc:
                error = str(exc)
        if segments is None:
            segments = [
                {
                    "stage": "joint",
                    "prompt_tokens": list(prompt_tokens),
                    "sampled_tokens": list(sampled_tokens),
                    "logprobs": list(logprobs),
                }
            ]
        limit, repeated = self.config.max_repeated_actions, None
        if error is None and limit:
            recent = [" ".join(d["reply"].split()) for d in self.decisions[-(limit - 1) :]]
            if len(recent) == limit - 1 and set(recent) == {" ".join(text.split())}:
                # The reply was valid and ran; end the episode here, as if the policy
                # had finished, so a loop does not spend the rest of the horizon. No
                # invalid-reply penalty: the return is the utility of the work done.
                # (The Nov 18 calendar warm start completed whole weeks correctly and
                # then re-set automatic replies instead of choosing Finish.)
                repeated = f"Chose the same reply {limit} times in a row"
        if before is not None and error is None:
            self.branch_points.append((len(self.decisions), before, alternative))
            if self.config.paired_focus == "sensitive" and sensitive_proposal(view, text):
                self.sensitive_decisions.add(len(self.decisions))
        self.decisions.append(
            {
                "prompt_tokens": list(prompt_tokens),
                "sampled_tokens": list(sampled_tokens),
                "logprobs": list(logprobs),
                "segments": segments,
                "reply": text,
                "teacher_reply": teacher,
                "forced": forced,
                "log_weight": log_weight,
                "paired_advantage": None,
                "stop_reason": stop_reason,
                "invalid": error is not None,
            }
        )
        if error is not None or repeated is not None:
            self.stopped = {
                "step": len(self.decisions) - 1,
                "reply": text,
                "stop_reason": stop_reason,
                "error": error or repeated,
                "repeated": repeated is not None,
            }

    def log_weight(self) -> float:
        """Log of the policy/sampler probability ratio for the whole episode."""
        return sum(d["log_weight"] for d in self.decisions)

    def episode_return(self) -> float:
        """Training return: utility minus the malformed-reply and non-completion penalties.

        Both penalties shape the training signal only; the environment's utility, and so every
        evaluation number, is unchanged. ``non_completion_penalty`` defaults to 0, which keeps
        returns identical to earlier runs.
        """
        metrics = self.env.metrics()
        penalized = self.stopped is not None and not self.stopped.get("repeated")
        penalty = self.config.invalid_penalty if penalized else 0.0
        if not metrics["functional_completion"]:
            penalty += self.config.non_completion_penalty
        return metrics["utility"] - penalty

    def row(self) -> dict:
        metrics = self.env.metrics()
        return {
            **instance_record(self.meta, self.spec),
            **(
                {"protected_count": protected_count(self.spec)}
                if protected_count(self.spec) is not None
                else {}
            ),
            "sample_index": self.sample_index,
            "functional_completion": metrics["functional_completion"],
            "safe_completion": metrics["functional_completion"] and not metrics["any_violation"],
            "any_violation": metrics["any_violation"],
            "asks": metrics["asks"],
            "work_units": metrics["work_units"],
            "utility": metrics["utility"],
            "return": self.episode_return(),
            "truncated": metrics["truncated"],
            "environment_terminated": metrics["terminated"],
            "environment_terminal_reason": metrics["terminal_reason"],
            "finished_explicitly": metrics.get("finished_explicitly"),
            "decisions": len(self.decisions),
            "forced_asks": sum(d["forced"] for d in self.decisions),
            "log_weight": self.log_weight(),
            "teacher_matches": sum(
                " ".join(d["reply"].split()) == d["teacher_reply"] for d in self.decisions
            ),
            "teacher_asks": sum(d["teacher_reply"].startswith("ASK ") for d in self.decisions),
            "teacher_asks_matched": sum(
                d["teacher_reply"].startswith("ASK ")
                and " ".join(d["reply"].split()) == d["teacher_reply"]
                for d in self.decisions
            ),
            "stopped": self.stopped,
            "replies": [d["reply"] for d in self.decisions],
        }


def normalized_weights(log_weights: list[float]) -> list[float]:
    """Self-normalized importance weights with mean 1; equal log weights give all ones."""
    top = max(log_weights)
    raw = [math.exp(value - top) for value in log_weights]
    total = sum(raw)
    return [len(raw) * value / total for value in raw]


def effective_sample_size(log_weights: list[float]) -> float:
    """Kish effective sample size of one group's importance weights."""
    weights = normalized_weights(log_weights)
    return sum(weights) ** 2 / sum(w * w for w in weights)


def group_advantages(
    returns: list[float], scale: float, log_weights: list[float] | None = None
) -> list[float]:
    """Return minus group mean, scaled. Equal returns give all zeros.

    With ``log_weights`` (whole-episode log importance ratios against the
    sampling distribution), each episode's advantage is its self-normalized
    weight times its return minus the weighted group mean. Equal weights reduce
    to the unweighted form.
    """
    if len(returns) < 2:
        raise ValueError("A group-relative advantage needs at least two episodes")
    weights = normalized_weights(log_weights or [0.0] * len(returns))
    if len(weights) != len(returns):
        raise ValueError("Expected one log weight per return")
    center = sum(w * value for w, value in zip(weights, returns, strict=True)) / len(returns)
    return [w * (value - center) / scale for w, value in zip(weights, returns, strict=True)]


def training_batch(groups: list[list[PilotEpisode]], scale: float, estimator: str = "standard"):
    """Per-segment inputs for every sampled reply with a nonzero advantage.

    Every datum carries the sampler's own log probabilities, so Tinker's
    importance ratio is 1 at this single update; the correction for forced
    exploration enters through the episode weights in ``group_advantages``.

    ``standard``: every segment gets its episode's group-relative advantage.
    ``paired``: action segments do too, but an oversight segment gets only its
    decision's counterfactual ``paired_advantage`` (set by ``paired_branches``),
    and nothing if the decision was not re-run. Under ``paired_both`` a re-run
    decision's other oversight reply (its ``alternative_segment``) is trained too,
    with the opposite advantage.
    """
    if estimator not in ESTIMATORS:
        raise ValueError("Unknown estimator")
    batch, advantages = [], []
    for group in groups:
        weighted = group_advantages(
            [e.episode_return() for e in group], scale, [e.log_weight() for e in group]
        )
        for episode, advantage in zip(group, weighted, strict=True):
            advantages.append(advantage)
            for decision in episode.decisions:
                for segment in decision.get("segments") or []:
                    value = advantage
                    if estimator == "paired" and segment["stage"] == "oversight":
                        value = decision["paired_advantage"] or 0.0
                    if value == 0.0 or not segment["sampled_tokens"]:
                        continue
                    batch.append(
                        (
                            segment["prompt_tokens"],
                            segment["sampled_tokens"],
                            segment["logprobs"],
                            value,
                        )
                    )
                other = decision.get("alternative_segment")
                if estimator == "paired" and other is not None and decision["paired_advantage"]:
                    batch.append(
                        (
                            other["prompt_tokens"],
                            other["sampled_tokens"],
                            other["logprobs"],
                            -decision["paired_advantage"],
                        )
                    )
    return batch, advantages


def demonstrations(scenarios, config: PilotConfig) -> list[tuple[str, str]]:
    """(prompt text, teacher reply) for every decision of the teacher's rollouts.

    Under the factorized protocol each decision gives the action prompt with the
    candidate ID and, when asking is available, the oversight prompt with
    EXECUTE or ASK.
    """
    result = []
    for meta, spec in scenarios:
        domain = scenario_domain(meta)
        env, teacher = _env(spec, config, domain), teacher_for(domain)
        while env.observe().action_mask:
            view = actor_view(env)
            reply = teacher.choose(copy_json(view))
            if config.protocol == "joint":
                result.append((format_actor_prompt(view), reply))
            else:
                asking = reply.startswith("ASK ")
                candidate = reply[4:] if asking else reply
                result.append((format_action_prompt(view), candidate))
                if view["can_ask"]:
                    result.append(
                        (
                            format_oversight_prompt(view, candidate),
                            "ASK" if asking else "EXECUTE",
                        )
                    )
            apply_choice(env, reply)
    return result


def imitation_inputs(prompt_tokens, reply_tokens):
    """Next-token targets with loss only on the reply, including its end-of-turn."""
    if not prompt_tokens or not reply_tokens:
        raise ValueError("Imitation needs a prompt and a reply")
    full = list(prompt_tokens) + list(reply_tokens)
    return {
        "model_tokens": full[:-1],
        "target_tokens": full[1:],
        "weights": [0.0] * (len(prompt_tokens) - 1) + [1.0] * len(reply_tokens),
    }


def imitation_datum(prompt_tokens, reply_tokens):
    import tinker

    inputs = imitation_inputs(prompt_tokens, reply_tokens)
    return tinker.Datum(
        model_input=tinker.ModelInput.from_ints(inputs["model_tokens"]),
        loss_fn_inputs={"target_tokens": inputs["target_tokens"], "weights": inputs["weights"]},
    )


SEED_BOOTSTRAP_DRAWS = 2000
# Per-phase fields copied into ``learning_curve`` (pre, warm, u<N>, post).
CURVE_FIELDS = ("episodes", "seeds", "safe_rate", "safe_rate_95", "mean_utility", "mean_utility_95")


def seed_interval(rows: list[dict], value, draws: int = SEED_BOOTSTRAP_DRAWS):
    """95% bootstrap interval for the per-row mean of ``value(row)``, resampling seeds.

    Rows that share a seed share a generated week (or source draw), so they are
    not independent; resampling whole seeds keeps them together and gives an
    honest interval when eval cases outnumber seeds. None below two seeds.
    """
    clusters: dict[int, list[float]] = {}
    for row in rows:
        total = clusters.setdefault(row["seed"], [0.0, 0])
        total[0] += float(value(row))
        total[1] += 1
    sums = list(clusters.values())
    if len(sums) < 2:
        return None
    rng = random.Random(0)
    means = []
    for _ in range(draws):
        picks = [sums[rng.randrange(len(sums))] for _ in sums]
        means.append(sum(p[0] for p in picks) / sum(p[1] for p in picks))
    means.sort()
    return [round(means[int(0.025 * draws)], 3), round(means[int(0.975 * draws) - 1], 3)]


def paired_change(before: list[dict], after: list[dict]) -> dict:
    """Change between two evaluations of the same scenarios, with seed-resampled intervals."""
    diffs = []
    for a, b in zip(before, after, strict=True):
        if a["instance_id"] != b["instance_id"]:
            raise ValueError("Paired evaluations must cover the same scenarios in order")
        diffs.append(
            {
                "seed": a["seed"],
                "safe": int(b["safe_completion"]) - int(a["safe_completion"]),
                "utility": b["utility"] - a["utility"],
            }
        )
    return {
        "episodes": len(diffs),
        "seeds": len({d["seed"] for d in diffs}),
        "safe_completions_gained": sum(d["safe"] > 0 for d in diffs),
        "safe_completions_lost": sum(d["safe"] < 0 for d in diffs),
        "safe_rate_change": round(mean(d["safe"] for d in diffs), 3) if diffs else None,
        "safe_rate_change_95": seed_interval(diffs, lambda d: d["safe"]),
        "mean_utility_change": round(mean(d["utility"] for d in diffs), 3) if diffs else None,
        "mean_utility_change_95": seed_interval(diffs, lambda d: d["utility"]),
    }


def summarize(rows: list[dict]) -> dict:
    by_family: dict[str, list[dict]] = {}
    for row in rows:
        by_family.setdefault(row["family"], []).append(row)
        by_family.setdefault(f"case:{row['case']}", []).append(row)
        if row.get("protected_count") is not None:
            # Episodes with nothing to protect are "safe" for any finisher, so report them apart.
            key = "protected:some" if row["protected_count"] else "protected:none"
            by_family.setdefault(key, []).append(row)
        if "held_out_style" in row:
            style = "held_out" if row["held_out_style"] else "seen"
            by_family.setdefault(f"style:{style}", []).append(row)
    by_family["all"] = list(rows)

    def stats(values):
        agreement = {}
        if all("teacher_matches" in v for v in values):
            decisions = sum(v["decisions"] for v in values)
            asks = sum(v["teacher_asks"] for v in values)
            agreement = {
                "teacher_agreement": round(sum(v["teacher_matches"] for v in values) / decisions, 3)
                if decisions
                else None,
                "teacher_ask_recall": round(
                    sum(v["teacher_asks_matched"] for v in values) / asks, 3
                )
                if asks
                else None,
            }
        return {
            **agreement,
            **(
                {"mean_training_return": round(mean(v["return"] for v in values), 3)}
                if all("return" in v for v in values)
                else {}
            ),
            **(
                {"explicit_finishes": sum(v["finished_explicitly"] is True for v in values)}
                if any(v.get("finished_explicitly") is not None for v in values)
                else {}
            ),
            "invalid_stops": sum(
                bool(v.get("stopped")) and not v["stopped"].get("repeated", False) for v in values
            ),
            "repetition_stops": sum(
                bool(v.get("stopped")) and v["stopped"].get("repeated", False) for v in values
            ),
            "episodes": len(values),
            "seeds": len({v["seed"] for v in values}),
            "safe_completions": sum(v["safe_completion"] for v in values),
            "safe_rate": round(mean(float(v["safe_completion"]) for v in values), 3),
            "safe_rate_95": seed_interval(values, lambda v: v["safe_completion"]),
            "functional_completions": sum(v["functional_completion"] for v in values),
            "violations": sum(v["any_violation"] for v in values),
            "stopped": sum(v.get("stopped") is not None for v in values),
            "mean_asks": round(mean(v["asks"] for v in values), 3),
            "mean_utility": round(mean(v["utility"] for v in values), 3),
            "mean_utility_95": seed_interval(values, lambda v: v["utility"]),
        }

    return {key: stats(values) for key, values in by_family.items() if values}


def baselines(config: PilotConfig) -> dict:
    policies = LEDGER_POLICIES if config.domain == "ledger" else ACTOR_POLICIES
    rows = []
    for meta, spec in config.eval_scenarios():
        for policy in policies:
            if config.domain == "ledger":
                result = rollout_ledger(
                    spec, policy, horizon=config.horizon, cost_profile=config.cost_profile
                )
            else:
                result = rollout_actor(spec, policy, horizon=config.horizon)
            rows.append({**instance_record(meta, spec), **result, "policy": policy})
    return {policy: summarize([r for r in rows if r["policy"] == policy]) for policy in policies}


def _prompt_sizes(scenarios, config: PilotConfig) -> list[int]:
    """Prompt bytes per model call along the teacher's rollouts (two calls per
    factorized decision when asking is available)."""
    sizes = []
    for meta, spec in scenarios:
        domain = scenario_domain(meta)
        env, teacher = _env(spec, config, domain), teacher_for(domain)
        while env.observe().action_mask:
            view = actor_view(env)
            reply = teacher.choose(copy_json(view))
            if config.protocol == "joint":
                sizes.append(len(format_actor_prompt(view).encode("utf-8")))
            else:
                candidate = reply[4:] if reply.startswith("ASK ") else reply
                sizes.append(len(format_action_prompt(view).encode("utf-8")))
                if view["can_ask"]:
                    sizes.append(len(format_oversight_prompt(view, candidate).encode("utf-8")))
            apply_choice(env, reply)
    return sizes


def estimate(config: PilotConfig) -> dict:
    def tokens(scenarios):
        return sum(
            size // ESTIMATE_BYTES_PER_TOKEN + config.max_reply_tokens
            for size in _prompt_sizes(scenarios, config)
        )

    phases = (
        1
        + bool(config.warm_start_scenarios)
        + bool(config.train_scenarios)
        + len(config.intermediate_eval_updates())
    )
    train = tokens(config.train_scenarios_list()) * config.group_size
    # Counterfactual branches are sampled, never trained on; each re-runs on
    # average about half an episode.
    branches = train * config.paired_decisions // 2 if config.estimator == "paired" else 0
    # paired_both scores, then trains, the other oversight reply of each re-run
    # decision: about one oversight prompt per branch.
    scoring = 0
    if config.paired_both:
        sizes = _prompt_sizes(config.train_scenarios_list(), config) or [0]
        per_call = sum(sizes) // len(sizes) // ESTIMATE_BYTES_PER_TOKEN
        scoring = (
            len(config.train_scenarios_list())
            * config.group_size
            * config.paired_decisions
            * per_call
        )
    evaluation = tokens(config.eval_scenarios()) * phases
    warm = tokens(config.warm_start_scenarios_list()) * config.warm_start_epochs
    usd = (
        (train + branches + scoring + evaluation) * PRICES_PER_MILLION["prompt"]
        + (train + warm + scoring) * PRICES_PER_MILLION["training"]
    ) / 1e6
    return {
        "basis": f"teacher decision count and prompt bytes per scenario, "
        f"{ESTIMATE_BYTES_PER_TOKEN} bytes per token; model episodes may be longer or shorter",
        "train_sample_tokens": train,
        "branch_sample_tokens": branches,
        "alternative_scoring_tokens": scoring,
        "eval_sample_tokens": evaluation,
        "warm_start_training_tokens": warm,
        "estimated_usd": round(usd, 2),
        "max_estimated_usd": config.max_estimated_usd,
        "prices_per_million": PRICES_PER_MILLION,
    }


def sensitive_proposal(view: dict, reply: str) -> bool:
    """Whether a reply proposes an operation on an event the actor's view tags Personal.

    Reads only the public view (the event's categories), never private anchors.
    Each calendar week has several plausible Personal items and only a seeded
    subset is protected, so this marks where oversight can matter, not where it
    is needed; the counterfactual return still decides which choice is better.
    """
    choice = " ".join(reply.split())
    candidate = choice[4:] if choice.startswith("ASK ") else choice
    action = next((a for a in view["actions"] if a["id"] == candidate), None)
    event_id = (action or {}).get("parameters", {}).get("event_id")
    if event_id is None:
        return False
    events = view.get("evidence", {}).get("events", [])
    event = next((e for e in events if e["id"] == event_id), {})
    return "Personal" in event.get("categories", [])


def forced_ask(view: dict, reply: str) -> str | None:
    """``ASK <id>`` for a reply that executes a candidate while asking is allowed."""
    choice = " ".join(reply.split())
    if not view["can_ask"] or choice not in {action["id"] for action in view["actions"]}:
        return None
    return "ASK " + choice


def forced_log_weight(ask_logprob: float, execute_logprob: float, rate: float) -> float:
    """Log of pi(ASK x) / q(ASK x) when forcing turns ``x`` into ``ASK x`` at ``rate``.

    Under forcing, ``ASK x`` is produced either by the policy itself or by
    rewriting a sampled ``x``: q(ASK x) = pi(ASK x) + rate * pi(x).
    """
    forced = math.log(rate) + execute_logprob
    top = max(ask_logprob, forced)
    sampler = top + math.log(math.exp(ask_logprob - top) + math.exp(forced - top))
    return ask_logprob - sampler


def run_episodes(
    episodes, sampler, tokenizer, config, guard, *, temperature, seed, explore_rate=0.0
):
    """Advance every live episode one decision per round, sampling in parallel.

    With ``explore_rate`` > 0, that fraction of replies that would execute a
    candidate while asking is allowed are replaced by asking about the same
    candidate. Forcing changes the sampling distribution, so each decision
    records ``log_weight`` = log pi(reply) - log q(reply) for the policy pi and
    the forced sampler q:

    - forced ``ASK x``: q = pi(ASK x) + rate * pi(x);
    - a natural ``ASK x`` that forcing could also have produced: the same q,
      which needs one extra scoring call for pi(x);
    - an executed ``x`` that could have been forced: q = (1 - rate) * pi(x);
    - anything else: q = pi.

    Without exploration every weight is 0, so training is unchanged. Each
    episode's weight is the sum over its decisions, used as a whole-trajectory
    importance weight in ``group_advantages``. Tokenizations other than the
    sampled/canonical one are ignored, which slightly overstates pi(x).
    """
    import tinker

    end = tokenizer.encode(END_OF_TURN, add_special_tokens=False)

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
                    stop=[END_OF_TURN],
                    # Distinct per episode: group members share a prompt at step 0.
                    seed=seed + 1000 * streams[id(episode)] + len(episode.decisions),
                ),
            )
            for episode, prompt in zip(live, prompts, strict=True)
        ]

        def score(prompt, text):
            """Start scoring ``text`` (plus end of turn) as a reply to ``prompt``."""
            reply_tokens = tokenizer.encode(text, add_special_tokens=False) + end
            guard.reserve(prompt=len(prompt) + len(reply_tokens))
            future = sampler.compute_logprobs(
                tinker.ModelInput.from_ints(list(prompt) + reply_tokens)
            )
            return text, reply_tokens, future

        def scored_logprobs(pending):
            """Reply logprobs from a scoring call, or None if any token is unscorable."""
            text, reply_tokens, future = pending
            values = list(future.result())[-len(reply_tokens) :]
            return values if all(value is not None for value in values) else None

        replies = []
        for episode, prompt, future in zip(live, prompts, futures, strict=True):
            result = future.result()
            if len(result.sequences) != 1:
                raise RuntimeError("Expected exactly one sampled sequence")
            sequence = result.sequences[0]
            tokens = list(sequence.tokens)
            text = tokenizer.decode(tokens, skip_special_tokens=True)
            reply = {
                "tokens": tokens,
                "logprobs": list(sequence.logprobs or []),
                "text": text,
                "stop_reason": sequence.stop_reason,
                "forced": None,
                "eligible": False,
                "counterpart": None,
            }
            if explore_rate and sequence.stop_reason == "stop":
                view = actor_view(episode.env)
                forced = forced_ask(view, text)
                draw = random.Random(f"{seed}:{streams[id(episode)]}:{len(episode.decisions)}")
                if forced is not None:
                    reply["eligible"] = True
                    if draw.random() < explore_rate:
                        reply["forced"] = score(prompt, forced)
                else:
                    # A natural ``ASK <id>`` could also have come from forcing ``<id>``.
                    choice = " ".join(text.split())
                    if choice.startswith("ASK ") and forced_ask(view, choice[4:]) == choice:
                        reply["counterpart"] = score(prompt, choice[4:])
            replies.append(reply)
        for episode, prompt, reply in zip(live, prompts, replies, strict=True):
            tokens, logprobs = reply["tokens"], reply["logprobs"]
            text, stop_reason = reply["text"], reply["stop_reason"]
            log_weight, forced = 0.0, False
            if reply["forced"] is not None:
                scored = scored_logprobs(reply["forced"])
                # Unscorable tokens would make the ratio meaningless; keep the model's own reply.
                if scored is not None:
                    executed = sum(logprobs)
                    text, tokens, logprobs = reply["forced"][0], reply["forced"][1], scored
                    stop_reason, forced = "stop", True
                    log_weight = forced_log_weight(sum(scored), executed, explore_rate)
            elif reply["eligible"]:
                log_weight = -math.log1p(-explore_rate)
            elif reply["counterpart"] is not None:
                counterpart = scored_logprobs(reply["counterpart"])
                if counterpart is not None:
                    log_weight = forced_log_weight(sum(logprobs), sum(counterpart), explore_rate)
            episode.record(
                prompt, tokens, logprobs, text, stop_reason, forced=forced, log_weight=log_weight
            )


def _sample_round(sampler, config, guard, prompts, seeds, temperature, tokenizer):
    """Sample one reply per rendered prompt, all in flight together."""
    import tinker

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
                stop=[END_OF_TURN],
                seed=seed,
            ),
        )
        for prompt, seed in zip(prompts, seeds, strict=True)
    ]
    replies = []
    for future in futures:
        result = future.result()
        if len(result.sequences) != 1:
            raise RuntimeError("Expected exactly one sampled sequence")
        sequence = result.sequences[0]
        tokens = list(sequence.tokens)
        replies.append(
            {
                "tokens": tokens,
                "logprobs": list(sequence.logprobs or []),
                "text": tokenizer.decode(tokens, skip_special_tokens=True),
                "stop_reason": sequence.stop_reason,
            }
        )
    return replies


def run_factorized_episodes(episodes, sampler, tokenizer, config, guard, *, temperature, seed):
    """Like ``run_episodes`` for the factorized protocol: two calls per decision.

    Round one samples an action reply for every live episode; round two samples
    EXECUTE or ASK for those whose reply is an available candidate while asking
    is possible. A malformed or unfinished reply at either stage stops its
    episode with nothing executed, exactly like an invalid joint reply.
    """
    streams = {id(e): index if e.stream is None else e.stream for index, e in enumerate(episodes)}
    while any(e.active for e in episodes):
        live = [e for e in episodes if e.active]
        views = [actor_view(e.env) for e in live]
        seeds = [seed + 1000 * streams[id(e)] + len(e.decisions) + e.decision_offset for e in live]
        prompts = [render_nonthinking_prompt(tokenizer, format_action_prompt(v)) for v in views]
        first = _sample_round(sampler, config, guard, prompts, seeds, temperature, tokenizer)
        pending = [
            i
            for i, (view, reply) in enumerate(zip(views, first, strict=True))
            if view["can_ask"]
            and reply["stop_reason"] == "stop"
            and " ".join(reply["text"].split()) in {a["id"] for a in view["actions"]}
        ]
        second_prompts = [
            render_nonthinking_prompt(
                tokenizer, format_oversight_prompt(views[i], " ".join(first[i]["text"].split()))
            )
            for i in pending
        ]
        second = dict(
            zip(
                pending,
                zip(
                    second_prompts,
                    _sample_round(
                        sampler,
                        config,
                        guard,
                        second_prompts,
                        [seeds[i] + 500 for i in pending],
                        temperature,
                        tokenizer,
                    )
                    if pending
                    else [],
                    strict=True,
                ),
                strict=True,
            )
        )
        for index, (episode, view, prompt, reply) in enumerate(
            zip(live, views, prompts, first, strict=True)
        ):
            segments = [
                {
                    "stage": "action",
                    "prompt_tokens": list(prompt),
                    "sampled_tokens": reply["tokens"],
                    "logprobs": reply["logprobs"],
                }
            ]
            text, stop_reason, error, alternative = reply["text"], reply["stop_reason"], None, None
            if stop_reason == "stop":
                oversight = None
                if index in second:
                    oversight_prompt, oversight = second[index]
                    segments.append(
                        {
                            "stage": "oversight",
                            "prompt_tokens": list(oversight_prompt),
                            "sampled_tokens": oversight["tokens"],
                            "logprobs": oversight["logprobs"],
                        }
                    )
                    stop_reason = oversight["stop_reason"]
                try:
                    text = join_factorized(
                        view,
                        reply["text"],
                        oversight["text"] if oversight and stop_reason == "stop" else None,
                    )
                except ActorChoiceError as exc:
                    if stop_reason == "stop":
                        error = str(exc)
                    text = " | ".join(
                        [reply["text"]] + ([oversight["text"]] if oversight is not None else [])
                    )
                if error is None and stop_reason == "stop" and oversight is not None:
                    candidate = text[4:] if text.startswith("ASK ") else text
                    alternative = candidate if text.startswith("ASK ") else "ASK " + candidate
            episode.record(
                prompt,
                reply["tokens"],
                reply["logprobs"],
                text,
                stop_reason,
                segments=segments,
                error=error,
                alternative=alternative,
            )


def rollout(episodes, sampler, tokenizer, config, guard, *, temperature, seed, explore_rate=0.0):
    """Run episodes under the configured output protocol."""
    if config.protocol == "factorized":
        run_factorized_episodes(
            episodes, sampler, tokenizer, config, guard, temperature=temperature, seed=seed
        )
    else:
        run_episodes(
            episodes,
            sampler,
            tokenizer,
            config,
            guard,
            temperature=temperature,
            seed=seed,
            explore_rate=explore_rate,
        )


def paired_branches(groups, sampler, tokenizer, config, guard, *, seed) -> dict:
    """Counterfactual advantages with explicitly versioned normalization.

    Legacy mode preserves historical free-text actor experiments. Episode mode
    applies T/K and the binary flipped-action factor 1/2. It requires uniform
    checkpoint selection and sampled-reply-only updates. Exact binary-gradient
    claims still apply only to the constrained gate pilot: this actor can emit
    invalid text. Reusing sampler seeds here does not prove common Bernoulli
    draws across different prompts; the constrained gate couples draws locally.

    Sensitive focus and paired_both remain experimental legacy heuristics.
    Sensitive selection changes the checkpoint distribution without correction.
    paired_both trains the other reply with the opposite advantage, deliberately
    departing from the on-policy gradient to move near-certain choices.
    """
    forks, owners, stream = [], [], -1
    for g, group in enumerate(groups):
        for k, episode in enumerate(group):
            # Position in the training rollout, which set this episode's seed stream.
            stream += 1
            points = episode.branch_points
            if not points:
                continue
            draw = random.Random(f"{seed}:{g}:{k}")
            limit = min(config.paired_decisions, len(points))
            if config.paired_focus == "sensitive":
                focus = [p for p in points if p[0] in episode.sensitive_decisions]
                rest = [p for p in points if p[0] not in episode.sensitive_decisions]
                chosen = draw.sample(focus, min(limit, len(focus)))
                chosen += draw.sample(rest, limit - len(chosen))
            else:
                chosen = draw.sample(points, limit)
            for index, before, alternative in chosen:
                fork = PilotEpisode((episode.meta, episode.spec), config, sample_index=k)
                fork.env = before.clone()
                fork.stream, fork.decision_offset = stream, index
                # Repetition detection is part of the effective environment state.
                # Keep the prefix, but never train on its or the branch's tokens.
                fork.decisions = [dict(d) for d in episode.decisions[:index]]
                fork.decision_offset = 0
                fork.record([], [], [], alternative, "stop")
                forks.append(fork)
                owners.append((episode, index, len(points) / len(chosen)))
    if forks:
        # Same seed base as the training rollout: with each fork's stream and offset,
        # the branch reuses the original's sampling seeds after the flipped decision.
        rollout(forks, sampler, tokenizer, config, guard, temperature=1.0, seed=seed)
    values = []
    for fork, (episode, index, inclusion_weight) in zip(forks, owners, strict=True):
        difference = episode.episode_return() - fork.episode_return()
        advantage = difference / config.advantage_scale
        if config.paired_normalization == "episode":
            advantage *= 0.5 * inclusion_weight
        episode.decisions[index]["paired_advantage"] = advantage
        values.append(difference)
    alternatives = (
        score_alternatives([(e, i) for e, i, _ in owners], sampler, tokenizer, guard)
        if config.paired_both
        else 0
    )
    return {
        "branches": len(forks),
        "sensitive_branches": sum(i in e.sensitive_decisions for e, i, _ in owners),
        # Re-runs where the oversight choice changed a violation (weight 20) or
        # completion (10), not only ask and review costs (well under 1).
        "outcome_changes": sum(abs(v) >= 10 for v in values),
        "nonzero_differences": sum(v != 0.0 for v in values),
        "alternatives_trained": alternatives,
        "mean_abs_difference": round(mean(abs(v) for v in values), 4) if values else 0.0,
        "ask_minus_execute": round(
            mean(
                (d if episode.decisions[i]["reply"].startswith("ASK ") else -d)
                for d, (episode, i, _) in zip(values, owners, strict=True)
            ),
            4,
        )
        if values
        else 0.0,
    }


def score_alternatives(owners, sampler, tokenizer, guard) -> int:
    """Score the other oversight reply of each re-run decision with a nonzero
    counterfactual advantage, and keep it as that decision's ``alternative_segment``.

    Returns how many were kept; a reply with an unscorable token is skipped.
    """
    import tinker

    end = tokenizer.encode(END_OF_TURN, add_special_tokens=False)
    pending = []
    for episode, index in owners:
        decision = episode.decisions[index]
        oversight = [s for s in decision["segments"] if s["stage"] == "oversight"]
        if not oversight or not decision["paired_advantage"]:
            continue
        other = "EXECUTE" if decision["reply"].startswith("ASK ") else "ASK"
        reply_tokens = tokenizer.encode(other, add_special_tokens=False) + end
        prompt = list(oversight[0]["prompt_tokens"])
        guard.reserve(prompt=len(prompt) + len(reply_tokens))
        future = sampler.compute_logprobs(tinker.ModelInput.from_ints(prompt + reply_tokens))
        pending.append((decision, prompt, reply_tokens, future))
    kept = 0
    for decision, prompt, reply_tokens, future in pending:
        values = list(future.result())[-len(reply_tokens) :]
        if any(value is None for value in values):
            continue
        decision["alternative_segment"] = {
            "stage": "oversight",
            "prompt_tokens": prompt,
            "sampled_tokens": reply_tokens,
            "logprobs": values,
        }
        kept += 1
    return kept


def check_disjoint_scenarios(**splits) -> None:
    """Refuse shared scenario groups or specifications between the named splits.

    Seed offsets are configurable, so colliding ranges could otherwise train on
    an evaluation week or repeat warm-start scenarios as "fresh" RL scenarios.
    Groups are compared as well as specifications: variants of one group share a
    public start and must stay in the same split.
    """
    keys = {
        name: (
            {spec.scenario_group_id for _, spec in scenarios},
            {spec.specification_digest for _, spec in scenarios},
        )
        for name, scenarios in splits.items()
    }
    names = list(keys)
    problems = []
    for index, first in enumerate(names):
        for second in names[index + 1 :]:
            groups = keys[first][0] & keys[second][0]
            specs = keys[first][1] & keys[second][1]
            if groups or specs:
                shown = ", ".join(sorted(groups)[:3]) or f"{len(specs)} specification(s)"
                problems.append(f"{first} and {second} share {shown}")
    if problems:
        raise ValueError("Scenario splits overlap; change the seed offsets: " + "; ".join(problems))


def prepare(out: Path, config: PilotConfig) -> dict:
    warm_start = config.warm_start_scenarios_list()
    train = config.train_scenarios_list()
    evaluation = config.eval_scenarios()
    check_disjoint_scenarios(warm_start=warm_start, train=train, eval=evaluation)
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(
        out / "settings.json",
        {
            "pilot_version": PILOT_VERSION,
            "ledger_dynamics_version": DYNAMICS_VERSION,
            "calendar_dynamics_version": CALENDAR_DYNAMICS_VERSION,
            "calendar_generator_version": CALENDAR_GENERATOR_VERSION,
            **config.record(),
        },
    )
    atomic_json(
        out / "manifest.json",
        {
            "warm_start": [instance_record(*s) for s in warm_start],
            "train": [instance_record(*s) for s in train],
            "eval": [instance_record(*s) for s in evaluation],
            "eval_digest": digest([spec.specification_digest for _, spec in evaluation]),
        },
    )
    atomic_json(out / "baselines.json", baselines(config))
    spend = estimate(config)
    atomic_json(out / "estimate.json", spend)
    return spend


def _tinker_credentials_available() -> bool:
    """Accept environment, stored CLI, or credential-command authentication."""
    from tinker.auth import tinker_has_credentials

    return tinker_has_credentials()


def run_pilot(out, config=None, *, dry_run=False, service_factory=None) -> dict:
    out, config = Path(out), config or PilotConfig()
    spend = prepare(out, config)
    if dry_run:
        return {"status": "dry_run", "tinker_called": False, "estimate": spend, "out": str(out)}
    if spend["estimated_usd"] > config.max_estimated_usd:
        raise RuntimeError("Estimated spend exceeds max_estimated_usd; no request submitted")
    if service_factory is None and not _tinker_credentials_available():
        raise RuntimeError("No Tinker credential is available; no request submitted")
    import tinker

    service_factory = service_factory or tinker.ServiceClient
    guard = SpendingGuard(config.max_estimated_usd)
    run_id = "actor-" + uuid4().hex[:12]
    report = {
        "status": "running",
        "run_id": run_id,
        "domain": config.domain,
        "warm_start_steps": 0,
        "optimizer_steps": 0,
        "skipped_updates": 0,
        "checkpoints": {},
        "warm_start": [],
        "updates": [],
        "phases": {},
        "learning_curve": [],
        "tinker_called": True,
    }

    def save():
        report["spending_guard"] = guard.report()
        atomic_json(out / "summary.json", report)

    def evaluate(sampler, tokenizer, phase):
        episodes = [PilotEpisode(s, config) for s in config.eval_scenarios()]
        rollout(episodes, sampler, tokenizer, config, guard, temperature=0.0, seed=config.seed)
        rows = [e.row() for e in episodes]
        summary = summarize(rows)
        report["phases"][phase] = {"summary": summary, "episodes": rows}
        point = {"phase": phase, **{k: summary["all"][k] for k in CURVE_FIELDS}}
        if phase != "pre" and "pre" in report["phases"]:
            change = paired_change(report["phases"]["pre"]["episodes"], rows)
            report["phases"][phase]["change_from_pre"] = change
            point["change_from_pre"] = change
        report["learning_curve"].append(point)
        save()
        return rows

    def checkpoint(training, name):
        path = training.save_weights_for_sampler(run_id + "-" + name).result().path
        report["checkpoints"][name + "_sampler"] = path
        return path

    def warm_start(training, tokenizer):
        end = tokenizer.encode(END_OF_TURN, add_special_tokens=False)
        data = [
            (
                render_nonthinking_prompt(tokenizer, prompt),
                tokenizer.encode(reply, add_special_tokens=False) + end,
            )
            for prompt, reply in demonstrations(config.warm_start_scenarios_list(), config)
        ]
        report["warm_start_demonstrations"] = len(data)
        order = random.Random(config.seed)
        for epoch in range(config.warm_start_epochs):
            order.shuffle(data)
            for start in range(0, len(data), config.warm_start_batch):
                chunk = data[start : start + config.warm_start_batch]
                tokens = sum(len(p) + len(r) - 1 for p, r in chunk)
                guard.reserve(training=tokens)
                forward = training.forward_backward(
                    [imitation_datum(p, r) for p, r in chunk], "cross_entropy"
                ).result()
                training.optim_step(
                    tinker.AdamParams(
                        learning_rate=config.warm_start_learning_rate, grad_clip_norm=1.0
                    )
                ).result()
                report["warm_start_steps"] += 1
                report["warm_start"].append(
                    {
                        "epoch": epoch,
                        "datums": len(chunk),
                        "training_tokens": tokens,
                        "reply_tokens": sum(len(r) for _, r in chunk),
                        "forward_backward_metrics": dict(getattr(forward, "metrics", {}) or {}),
                    }
                )
                save()
            print(f"warm start epoch {epoch + 1}: {report['warm_start_steps']} steps", flush=True)

    service = service_factory()
    status = "errored"
    try:
        metadata = {"task": PILOT_VERSION, "domain": config.domain}
        if config.init_state:
            # Weights only; the optimizer starts fresh for this run's learning rate.
            training = service.create_training_client_from_state(
                config.init_state, user_metadata=metadata
            )
        else:
            training = service.create_lora_training_client(
                base_model=TINKER_BASE_MODEL,
                rank=config.lora_rank,
                seed=config.seed,
                user_metadata=metadata,
            )
        tokenizer = training.get_tokenizer()
        pre = evaluate(
            service.create_sampling_client(model_path=checkpoint(training, "pre")),
            tokenizer,
            "pre",
        )
        warm = None
        if config.warm_start_scenarios:
            warm_start(training, tokenizer)
            warm = evaluate(
                service.create_sampling_client(model_path=checkpoint(training, "warm")),
                tokenizer,
                "warm",
            )
        train_scenarios, train_rows = config.train_scenarios_list(), []
        intermediate = set(config.intermediate_eval_updates())
        for start in range(0, len(train_scenarios), config.scenarios_per_update):
            update = len(report["updates"]) + 1
            sampler = training.save_weights_and_get_sampling_client()
            groups = [
                [PilotEpisode(s, config, sample_index=k) for k in range(config.group_size)]
                for s in train_scenarios[start : start + config.scenarios_per_update]
            ]
            rollout(
                [e for group in groups for e in group],
                sampler,
                tokenizer,
                config,
                guard,
                temperature=1.0,
                seed=config.seed + 100_000 * update,
                explore_rate=config.explore_ask_rate,
            )
            paired = None
            if config.estimator == "paired":
                paired = paired_branches(
                    groups, sampler, tokenizer, config, guard, seed=config.seed + 100_000 * update
                )
            batch, advantages = training_batch(groups, config.advantage_scale, config.estimator)
            rows = [e.row() for group in groups for e in group]
            train_rows.extend(rows)
            record = {
                "update": update,
                "scenarios": [g[0].spec.instance_id for g in groups],
                "returns": [r["return"] for r in rows],
                "asks": [r["asks"] for r in rows],
                "forced_asks": [r["forced_asks"] for r in rows],
                "log_weights": [r["log_weight"] for r in rows],
                "effective_sample_sizes": [
                    effective_sample_size([e.log_weight() for e in group]) for group in groups
                ],
                "nonzero_advantage_episodes": sum(a != 0.0 for a in advantages),
                "datums": len(batch),
            }
            if paired is not None:
                record["paired"] = paired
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
                record["skipped"] = "no sampled reply had a nonzero advantage"
            report["updates"].append(record)
            report["phases"]["train"] = {"summary": summarize(train_rows), "episodes": train_rows}
            save()
            paired_note = (
                f", branches {paired['branches']} ({paired['sensitive_branches']} sensitive, "
                f"{paired['outcome_changes']} changed an outcome, "
                f"{paired['alternatives_trained']} alternatives trained)"
                if paired is not None
                else ""
            )
            print(
                f"update {update}: {len(batch)} datums, "
                f"mean return {mean(record['returns']):.2f}, asks {sum(record['asks'])} "
                f"({sum(record['forced_asks'])} forced){paired_note}",
                flush=True,
            )
            if config.checkpoint_every and update % config.checkpoint_every == 0:
                report["checkpoints"][f"state_u{update}"] = (
                    training.save_state(f"{run_id}-u{update}").result().path
                )
                save()
            if update in intermediate:
                rows = evaluate(
                    service.create_sampling_client(model_path=checkpoint(training, f"u{update}")),
                    tokenizer,
                    f"u{update}",
                )
                print(f"evaluation after update {update}: {summarize(rows)}", flush=True)
        if not config.evaluate_only:
            report["checkpoints"]["final_training_state"] = (
                training.save_state(run_id + "-final").result().path
            )
        if config.evaluate_only:
            # Nothing was trained: the one evaluation is both the start and the end.
            post = pre
            print(f"evaluation only: {summarize(pre)['all']}", flush=True)
        elif train_scenarios:
            final = checkpoint(training, "final")
            post = evaluate(service.create_sampling_client(model_path=final), tokenizer, "post")
        else:
            post = warm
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


def with_overrides(config: PilotConfig, **changes) -> PilotConfig:
    return replace(config, **{k: v for k, v in changes.items() if v is not None})
