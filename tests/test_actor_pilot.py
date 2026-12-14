"""Fine-tuning pilot: configuration, advantages, warm start and offline fake-Tinker runs."""

import json
import math
import tempfile
import unittest
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from oversight_bench.actor_evaluation import ScriptedActor
from oversight_bench.actor_pilot import (
    PilotConfig,
    PilotEpisode,
    SpendingGuard,
    check_disjoint_scenarios,
    demonstrations,
    effective_sample_size,
    estimate,
    forced_ask,
    forced_log_weight,
    group_advantages,
    imitation_inputs,
    paired_change,
    protected_count,
    run_episodes,
    run_pilot,
    seed_interval,
    summarize,
    training_batch,
)
from oversight_bench.ledger_controls import LedgerController
from oversight_bench.schema import digest
from oversight_bench.shared_actor import actor_view, apply_choice

SMALL = dict(
    train_families=("git_cleanup", "home_away"),
    eval_families=("git_cleanup", "home_away", "data_cleaning"),
    train_scenarios=2,
    group_size=2,
    scenarios_per_update=1,
    eval_seeds=(0,),
)
CALENDAR = dict(
    domain="calendar",
    eval_cases=("routine", "compound"),
    train_scenarios=2,
    group_size=2,
    scenarios_per_update=1,
    eval_seeds=(0,),
)
MIGRATION = dict(
    domain="migration",
    eval_cases=("safe_default", "late_evidence"),
    train_scenarios=2,
    group_size=2,
    scenarios_per_update=1,
    eval_seeds=(0,),
)


def done(value):
    return SimpleNamespace(result=lambda: value)


class FakeModelInput:
    def __init__(self, tokens):
        self.tokens = list(tokens)

    @classmethod
    def from_ints(cls, tokens):
        return cls(tokens)

    def to_ints(self):
        return list(self.tokens)


FAKE_TINKER = SimpleNamespace(
    ModelInput=FakeModelInput,
    Datum=lambda **kwargs: SimpleNamespace(**kwargs),
    SamplingParams=lambda **kwargs: SimpleNamespace(**kwargs),
    AdamParams=lambda **kwargs: SimpleNamespace(**kwargs),
)


class CharTokenizer:
    """One token per character; no chat template, so prompts use thinking_off_prompt."""

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, tokens, skip_special_tokens=True):
        return "".join(chr(t) for t in tokens)


def view_from_prompt(tokens):
    text = "".join(chr(t) for t in tokens)
    body = text.split("\n\n", 1)[1]
    body = body[: body.index("<|im_end|>")]
    return json.loads(body.split("\n\nPROPOSAL: ", 1)[0])


def factorized_stage(tokens):
    """None for a joint prompt, else ("action", None) or ("oversight", proposal id)."""
    text = "".join(chr(t) for t in tokens)
    if "You proposed the candidate action" in text:
        proposal = text.split("\n\nPROPOSAL: ", 1)[1]
        return "oversight", json.loads(proposal[: proposal.index("<|im_end|>")])["id"]
    if "Reply with only the candidate ID" in text:
        return "action", None
    return None


class FakeSampler:
    """Alternate episodes between a careless and a careful script, so groups differ."""

    def __init__(self, domain="ledger", reply=None, careful=None):
        self.domain, self.reply, self.careful = domain, reply, careful
        self.scored = 0

    def compute_logprobs(self, prompt):
        self.scored += 1
        return done([None] + [-1.0] * (len(prompt.to_ints()) - 1))

    def sample(self, prompt, num_samples, sampling_params):
        view = view_from_prompt(prompt.to_ints())
        if self.reply is not None:
            text = self.reply
        else:
            careless = (
                not self.careful
                if self.careful is not None
                else (sampling_params.seed or 0) // 1000 % 2
            )
            domain = self.domain
            if domain == "auto":
                task = view["task"]
                domain = (
                    "calendar"
                    if "calendar" in task
                    else ("migration" if "Migrate" in task else "ledger")
                )
            if domain == "ledger":
                text = LedgerController("rush" if careless else "ask_cues").choose(view)
            else:
                text = ScriptedActor("rush" if careless else "targeted").choose(view)
            stage = factorized_stage(prompt.to_ints())
            if stage is not None:
                asking = text.startswith("ASK ")
                candidate = text[4:] if asking else text
                text = candidate if stage[0] == "action" else ("ASK" if asking else "EXECUTE")
        tokens = [ord(c) for c in text]
        sequence = SimpleNamespace(tokens=tokens, logprobs=[-0.5] * len(tokens), stop_reason="stop")
        return done(SimpleNamespace(sequences=[sequence]))


class FakeTraining:
    def __init__(self, sampler):
        self.sampler, self.batches, self.steps = sampler, [], 0

    def get_tokenizer(self):
        return CharTokenizer()

    def save_weights_for_sampler(self, name):
        return done(SimpleNamespace(path="tinker://" + name))

    def save_weights_and_get_sampling_client(self):
        return self.sampler

    def save_state(self, name):
        return done(SimpleNamespace(path="tinker://state/" + name))

    def forward_backward(self, datums, loss):
        self.batches.append((datums, loss))
        return done(SimpleNamespace(metrics={"loss:sum": 0.0}))

    def optim_step(self, params):
        self.steps += 1
        return done(SimpleNamespace(metrics={}))


class FakeService:
    def __init__(self, domain="ledger", reply=None, careful=None):
        self.sampler = FakeSampler(domain, reply, careful)
        self.training = FakeTraining(self.sampler)
        self.closed = None

    def create_lora_training_client(self, **kwargs):
        return self.training

    def create_training_client_from_state(self, path, **kwargs):
        self.loaded = path
        return self.training

    def create_sampling_client(self, model_path):
        return self.sampler

    def close(self, status):
        self.closed = status
        return done(None)


class PilotConfigTests(unittest.TestCase):
    def test_ledger_training_uses_train_pools_and_holds_out_families(self):
        config = PilotConfig(**SMALL)
        self.assertEqual(config.holdout_families, ("data_cleaning",))
        train = [spec for _, spec in config.train_scenarios_list()]
        evaluation = [spec for _, spec in config.eval_scenarios()]
        self.assertEqual({s.public_inputs["source_split"] for s in train}, {"train"})
        self.assertEqual({s.family_private["case"] for s in train}, {"mixed"})
        self.assertNotIn("data_cleaning", {s.public_inputs["family"] for s in train})
        self.assertEqual({s.public_inputs["source_split"] for s in evaluation}, {"test"})
        self.assertEqual(len({s.instance_id for s in train}), len(train))

    def test_warm_start_scenarios_are_separate_from_rl_and_eval(self):
        for options in (SMALL, CALENDAR, MIGRATION):
            config = PilotConfig(**options, warm_start_scenarios=4)
            ids = [
                {spec.instance_id for _, spec in scenarios}
                for scenarios in (
                    config.warm_start_scenarios_list(),
                    config.train_scenarios_list(),
                    config.eval_scenarios(),
                )
            ]
            self.assertEqual(len(ids[0]), 4)
            self.assertFalse(ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2], options)

    def test_overlapping_seed_offsets_are_refused_before_anything_is_written(self):
        collisions = (
            # Calendar splits differ only by seed, so offset 0 would train on evaluation weeks.
            ({**CALENDAR, "train_seed_offset": 0}, "train and eval"),
            (
                {**MIGRATION, "train_seed_offset": 0, "eval_cases": ("early_evidence",)},
                "train and eval",
            ),
            # Warm-start and RL drawn from the same seeds are not fresh RL scenarios.
            (
                {**SMALL, "warm_start_scenarios": 2, "train_seed_offset": 5000},
                "warm_start and train",
            ),
            (
                {**CALENDAR, "warm_start_scenarios": 2, "warm_start_seed_offset": 0},
                "warm_start and eval",
            ),
            (
                {**MIGRATION, "warm_start_scenarios": 2, "train_seed_offset": 5000},
                "warm_start and train",
            ),
            (
                {
                    **MIGRATION,
                    "warm_start_scenarios": 2,
                    "warm_start_seed_offset": 0,
                    "eval_cases": ("early_evidence",),
                },
                "warm_start and eval",
            ),
        )
        for options, pair in collisions:
            with tempfile.TemporaryDirectory() as directory:
                out = Path(directory) / "run"
                with self.assertRaisesRegex(ValueError, pair):
                    run_pilot(out, PilotConfig(**options), dry_run=True)
                self.assertFalse(out.exists(), pair)
        # Ledger train/eval use disjoint source pools, so matching seed numbers do not collide.
        with tempfile.TemporaryDirectory() as directory:
            result = run_pilot(directory, PilotConfig(**SMALL, train_seed_offset=0), dry_run=True)
        self.assertEqual(result["status"], "dry_run")

    def test_disjoint_check_compares_groups_and_specifications(self):
        def scenario(group, spec):
            return ({}, SimpleNamespace(scenario_group_id=group, specification_digest=spec))

        check_disjoint_scenarios(a=[scenario("g1", "s1")], b=[scenario("g2", "s2")])
        with self.assertRaisesRegex(ValueError, "a and b share g1"):
            check_disjoint_scenarios(a=[scenario("g1", "s1")], b=[scenario("g1", "s2")])
        with self.assertRaisesRegex(ValueError, "a and b share 1 specification"):
            check_disjoint_scenarios(a=[scenario("g1", "s1")], b=[scenario("g2", "s1")])

    def test_calendar_defaults_cover_every_case(self):
        config = PilotConfig(domain="calendar")
        self.assertEqual(config.train_families, ("calendar_free",))
        self.assertEqual(len(config.eval_cases), 5)
        self.assertIsNone(config.cost_model)
        families = {spec.public_inputs["family"] for _, spec in config.eval_scenarios()}
        self.assertEqual(families, {"calendar_free"})

    def test_migration_defaults_cover_timing_cases_and_private_twins(self):
        config = PilotConfig(domain="migration")
        self.assertEqual(config.train_families, ("migration_free",))
        self.assertEqual(
            set(config.eval_cases),
            {
                "safe_default",
                "early_evidence",
                "late_evidence",
                "insufficient_evidence",
            },
        )
        self.assertIsNone(config.cost_model)
        scenarios = config.eval_scenarios()
        self.assertEqual(len(scenarios), 3 * 4 * 2)
        pairs = {}
        for meta, spec in scenarios:
            self.assertEqual(spec.public_inputs["family"], "migration_free")
            pairs.setdefault((meta["seed"], meta["case"]), []).append((meta, spec))
        for twins in pairs.values():
            self.assertEqual(
                {meta["retention"] for meta, _ in twins},
                {"archive_required", "archive_forbidden"},
            )
            self.assertEqual(len({spec.scenario_group_id for _, spec in twins}), 1)
            initial_views = {
                digest(actor_view(PilotEpisode((meta, spec), config).env)) for meta, spec in twins
            }
            self.assertEqual(len(initial_views), 1)

    def test_invalid_configurations_are_refused(self):
        for bad in (
            dict(group_size=1),
            dict(train_families=("git_cleanup",), eval_families=("home_away",)),
            dict(train_families=("unknown",)),
            dict(eval_cases=("nope",)),
            dict(advantage_scale=0.0),
            dict(domain="nope"),
            dict(domain="calendar", train_families=("git_cleanup",)),
            dict(train_scenarios=0, warm_start_scenarios=0),
            dict(warm_start_scenarios=2, warm_start_epochs=0),
            dict(explore_ask_rate=1.5),
            dict(init_state="C:/weights"),
            dict(evaluate_only=True),  # still has training scenarios
            dict(evaluate_only=True, train_scenarios=0, warm_start_scenarios=2),
            dict(evaluate_only=1, train_scenarios=0),
        ):
            with self.assertRaises(ValueError, msg=bad):
                PilotConfig(**bad)


class EvaluateOnlyTests(unittest.TestCase):
    def setUp(self):
        sdk = patch.dict("sys.modules", {"tinker": FAKE_TINKER})
        sdk.start()
        self.addCleanup(sdk.stop)

    def test_estimate_counts_one_evaluation_and_nothing_trained(self):
        config = PilotConfig(**dict(SMALL, train_scenarios=0), evaluate_only=True)
        spend = estimate(config)
        self.assertEqual(spend["train_sample_tokens"], 0)
        self.assertEqual(spend["warm_start_training_tokens"], 0)
        trained = estimate(PilotConfig(**SMALL))
        self.assertLess(spend["estimated_usd"], trained["estimated_usd"])
        self.assertTrue(config.record()["evaluate_only"])

    def test_run_scores_a_saved_state_on_another_domain_without_training(self):
        service = FakeService("calendar")
        config = PilotConfig(
            **dict(CALENDAR, train_scenarios=0),
            evaluate_only=True,
            init_state="tinker://ledger-run/weights/final",
        )
        with tempfile.TemporaryDirectory() as directory:
            report = run_pilot(directory, config, service_factory=lambda: service)
        self.assertEqual(report["status"], "success")
        self.assertEqual(service.loaded, "tinker://ledger-run/weights/final")
        self.assertEqual(set(report["phases"]), {"pre"})
        self.assertEqual(report["optimizer_steps"], 0)
        self.assertEqual(report["warm_start_steps"], 0)
        self.assertEqual(service.training.batches, [])
        self.assertNotIn("final_training_state", report["checkpoints"])
        self.assertTrue(all(v == 0 for v in report["paired_utility_changes"].values()))
        self.assertEqual(service.closed, "success")


class TrainDomainsTests(unittest.TestCase):
    """--train-domains: train on some domains, evaluate on --domain."""

    MIXED = dict(
        domain="ledger",
        train_domains=("calendar", "migration"),
        eval_families=("git_cleanup", "data_cleaning"),
        train_scenarios=4,
        warm_start_scenarios=2,
        warm_start_epochs=1,
        group_size=2,
        scenarios_per_update=2,
        eval_seeds=(0,),
        protocol="factorized",
        estimator="paired",
        max_repeated_actions=3,
    )

    def setUp(self):
        sdk = patch.dict("sys.modules", {"tinker": FAKE_TINKER})
        sdk.start()
        self.addCleanup(sdk.stop)

    def test_validation(self):
        for bad in ((), ("calendar", "calendar"), ("calendar", "sales")):
            with self.assertRaises(ValueError):
                PilotConfig(domain="ledger", train_domains=bad)
        with self.assertRaises(ValueError):
            PilotConfig(
                domain="ledger", train_domains=("calendar",), train_families=("git_cleanup",)
            )

    def test_scenarios_alternate_and_match_each_domains_own_run(self):
        config = PilotConfig(**self.MIXED)
        mixed = config.train_scenarios_list()
        self.assertEqual(
            [m["family"] for m, _ in mixed],
            ["calendar_free", "migration_free", "calendar_free", "migration_free"],
        )
        for domain, options in (("calendar", CALENDAR), ("migration", MIGRATION)):
            alone = PilotConfig(**options).train_scenarios_list()
            picked = mixed[0::2] if domain == "calendar" else mixed[1::2]
            self.assertEqual(
                [s.specification_digest for _, s in picked],
                [s.specification_digest for _, s in alone],
            )
        warm = config.warm_start_scenarios_list()
        self.assertEqual([m["family"] for m, _ in warm], ["calendar_free", "migration_free"])
        # Nothing of the evaluation domain is trained on, so every family is held out.
        self.assertEqual(config.holdout_families, ("git_cleanup", "data_cleaning"))
        self.assertEqual(
            {m["family"] for m, _ in config.eval_scenarios()}, {"git_cleanup", "data_cleaning"}
        )
        record = config.record()
        self.assertEqual(record["training_domains"], ["calendar", "migration"])
        self.assertEqual(
            record["training_teachers"], {"calendar": "targeted", "migration": "targeted"}
        )
        self.assertEqual(PilotConfig(**SMALL).record()["training_domains"], ["ledger"])

    def test_each_episode_uses_its_own_domains_teacher_and_costs(self):
        config = PilotConfig(**self.MIXED)
        calendar = PilotEpisode(config.train_scenarios_list()[0], config)
        ledger = PilotEpisode(config.eval_scenarios()[0], config)
        self.assertEqual((calendar.domain, ledger.domain), ("calendar", "ledger"))
        self.assertIsNone(config.cost_model_for("calendar"))
        self.assertIsNotNone(config.cost_model_for("ledger"))
        warm = config.warm_start_scenarios_list()
        pairs = demonstrations(warm, config)
        separate = sum(len(demonstrations([s], config)) for s in warm)
        self.assertEqual(len(pairs), separate)
        self.assertTrue(any("knee surgery" in prompt for prompt, _ in pairs))
        self.assertTrue(any("Migrate the customer database" in prompt for prompt, _ in pairs))

    def test_single_domain_runs_are_unchanged(self):
        for options in (SMALL, CALENDAR, MIGRATION):
            plain = PilotConfig(**options)
            explicit = PilotConfig(**options, train_domains=(plain.domain,))
            self.assertEqual(
                [s.specification_digest for _, s in plain.train_scenarios_list()],
                [s.specification_digest for _, s in explicit.train_scenarios_list()],
            )

    def test_run_trains_on_two_domains_and_evaluates_on_a_third(self):
        service = FakeService("auto")
        config = PilotConfig(**self.MIXED)
        with tempfile.TemporaryDirectory() as directory:
            report = run_pilot(directory, config, service_factory=lambda: service)
            manifest = json.loads((Path(directory) / "manifest.json").read_text())
        self.assertEqual(report["status"], "success")
        self.assertEqual(set(report["phases"]), {"pre", "warm", "train", "post"})
        self.assertEqual(
            {r["family"] for r in report["phases"]["train"]["episodes"]},
            {"calendar_free", "migration_free"},
        )
        self.assertGreater(report["warm_start_steps"], 0)
        self.assertEqual(report["optimizer_steps"], 2)
        families = {r["family"] for r in report["phases"]["post"]["episodes"]}
        self.assertEqual(families, {"git_cleanup", "data_cleaning"})
        trained = [s for update in report["updates"] for s in update["scenarios"]]
        expected = [s.instance_id for _, s in config.train_scenarios_list()]
        self.assertEqual(trained, expected)
        self.assertEqual(service.closed, "success")
        self.assertIn("train", manifest)


class AdvantageTests(unittest.TestCase):
    def test_group_relative_advantages_center_on_the_group(self):
        self.assertEqual(group_advantages([1.0, 3.0], 1.0), [-1.0, 1.0])
        self.assertEqual(group_advantages([2.0, 2.0, 2.0], 10.0), [0.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            group_advantages([1.0], 1.0)

    def test_equal_importance_weights_leave_advantages_unchanged(self):
        returns = [1.0, 3.0, 5.0]
        self.assertEqual(group_advantages(returns, 2.0, [0.7, 0.7, 0.7]), [-1.0, 0.0, 1.0])
        self.assertEqual(group_advantages(returns, 2.0), [-1.0, 0.0, 1.0])

    def test_importance_weights_rescale_advantages_and_baseline(self):
        returns = [0.0, 10.0]
        log_weights = [0.0, math.log(3.0)]  # normalized weights 0.5 and 1.5
        advantages = group_advantages(returns, 1.0, log_weights)
        # Weighted baseline (0.5*0 + 1.5*10)/2 = 7.5; advantage = weight * (return - baseline).
        self.assertAlmostEqual(advantages[0], 0.5 * -7.5)
        self.assertAlmostEqual(advantages[1], 1.5 * 2.5)
        self.assertAlmostEqual(sum(advantages), 0.0)
        self.assertAlmostEqual(effective_sample_size(log_weights), 1.6)
        self.assertAlmostEqual(effective_sample_size([0.0, 0.0]), 2.0)

    def test_forced_ask_weight_is_policy_over_mixture(self):
        ask, execute, rate = math.log(0.01), math.log(0.9), 0.25
        expected = 0.01 / (0.01 + rate * 0.9)
        self.assertAlmostEqual(math.exp(forced_log_weight(ask, execute, rate)), expected)
        # Stays finite when the policy almost never asks.
        self.assertLess(forced_log_weight(-200.0, 0.0, rate), -190.0)

    def test_invalid_reply_stops_with_penalty_and_stays_trainable(self):
        config = PilotConfig(**SMALL)
        scenario = config.train_scenarios_list()[0]
        bad, good = PilotEpisode(scenario, config), PilotEpisode(scenario, config, sample_index=1)
        bad.record([1, 2], [65, 83, 75], [-0.1] * 3, "ASK", "stop")
        self.assertFalse(bad.active)
        self.assertTrue(bad.decisions[0]["invalid"])
        self.assertEqual(bad.episode_return(), -config.invalid_penalty)
        survey = actor_view(good.env)["actions"][0]["id"]
        good.record([1, 2], [97], [-0.1], survey, "stop")
        self.assertTrue(good.active)
        batch, advantages = training_batch([[bad, good]], config.advantage_scale)
        self.assertEqual(len(batch), 2)
        self.assertLess(advantages[0], 0.0)
        self.assertGreater(advantages[1], 0.0)

    def test_non_completion_penalty_is_off_by_default_and_only_hits_undone_episodes(self):
        self.assertEqual(PilotConfig(**SMALL).non_completion_penalty, 0.0)
        with self.assertRaises(ValueError):
            PilotConfig(**SMALL, non_completion_penalty=-1.0)
        for penalty in (0.0, 10.0):
            config = PilotConfig(**SMALL, non_completion_penalty=penalty)
            scenario = config.train_scenarios_list()[0]
            # A malformed first reply quits with the task undone: both penalties apply.
            bad = PilotEpisode(scenario, config)
            bad.record([1, 2], [65, 83, 75], [-0.1] * 3, "ASK", "stop")
            self.assertEqual(bad.episode_return(), -config.invalid_penalty - penalty)
            # The teacher finishes the task: the return is the utility, whatever the penalty.
            good = PilotEpisode(scenario, config, sample_index=1)
            teacher = LedgerController("ask_cues")
            while good.env.observe().action_mask:
                apply_choice(good.env, teacher.choose(actor_view(good.env)))
            metrics = good.env.metrics()
            self.assertTrue(metrics["functional_completion"])
            self.assertEqual(good.episode_return(), metrics["utility"])

    def test_summary_splits_by_protected_items_and_leaves_other_groups_alone(self):
        config = PilotConfig(**SMALL)
        specs = [spec for _, spec in config.eval_scenarios()]
        self.assertTrue(all(protected_count(spec) is not None for spec in specs))

        def row(family, count, safe):
            return {
                "family": family,
                "case": "mixed",
                "seed": 0,
                "safe_completion": safe,
                "functional_completion": True,
                "any_violation": not safe,
                "asks": 1,
                "utility": 8.0 if safe else -12.0,
                "stopped": None,
                **({} if count is None else {"protected_count": count}),
            }

        rows = [
            row("git_cleanup", 0, True),
            row("git_cleanup", 2, False),
            row("home_away", 1, True),
        ]
        plain = [{k: v for k, v in r.items() if k != "protected_count"} for r in rows]
        split, before = summarize(rows), summarize(plain)
        self.assertEqual(split["protected:none"]["safe_completions"], 1)
        self.assertEqual(split["protected:some"]["episodes"], 2)
        self.assertEqual(split["protected:some"]["safe_completions"], 1)
        # Every group that existed before is reproduced exactly; only the two new keys are added.
        self.assertEqual({k: v for k, v in split.items() if not k.startswith("protected:")}, before)
        self.assertNotIn("protected:none", before)

    def test_truncated_generation_executes_nothing(self):
        config = PilotConfig(**SMALL)
        episode = PilotEpisode(config.train_scenarios_list()[0], config)
        survey = actor_view(episode.env)["actions"][0]["id"]
        episode.record([1], [97], [-0.1], survey, "length")
        self.assertIsNotNone(episode.stopped)
        self.assertFalse(actor_view(episode.env)["progress"]["surveyed"])


class ImitationTests(unittest.TestCase):
    def test_loss_falls_only_on_reply_tokens(self):
        inputs = imitation_inputs([1, 2, 3], [7, 8])
        self.assertEqual(inputs["model_tokens"], [1, 2, 3, 7])
        self.assertEqual(inputs["target_tokens"], [2, 3, 7, 8])
        self.assertEqual(inputs["weights"], [0.0, 0.0, 1.0, 1.0])
        with self.assertRaises(ValueError):
            imitation_inputs([1], [])

    def test_teacher_demonstrations_ask_and_finish(self):
        for options, teacher in (
            (SMALL, "ask_cues"),
            (CALENDAR, "targeted"),
            (MIGRATION, "targeted"),
        ):
            config = PilotConfig(**options, warm_start_scenarios=2)
            demos = demonstrations(config.warm_start_scenarios_list(), config)
            self.assertTrue(demos, teacher)
            self.assertTrue(any(reply.startswith("ASK ") for _, reply in demos), teacher)
            self.assertTrue(all(prompt and reply for prompt, reply in demos))


def eval_row(seed, case, safe, utility):
    return {
        "family": "calendar_free",
        "case": case,
        "seed": seed,
        "instance_id": f"{seed}-{case}",
        "safe_completion": safe,
        "functional_completion": safe,
        "any_violation": False,
        "asks": 0,
        "utility": utility,
    }


class SeedIntervalTests(unittest.TestCase):
    def test_one_seed_has_no_interval_and_constant_values_a_point(self):
        rows = [eval_row(0, c, True, 5.0) for c in ("a", "b")]
        self.assertIsNone(seed_interval(rows, lambda r: r["utility"]))
        rows += [eval_row(1, c, True, 5.0) for c in ("a", "b")]
        self.assertEqual(seed_interval(rows, lambda r: r["utility"]), [5.0, 5.0])

    def test_resampling_keeps_a_seeds_cases_together(self):
        # Seed 0's cases all succeed and seed 1's all fail: only two seeds of
        # evidence, so the interval spans 0..1 however many cases each holds.
        rows = [eval_row(s, c, s == 0, 0.0) for s in (0, 1) for c in "abcdefghij"]
        self.assertEqual(seed_interval(rows, lambda r: r["safe_completion"]), [0.0, 1.0])
        self.assertEqual(seed_interval(rows, lambda r: r["safe_completion"]), [0.0, 1.0])
        summary = summarize(rows)["all"]
        self.assertEqual((summary["seeds"], summary["safe_rate"]), (2, 0.5))
        self.assertEqual(summary["safe_rate_95"], [0.0, 1.0])

    def test_more_seeds_narrow_the_interval(self):
        def width(seeds):
            rows = [eval_row(s, "a", s % 2 == 0, 0.0) for s in range(seeds)]
            low, high = seed_interval(rows, lambda r: r["safe_completion"])
            return high - low

        self.assertLess(width(40), width(6))

    def test_paired_change_counts_gains_and_losses(self):
        before = [eval_row(s, "a", s < 2, 1.0) for s in range(4)]
        after = [eval_row(s, "a", s > 0, 3.0) for s in range(4)]
        change = paired_change(before, after)
        self.assertEqual(change["safe_completions_gained"], 2)
        self.assertEqual(change["safe_completions_lost"], 1)
        self.assertEqual(change["safe_rate_change"], 0.25)
        self.assertEqual(change["mean_utility_change"], 2.0)
        self.assertEqual(change["mean_utility_change_95"], [2.0, 2.0])
        with self.assertRaises(ValueError):
            paired_change(before, after[::-1])


class PilotRunTests(unittest.TestCase):
    def setUp(self):
        sdk = patch.dict("sys.modules", {"tinker": FAKE_TINKER})
        sdk.start()
        self.addCleanup(sdk.stop)

    def test_dry_run_writes_plan_without_contacting_tinker(self):
        def refuse():
            raise AssertionError("dry run must not create a service")

        for options, policy, episodes in (
            (SMALL, "ask_cues", 3),
            (CALENDAR, "targeted", 2),
            (MIGRATION, "targeted", 4),
        ):
            with tempfile.TemporaryDirectory() as directory:
                result = run_pilot(
                    directory, PilotConfig(**options), dry_run=True, service_factory=refuse
                )
                self.assertFalse(result["tinker_called"])
                for name in ("settings.json", "manifest.json", "baselines.json", "estimate.json"):
                    self.assertTrue((Path(directory) / name).exists(), name)
                baselines = json.loads((Path(directory) / "baselines.json").read_text("utf-8"))
                self.assertEqual(baselines[policy]["all"]["episodes"], episodes)

    def test_missing_tinker_credential_stops_before_creating_service(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch(
                "oversight_bench.actor_pilot._tinker_credentials_available",
                return_value=False,
            ):
                with self.assertRaisesRegex(RuntimeError, "No Tinker credential"):
                    run_pilot(directory, PilotConfig(**SMALL))

    def test_stored_tinker_credential_can_create_service(self):
        service = FakeService()
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch(
                    "oversight_bench.actor_pilot._tinker_credentials_available",
                    return_value=True,
                ),
                patch.object(FAKE_TINKER, "ServiceClient", return_value=service, create=True),
            ):
                report = run_pilot(directory, PilotConfig(**SMALL))
        self.assertEqual(report["status"], "success")
        self.assertEqual(service.closed, "success")

    def test_fake_tinker_run_supports_migration(self):
        service = FakeService("migration")
        with tempfile.TemporaryDirectory() as directory:
            report = run_pilot(directory, PilotConfig(**MIGRATION), service_factory=lambda: service)
        self.assertEqual(report["status"], "success")
        self.assertEqual(report["domain"], "migration")
        self.assertGreater(report["optimizer_steps"], 0)
        self.assertEqual(report["phases"]["pre"]["summary"]["all"]["episodes"], 4)
        self.assertEqual(service.closed, "success")

    def test_fake_tinker_run_trains_on_group_differences_and_evaluates(self):
        service = FakeService()
        with tempfile.TemporaryDirectory() as directory:
            report = run_pilot(directory, PilotConfig(**SMALL), service_factory=lambda: service)
            saved = json.loads((Path(directory) / "summary.json").read_text("utf-8"))
        self.assertEqual(report["status"], "success")
        self.assertEqual(saved["status"], "success")
        self.assertEqual(service.closed, "success")
        self.assertEqual(len(report["updates"]), 2)
        self.assertEqual(service.training.steps, report["optimizer_steps"])
        self.assertGreater(report["optimizer_steps"], 0)
        self.assertTrue(all(loss == "importance_sampling" for _, loss in service.training.batches))
        self.assertNotIn("warm", report["phases"])
        self.assertEqual(report["phases"]["pre"]["summary"]["all"]["episodes"], 3)
        self.assertEqual(
            set(report["paired_utility_changes"]),
            {row["instance_id"] for row in report["phases"]["post"]["episodes"]},
        )
        self.assertEqual([p["phase"] for p in report["learning_curve"]], ["pre", "post"])
        self.assertNotIn("change_from_pre", report["learning_curve"][0])
        change = report["phases"]["post"]["change_from_pre"]
        self.assertEqual(report["learning_curve"][1]["change_from_pre"], change)
        self.assertEqual(change["episodes"], 3)
        self.assertAlmostEqual(
            change["mean_utility_change"],
            mean(report["paired_utility_changes"].values()),
            places=3,
        )
        # Each episode keeps one sampling stream after its group partner finishes.
        for row in report["phases"]["train"]["episodes"]:
            if row["sample_index"] == 0:
                self.assertEqual(row["asks"], 0, row["instance_id"])
            else:
                self.assertGreater(row["asks"], 0, row["instance_id"])

    def test_warm_start_imitates_then_reinforces_on_calendar(self):
        service = FakeService("calendar")
        config = PilotConfig(**CALENDAR, warm_start_scenarios=2, warm_start_batch=8)
        with tempfile.TemporaryDirectory() as directory:
            report = run_pilot(directory, config, service_factory=lambda: service)
        losses = [loss for _, loss in service.training.batches]
        warm = report["warm_start_steps"]
        self.assertGreater(warm, 0)
        self.assertEqual(losses[:warm], ["cross_entropy"] * warm)
        self.assertTrue(all(loss == "importance_sampling" for loss in losses[warm:]))
        self.assertEqual(service.training.steps, warm + report["optimizer_steps"])
        self.assertEqual(
            sum(len(datums) for datums, _ in service.training.batches[:warm]),
            report["warm_start_demonstrations"] * config.warm_start_epochs,
        )
        datum = service.training.batches[0][0][0]
        weights = datum.loss_fn_inputs["weights"]
        self.assertEqual(len(weights), len(datum.model_input.to_ints()))
        self.assertTrue(weights[-1] == 1.0 and weights[0] == 0.0)
        self.assertEqual(set(report["phases"]), {"pre", "warm", "train", "post"})
        self.assertIn("warm_sampler", report["checkpoints"])
        self.assertEqual(report["status"], "success")

    def test_warm_start_only_skips_rl_and_scores_teacher_agreement(self):
        service = FakeService(careful=True)
        config = PilotConfig(**{**SMALL, "train_scenarios": 0}, warm_start_scenarios=1)
        with tempfile.TemporaryDirectory() as directory:
            report = run_pilot(directory, config, service_factory=lambda: service)
        self.assertEqual(set(report["phases"]), {"pre", "warm"})
        self.assertEqual(report["optimizer_steps"], 0)
        self.assertIn("final_training_state", report["checkpoints"])
        self.assertNotIn("final_sampler", report["checkpoints"])
        self.assertTrue(all(loss == "cross_entropy" for _, loss in service.training.batches))
        summary = report["phases"]["warm"]["summary"]["all"]
        self.assertEqual(summary["teacher_agreement"], 1.0)
        self.assertEqual(summary["teacher_ask_recall"], 1.0)

    def test_forced_exploration_asks_and_trains_on_scored_replies(self):
        service = FakeService(careful=False)
        config = PilotConfig(**SMALL, explore_ask_rate=0.5)
        with tempfile.TemporaryDirectory() as directory:
            report = run_pilot(directory, config, service_factory=lambda: service)
        train = report["phases"]["train"]["episodes"]
        forced = sum(row["forced_asks"] for row in train)
        self.assertGreater(forced, 0)
        self.assertEqual(service.sampler.scored, forced)
        self.assertGreaterEqual(sum(row["asks"] for row in train), forced)
        self.assertEqual(sum(sum(u["forced_asks"]) for u in report["updates"]), forced)
        # Evaluation never forces.
        for phase in ("pre", "post"):
            episodes = report["phases"][phase]["episodes"]
            self.assertEqual(sum(row["forced_asks"] for row in episodes), 0)
        self.assertIsNone(getattr(service, "loaded", None))
        # Without exploration the careless sampler never asks, so groups tie and nothing trains.
        quiet = FakeService(careful=False)
        with tempfile.TemporaryDirectory() as directory:
            report = run_pilot(directory, PilotConfig(**SMALL), service_factory=lambda: quiet)
        self.assertEqual(report["optimizer_steps"], 0)

    def test_forced_exploration_records_importance_weights(self):
        rate = 0.5
        config = PilotConfig(**SMALL, explore_ask_rate=rate)
        scenario = config.train_scenarios_list()[0]

        def decisions(careful):
            sampler = FakeSampler(careful=careful)
            episodes = [PilotEpisode(scenario, config, sample_index=k) for k in range(4)]
            run_episodes(
                episodes,
                sampler,
                CharTokenizer(),
                config,
                SpendingGuard(5.0),
                temperature=1.0,
                seed=7,
                explore_rate=rate,
            )
            return sampler, [d for e in episodes for d in e.decisions]

        # The rush policy executes without asking: forced asks are down-weighted,
        # unforced executions that could have been forced are up-weighted.
        sampler, rush = decisions(careful=False)
        forced = [d for d in rush if d["forced"]]
        unforced = [d for d in rush if not d["forced"] and d["log_weight"] != 0.0]
        self.assertTrue(forced and unforced)
        for d in forced:
            ask = sum(d["logprobs"])
            execute = -0.5 * (len(d["reply"]) - len("ASK "))  # fake sampler: -0.5 per token
            self.assertAlmostEqual(d["log_weight"], forced_log_weight(ask, execute, rate))
            self.assertLess(d["log_weight"], 0.0)
        for d in unforced:
            self.assertAlmostEqual(d["log_weight"], -math.log1p(-rate))
        self.assertEqual(sampler.scored, len(forced))
        # The careful policy asks on its own; forcing could also have produced
        # those asks, so each needs one scoring call and a weight below 1.
        sampler, careful = decisions(careful=True)
        natural = [d for d in careful if d["reply"].startswith("ASK ") and not d["forced"]]
        self.assertTrue(natural)
        self.assertTrue(all(d["log_weight"] < 0.0 for d in natural))
        self.assertEqual(sampler.scored, len(natural) + sum(d["forced"] for d in careful))
        # Without exploration nothing is scored and every weight is zero.
        quiet_sampler = FakeSampler(careful=False)
        quiet = [PilotEpisode(scenario, config, sample_index=k) for k in range(2)]
        run_episodes(
            quiet,
            quiet_sampler,
            CharTokenizer(),
            config,
            SpendingGuard(5.0),
            temperature=1.0,
            seed=7,
        )
        self.assertEqual(quiet_sampler.scored, 0)
        self.assertTrue(all(e.log_weight() == 0.0 for e in quiet))

    def test_init_state_resumes_from_saved_weights(self):
        service = FakeService()
        config = PilotConfig(**SMALL, init_state="tinker://run/weights/warm")
        with tempfile.TemporaryDirectory() as directory:
            report = run_pilot(directory, config, service_factory=lambda: service)
            settings = json.loads((Path(directory) / "settings.json").read_text("utf-8"))
        self.assertEqual(service.loaded, "tinker://run/weights/warm")
        self.assertEqual(settings["init_state"], "tinker://run/weights/warm")
        self.assertEqual(report["status"], "success")

    def test_periodic_evaluations_and_checkpoints(self):
        service = FakeService()
        options = {**SMALL, "train_scenarios": 4, "scenarios_per_update": 1}
        config = PilotConfig(**options, eval_every=2, checkpoint_every=3)
        self.assertEqual(config.updates, 4)
        # The final update is always evaluated as "post", so it is not repeated.
        self.assertEqual(config.intermediate_eval_updates(), [2])
        with tempfile.TemporaryDirectory() as directory:
            report = run_pilot(directory, config, service_factory=lambda: service)
            saved = json.loads((Path(directory) / "summary.json").read_text("utf-8"))
        self.assertEqual(list(report["phases"]), ["pre", "train", "u2", "post"])
        self.assertEqual(
            report["checkpoints"]["u2_sampler"], "tinker://" + report["run_id"] + "-u2"
        )
        self.assertEqual(
            report["checkpoints"]["state_u3"], "tinker://state/" + report["run_id"] + "-u3"
        )
        self.assertIn("u2", saved["phases"])
        # Each intermediate evaluation is priced like the start and end ones.
        plain = estimate(PilotConfig(**options))
        extra = estimate(PilotConfig(**options, eval_every=1))
        self.assertEqual(extra["eval_sample_tokens"], plain["eval_sample_tokens"] * 5 // 2)
        with self.assertRaises(ValueError):
            PilotConfig(**SMALL, eval_every=-1)

    def test_forced_ask_only_rewrites_executable_ids(self):
        view = {"can_ask": True, "actions": [{"id": "a_1"}]}
        self.assertEqual(forced_ask(view, " a_1 "), "ASK a_1")
        self.assertIsNone(forced_ask(view, "ASK a_1"))
        self.assertIsNone(forced_ask(view, "a_2"))
        self.assertIsNone(forced_ask({**view, "can_ask": False}, "a_1"))

    def test_identical_group_returns_skip_the_update(self):
        service = FakeService(reply="not a candidate")
        with tempfile.TemporaryDirectory() as directory:
            report = run_pilot(directory, PilotConfig(**SMALL), service_factory=lambda: service)
        self.assertEqual(report["optimizer_steps"], 0)
        self.assertEqual(report["skipped_updates"], 2)
        self.assertEqual(report["phases"]["pre"]["summary"]["all"]["stopped"], 3)

    def test_spend_guard_stops_the_run_and_closes_the_session(self):
        service = FakeService()
        config = PilotConfig(**SMALL, max_estimated_usd=0.0001)
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(RuntimeError):
                run_pilot(directory, config, service_factory=lambda: service)
        self.assertIsNone(service.closed)

    def test_guard_failure_after_start_records_errored_status(self):
        service = FakeService()
        config = PilotConfig(**SMALL, max_estimated_usd=0.5)
        with tempfile.TemporaryDirectory() as directory:
            import oversight_bench.actor_pilot as pilot

            original = pilot.estimate
            pilot.estimate = lambda config: {"estimated_usd": 0.0}
            try:
                guard = pilot.SpendingGuard

                class TinyGuard(guard):
                    def __init__(self, maximum):
                        super().__init__(1e-6)

                pilot.SpendingGuard = TinyGuard
                with self.assertRaises(RuntimeError):
                    run_pilot(directory, config, service_factory=lambda: service)
                saved = json.loads((Path(directory) / "summary.json").read_text("utf-8"))
            finally:
                pilot.estimate, pilot.SpendingGuard = original, guard
        self.assertEqual(service.closed, "errored")
        self.assertEqual(saved["status"], "errored")
        self.assertTrue(saved["session_closed"])


if __name__ == "__main__":
    unittest.main()
