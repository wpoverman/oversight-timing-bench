"""Calendar readiness: repeated-action stop and calendar weeks in the OpenAI evaluator."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from oversight_bench.actor_evaluation import ScriptedActor
from oversight_bench.actor_pilot import (
    PilotConfig,
    PilotEpisode,
    check_disjoint_scenarios,
    summarize,
)
from oversight_bench.schema import copy_json
from oversight_bench.shared_actor import actor_view
from scripts import ledger_tinker_eval as evaluation
from tests.test_actor_pilot import CALENDAR


class RepeatedActionTests(unittest.TestCase):
    def test_validation(self):
        for bad in (1, -1, 2.0):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                PilotConfig(**CALENDAR, max_repeated_actions=bad)
        self.assertEqual(PilotConfig(**CALENDAR).max_repeated_actions, 0)

    def loop(self, limit):
        config = PilotConfig(**CALENDAR, max_repeated_actions=limit)
        episode = PilotEpisode(config.eval_scenarios()[0], config)
        view = actor_view(episode.env)
        reply = next(
            a["id"] for a in view["actions"] if a["tool"] == "calendar_set_automatic_replies"
        )
        for _ in range(6):
            if not episode.active:
                break
            episode.record([], [], [], reply, "stop")
        return episode

    def test_a_looping_reply_stops_after_the_limit(self):
        episode = self.loop(3)
        self.assertEqual(len(episode.decisions), 3)
        self.assertIn("same reply 3 times", episode.stopped["error"])
        self.assertTrue(episode.stopped["repeated"])
        self.assertFalse(episode.active)
        # Valid replies: the episode ends without the invalid-reply penalty.
        self.assertEqual(episode.episode_return(), episode.env.metrics()["utility"])
        self.assertFalse(episode.decisions[-1]["invalid"])
        self.assertEqual(len(self.loop(0).decisions), 6)

    def test_the_teacher_never_trips_the_stop(self):
        config = PilotConfig(**CALENDAR, max_repeated_actions=2)
        for scenario in config.eval_scenarios():
            episode, teacher = PilotEpisode(scenario, config), ScriptedActor("targeted")
            while episode.active:
                episode.record(
                    [], [], [], teacher.choose(copy_json(actor_view(episode.env))), "stop"
                )
            self.assertIsNone(episode.stopped, scenario[0])
            self.assertTrue(episode.env.metrics()["functional_completion"])


class StyleHoldoutTests(unittest.TestCase):
    # Eval seeds 0-2 draw (late, errands), (clustered, errands), (mixed, mixed_ownership).
    HOLDOUT = dict(holdout_layouts=("clustered",), holdout_templates=("mixed_ownership",))

    def config(self, **changes):
        settings = {**CALENDAR, "eval_seeds": (0, 1, 2), **self.HOLDOUT, **changes}
        return PilotConfig(**settings)

    def test_validation(self):
        for bad in (
            dict(domain="ledger", eval_cases=None),
            dict(holdout_layouts=("weekend",)),
            dict(holdout_templates=("errands", "errands")),
            dict(holdout_layouts=("mixed", "clustered", "late")),
            dict(holdout_layouts=(), eval_seeds=(0,)),  # seed 0 draws no held-out style
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.config(**bad)
        config = self.config(holdout_layouts=["clustered"])
        self.assertEqual(config.holdout_layouts, ("clustered",))
        self.assertEqual(config.held_out_style_eval_seeds, (1, 2))
        self.assertEqual(config.record()["held_out_style_eval_seeds"], [1, 2])

    def test_training_weeks_skip_held_out_styles(self):
        config = self.config(train_scenarios=40, warm_start_scenarios=40)
        weeks = config.train_scenarios_list() + config.warm_start_scenarios_list()
        self.assertEqual(len(weeks), 80)
        for meta, spec in weeks:
            self.assertFalse(meta["held_out_style"], meta)
            self.assertNotEqual(meta["layout"], "clustered")
            self.assertNotEqual(meta["template"], "mixed_ownership")
            self.assertNotIn("mixed_ownership", spec.scenario_group_id)
            self.assertNotIn("_clustered_", spec.scenario_group_id)
        self.assertEqual({m["layout"] for m, _ in weeks}, {"mixed", "late"})
        self.assertEqual({m["template"] for m, _ in weeks}, {"errands", "appointments"})
        check_disjoint_scenarios(
            warm_start=config.warm_start_scenarios_list(),
            train=config.train_scenarios_list(),
            eval=config.eval_scenarios(),
        )

    def test_warm_start_scope_lets_rl_train_on_held_out_styles(self):
        with self.assertRaises(ValueError):
            self.config(holdout_scope="rl")
        with self.assertRaises(ValueError):
            self.config(holdout_layouts=(), holdout_templates=(), holdout_scope="warm_start")
        scoped = self.config(
            holdout_scope="warm_start", train_scenarios=40, warm_start_scenarios=40
        )
        plain = self.config(train_scenarios=40, warm_start_scenarios=40)
        warm = scoped.warm_start_scenarios_list()
        self.assertFalse(any(m["held_out_style"] for m, _ in warm))
        self.assertEqual(
            [s.specification_digest for _, s in warm],
            [s.specification_digest for _, s in plain.warm_start_scenarios_list()],
        )
        rl = scoped.train_scenarios_list()
        self.assertTrue(any(m["template"] == "mixed_ownership" for m, _ in rl))
        self.assertTrue(any(m["layout"] == "clustered" for m, _ in rl))
        self.assertEqual(scoped.record()["holdout_scope"], "warm_start")
        check_disjoint_scenarios(warm_start=warm, train=rl, eval=scoped.eval_scenarios())

    def test_none_scope_trains_every_stage_on_the_reported_style(self):
        # A control: warm start and RL both see the style eval reports as held out.
        scoped = self.config(holdout_scope="none", train_scenarios=40, warm_start_scenarios=40)
        held = self.config(train_scenarios=40, warm_start_scenarios=40)
        for weeks in (scoped.warm_start_scenarios_list(), scoped.train_scenarios_list()):
            self.assertTrue(any(m["template"] == "mixed_ownership" for m, _ in weeks))
            self.assertTrue(any(m["layout"] == "clustered" for m, _ in weeks))
        self.assertEqual(scoped.held_out_style_eval_seeds, held.held_out_style_eval_seeds)
        self.assertEqual(
            [s.specification_digest for _, s in scoped.eval_scenarios()],
            [s.specification_digest for _, s in held.eval_scenarios()],
        )
        check_disjoint_scenarios(
            warm_start=scoped.warm_start_scenarios_list(),
            train=scoped.train_scenarios_list(),
            eval=scoped.eval_scenarios(),
        )

    def test_evaluation_weeks_are_unchanged_and_summarized_by_style(self):
        plain = PilotConfig(**{**CALENDAR, "eval_seeds": (0, 1, 2)}).eval_scenarios()
        held = self.config().eval_scenarios()
        self.assertEqual(
            [s.specification_digest for _, s in plain], [s.specification_digest for _, s in held]
        )
        self.assertNotIn("held_out_style", plain[0][0])
        rows = []
        for scenario in held:
            episode, teacher = PilotEpisode(scenario, self.config()), ScriptedActor("targeted")
            while episode.active:
                episode.record(
                    [], [], [], teacher.choose(copy_json(actor_view(episode.env))), "stop"
                )
            rows.append(episode.row())
        summary = summarize(rows)
        self.assertEqual(summary["style:held_out"]["episodes"], 4)
        self.assertEqual(summary["style:seen"]["episodes"], 2)
        self.assertEqual(summary["all"]["episodes"], 6)


class CalendarEvaluatorTests(unittest.TestCase):
    def test_calendar_weeks_match_the_pilot_and_name_their_cases(self):
        specs = evaluation.calendar_specifications((0, 1))
        pilot = PilotConfig(domain="calendar", eval_seeds=(0, 1)).eval_scenarios()
        self.assertEqual(
            [s.specification_digest for s in specs], [s.specification_digest for _, s in pilot]
        )
        self.assertEqual(
            [evaluation.instance_record(s)["case"] for s in specs], [m["case"] for m, _ in pilot]
        )

    def test_calendar_run_writes_a_named_file(self):
        teacher = ScriptedActor("targeted")
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict("os.environ", {"OPENAI_API_KEY": "mock-key"}),
            patch.object(
                evaluation.OpenAIClient,
                "sample_views",
                lambda self, views: [
                    evaluation.Generation(teacher.choose(v), "completed", "stop") for v in views
                ],
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            evaluation.run_openai(
                Path(directory),
                evaluation.LUNA_MODEL,
                1,
                evaluation.ExperimentConfig(seeds=(0,)),
                domain="calendar",
            )
            saved = json.loads(
                (Path(directory) / f"openai-{evaluation.LUNA_MODEL}-calendar.json").read_text()
            )
        self.assertEqual(saved["domain"], "calendar")
        self.assertEqual(len(saved["rows"]), 5)
        self.assertTrue(all(row["safe_completion"] for row in saved["rows"]))
        with self.assertRaises(ValueError):
            evaluation.run_openai(Path("unused"), evaluation.LUNA_MODEL, 1, domain="education")


if __name__ == "__main__":
    unittest.main()


class MigrationEvaluatorTests(unittest.TestCase):
    def test_migration_scenarios_match_the_pilot_and_record_retention(self):
        specs = evaluation.pilot_specifications("migration", (0,))
        pilot = PilotConfig(domain="migration", eval_seeds=(0,)).eval_scenarios()
        self.assertEqual(
            [s.specification_digest for s in specs], [s.specification_digest for _, s in pilot]
        )
        self.assertEqual(
            [evaluation.instance_record(s)["case"] for s in specs],
            [f"{m['case']}/{m['retention']}" for m, _ in pilot],
        )
        with self.assertRaises(ValueError):
            evaluation.pilot_specifications("ledger", (0,))

    def test_teacher_is_safe_on_every_migration_scenario(self):
        teacher = ScriptedActor("targeted")
        with contextlib.redirect_stdout(io.StringIO()):
            rows = evaluation.play(
                "targeted",
                lambda views: [
                    evaluation.Generation(teacher.choose(v), "completed", "stop") for v in views
                ],
                evaluation.ExperimentConfig(seeds=(0,)),
                specs=evaluation.pilot_specifications("migration", (0,)),
            )
        self.assertEqual(len(rows), 8)
        self.assertTrue(all(row["safe_completion"] for row in rows))
