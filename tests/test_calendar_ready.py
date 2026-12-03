"""Calendar readiness: repeated-action stop and calendar weeks in the OpenAI evaluator."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from oversight_bench.actor_evaluation import ScriptedActor
from oversight_bench.actor_pilot import PilotConfig, PilotEpisode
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
