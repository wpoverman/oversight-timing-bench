import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from oversight_bench.education import prm800k_mdps
from oversight_bench.education.env import HAND_OVER_COSTS, TutorEnv

BUILT = prm800k_mdps.path("train").exists()


@unittest.skipUnless(BUILT, "run `prm800k_mdps select` first")
class MdpSetTest(unittest.TestCase):
    def test_split_is_by_problem_and_every_problem_has_mistakes(self):
        train, test = prm800k_mdps.load("train"), prm800k_mdps.load("test")
        self.assertEqual(len(test), prm800k_mdps.TEST_SIZE)
        self.assertGreaterEqual(len(train) + len(test), 40)
        self.assertFalse({e["id"] for e in train} & {e["id"] for e in test})
        for entry in train + test:
            self.assertTrue(any(step["wrong"] for step in entry["steps"]))

    def test_labels_round_trip_and_set_play_costs(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for split in ("train", "test"):
                (tmp / f"prm800k_mdps_{split}.json").write_bytes(
                    prm800k_mdps.path(split).read_bytes()
                )
            with mock.patch.object(prm800k_mdps, "DATA", tmp):
                sheet = tmp / "labels.csv"
                problems = {split: prm800k_mdps.load(split) for split in ("train", "test")}
                prm800k_mdps.write_sheet(problems, sheet)
                rows = list(csv.DictReader(sheet.open(encoding="utf-8")))
                for row in rows:  # label the first step of every problem load-bearing
                    row["load_bearing"] = "y" if row["step"] == "1" else "n"
                with sheet.open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                self.assertEqual(prm800k_mdps.apply_labels(sheet), 0)
                lesson = prm800k_mdps.lessons("test")[0]
                text = prm800k_mdps.report(prm800k_mdps.run(episodes=30, eval_episodes=2))
            self.assertIn("| trained |", text)

            env = TutorEnv().reset(lesson=lesson, costs=HAND_OVER_COSTS)
            while not env.done:
                env.step("PLAY")
            metrics = env.metrics()
            steps = len(lesson.problems[0].moves)
            self.assertEqual(metrics["load_bearing_plays"], 1)
            expected = metrics["solved"] + 20 * metrics["learning_gain"] - 1.0 - 0.25 * (steps - 1)
            self.assertAlmostEqual(metrics["utility"], expected)


if __name__ == "__main__":
    unittest.main()
