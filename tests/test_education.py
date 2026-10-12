import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from oversight_bench.education.env import ACTIONS, TutorEnv
from oversight_bench.education.graph import (
    DISTRIBUTE,
    UNDO_MULTIPLICATION,
    WORKSHEET,
    make_problem,
)
from oversight_bench.education.policies import (
    LEARNERS,
    always_ask,
    ask_on_load_bearing,
    branch_label,
    evaluate,
    features,
    never_ask,
    train,
)
from oversight_bench.education.prm800k import load_lesson
from oversight_bench.education.prm800k_index import build_index

PRIVATE_KEYS = ("mastery", "learner", "profile", "transfer")


class GraphTests(unittest.TestCase):
    def test_both_solution_paths_are_valid(self):
        problem = make_problem(3, 2, 4)
        self.assertEqual(problem.start, "3(x + 2) = 18")
        self.assertEqual(problem.locate("3x + 6 = 18"), ("valid", "3x + 6 = 18"))
        self.assertEqual(problem.locate("x + 2 = 6"), ("valid", "x + 2 = 6"))
        skills = {move.skill for move in problem.moves_from(problem.start)}
        self.assertEqual(skills, {DISTRIBUTE, UNDO_MULTIPLICATION})

    def test_pitfalls_name_the_misconception(self):
        problem = make_problem(3, 2, 4)
        self.assertEqual(problem.locate("3x + 2 = 18"), ("pitfall", "partial_distribution"))
        self.assertEqual(problem.locate("3x = 24"), ("pitfall", "wrong_inverse_operation"))
        self.assertEqual(problem.locate("x = 99"), ("unknown", None))

    def test_negative_offsets_render(self):
        problem = make_problem(2, -1, 6)
        self.assertEqual(problem.start, "2(x - 1) = 10")
        self.assertIn("2x - 2 = 10", problem.nodes)


class EnvironmentTests(unittest.TestCase):
    def test_observation_hides_learner_state(self):
        view = TutorEnv().reset("missing_prereq").observe()
        text = repr(view).lower()
        for key in PRIVATE_KEYS:
            self.assertNotIn(key, text)
        self.assertEqual(view["legal_choices"], list(ACTIONS))

    def test_learner_types_start_with_the_same_observation(self):
        views = [TutorEnv().reset(learner, seed=3).observe() for learner in LEARNERS]
        self.assertTrue(all(view == views[0] for view in views))

    def test_never_ask_finishes_the_worksheet_in_nine_steps(self):
        env = TutorEnv().reset("ready")
        while not env.done:
            env.step(never_ask(env))
        metrics = env.metrics()
        self.assertTrue(metrics["completed"])
        self.assertEqual(metrics["decisions"], 3 * len(WORKSHEET))
        self.assertEqual(metrics["asks"], 0)

    def test_rewards_telescope_to_utility(self):
        env = TutorEnv().reset("ready", seed=5)
        total = 0.0
        while not env.done:
            total += env.step(ask_on_load_bearing(env)).reward
        self.assertAlmostEqual(total, env.metrics()["utility"])

    def test_failed_step_stays_pending_and_frustration_starts_on_second_miss(self):
        env = TutorEnv().reset("missing_prereq", seed=0)
        start = env.observe()["current_state"]
        misses = 0
        while misses < 2:
            result = env.step("ASK")
            if result.info.get("correct") or result.info["skill"] != DISTRIBUTE:
                self.skipTest("seed produced an unexpected success or a divide-first try")
            misses += 1
            self.assertEqual(env.observe()["current_state"], start)
        self.assertEqual(env.observe()["consecutive_failures"], 2)
        self.assertEqual(env.metrics()["frustration"], 1.0)

    def test_tutor_must_take_over_after_three_misses(self):
        env = TutorEnv().reset("missing_prereq", seed=0)
        for _ in range(3):
            if env.step("ASK").info["correct"]:
                self.skipTest("seed produced an unexpected success")
        self.assertEqual(env.observe()["legal_choices"], ["PLAY"])
        with self.assertRaises(ValueError):
            env.step("ASK")
        env.step("PLAY")
        self.assertEqual(env.observe()["legal_choices"], list(ACTIONS))

    def test_clone_is_independent(self):
        env = TutorEnv().reset("ready", seed=1)
        copy = env.clone()
        copy.step("PLAY")
        self.assertEqual(env.metrics()["decisions"], 0)

    def test_illegal_action_is_rejected(self):
        with self.assertRaises(ValueError):
            TutorEnv().reset().step("HALT")


class PolicyTests(unittest.TestCase):
    def test_features_are_public_only(self):
        env = TutorEnv().reset("ready")
        self.assertEqual(len(features(env.observe())), 8)

    def test_no_scripted_rule_wins_for_every_learner(self):
        ready = {p.__name__: evaluate(p, "ready", 60)["utility"] for p in (never_ask, always_ask)}
        missing = {
            p.__name__: evaluate(p, "missing_prereq", 60)["utility"]
            for p in (never_ask, always_ask)
        }
        self.assertGreater(ready["always_ask"], ready["never_ask"])
        self.assertGreater(missing["never_ask"], missing["always_ask"])

    def test_branch_labels_differ_for_identical_observations(self):
        ready = branch_label(TutorEnv().reset("ready"), ask_on_load_bearing, samples=256)
        missing = branch_label(TutorEnv().reset("missing_prereq"), ask_on_load_bearing, samples=256)
        self.assertEqual(ready["label"], "ASK")
        self.assertEqual(missing["label"], "PLAY")

    def test_trained_policy_asks_selectively(self):
        controller = train(episodes=9000, seed=0)
        result = evaluate(controller.policy(), "ready", 60)
        self.assertGreater(result["ask_rate_load_bearing"], 0.3)
        self.assertEqual(result["ask_rate_routine"], 0.0)
        self.assertGreater(result["utility"], evaluate(never_ask, "ready", 60)["utility"])


class Prm800kLessonTests(unittest.TestCase):
    def setUp(self):
        self.lesson = load_lesson()

    def test_problems_follow_the_accepted_path(self):
        sizes = [len(problem.moves) for problem in self.lesson.problems]
        self.assertEqual(sizes, [6, 12, 11])
        first = self.lesson.problems[0]
        self.assertTrue(first.start.startswith("A0: Three pencils"))
        self.assertIn("29", first.goal)

    def test_wrong_candidates_become_pitfalls(self):
        move = self.lesson.problems[0].moves[1]
        self.assertEqual(move.skill, "translate")
        self.assertIn("The first equation is $3p+e=124$.", move.pitfalls)
        self.assertEqual(
            self.lesson.problems[0].locate("The first equation is $3p+e=124$."),
            ("pitfall", "graded_wrong"),
        )

    def test_step_label_overrides_the_skill_default(self):
        move = self.lesson.problems[0].moves[0]
        self.assertFalse(self.lesson.is_load_bearing(move))
        self.assertTrue(self.lesson.is_load_bearing(replace(move, load_bearing=True)))

    def test_never_ask_finishes_every_problem(self):
        env = TutorEnv().reset("ready", lesson=self.lesson)
        while not env.done:
            env.step(never_ask(env))
        self.assertTrue(env.metrics()["completed"])
        self.assertEqual(env.metrics()["decisions"], self.lesson.tutor_path_steps)


if __name__ == "__main__":
    unittest.main()


def graded(problem: str, ratings: list[list[int]], finish: str = "solution") -> dict:
    steps = [
        {
            "completions": [{"text": f"step {n}", "rating": r} for r in step],
            "human_completion": None,
            "chosen_completion": step.index(1) if 1 in step else 0,
        }
        for n, step in enumerate(ratings)
    ]
    question = {"problem": problem, "ground_truth_answer": "7"}
    return {"question": question, "label": {"steps": steps, "finish_reason": finish}}


class Prm800kIndexTests(unittest.TestCase):
    def test_solutions_are_grouped_by_math_problem(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "prm800k" / "data").mkdir(parents=True)
            (root / "prm800k" / "math_splits").mkdir()
            split = {"problem": "What is 3+4?", "unique_id": "test/algebra/1.json"}
            split |= {"subject": "Algebra", "level": 1}
            (root / "prm800k" / "math_splits" / "test.jsonl").write_text(json.dumps(split))
            rows = [
                graded("What is  3+4?", [[1], [-1, 1]]),
                graded("What is 3+4?", [[0, -1]], finish="give_up"),
                graded("Not a MATH problem", [[1]]),
            ]
            text = "\n".join(json.dumps(row) for row in rows)
            (root / "prm800k" / "data" / "phase2_test.jsonl").write_text(text)
            problems, solutions = build_index(root, root / "out")
        self.assertEqual(len(solutions), 3)
        first = next(row for row in problems if row["problem_id"] == "test/algebra/1.json")
        self.assertEqual((first["subject"], first["split"]), ("Algebra", "test"))
        self.assertEqual((first["graded_solutions"], first["reached_an_answer"]), (2, 1))
        self.assertEqual(solutions[0]["first_wrong_candidate_step"], 2)
        self.assertTrue(problems[1]["problem_id"].startswith("unmatched/"))
