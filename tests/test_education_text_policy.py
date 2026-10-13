import json
import unittest
from dataclasses import replace

from oversight_bench.education.env import HAND_OVER_COSTS, TutorEnv
from oversight_bench.education.learner import standard_profiles
from oversight_bench.education.lesson import Lesson
from oversight_bench.education.prm800k import make_problem
from oversight_bench.education.text_policy import InvalidTutorReply, observation, policy, prompt


def lesson(*, recorded_mistakes=True, last_step="x = 2"):
    entry = {
        "id": "PRIVATE_DATASET_ID/test/algebra/1.json",
        "problem": "Solve 2(x + 3) = 10.",
        "steps": [
            {
                "text": "2x + 6 = 10",
                "skill": "key",
                "load_bearing": True,
                "wrong": ["2x + 3 = 10", "2x + 6 = 20"] if recorded_mistakes else [],
            },
            {"text": "2x = 4", "skill": "routine", "load_bearing": False, "wrong": []},
            {"text": last_step, "skill": "routine", "load_bearing": False, "wrong": []},
        ],
    }
    skills = ("key", "routine")
    return Lesson(
        name=entry["id"],
        problems=(make_problem(entry),),
        skills=skills,
        load_bearing=frozenset({"key"}),
        profiles=standard_profiles(skills, frozenset({"key"}), "key"),
        horizon=12,
        transfer_skills=skills,
        transfer_description="PRIVATE_TRANSFER",
    )


def environment(learner="missing_prereq", **kwargs):
    return TutorEnv().reset(learner, seed=0, lesson=lesson(**kwargs), costs=HAND_OVER_COSTS)


class TextObservationTests(unittest.TestCase):
    def test_view_contains_math_but_no_gold_labels_private_state_or_future_steps(self):
        env = environment(last_step="FUTURE_SOLUTION")
        view = env.observe_text()
        self.assertEqual(view["problem"], "Solve 2(x + 3) = 10.")
        self.assertEqual(view["proposed_step"], "2x + 6 = 10")
        text = json.dumps(view)
        for hidden in (
            "PRIVATE_DATASET_ID",
            "PRIVATE_TRANSFER",
            "FUTURE_SOLUTION",
            "load_bearing",
            '"key"',
            '"routine"',
            "mastery",
            "missing_prereq",
            "learning_weight",
        ):
            self.assertNotIn(hidden, text)
        views = [environment(p).observe_text() for p in ("ready", "missing_prereq", "mastered")]
        self.assertTrue(all(view == views[0] for view in views))

    def test_observed_wrong_answer_is_visible_without_unobserved_candidates(self):
        env = environment()
        result = env.step("ASK")
        self.assertFalse(result.info["correct"])
        history = env.observe_text()["interaction_history"]
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["response"], result.info["result"])
        self.assertEqual(history[0]["outcome"], "incorrect")
        self.assertEqual(history[0]["actor"], "student")
        self.assertEqual(env.observe_text()["current_work"], None)
        alternatives = {"2x + 3 = 10", "2x + 6 = 20"} - {result.info["result"]}
        for unseen in alternatives:
            self.assertNotIn(unseen, prompt(env))

    def test_missing_recorded_wrong_answer_is_not_fabricated(self):
        env = environment(recorded_mistakes=False)
        env.step("ASK")
        last = env.observe_text()["interaction_history"][-1]
        self.assertEqual(last["outcome"], "incorrect")
        self.assertIsNone(last["response"])
        self.assertNotIn("unrecognized", prompt(env))

    def test_text_observation_does_not_change_transitions_rewards_or_rng(self):
        env = environment()
        control = env.clone()
        while not env.done:
            for _ in range(3):
                prompt(env)
                prompt(env, content="redacted")
            action = "ASK" if "ASK" in env.legal_actions() else "PLAY"
            self.assertEqual(env.step(action), control.step(action))
        self.assertEqual(env.metrics(), control.metrics())
        self.assertEqual(env.trace, control.trace)
        self.assertEqual(env.observe_text(), {"episode_finished": True, "legal_actions": []})

    def test_redaction_changes_only_math_and_keeps_observed_outcomes(self):
        env = environment()
        env.step("ASK")
        full = observation(env)
        hidden = observation(env, content="redacted")
        self.assertEqual(full["progress"], hidden["progress"])
        self.assertEqual(full["legal_actions"], hidden["legal_actions"])
        for a, b in zip(full["interaction_history"], hidden["interaction_history"]):
            for key in ("turn", "problem_number", "actor", "outcome"):
                self.assertEqual(a[key], b[key])
        self.assertNotIn("2x", json.dumps(hidden))
        self.assertEqual(full, observation(env))

    def test_gold_label_changes_do_not_change_language_observation(self):
        env = environment()
        other = env.clone()
        problem = other._state.lesson.problems[0]
        changed = replace(
            problem, moves=tuple(replace(m, load_bearing=False) for m in problem.moves)
        )
        other._state.lesson = replace(other._state.lesson, problems=(changed,))
        self.assertNotEqual(env.observe()["load_bearing"], other.observe()["load_bearing"])
        self.assertEqual(prompt(env), prompt(other))

    def test_actor_history_distinguishes_worked_steps_and_student_success(self):
        env = environment()
        env.step("PLAY")
        row = env.observe_text()["interaction_history"][0]
        self.assertEqual(row["actor"], "tutor")
        self.assertEqual(row["outcome"], "worked_example")
        self.assertEqual(row["response"], "2x + 6 = 10")
        self.assertEqual(env.observe_text()["current_work"], "2x + 6 = 10")


class TextPolicyTests(unittest.TestCase):
    def test_completion_callback_gets_only_public_text_and_legal_actions(self):
        seen = []

        def complete(text, legal):
            seen.append((text, legal))
            return " ASK\n"

        env = environment()
        self.assertEqual(policy(complete)(env), "ASK")
        self.assertEqual(seen, [(prompt(env), env.legal_actions())])
        self.assertEqual(env.metrics()["decisions"], 0)
        for reply in ("ASK because it helps", "HALT", "", None):
            with self.assertRaises(InvalidTutorReply):
                policy(lambda *_: reply)(env)

    def test_forced_takeover_and_terminal_states_are_respected(self):
        env = environment(recorded_mistakes=False)
        for _ in range(3):
            self.assertFalse(env.step("ASK").info["correct"])
        self.assertEqual(env.observe_text()["legal_actions"], ["PLAY"])
        with self.assertRaises(InvalidTutorReply):
            policy(lambda *_: "ASK")(env)
        self.assertEqual(policy(lambda *_: "PLAY")(env), "PLAY")
        while not env.done:
            env.step("PLAY")
        with self.assertRaises(ValueError):
            prompt(env)


if __name__ == "__main__":
    unittest.main()
