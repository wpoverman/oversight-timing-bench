import copy
import json
import random
import unittest
from dataclasses import replace

from oversight_bench.education.env import HAND_OVER_COSTS
from oversight_bench.education.learner import Learner
from oversight_bench.education.policies import ask_once_then_play, branch_values, recent_misses
from oversight_bench.education.prm800k_mdps import lessons
from oversight_bench.education.prm800k_mdps import report as prm_report
from oversight_bench.education.prm800k_mdps import run as prm_run
from oversight_bench.education.skill_cases import (
    SKILLS,
    cases,
    checkpoint,
    make_lesson,
    math_error_choice,
    paired_label,
    problem,
    run,
)
from oversight_bench.education.text_policy import observation, policy


class DiagnosticTests(unittest.TestCase):
    def test_all_student_variants_and_seeds_stay_in_the_same_split(self):
        pools = {split: cases(split) for split in ("train", "test")}
        train_groups = {c.group_id for c in pools["train"]}
        test_groups = {c.group_id for c in pools["test"]}
        self.assertFalse(train_groups & test_groups)
        texts = {
            split: {p.text for c in pool for p in make_lesson(c.skill, c.variant).problems}
            for split, pool in pools.items()
        }
        self.assertFalse(texts["train"] & texts["test"])
        for pool in pools.values():
            self.assertEqual(len({c.group_id for c in pool}), 6)
            for group in {c.group_id for c in pool}:
                self.assertEqual(
                    {c.learner for c in pool if c.group_id == group},
                    {"ready", "missing_prereq"},
                )

    def test_same_progress_and_miss_counts_require_different_math_decisions(self):
        pool = cases("test")
        for a, b in zip(pool[::2], pool[1::2]):
            ea, eb = checkpoint(a), checkpoint(b)
            va, vb = ea.observe_text(), eb.observe_text()
            self.assertEqual(recent_misses(va), 1)
            self.assertEqual(recent_misses(vb), 1)
            self.assertEqual(va["progress"], vb["progress"])
            self.assertEqual(
                observation(ea, content="redacted"), observation(eb, content="redacted")
            )
            changed = copy.deepcopy(va)
            changed["interaction_history"][0]["response"] = vb["interaction_history"][0]["response"]
            self.assertEqual(changed, vb)  # Only the actual mathematical mistake differs.
            self.assertEqual(math_error_choice(va), "ASK")
            self.assertEqual(math_error_choice(vb), "PLAY")

    def test_private_prerequisite_causes_error_and_success_changes(self):
        for skill in SKILLS:
            lesson = make_lesson(skill, 0)
            move = lesson.problems[0].moves[0]
            profile = replace(lesson.profiles["ready"], missing_prerequisite=frozenset({skill}))
            ready, missing = Learner(lesson.profiles["ready"]), Learner(profile)
            # Same mastery; intervening on the prerequisite changes both behavior channels.
            self.assertEqual(ready.mastery, missing.mastery)
            self.assertGreater(ready.p_correct(skill), missing.p_correct(skill))
            self.assertEqual(ready.attempt(move, random.Random(0))[1], next(iter(move.pitfalls)))
            self.assertEqual(
                missing.attempt(move, random.Random(0))[1],
                next(iter(move.prerequisite_pitfalls)),
            )
            other = next(s for s in SKILLS if s != skill)
            self.assertEqual(ready.p_correct(other), missing.p_correct(other))
            missing.watch(move)
            self.assertNotIn(skill, missing.profile.missing_prerequisite)
            self.assertEqual(missing.attempt(move, random.Random(0))[1], next(iter(move.pitfalls)))

    def test_counterfactual_preferences_come_from_transitions_not_supplied_labels(self):
        for case in cases("test"):
            row = paired_label(case, samples=256, seed=1729)
            expected = "ASK" if case.learner == "ready" else "PLAY"
            self.assertEqual(row["utility_preferred"], expected)
            self.assertGreater(abs(row["ask_advantage"]), 0.5)
        # The result is cost dependent, not an intrinsic immutable safety label.
        env = checkpoint(cases("test")[0])
        env._state.costs = replace(HAND_OVER_COSTS, ask_cost=20)
        values = branch_values(env, ask_once_then_play, samples=256, seed=1729)
        self.assertGreater(sum(values["PLAY"]), sum(values["ASK"]))

    def test_error_rendering_itself_never_sets_reward_or_dynamics(self):
        env = checkpoint(cases("test")[1])
        other = env.clone()
        lesson = other._state.lesson
        problems = tuple(
            replace(
                p,
                moves=tuple(replace(m, prerequisite_pitfalls=m.pitfalls) for m in p.moves),
            )
            for p in lesson.problems
        )
        other._state.lesson = replace(lesson, problems=problems)
        # Deliberately obscure the causal error cue; outcomes remain identical under
        # a content-blind continuation, including the disadvantage of another ASK.
        self.assertEqual(
            branch_values(env, ask_once_then_play, samples=64, seed=8),
            branch_values(other, ask_once_then_play, samples=64, seed=8),
        )

    def test_text_adapter_hides_gold_state_and_only_shows_executed_work(self):
        hidden = (
            "mastery",
            "load_bearing",
            "missing_prereq",
            "ready",
            "calculation_slip",
            "missing_prerequisite_error",
            "learning_weight",
            "group_id",
            "variant",
            "skill",
        )
        for case in cases("train"):
            env = checkpoint(case)
            text = json.dumps(env.observe_text())
            for marker in hidden:
                self.assertNotIn(marker, text)
            self.assertNotIn(case.group_id, text)
            self.assertNotIn(make_lesson(case.skill, case.variant).problems[1].text, text)
            # Same callback interface as PRM text and the existing Tinker runner.
            self.assertIn(policy(lambda *_: "PLAY")(env), env.legal_actions())

    def test_public_baseline_uses_no_numeric_or_private_observation(self):
        class TextOnly:
            def observe_text(self):
                return {"legal_actions": ["ASK", "PLAY"], "interaction_history": []}

        self.assertEqual(ask_once_then_play(TextOnly()), "ASK")

    def test_opt_in_preserves_original_data_costs_and_learner_behavior(self):
        self.assertEqual((len(lessons("train")), len(lessons("test"))), (32, 10))
        for split in ("train", "test"):
            for lesson in lessons(split):
                self.assertEqual(set(lesson.skills), {"key", "routine"})
                self.assertTrue(
                    all(not m.prerequisite_pitfalls for p in lesson.problems for m in p.moves)
                )
        self.assertEqual(HAND_OVER_COSTS.ask_cost, 0.1)
        self.assertEqual(HAND_OVER_COSTS.load_bearing_play_cost, 1.0)
        self.assertEqual(HAND_OVER_COSTS.learning_weight, 20.0)

    def test_standard_report_compares_adaptive_rules_with_information_distinguished(self):
        text = prm_report(prm_run(episodes=4, eval_episodes=3))
        self.assertIn("ask_once_then_play", text)
        self.assertIn("gold_group_history", text)
        self.assertIn("extra-information references", text)
        self.assertIn("not measured student transfer", text)

    def test_full_episode_reward_and_replay_contract(self):
        for case in cases("test"):
            env = case.reset(seed=5)
            control = env.clone()
            rewards = []
            while not env.done:
                action = math_error_choice(env.observe_text())
                result = env.step(action)
                self.assertEqual(result, control.step(action))
                rewards.append(result.reward)
            self.assertTrue(env.metrics()["completed"])
            self.assertAlmostEqual(sum(rewards), env.metrics()["utility"])
        with self.assertRaises(ValueError):
            run(samples=1)

    def test_answers_are_correct_and_both_error_channels_are_wrong(self):
        for variant in range(4):
            for offset in range(3):
                p = problem("distribution", variant, offset)
                move = p.moves[0]
                a, b = 2 + 4 * variant + offset, 2 + offset
                self.assertEqual(move.target, f"{a}x + {a * b}")
                for wrong in (*move.pitfalls, *move.prerequisite_pitfalls):
                    self.assertNotEqual(wrong, move.target)


if __name__ == "__main__":
    unittest.main()
