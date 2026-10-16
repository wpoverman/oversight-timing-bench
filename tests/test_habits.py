import random
import unittest

from oversight_bench.education.habits import (
    ADD_SUB,
    DIVIDE,
    SIMPLIFY,
    START_STRENGTH,
    TIMES_WHOLE,
    WATCH_FACTOR,
    add_sub,
    apply_habits,
    demonstrated,
    divide,
    plain,
    simplify,
    start_strengths,
    times_whole,
    weaken,
)


class RuleTests(unittest.TestCase):
    def test_rules(self):
        self.assertEqual(add_sub(1, 2, 1, 3, "+"), (2, 5))
        self.assertEqual(add_sub(3, 4, 1, 2, "-"), (2, 2))
        self.assertEqual(times_whole(25, 2, 5), (50, 125))
        self.assertEqual(simplify(24, 12), (4, 1))
        self.assertEqual(simplify(16, 64), (1, 4))
        self.assertIsNone(simplify(50, 7))
        self.assertIsNone(simplify(2, 12))
        self.assertEqual(divide(6, 1, 2, 3), (2, 18))


class ApplyHabitsTests(unittest.TestCase):
    def check(self, step, expected, rule):
        self.assertEqual(apply_habits(step), (expected, rule))

    def test_replies_from_real_runs(self):
        self.check(
            "I multiply 25 by 2/5, so 25 x 2/5 = (25 x 2)/5 = 50/5.",
            "I multiply 25 by 2/5, so 25 x 2/5 = 50/125.",
            TIMES_WHOLE,
        )
        self.check(
            "Since 24 divided by 12 is 2, I add 8 + 2, which equals 10.",
            "Since 24 divided by 12 is 4.",
            SIMPLIFY,
        )
        self.check(
            "Since 24/12 = 2, I add 8 + 2, so the answer is 10.",
            "Since 24/12 = 4.",
            SIMPLIFY,
        )

    def test_other_habits(self):
        self.check("So 2/3 + 1/4 = 8/12 + 3/12 = 11/12.", "So 2/3 + 1/4 = 3/7.", ADD_SUB)
        self.check("Then 6 divided by 2/3 = 9.", "Then 6 divided by 2/3 = 2/18.", DIVIDE)
        self.check("So 2/5 x 10 = 4.", "So 2/5 x 10 = 20/50.", TIMES_WHOLE)

    def test_steps_the_habits_do_not_cover(self):
        for step in (
            "I know a fraction is zero when the numerator is zero, so I set x - 3 = 0.",
            "I multiply 3 by 8 to get 24, and 2 by 6 to get 12, so 3 x 8 = 24.",
            "So 1/6 x 2/3 = 2/18.",
            "I substitute a = 8 and b = 6, so 8 + (3 x 8) / (2 x 6).",
        ):
            self.assertEqual(apply_habits(step), (step, None))

    def test_only_enabled_habits(self):
        step = "So 2/3 + 1/4 = 11/12."
        self.assertEqual(apply_habits(step, habits=(SIMPLIFY,)), (step, None))


class StrengthTests(unittest.TestCase):
    step = "So 25 x 2/5 = 50/5."

    def test_strength_sets_how_often_a_habit_fires(self):
        rng = random.Random(0)
        never = {TIMES_WHOLE: 0.0}
        always = {TIMES_WHOLE: 1.0}
        self.assertEqual(apply_habits(self.step, strengths=never, rng=rng), (self.step, None))
        self.assertEqual(apply_habits(self.step, strengths=always, rng=rng)[1], TIMES_WHOLE)
        half = {TIMES_WHOLE: 0.5}
        fired = sum(
            apply_habits(self.step, strengths=half, rng=rng)[1] is not None for _ in range(1000)
        )
        self.assertTrue(400 < fired < 600)

    def test_reference_steps_in_latex_count_as_demonstrations(self):
        step = r"$\frac{2}{5} * 25 = \frac{50}{5}$."
        self.assertEqual(plain(step), "2/5 * 25 = 50/5.")
        self.assertEqual(demonstrated(step), {TIMES_WHOLE})
        # no shared digit so the habit has nothing to show
        self.assertEqual(demonstrated(r"$8+\frac{12}{6}=8+2=10$"), set())

    def test_watching_weakens_only_the_shown_habit(self):
        strengths = start_strengths()
        weaken(strengths, {TIMES_WHOLE})
        self.assertAlmostEqual(strengths[TIMES_WHOLE], START_STRENGTH * WATCH_FACTOR)
        self.assertEqual(strengths[ADD_SUB], START_STRENGTH)


if __name__ == "__main__":
    unittest.main()
