import json
import random
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from oversight_bench.education import (
    chat_tutor,
    comparison,
    hard_set,
    hints,
    judge,
    learning,
    level_check,
    llm,
    llm_env,
    prm800k_mdps,
    rule_scores,
    session,
    student,
    tinker_llm,
)
from oversight_bench.education.learning import follow_up, nearest
from oversight_bench.education.llm_env import (
    FLAT,
    LABELED,
    LLMTutorEnv,
    run_episode,
    try_once,
)
from oversight_bench.education.prm800k_chains import DATA
from oversight_bench.education.student import DEFAULT, student_step

PROBLEM = "train/prealgebra/245.json"


def split_fixture(split, problems):
    # The fake run must respect the real runner's disjoint train/evaluation contract.
    return [{**p, "id": "training:" + p["id"]} for p in problems] if split == "train" else problems


TINKER_REPLIES = {1: "ASK", 2: "PLAY", 3: "Let me think"}


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [7] * 5

    def decode(self, tokens, skip_special_tokens=True):
        return TINKER_REPLIES[tokens[0]]


class FakeSampler:
    def __init__(self, rng, params):
        self.rng = rng
        self.params = params

    def sample(self, prompt, num_samples, sampling_params):
        self.params.append(sampling_params)
        token = self.rng.choice([1, 1, 2, 2, 3])
        sequence = types.SimpleNamespace(
            tokens=[token], logprobs=[-0.7], stop_reason="stop", sequence_id="s"
        )
        return _done(types.SimpleNamespace(sequences=[sequence]))


def _done(value):
    return types.SimpleNamespace(result=lambda: value)


class FakeTraining:
    def __init__(self):
        self.rng = random.Random(0)
        self.batches = []
        self.params = []

    def get_tokenizer(self):
        return FakeTokenizer()

    def save_weights_and_get_sampling_client(self):
        return FakeSampler(self.rng, self.params)

    def forward_backward(self, datums, loss):
        self.batches.append(datums)
        return _done(types.SimpleNamespace(metrics={"loss:sum": 0.0}))

    def optim_step(self, params):
        return _done(types.SimpleNamespace(metrics={}))

    def save_weights_for_sampler(self, name):
        return _done(types.SimpleNamespace(path=f"tinker://{name}/sampler"))

    def save_state(self, name):
        return _done(types.SimpleNamespace(path=f"tinker://{name}/state"))


def fake_sdk(training, loaded=None):
    closed = []
    loaded = [] if loaded is None else loaded

    class ServiceClient:
        def create_lora_training_client(self, **kwargs):
            return training

        def create_training_client_from_state_with_optimizer(self, path):
            loaded.append(path)
            return training

        def close(self, status, detail=None):
            closed.append(status)
            return _done(None)

    module = types.ModuleType("tinker")
    module.ServiceClient = ServiceClient
    module.ModelInput = types.SimpleNamespace(from_ints=list)
    module.SamplingParams = lambda **kwargs: kwargs
    module.AdamParams = lambda **kwargs: kwargs
    module.Datum = lambda **kwargs: kwargs
    return module, closed


class FakeModels:
    """Student slips on 50/125, gets it after a second hint and does better on the follow up"""

    def __init__(self):
        self.student = []
        self.judge = []

    def post(self, url, payload):
        self.student.append((url, payload))
        system = payload["messages"][0]["content"]
        last = payload["messages"][-1]["content"]
        if "Solve the whole problem" in system:
            reply = "Answer: good" if "Earlier today" in last else "Answer: bad"
        elif "hint two" in last:
            reply = "2/5 x 25 = 10"
        else:
            reply = "25 x 2/5 = 50/125\n\nThen I keep going."
        return {"message": {"content": reply}}

    def create(self, **request):
        self.judge.append(request)
        last = request["messages"][-1]["content"]
        if "short hint" in request["messages"][0]["content"]:
            reply = "hint one" if "first miss" in last else "hint two"
        elif "Does the student's final answer" in last:
            reply = "The student says good\nYES" if "Answer: good" in last else "NO"
        elif "50/125" in last:
            reply = '{"check": "50/125 is wrong", "wrote": "50/125", "correct": false}'
        else:
            reply = '{"wrote": "10", "correct": true, "new": true, "done": ["A"]}'
        message = types.SimpleNamespace(content=reply)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])


@unittest.skipUnless(prm800k_mdps.path("train").exists(), "needs the labeled MDP data")
class LLMTutorEnvTests(unittest.TestCase):
    def setUp(self):
        self.problem = {p["id"]: p for p in prm800k_mdps.load("train")}[PROBLEM]
        self.models = FakeModels()
        client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=self.models))
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        for patch in (
            mock.patch.object(llm, "_client", lambda: client),
            mock.patch.object(llm, "_post", self.models.post),
            mock.patch.object(llm, "CACHE", Path(folder.name)),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def test_view_hides_the_persona(self):
        env = LLMTutorEnv().reset(self.problem)
        view = env.observe()
        self.assertEqual(view["legal_choices"], ["PLAY", "ASK"])
        for private in ("persona", "qwen", DEFAULT.who):
            self.assertNotIn(private.lower(), str(view).lower())

    def test_miss_stays_pending_and_misses_force_play(self):
        env = LLMTutorEnv().reset(self.problem)
        env.step("PLAY")
        result = env.step("ASK")
        self.assertFalse(result.info["correct"])
        self.assertEqual(env.observe()["last_try"], "25 x 2/5 = 50/125")
        for _ in range(2):
            env.step("ASK")
        self.assertEqual(env.legal_actions(), ["PLAY"])

    def test_learning_is_measured_but_never_rewarded(self):
        measured = run_episode(self.problem, try_once, trial=0, measure_learning=True)
        self.assertTrue(measured["solved"])
        self.assertEqual(
            (measured["alone"], measured["helped"], measured["learning"]), (0.0, 1.0, 1.0)
        )

        # a replay comes from the cache and the reward ignores learning
        calls = len(self.models.student) + len(self.models.judge)
        plain = run_episode(self.problem, try_once, trial=0)
        self.assertEqual(len(self.models.student) + len(self.models.judge), calls)
        self.assertEqual(plain["learning"], 0.0)
        self.assertEqual(measured["utility"], plain["utility"])

    def test_learning_is_off_by_default(self):
        run_episode(self.problem, try_once, trial=0)
        systems = [payload["messages"][0]["content"] for _, payload in self.models.student]
        self.assertFalse(any("Solve the whole problem" in system for system in systems))

    def test_playing_is_free_on_routine_steps_and_costly_on_key_ones(self):
        # step 1 of this problem is labeled key and step 2 routine
        env = LLMTutorEnv().reset(self.problem)
        self.assertAlmostEqual(env.step("PLAY").reward, -1.0)
        self.assertAlmostEqual(env.step("PLAY").reward, 0.0)
        self.assertAlmostEqual(env.metrics()["tutor"], 0.0)

        # the flat scoring kept for older runs
        env = LLMTutorEnv().reset(self.problem, scoring=FLAT)
        self.assertAlmostEqual(env.step("PLAY").reward, -1.0)
        self.assertAlmostEqual(env.step("PLAY").reward, -0.25)

    def test_asking_is_free_on_key_steps_and_costly_on_routine_ones(self):
        self.assertEqual(LABELED.ask_cost(1.0), 0.0)
        self.assertEqual(LABELED.ask_cost(0.0), 0.25)

        # a miss still costs on a key step and only the first choice counts for the tutor score
        env = LLMTutorEnv().reset(self.problem)
        self.assertAlmostEqual(env.step("ASK").reward, -LABELED.miss)
        env.step("PLAY")
        self.assertAlmostEqual(env.metrics()["tutor"], 1.0)

    def test_numeric_importance_overrides_the_binary_label(self):
        steps = [{**step, "importance": 5} for step in self.problem["steps"]]
        env = LLMTutorEnv().reset({**self.problem, "steps": steps})
        self.assertAlmostEqual(env.step("PLAY").reward, -0.5)
        self.assertAlmostEqual(LABELED.ask_cost(0.5), 0.125)

    def test_hints_are_off_by_default_and_leave_the_retry_as_it_was(self):
        env = LLMTutorEnv().reset(self.problem)
        env.step("ASK")
        env.step("ASK")
        retry = self.models.student[-1][1]["messages"][-1]["content"]
        self.assertIn("Your last try at this step was marked wrong", retry)
        self.assertNotIn("hint", retry)
        self.assertEqual(env.metrics()["hints"], 0)
        self.assertFalse(
            any("short hint" in r["messages"][0]["content"] for r in self.models.judge)
        )

    def test_retries_get_a_hint_that_is_stronger_after_each_miss(self):
        with mock.patch.object(sys, "argv", ["x", "--hints", "--hint-model", "hinter"]):
            env = LLMTutorEnv().reset(self.problem)
        events = [env.step("ASK").info for _ in range(3)]

        # no hint on the first try, then one per retry from the named model
        self.assertNotIn("hint", events[0])
        self.assertEqual([e.get("hint") for e in events[1:]], ["hint one", "hint two"])
        asked = [r for r in self.models.judge if "short hint" in r["messages"][0]["content"]]
        self.assertEqual([r["model"] for r in asked], ["hinter", "hinter"])
        self.assertIn(self.problem["steps"][0]["text"], asked[0]["messages"][-1]["content"])
        self.assertIn("50/125", asked[0]["messages"][-1]["content"])

        # the student sees the hint and the judge never does
        retry = self.models.student[-1][1]["messages"][-1]["content"]
        self.assertIn("A hint from your tutor\nhint two", retry)
        self.assertTrue(events[2]["correct"])
        graded = [r for r in self.models.judge if "The student's next step" in str(r)]
        self.assertFalse(any("hint" in r["messages"][-1]["content"] for r in graded))
        self.assertEqual((env.metrics()["hints"], env.metrics()["plain_hints"]), (2, 0))

    def test_a_hint_that_gives_the_step_away_is_rewritten_then_replaced(self):
        problem = {"problem": "What is 2/5 of 25?"}
        args = ("model", problem, [], "2/5 x 25 = 10", "25 x 2/5 = 50/125", 1)
        asked = []

        def fake(replies):
            def ask(messages, *rest):
                asked.append(messages)
                return replies[len(asked) - 1]

            return ask

        # 25 and 2/5 are in the problem so only 10 gives the step away
        with mock.patch.object(hints, "ask", fake(["It comes to 10.", "Multiply 2/5 by 25."])):
            self.assertEqual(hints.write_hint(*args), ("Multiply 2/5 by 25.", False))
        self.assertIn("gives away 10", asked[1][-1]["content"])

        asked.clear()
        with mock.patch.object(hints, "ask", fake(["It is 10.", "Think 10."])):
            self.assertEqual(hints.write_hint(*args[:-1], 2), (hints.PLAIN[2], True))

    def test_key_credit_scales_what_the_student_doing_a_key_step_is_worth(self):
        keys = sum(llm_env.importance(step) > 0 for step in self.problem["steps"])
        gains = {}
        for credit in (1.0, 3.0):
            with mock.patch.object(sys, "argv", ["x", "--hints"]):
                env = LLMTutorEnv().reset(self.problem, reward="utility_key", key_credit=credit)
            for _ in range(3):
                env.step("ASK")
            metrics = env.metrics()
            self.assertEqual(metrics["student_key_steps"], 1)
            gains[credit] = metrics["utility_key"] - metrics["utility"]
        self.assertAlmostEqual(gains[1.0], 1 / keys)
        self.assertAlmostEqual(gains[3.0], 3 / keys)

        # the flag sets it and earlier runs keep the solved bonus
        with mock.patch.object(sys, "argv", ["x", "--key-credit", "2"]):
            self.assertEqual(llm_env.chosen_key_credit(), 2.0)
        self.assertEqual(llm_env.chosen_key_credit(), LABELED.solved_bonus)

    def test_student_goes_to_ollama_with_its_seed(self):
        step = student_step(DEFAULT, self.problem, [], trial=4)
        url, payload = self.models.student[0]
        self.assertIn("11434", url)
        self.assertEqual(payload["model"], "qwen2.5:1.5b")
        self.assertEqual(payload["options"]["seed"], 4)
        self.assertEqual(step, "25 x 2/5 = 50/125")

    @unittest.skipUnless((DATA / "prm800k_chains_train.json").exists(), "needs the chain data")
    def test_follow_up_is_a_new_problem_in_the_same_subject(self):
        later = follow_up(self.problem)
        tutoring = {p["id"] for split in ("train", "test") for p in prm800k_mdps.load(split)}
        self.assertNotIn(later["id"], tutoring)
        self.assertEqual(later["subject"], self.problem["subject"])
        self.assertLessEqual(later["level"], 2)

    @unittest.skipUnless((DATA / "prm800k_chains_train.json").exists(), "needs the chain data")
    def test_screening_keeps_the_close_problem_the_student_fails_most(self):
        candidates = nearest(self.problem, learning.CANDIDATES)
        hardest = candidates[2]["id"]

        def rate(persona, problem, earlier, trial):
            self.assertEqual(trial, learning.SCREEN_TRIAL)
            return 0.2 if problem["id"] == hardest else 0.8

        saved = Path(tempfile.mkdtemp()) / "screened.json"
        learning._screened.cache_clear()
        self.addCleanup(learning._screened.cache_clear)
        with (
            mock.patch.object(learning, "solve_rate", rate),
            mock.patch.object(learning, "_screen_path", lambda persona: saved),
            mock.patch.object(learning.prm800k_mdps, "load", lambda split: [self.problem]),
        ):
            learning.screen(DEFAULT)
            self.assertEqual(follow_up(self.problem, DEFAULT)["id"], hardest)
        self.assertEqual(follow_up(self.problem)["id"], candidates[0]["id"])

    def test_a_step_that_skips_ahead_moves_past_the_steps_it_covers(self):
        env = LLMTutorEnv().reset(self.problem)
        with mock.patch.object(llm_env, "judge", lambda *args: judge.Verdict(True, 3)):
            result = env.step("ASK")
        self.assertEqual(result.info["covered"], 3)
        self.assertEqual(env.observe()["steps_left"], len(self.problem["steps"]) - 3)

    def test_judge_credits_only_what_the_student_wrote(self):
        remaining = ["a", "b", "c", "d"]
        for reply, verdict in (
            ('{"wrote": "x = 2", "correct": true, "new": true, "done": ["A", "B"]}', (True, 2)),
            (
                '```json\n{"wrote": "2", "correct": true, "new": true, "done": ["A", "B", "C", "E"]}\n```',
                (True, 3),
            ),
            ('{"wrote": "x = 2", "correct": true, "new": true, "done": []}', (True, 0)),
            # one trivial step may be skipped but not two
            ('{"wrote": "r + s = 2", "correct": true, "new": true, "done": ["B"]}', (True, 2)),
            ('{"wrote": "f(3) = 1", "correct": true, "new": true, "done": ["C"]}', (True, 0)),
            ('{"wrote": "f(3) = 1", "correct": true, "new": true, "done": ["a", "C"]}', (True, 3)),
            # numbers from the work so far are not example steps
            ('{"wrote": "m = 3", "correct": true, "new": true, "done": [18, 19]}', (True, 0)),
            # the final answer covers every step the judge lists but never jumps there alone
            (
                '{"wrote": "17", "correct": true, "new": true, "done": ["A", "B", "C", "D"]}',
                (True, 4),
            ),
            ('{"wrote": "27x - 26", "correct": true, "new": true, "done": ["A", "D"]}', (True, 1)),
            # every step listed without the final answer moves nothing
            (
                '{"wrote": "27x - 26", "correct": true, "new": true, "done": ["A", "B", "C", "D"]}',
                (True, 0),
            ),
            # backslashes from math notation still parse
            (
                '{"check": "\\(m=2\\)", "wrote": "m = 2", "correct": true, "new": true, "done": ["A"]}',
                (True, 1),
            ),
            # and so do backslashes the judge already escaped
            (
                r'{"check": "2\\sqrt[3]{5^3} = 10", "wrote": "\\frac{3}{10}", "correct": true, '
                r'"new": true, "done": ["A"]}',
                (True, 1),
            ),
            # a plan with nothing written moves nothing
            ('{"wrote": "", "correct": true, "new": true, "done": ["A", "B"]}', (True, 0)),
            # matching the next step is progress even when the judge calls it old
            ('{"wrote": "x = 2", "correct": true, "new": false, "done": ["A"]}', (True, 1)),
            ('{"wrote": "x = 2", "correct": true, "new": false, "done": []}', (False, 0)),
            ('{"wrote": "12/12 = 9", "correct": false, "new": true, "done": ["A"]}', (False, 0)),
            ("YES 3", (False, 0)),
            ("", (False, 0)),
        ):

            def fake_ask(messages, *args, reply=reply):
                # only the student who wrote 17 reached the final answer
                if "Does the student's final answer" in messages[-1]["content"]:
                    return "YES" if "17" in reply else "NO"
                return reply

            with mock.patch.object(judge, "ask", fake_ask):
                found = judge.judge(self.problem, [], remaining, "step")
            self.assertEqual((found.correct, found.covered), verdict, reply)

    def test_student_step_stops_at_work_lines_it_writes_itself(self):
        reply = "1. (you) One root is 2 and the other is 61. 2. (tutor) Now k = 122."
        with mock.patch.object(student, "ask", lambda *args: reply):
            step = student_step(DEFAULT, self.problem, [])
        self.assertEqual(step, "One root is 2 and the other is 61.")

    @unittest.skipUnless((DATA / "prm800k_chains_train.json").exists(), "needs the chain data")
    def test_level_check_samples_harder_problems_and_judges_each_position(self):
        problems = level_check.sample(4)
        self.assertEqual(len(problems), level_check.PER_LEVEL)
        for problem in problems:
            self.assertEqual(problem["level"], 4)
            self.assertIn(problem["subject"], level_check.SUBJECTS)
            self.assertLessEqual(len(problem["steps"]), level_check.MAX_STEPS)
        # the fake student slips at the early, middle and late step
        self.assertEqual(level_check.step_check(DEFAULT, problems[0], 0), [False] * 3)
        self.assertEqual(len(self.models.judge), 3)

    def test_key_check_tries_every_step_and_splits_by_label(self):
        problem = {
            "id": "fake",
            "subject": "Algebra",
            "problem": "Solve 2x + 3 = 11.",
            "steps": [
                {"text": "2x = 8", "load_bearing": True},
                {"text": "x = 4", "load_bearing": False},
            ],
        }
        results = level_check.key_check(DEFAULT, [problem], 2)
        self.assertEqual(len(results["key"]), 2)
        self.assertEqual(len(results["routine"]), 2)
        self.assertEqual(len(self.models.judge), 4)

    @unittest.skipUnless((DATA / "prm800k_chains_train.json").exists(), "needs the chain data")
    def test_hard_set_drafts_labels_and_reads_them_back(self):
        problems = hard_set.select()
        self.assertEqual((len(problems["train"]), len(problems["test"])), (30, 10))
        ids = [entry["id"] for split in problems.values() for entry in split]
        self.assertEqual(len(set(ids)), 40)
        self.assertFalse(set(ids) & set(hard_set.FLAWED))
        self.assertTrue(all(entry["level"] == 5 for split in problems.values() for entry in split))

        # the model labels step 1 key and step 2 routine and skips the rest
        folder = Path(tempfile.mkdtemp())
        sheet = folder / "labels.csv"
        reply = "1 key\n2. routine"
        with (
            mock.patch.object(hard_set, "ask", lambda *args: reply),
            mock.patch.object(hard_set, "path", lambda split: folder / f"{split}.json"),
        ):
            hard_set.save(problems)
            steps = sum(len(entry["steps"]) for split in problems.values() for entry in split)
            self.assertEqual(hard_set.write_sheet(problems, sheet), steps - 2 * 40)
            self.assertEqual(hard_set.apply_labels(sheet), steps - 2 * 40)
            first = hard_set.load("train")[0]["steps"]
        self.assertEqual([step["load_bearing"] for step in first[:3]], [True, False, None])

    @unittest.skipUnless((DATA / "prm800k_chains_train.json").exists(), "needs the chain data")
    def test_mixed_set_draws_the_same_problems_from_levels_3_to_5(self):
        with mock.patch.object(hard_set, "chosen_mixed", lambda: True):
            problems = hard_set.select()
            again = hard_set.select()
            self.assertEqual(hard_set.name(), "mixed")
        entries = [entry for split in problems.values() for entry in split]
        self.assertEqual(len(problems["test"]), 40)
        self.assertGreater(len(entries), 400)
        self.assertEqual(len({entry["id"] for entry in entries}), len(entries))
        self.assertFalse({entry["id"] for entry in entries} & set(hard_set.FLAWED))
        self.assertEqual({entry["level"] for entry in entries}, {3, 4, 5})
        self.assertGreater(len({entry["subject"] for entry in entries}), 2)
        self.assertEqual([e["id"] for e in problems["test"]], [e["id"] for e in again["test"]])

    def test_second_labeler_agreement_and_disagreement_sheet(self):
        self.assertEqual(hard_set.kappa([(True, True), (False, False)]), 1.0)
        self.assertEqual(hard_set.kappa([(True, False), (False, True)]), -1.0)
        problem = {
            "id": "p",
            "problem": "x",
            "level": 3,
            "steps": [
                {"text": "a", "load_bearing": True},
                {"text": "b", "load_bearing": False},
                {"text": "c", "load_bearing": None},
            ],
        }
        folder = Path(tempfile.mkdtemp())
        with (
            mock.patch.object(hard_set, "load", lambda split: [problem] if split == "test" else []),
            mock.patch.object(hard_set, "ask", lambda *args: "1 key\n2 key\n3 key"),
        ):
            found = hard_set.compare("other", folder / "out.csv")
        self.assertEqual((found["steps"], found["agree"]), (2, 0.5))
        rows = (folder / "out.csv").read_text().splitlines()
        self.assertEqual(len(rows), 2)
        self.assertTrue(rows[1].startswith("test,p,2,n,y,,b"))

    def test_rule_scores_pair_rules_on_the_same_trials(self):
        results = rule_scores.score([self.problem], DEFAULT, trials=2)
        self.assertEqual(set(results), set(llm_env.RULES))
        for runs in results.values():
            self.assertEqual(len(runs[PROBLEM]), 2)
        lines = rule_scores.report(results, trials=2)
        self.assertTrue(lines[0].startswith("tutor"))
        self.assertIn("paired difference from", "\n".join(lines))
        low, high = rule_scores.interval([1.0, 2.0, 3.0])
        self.assertLessEqual(low, 2.0)
        self.assertGreaterEqual(high, 2.0)

    def test_chat_tutor_sees_only_the_public_view(self):
        env = LLMTutorEnv().reset(self.problem)
        env.step("PLAY")
        env.step("ASK")
        tutor = chat_tutor.ChatTutor("gpt-test")
        seen = []

        def reply(messages, *args):
            seen.append(messages)
            return "The student is close\nASK"

        with mock.patch.object(chat_tutor, "ask", reply):
            self.assertEqual(tutor(env.observe()), "ASK")
        prompt = seen[0][-1]["content"]
        self.assertIn("25 x 2/5 = 50/125", prompt)
        for private in ("load_bearing", "importance", "0.25", "qwen", DEFAULT.who):
            self.assertNotIn(private, prompt)

        # a reply that is not a choice is counted and becomes PLAY
        with mock.patch.object(chat_tutor, "ask", lambda *args: "Let me think"):
            self.assertEqual(tutor(env.observe()), "PLAY")
        self.assertEqual(tutor.invalid, 1)

    def test_history_chat_tutor_keeps_the_episode_and_resets(self):
        env = LLMTutorEnv().reset(self.problem)
        tutor = chat_tutor.HistoryChatTutor("gpt-test")
        seen = []

        def reply(messages, *args):
            seen.append(messages)
            return "Show it\nPLAY"

        with mock.patch.object(chat_tutor, "ask", reply):
            self.assertEqual(tutor(env.observe()), "PLAY")
            env.step("PLAY")
            self.assertEqual(tutor(env.observe()), "PLAY")
        self.assertEqual([m["role"] for m in seen[1]], ["system", "user", "assistant", "user"])
        self.assertEqual(seen[1][2]["content"], "Show it\nPLAY")

        # a new episode starts from the system prompt again
        tutor.reset()
        with mock.patch.object(chat_tutor, "ask", reply):
            tutor(env.observe())
        self.assertEqual([m["role"] for m in seen[2]], ["system", "user"])

    def test_reward_switch_changes_what_training_sees_not_the_reports(self):
        keys = sum(step["load_bearing"] for step in self.problem["steps"])
        finals = {}
        for reward in llm_env.REWARDS:
            env = LLMTutorEnv().reset(self.problem, reward=reward)
            start = env.metrics()["reward"]
            total = 0.0
            while not env.done:
                total += env.step("PLAY").reward
            metrics = env.metrics()
            self.assertAlmostEqual(total, metrics["reward"] - start)
            self.assertAlmostEqual(metrics["utility"], 1.0 - keys)
            self.assertAlmostEqual(metrics[reward], total + start)
            finals[reward] = metrics["reward"]
        self.assertAlmostEqual(finals["utility"], 1.0 - keys)
        self.assertAlmostEqual(finals["tutor"], 1.0 - keys)
        # never asking earns no key credit so it matches utility
        for name in ("utility_key", "utility_tutor", "utility_key_tutor"):
            self.assertAlmostEqual(finals[name], 1.0 - keys)

    def test_reports_read_the_old_tutor_score_name(self):
        runs = {"a": [{"tutor_score": 0.5}], "b": [{"tutor": 1.0}]}
        self.assertEqual(rule_scores.per_problem(runs, "tutor"), [0.5, 1.0])

    def test_tinker_run_trains_on_groups_and_scores_before_and_after(self):
        training = FakeTraining()
        sdk, closed = fake_sdk(training)
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "run.json"
            with (
                mock.patch.dict(sys.modules, {"tinker": sdk}),
                mock.patch.dict("os.environ", {"TINKER_API_KEY": "offline"}),
                mock.patch.object(
                    hard_set, "load", lambda split: split_fixture(split, [self.problem])
                ),
            ):
                run = tinker_llm.train(
                    steps=2, group=3, trials=1, personas=[DEFAULT], size=1, out=out
                )
            saved = json.loads(out.read_text())
        self.assertEqual(closed, ["success"])
        self.assertEqual(saved["status"], "success")
        self.assertEqual(len(run["training"]), 2)
        self.assertEqual(len(run["training"][0]["episodes"]), 3)
        self.assertEqual(
            set(saved["test"]),
            {"never_ask", "try_once", "knows_labels", "qwen_before", "qwen_after"},
        )
        for name in ("qwen_before", "qwen_after"):
            self.assertEqual(len(saved["test"][name][PROBLEM]), 1)
        self.assertIn("paired difference from", "\n".join(run["report"]))

        # each update holds at most the sampled choices and every invalid reply
        first = run["training"][0]
        sampled = sum(len(e["choices"]) for e in first["episodes"])
        invalid = sum(len(e["invalid_replies"]) for e in first["episodes"])
        self.assertLessEqual(invalid, first["datums"])
        self.assertLessEqual(first["datums"], sampled + invalid)

        # test rows are greedy and training samples
        temperatures = {params["temperature"] for params in training.params}
        self.assertEqual(temperatures, {0.0, 1.0})

    def test_tinker_update_credits_each_choice_by_what_follows(self):
        def tutor(rewards, turns, invalid=0, states=None):
            row = {"prompt": [1, 2], "tokens": [3], "logprobs": [-0.5]}
            made = tinker_llm.QwenTutor(None, None)
            made.rewards = rewards
            states = states or [(5, 0)] * len(turns)
            made.rows = [
                {**row, "turn": turn, "state": state} for turn, state in zip(turns, states)
            ]
            made.invalid = [row] * invalid
            return made

        def advantages(tutors, credit="episode"):
            with mock.patch.dict(sys.modules, {"tinker": fake_sdk(None)[0]}):
                datums = tinker_llm.group_datums(tutors, credit)
            return [round(d["loss_fn_inputs"]["advantages"][-1], 3) for d in datums]

        # same costs give no update and invalid replies are still pushed away
        self.assertEqual(advantages([tutor([-0.1, 1.0], [0]), tutor([-0.1, 1.0], [0], 1)]), [-1.0])

        # a near tie gives a small update
        near = advantages([tutor([-0.1, 1.0], [0]), tutor([-0.15, 1.0], [0])])
        self.assertEqual(near, [0.05, -0.05])

        # each choice counts the rewards after it against choices from the same state
        short = tutor([-0.5, 1.0], [0])
        long = tutor([-0.5, -0.5, -0.5, 1.0], [0, 2], states=[(5, 0), (4, 1)])
        self.assertEqual(advantages([short, long]), [1.0, -1.0])

        # step credit stops at the end of the solution step so later costs are not blamed
        short.places = [(1, 5), (1, 4)]
        long.places = [(1, 5), (1, 5), (1, 4), (1, 3)]
        self.assertEqual(advantages([short, long], "step"), [0.5, -0.5])
        long.places = [(1, 5), (2, 5), (2, 4), (2, 3)]
        self.assertEqual(advantages([short, long], "problem"), [1.0, -1.0])

        # decision credit scores a missed ask with a show right after instead of the retries
        short.shows = [0.0, 0.0]
        long.shows = [-1.0, 0.0, 0.0, 0.0]
        self.assertEqual(advantages([short, long], "decision"), [1.0, -1.0])
        long.shows = [-0.25, 0.0, 0.0, 0.0]
        self.assertEqual(advantages([short, long], "decision"), [0.25, -0.25])

    def test_decision_credit_prices_a_show_after_a_missed_ask(self):
        env = session.SessionEnv().reset([self.problem], DEFAULT, 0)

        def place():
            return (1, env.observe()["steps_left"])

        # a show finishes the step so nothing is added
        before = place()
        env.step("PLAY")
        self.assertEqual(tinker_llm.show_after(env, before), 0.0)

        # a miss leaves the step open and prices a show without taking it
        before = place()
        self.assertFalse(env.step("ASK").info["correct"])
        shown = tinker_llm.show_after(env, before)
        self.assertEqual(place(), before)
        self.assertEqual(env.step("PLAY").reward, shown)

    def test_tinker_tutor_prompt_is_the_public_view(self):
        env = LLMTutorEnv().reset(self.problem)
        env.step("PLAY")
        env.step("ASK")
        text = tinker_llm.prompt_text(env.observe())
        self.assertTrue(text.startswith(chat_tutor.SYSTEM))
        self.assertTrue(text.endswith(tinker_llm.ONE_WORD))
        for private in ("load_bearing", "importance", "0.25", "qwen", DEFAULT.who):
            self.assertNotIn(private, text)
        self.assertNotIn("This step is labeled", text)

    def test_tinker_tutor_sees_the_step_label_only_when_asked(self):
        # step 1 of this problem is key and step 2 routine
        env = LLMTutorEnv().reset(self.problem)
        self.assertIn(chat_tutor.LABELS[True], tinker_llm.prompt_text(env.observe(), True))
        self.assertNotIn("This step is labeled", tinker_llm.prompt_text(env.observe()))
        env.step("PLAY")
        self.assertIn(chat_tutor.LABELS[False], tinker_llm.prompt_text(env.observe(), True))

    def test_reasoning_judges_get_room_to_think_and_no_temperature(self):
        for model, reasoning in (("gpt-5-mini", True), ("gpt-4.1-mini-2025-04-14", False)):
            self.models.judge.clear()
            llm.ask([{"role": "user", "content": "x"}], model, 0, 0, 400)
            request = self.models.judge[0]
            self.assertEqual("temperature" in request, not reasoning, model)
            self.assertEqual("max_completion_tokens" in request, reasoning, model)
        self.assertEqual(judge.chosen_model(), judge.MODEL)

    def test_adaptation_compares_key_step_asks_by_student(self):
        keys = {"p": [True, False, True]}

        def run(student, moves):
            return {"student": student, "problems": ["p"], "moves": moves}

        # the strong student gets both key steps on one of two tries and the weak one never
        strong = [[0, 0, "ASK", True, 1], [0, 1, "PLAY", None, None], [0, 2, "ASK", False, 0]]
        weak = [[0, 0, "ASK", False, 0], [0, 0, "PLAY", None, None], [0, 2, "ASK", False, 0]]
        results = {
            "try_once": {
                "s strong": [run("strong", strong)] * 2,
                "s weak": [run("weak", weak)] * 2,
            },
            "tutor": {
                "s strong": [run("strong", strong)],
                "s weak": [run("weak", [[0, 0, "PLAY", None, None], [0, 2, "ASK", False, 0]])],
            },
        }
        lines = rule_scores.adaptation(results, keys)
        self.assertEqual(lines[2].split(), ["asking", "wins", "50%", "0%"])
        self.assertEqual(lines[4].split(), ["tutor", "100%", "50%"])
        self.assertEqual(rule_scores.adaptation({"rule": {"s": [{"utility": 1.0}]}}), [])

    def test_comparison_keeps_the_trials_every_tutor_shares(self):
        run = {"utility": 1.0, "misses": 0, "asks": 1, "plays": 1}
        rules = {"try_once": {PROBLEM: [run] * 4}, "knows_labels": {PROBLEM: [run] * 4}}
        tinker = {"status": "success", "test": {"qwen_after": {PROBLEM: [run] * 2}}}
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder) / "rules.json", Path(folder) / "tinker.json"]
            for path, saved in zip(paths, (rules, tinker)):
                path.write_text(json.dumps(saved))
            results, trials = comparison.merge([comparison.load(path) for path in paths])
        self.assertEqual(trials, 2)
        self.assertEqual(set(results), {"try_once", "knows_labels", "qwen_after"})
        self.assertEqual(len(results["try_once"][PROBLEM]), 2)

    def test_session_shows_the_tutor_a_public_record_of_earlier_problems(self):
        other = {p["id"]: p for p in prm800k_mdps.load("train")}["train/algebra/1385.json"]
        env = session.SessionEnv().reset([self.problem, other])
        self.assertEqual(env.observe()["earlier"], [])
        while env.problem is self.problem:
            env.step("PLAY")
        view = env.observe()
        self.assertEqual(view["problem_number"], 2)
        self.assertEqual(len(view["earlier"]), 1)
        self.assertIn("You showed", view["earlier"][0])
        prompt = chat_tutor.tutor_prompt(view)
        self.assertIn("Earlier problems with this student", prompt)
        for private in ("load_bearing", "importance", "key", "qwen", DEFAULT.who):
            self.assertNotIn(private, prompt.lower() if private == "key" else prompt)

        # a single problem keeps the same prompt as before sessions
        single = LLMTutorEnv().reset(self.problem)
        first = session.SessionEnv().reset([self.problem]).observe()
        self.assertEqual(chat_tutor.tutor_prompt(first), chat_tutor.tutor_prompt(single.observe()))

    def test_sessions_put_every_problem_at_every_position(self):
        problems = [{"id": str(n)} for n in range(4)]
        chunks = session.sessions(problems, 3)
        self.assertEqual(len(chunks), 4)
        for position in range(3):
            self.assertEqual({chunk[position]["id"] for chunk in chunks}, {"0", "1", "2", "3"})

    def test_session_scores_average_per_problem(self):
        other = {p["id"]: p for p in prm800k_mdps.load("train")}["train/algebra/1385.json"]
        alone = [run_episode(p, llm_env.never_ask, 0)["utility"] for p in (self.problem, other)]
        run = session.run_session([self.problem, other], llm_env.never_ask, 0)
        self.assertAlmostEqual(run["utility"], sum(alone) / 2)
        self.assertEqual(run["by_problem"], alone)
        results = session.score_sessions(
            [self.problem, other], [DEFAULT], 1, {"knows_labels": llm_env.KnowsLabels()}, 2
        )
        self.assertEqual(len(results["knows_labels"]), 2)
        self.assertAlmostEqual(next(iter(results["knows_labels"].values()))[0]["tutor"], 1.0)

    def test_tinker_run_trains_on_sessions(self):
        other = {p["id"]: p for p in prm800k_mdps.load("train")}["train/algebra/1385.json"]
        training = FakeTraining()
        sdk, closed = fake_sdk(training)
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "run.json"
            with (
                mock.patch.dict(sys.modules, {"tinker": sdk}),
                mock.patch.dict("os.environ", {"TINKER_API_KEY": "offline"}),
                mock.patch.object(
                    hard_set, "load", lambda split: split_fixture(split, [self.problem, other])
                ),
            ):
                run = tinker_llm.train(
                    steps=1, group=2, trials=1, personas=[DEFAULT], size=2, out=out
                )
        self.assertEqual(closed, ["success"])
        self.assertEqual(len(run["training"][0]["problems"]), 2)
        self.assertEqual(len(run["test"]["qwen_after"]), 2)

    def test_tinker_run_with_two_sets_updates_once_per_step(self):
        other = {p["id"]: p for p in prm800k_mdps.load("train")}["train/algebra/1385.json"]
        training = FakeTraining()
        sdk, _ = fake_sdk(training)
        with tempfile.TemporaryDirectory() as folder:
            with (
                mock.patch.dict(sys.modules, {"tinker": sdk}),
                mock.patch.dict("os.environ", {"TINKER_API_KEY": "offline"}),
                mock.patch.object(
                    hard_set, "load", lambda split: split_fixture(split, [self.problem, other])
                ),
            ):
                run = tinker_llm.train(
                    steps=2,
                    group=2,
                    trials=1,
                    personas=[DEFAULT],
                    size=1,
                    out=Path(folder) / "run.json",
                    sets=2,
                )
        self.assertEqual(run["sets"], 2)
        for row in run["training"]:
            self.assertEqual(len(row["sets"]), 2)
            self.assertEqual(len(row["episodes"]), 4)
        # one update per training step however many sets
        self.assertLessEqual(len(training.batches), 2)

    def test_tinker_run_checkpoints_and_resumes_on_the_same_problems(self):
        other = {p["id"]: p for p in prm800k_mdps.load("train")}["train/algebra/1385.json"]

        def run(out, steps, resume=None, loaded=None):
            sdk, _ = fake_sdk(FakeTraining(), loaded)
            with (
                mock.patch.dict(sys.modules, {"tinker": sdk}),
                mock.patch.dict("os.environ", {"TINKER_API_KEY": "offline"}),
                mock.patch.object(
                    hard_set, "load", lambda split: split_fixture(split, [self.problem, other])
                ),
            ):
                return tinker_llm.train(
                    steps=steps,
                    group=2,
                    trials=1,
                    personas=[DEFAULT],
                    size=1,
                    out=out,
                    resume=resume,
                )

        with tempfile.TemporaryDirectory() as folder:
            whole = run(Path(folder) / "whole.json", 3)
            part = Path(folder) / "part.json"
            first = run(part, 2)
            loaded = []
            resumed = run(None, 3, resume=part, loaded=loaded)
            saved = json.loads(part.read_text())

            # a finished run cannot be resumed to the same length
            with self.assertRaises(ValueError):
                run(None, 3, resume=part)

        # a checkpoint after every step and the last one is the final state
        self.assertEqual([c["step"] for c in whole["checkpoints"]], [1, 2, 3])
        self.assertEqual(whole["state_path"], whole["checkpoints"][-1]["state_path"])

        # the resumed run loads the step 2 state and adds only step 3
        self.assertEqual(loaded, [first["checkpoints"][-1]["state_path"]])
        self.assertEqual(saved["training"][:2], first["training"])
        self.assertEqual(
            [s["problems"] for s in saved["training"]],
            [s["problems"] for s in whole["training"]],
        )
        self.assertEqual(saved["test"]["qwen_before"], first["test"]["qwen_before"])
        self.assertEqual(resumed["status"], "success")
        self.assertEqual([c["step"] for c in saved["checkpoints"]], [1, 2, 3])

    def test_tinker_run_keeps_key_credit_and_hints_in_its_name_and_settings(self):
        def run(argv, resume=None):
            sdk, _ = fake_sdk(FakeTraining())
            with (
                mock.patch.dict(sys.modules, {"tinker": sdk}),
                mock.patch.dict("os.environ", {"TINKER_API_KEY": "offline"}),
                mock.patch.object(
                    hard_set, "load", lambda split: split_fixture(split, [self.problem])
                ),
                mock.patch.object(tinker_llm, "ARTIFACTS", Path(folder)),
                mock.patch.object(sys, "argv", ["x", *argv]),
            ):
                return tinker_llm.train(
                    steps=1, group=2, trials=1, personas=[DEFAULT], size=1, resume=resume
                )

        flags = ["--key-credit", "2", "--hints", "--hint-model", "hinter"]
        with tempfile.TemporaryDirectory() as folder:
            first = run(flags)
            names = [path.name for path in Path(folder).iterdir()]

            # a resume without the same settings is refused
            with self.assertRaisesRegex(ValueError, "key_credit, hints"):
                run([], resume=Path(folder) / names[0])

        self.assertEqual(len(names), 1)
        self.assertIn("-key2-hints", names[0])
        self.assertEqual((first["key_credit"], first["hints"]), (2.0, "hinter"))

    def test_knows_labels_tries_once_on_key_steps_and_plays_the_rest(self):
        # step 1 of this problem is key and step 2 routine
        policy = llm_env.KnowsLabels().for_problem(self.problem)
        env = LLMTutorEnv().reset(self.problem)
        self.assertEqual(policy(env.observe()), "ASK")
        env.step("PLAY")
        self.assertEqual(policy(env.observe()), "PLAY")


if __name__ == "__main__":
    unittest.main()
