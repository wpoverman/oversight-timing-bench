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
    judge,
    learning,
    level_check,
    llm,
    llm_env,
    prm800k_mdps,
    rule_scores,
    student,
    tinker_llm,
)
from oversight_bench.education.learning import follow_up, nearest
from oversight_bench.education.llm_env import (
    IMPORTANCE_COST,
    LLM_COSTS,
    LLMTutorEnv,
    run_episode,
    try_once,
)
from oversight_bench.education.prm800k_chains import DATA
from oversight_bench.education.student import DEFAULT, student_step

PROBLEM = "train/prealgebra/245.json"


TINKER_REPLIES = {1: "ASK", 2: "PLAY", 3: "Let me think"}


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [7] * 5

    def decode(self, tokens, skip_special_tokens=True):
        return TINKER_REPLIES[tokens[0]]


class FakeSampler:
    def __init__(self, rng):
        self.rng = rng

    def sample(self, prompt, num_samples, sampling_params):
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

    def get_tokenizer(self):
        return FakeTokenizer()

    def save_weights_and_get_sampling_client(self):
        return FakeSampler(self.rng)

    def forward_backward(self, datums, loss):
        self.batches.append(datums)
        return _done(types.SimpleNamespace(metrics={"loss:sum": 0.0}))

    def optim_step(self, params):
        return _done(types.SimpleNamespace(metrics={}))

    def save_weights_for_sampler(self, name):
        return _done(types.SimpleNamespace(path=f"tinker://{name}/sampler"))

    def save_state(self, name):
        return _done(types.SimpleNamespace(path=f"tinker://{name}/state"))


def fake_sdk(training):
    closed = []

    class ServiceClient:
        def create_lora_training_client(self, **kwargs):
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
    """Student slips on 50/125 and does better on the follow up after a session"""

    def __init__(self):
        self.student = []
        self.judge = []

    def post(self, url, payload):
        self.student.append((url, payload))
        system = payload["messages"][0]["content"]
        last = payload["messages"][-1]["content"]
        if "Solve the whole problem" in system:
            reply = "Answer: good" if "Earlier today" in last else "Answer: bad"
        else:
            reply = "25 x 2/5 = 50/125\n\nThen I keep going."
        return {"message": {"content": reply}}

    def create(self, **request):
        self.judge.append(request)
        last = request["messages"][-1]["content"]
        if "Does the student's final answer" in last:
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

    def test_playing_a_key_step_costs_more_than_a_routine_one(self):
        # step 1 of this problem is labeled key and step 2 routine
        env = LLMTutorEnv().reset(self.problem)
        key = env.step("PLAY").reward
        routine = env.step("PLAY").reward
        self.assertAlmostEqual(key, -(LLM_COSTS.work_cost + IMPORTANCE_COST))
        self.assertAlmostEqual(routine, -LLM_COSTS.work_cost)

    def test_teacher_importance_overrides_the_label(self):
        steps = [{**step, "importance": 5} for step in self.problem["steps"]]
        env = LLMTutorEnv().reset({**self.problem, "steps": steps})
        self.assertAlmostEqual(
            env.step("PLAY").reward, -(LLM_COSTS.work_cost + IMPORTANCE_COST / 2)
        )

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

    def test_tinker_run_trains_on_groups_and_scores_before_and_after(self):
        training = FakeTraining()
        sdk, closed = fake_sdk(training)
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "run.json"
            with (
                mock.patch.dict(sys.modules, {"tinker": sdk}),
                mock.patch.dict("os.environ", {"TINKER_API_KEY": "offline"}),
                mock.patch.object(hard_set, "load", lambda split: [self.problem]),
            ):
                run = tinker_llm.train(steps=2, group=3, trials=1, persona=DEFAULT, out=out)
            saved = json.loads(out.read_text())
        self.assertEqual(closed, ["success"])
        self.assertEqual(saved["status"], "success")
        self.assertEqual(len(run["training"]), 2)
        self.assertEqual(len(run["training"][0]["episodes"]), 3)
        self.assertEqual(
            set(saved["test"]), {"try_once", "knows_labels", "qwen_before", "qwen_after"}
        )
        for name in ("qwen_before", "qwen_after"):
            self.assertEqual(len(saved["test"][name][PROBLEM]), 1)
        self.assertIn("paired difference from", "\n".join(run["report"]))

        # each update holds the sampled choices and every invalid reply
        first = run["training"][0]
        sampled = sum(len(e["choices"]) for e in first["episodes"])
        invalid = sum(len(e["invalid_replies"]) for e in first["episodes"])
        utilities = {e["utility"] for e in first["episodes"]}
        expected = (sampled if len(utilities) > 1 else 0) + invalid
        self.assertEqual(first["datums"], expected)

    def test_tinker_tutor_prompt_is_the_public_view(self):
        env = LLMTutorEnv().reset(self.problem)
        env.step("PLAY")
        env.step("ASK")
        text = tinker_llm.prompt_text(env.observe())
        self.assertTrue(text.startswith(chat_tutor.SYSTEM))
        self.assertTrue(text.endswith(tinker_llm.ONE_WORD))
        for private in ("load_bearing", "importance", "0.25", "qwen", DEFAULT.who):
            self.assertNotIn(private, text)

    def test_reasoning_judges_get_room_to_think_and_no_temperature(self):
        for model, reasoning in (("gpt-5-mini", True), ("gpt-4.1-mini-2025-04-14", False)):
            self.models.judge.clear()
            llm.ask([{"role": "user", "content": "x"}], model, 0, 0, 400)
            request = self.models.judge[0]
            self.assertEqual("temperature" in request, not reasoning, model)
            self.assertEqual("max_completion_tokens" in request, reasoning, model)
        self.assertEqual(judge.chosen_model(), judge.MODEL)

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

    def test_knows_labels_tries_once_on_key_steps_and_plays_the_rest(self):
        # step 1 of this problem is key and step 2 routine
        policy = llm_env.KnowsLabels().for_problem(self.problem)
        env = LLMTutorEnv().reset(self.problem)
        self.assertEqual(policy(env.observe()), "ASK")
        env.step("PLAY")
        self.assertEqual(policy(env.observe()), "PLAY")


if __name__ == "__main__":
    unittest.main()
