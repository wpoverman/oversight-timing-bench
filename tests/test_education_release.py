"""Offline regression checks for education release and continuation safety."""

import contextlib
import io
import json
import sys
import tempfile
import types
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from oversight_bench.education import judge, llm, llm_env, rule_scores, session, tinker_llm
from oversight_bench.education.student import DEFAULT

PROBLEM = {
    "id": "train-p",
    "problem": "1+1?",
    "answer": "2",
    "steps": [{"text": "1+1=2", "load_bearing": True}],
}


def done(value):
    return types.SimpleNamespace(result=lambda: value)


class Training:
    def __init__(self):
        self.updates = 0
        self.loaded = []
        self.created = 0
        self.closed = []
        self.close_error = None

    def sdk(self):
        outer = self

        class Service:
            def __init__(self):
                outer.created += 1

            def create_lora_training_client(self, **kwargs):
                return outer

            def create_training_client_from_state_with_optimizer(self, path):
                outer.loaded.append(path)
                return outer

            def close(self, status):
                outer.closed.append(status)
                if outer.close_error:
                    raise outer.close_error
                return done(None)

        return types.SimpleNamespace(ServiceClient=Service, AdamParams=lambda **kw: kw)

    def get_tokenizer(self):
        return None

    def save_weights_and_get_sampling_client(self):
        return None

    def forward_backward(self, datums, loss):
        return done(types.SimpleNamespace(metrics={}))

    def optim_step(self, params):
        self.updates += 1
        return done(None)

    def save_state(self, name):
        return done(types.SimpleNamespace(path=f"checkpoint://{name}"))

    def save_weights_for_sampler(self, name):
        return done(types.SimpleNamespace(path=f"sampler://{name}"))


class EducationReleaseTests(unittest.TestCase):
    def run_fake(self, path, *, training=None, data=None, episode=None, **kwargs):
        training = training or Training()
        data = data or {"train": [PROBLEM], "test": [{**PROBLEM, "id": "test-p"}]}
        episode = episode or (lambda *a: {"utility": 0.0, "trace": []})
        with (
            contextlib.redirect_stdout(io.StringIO()),
            mock.patch.dict(sys.modules, {"tinker": training.sdk()}),
            mock.patch.dict("os.environ", {"TINKER_API_KEY": "offline"}),
            mock.patch.object(tinker_llm.hard_set, "load", side_effect=lambda split: data[split]),
            mock.patch.object(
                tinker_llm,
                "scored",
                return_value={"never_ask": {}, "try_once": {}, "knows_labels": {}},
            ),
            mock.patch.object(tinker_llm, "evaluate", return_value={}),
            mock.patch.object(tinker_llm, "report", return_value=[]),
            mock.patch.object(tinker_llm, "training_episode", side_effect=episode),
            mock.patch.object(tinker_llm, "group_datums", return_value=[object()]),
        ):
            return tinker_llm.train(
                out=path,
                personas=kwargs.pop("personas", [DEFAULT]),
                size=1,
                group=2,
                trials=1,
                **kwargs,
            )

    def test_resume_binds_actual_data_judge_student_and_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.json"
            first = self.run_fake(path, steps=1)
            for change in ("data", "judge", "student", "source", "legacy"):
                with self.subTest(change=change):
                    path.write_text(json.dumps(first))
                    training = Training()
                    options = {}
                    stack = contextlib.ExitStack()
                    with stack:
                        if change == "data":
                            options["data"] = {
                                "train": [{**PROBLEM, "problem": "different"}],
                                "test": [{**PROBLEM, "id": "test-p"}],
                            }
                        elif change == "judge":
                            stack.enter_context(
                                mock.patch.object(
                                    judge, "chosen_model", return_value="different-judge"
                                )
                            )
                        elif change == "student":
                            options["personas"] = [replace(DEFAULT, temperature=0.1)]
                        else:
                            saved = json.loads(path.read_text())
                            if change == "source":
                                saved["protocol"]["source_digest"] = "changed"
                            else:
                                saved.pop("protocol")
                            path.write_text(json.dumps(saved))
                        with self.assertRaisesRegex(ValueError, "matching data"):
                            self.run_fake(path, training=training, steps=2, resume=path, **options)
                    self.assertEqual(training.created, 0)
            path.write_text(json.dumps(first))
            training = Training()
            resumed = self.run_fake(path, steps=2, resume=path, training=training)
            self.assertEqual(training.loaded, [first["state_path"]])
            self.assertEqual(training.updates, 1)
            self.assertEqual(len(resumed["training"]), 2)

    def test_overlap_and_existing_output_rejected_before_service_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.json"
            training = Training()
            with self.assertRaisesRegex(ValueError, "disjoint"):
                self.run_fake(
                    path, steps=1, training=training, data={"train": [PROBLEM], "test": [PROBLEM]}
                )
            path.write_text("keep this")
            with self.assertRaisesRegex(ValueError, "already exists"):
                self.run_fake(path, steps=1, training=training)
            self.assertEqual(path.read_text(), "keep this")
            self.assertEqual(training.created, 0)

    def test_invalid_run_parameters_fail_before_provider(self):
        for kwargs in (
            {"steps": 0},
            {"steps": 1, "save_every": 0},
            {"steps": 1, "learning_rate": float("nan")},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.run_fake(Path("unused.json"), **kwargs)

    def test_interrupt_retains_finished_episodes_and_closes(self):
        training = Training()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.json"
            calls = 0

            def episode(*args):
                nonlocal calls
                calls += 1
                if calls == 4:
                    raise KeyboardInterrupt()
                return {"utility": float(calls), "trace": []}

            with self.assertRaises(KeyboardInterrupt):
                self.run_fake(path, steps=2, training=training, episode=episode)
            saved = json.loads(path.read_text())
            self.assertEqual(saved["status"], "interrupted")
            self.assertTrue(saved["session_closed"])
            self.assertEqual(len(saved["training"]), 1)
            self.assertEqual(len(saved["active_step"]["episodes"]), 1)
            self.assertEqual(saved["active_step"]["episodes"][0]["utility"], 3.0)
            self.assertEqual(training.updates, 1)
            self.assertEqual(training.closed, ["interrupted"])
            resumed = self.run_fake(path, steps=2, resume=path)
            self.assertEqual(
                len(resumed["abandoned_after_checkpoint"]["active_step"]["episodes"]), 1
            )

    def test_close_failure_not_success_and_no_exception_secret_in_artifact(self):
        training = Training()
        training.close_error = RuntimeError("SENTINEL_SECRET")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.json"
            with self.assertRaises(RuntimeError):
                self.run_fake(path, steps=1, training=training)
            text = path.read_text()
            saved = json.loads(text)
            self.assertEqual(saved["status"], "close_failed")
            self.assertEqual(saved["close_error_type"], "RuntimeError")
            self.assertEqual(len(saved["training"]), 1)
            self.assertNotIn("SENTINEL_SECRET", text)

    def test_save_failure_still_closes_provider_session(self):
        training = Training()
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(tinker_llm, "_atomic_save", side_effect=OSError("disk full")),
        ):
            with self.assertRaises(OSError):
                self.run_fake(Path(tmp) / "run.json", steps=1, training=training)
        self.assertEqual(training.closed, ["errored"])

    def test_close_failure_cannot_be_automatically_resumed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.json"
            run = self.run_fake(path, steps=1)
            run["status"] = "close_failed"
            run.pop("session_closed")
            path.write_text(json.dumps(run))
            training = Training()
            with self.assertRaisesRegex(ValueError, "confirmed closed"):
                self.run_fake(path, steps=2, resume=path, training=training)
            self.assertEqual(training.created, 0)

    def test_repeated_visits_do_not_supply_their_own_baseline(self):
        def tutor(returns):
            t = tinker_llm.QwenTutor(None, None)
            t.rewards = returns
            t.rows = [
                {"state": (1, 1, 0), "turn": i, "prompt": [1], "tokens": [2], "logprobs": [-1]}
                for i in range(len(returns))
            ]
            return t

        with mock.patch.object(
            tinker_llm, "policy_gradient_datum", side_effect=lambda p, t, logprobs, a: a
        ):
            self.assertEqual(tinker_llm.group_datums([tutor([1, 1])]), [])
            # Other-trajectory visits are averaged once: peer returns are (2,1), mean1.5.
            self.assertEqual(
                tinker_llm.group_datums([tutor([4]), tutor([1, 1])]), [2.5, -2.0, -3.0]
            )

    def test_judge_rejects_malformed_types(self):
        good = {"wrote": "2", "correct": True, "new": True, "done": ["A", "B"]}
        for key, value in (
            ("done", "AB"),
            ("done", {"A": True}),
            ("wrote", True),
            ("correct", 1),
            ("new", "true"),
        ):
            with self.subTest(key=key, value=value):
                self.assertEqual(
                    judge.read_verdict(json.dumps({**good, key: value}), 2), judge.Verdict(False, 0)
                )

    def test_importance_cannot_create_negative_or_nonfinite_costs(self):
        for weight in (-1, 11, float("nan"), float("inf"), True, "10"):
            with self.subTest(weight=weight), self.assertRaises(ValueError):
                llm_env.LLMTutorEnv().reset(
                    {**PROBLEM, "steps": [{"text": "2", "importance": weight}]}
                )

    def test_correct_zero_coverage_never_earns_key_bonus(self):
        env = llm_env.LLMTutorEnv().reset(PROBLEM, reward="utility_key")
        with (
            mock.patch.object(llm_env, "student_step", return_value="partial"),
            mock.patch.object(llm_env, "judge", return_value=judge.Verdict(True, 0)),
        ):
            env.step("ASK")
            env.step("ASK")
        self.assertEqual(env.metrics()["student_key_steps"], 0)
        self.assertEqual(env.metrics()["utility_key"], env.metrics()["utility"])

    def test_truncated_remote_reply_not_cached_as_a_judgment(self):
        choice = types.SimpleNamespace(
            finish_reason="length", message=types.SimpleNamespace(content='{"correct":true}')
        )
        client = types.SimpleNamespace(
            chat=types.SimpleNamespace(
                completions=types.SimpleNamespace(
                    create=lambda **kw: types.SimpleNamespace(choices=[choice])
                )
            )
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(llm, "CACHE", Path(tmp)),
            mock.patch.object(llm, "_client", return_value=client),
        ):
            with self.assertRaisesRegex(RuntimeError, "finish normally"):
                llm.ask([], "gpt-test", 0, 1, 10)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_session_report_does_not_bootstrap_overlapping_windows(self):
        run = {"utility": 1.0, "misses": 0, "asks": 0, "plays": 1, "by_problem": [1.0, 1.0]}
        results = {
            "a": {"window1": [run], "window2": [run]},
            "b": {"window1": [run], "window2": [run]},
        }
        with mock.patch.object(
            rule_scores, "interval", side_effect=AssertionError("IID bootstrap")
        ):
            report = "\n".join(rule_scores.report(results, 1))
        self.assertIn("not independent", report)

    def test_paired_report_aligns_ids_not_dictionary_order(self):
        results = {
            "a": {"x": [{"utility": 4}], "y": [{"utility": 2}]},
            "b": {"y": [{"utility": 1}], "x": [{"utility": 3}]},
        }
        with mock.patch.object(rule_scores, "interval", return_value=(-1, -1)) as interval:
            rule_scores.paired(results, "utility")
        self.assertEqual(interval.call_args.args[0], [-1, -1])

    def test_single_problem_scoring_keeps_all_requested_students(self):
        personas = [DEFAULT, replace(DEFAULT, name="second")]
        with mock.patch.object(tinker_llm, "score_sessions", return_value={}) as scored:
            tinker_llm.scored([PROBLEM], personas, 1, {}, 1)
        self.assertEqual(scored.call_args.args[1], personas)

    def test_session_explicitly_reports_fixed_student_dynamics(self):
        env = session.SessionEnv().reset([PROBLEM])
        env.step("PLAY")
        self.assertEqual(env.metrics()["student_dynamics"], "fixed_model_reset_per_problem")
