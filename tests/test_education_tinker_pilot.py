import contextlib
import hashlib
import io
import json
import tempfile
import threading
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from oversight_bench.education import tinker_pilot as pilot
from oversight_bench.migration_pilot import SpendingGuard


class Tokenizer:
    def encode(self, text, **_):
        return list(map(ord, text))

    def decode(self, tokens, **_):
        return "".join(map(chr, tokens))


def future(value):
    return SimpleNamespace(result=lambda: value)


class Sampler:
    def __init__(self, evaluation="PLAY", training="INVALID"):
        self.evaluation = evaluation
        self.training = training

    def sample(self, *, sampling_params, **_):
        text = self.training if sampling_params.temperature == 1 else self.evaluation
        sequence = SimpleNamespace(
            tokens=list(map(ord, text)), logprobs=[-0.1] * len(text), stop_reason="stop"
        )
        return future(SimpleNamespace(sequences=[sequence]))


class Training:
    def __init__(self, sampler):
        self.sampler = sampler
        self.batches = []

    def get_tokenizer(self):
        return Tokenizer()

    def save_weights_for_sampler(self, name):
        return future(SimpleNamespace(path="tinker://fake/sampler_weights/" + name))

    def save_state(self, name):
        return future(SimpleNamespace(path="tinker://fake/weights/" + name))

    def save_weights_and_get_sampling_client(self):
        return self.sampler

    def forward_backward(self, datums, loss):
        assert loss == "importance_sampling"
        self.batches.append(datums)
        return future(SimpleNamespace(metrics={}))

    def optim_step(self, _):
        return future(SimpleNamespace(metrics={}))


class Service:
    def __init__(self):
        self.sampler = Sampler()
        self.training = Training(self.sampler)
        self.closed = None

    def create_lora_training_client(self, **_):
        return self.training

    def create_sampling_client(self, **_):
        return self.sampler

    def close(self, status):
        self.closed = status
        return future(None)


class PilotTests(unittest.TestCase):
    def setUp(self):
        # Standard CI installs dev/test extras, not the optional Tinker SDK.
        # Exercise the complete adapter against an SDK double, with no service
        # contact or dependency on local credentials/package installation.
        sdk = SimpleNamespace(
            ServiceClient=mock.Mock(return_value=Service()),
            ModelInput=SimpleNamespace(from_ints=list),
            Datum=lambda **kwargs: SimpleNamespace(**kwargs),
            SamplingParams=lambda **kwargs: SimpleNamespace(**kwargs),
            AdamParams=lambda **kwargs: SimpleNamespace(**kwargs),
        )
        patcher = mock.patch.dict("sys.modules", {"tinker": sdk})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_default_manifests_match_the_two_preexisting_pilots_exactly(self):
        expected = {
            20: "5fd0fb52cc3c8db9d3c1aa82eccbd31107c6e5f0d31b5396bd3ee3a3b612c88a",
            96: "ebbf89862d1c0aba743d3fd08b63283051b3845b00b7c0c0d813fe308e5068d4",
        }
        for count, digest in expected.items():
            _, manifest = pilot.cases(20261012, count, balanced=count == 96)
            self.assertEqual(
                hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(), digest
            )

    def test_skill_manifest_preserves_whole_groups_and_resets_with_text_privacy(self):
        pools, suite = pilot.cases(19, 12, balanced=True, dataset="skill_cases")
        self.assertEqual(suite, pilot.cases(19, 12, balanced=True, dataset="skill_cases")[1])
        self.assertEqual(len(suite["train"]), 12)
        self.assertEqual(len(suite["eval"]), 12)
        self.assertEqual({c["learner"] for c in suite["train"]}, {"ready", "missing_prereq"})
        for field in ("scenario_group_id", "problem_id", "seed"):
            self.assertFalse({c[field] for c in suite["train"]} & {c[field] for c in suite["eval"]})
        for split in ("train", "eval"):
            self.assertEqual(
                set(Counter(c["scenario_group_id"] for c in suite[split]).values()), {2}
            )
            for c in suite[split]:
                env = pilot.environment(c, pools)
                text = pilot.prompt(env)
                for hidden in (
                    c["problem_id"],
                    '"learner"',
                    '"skill"',
                    '"load_bearing"',
                    "missing_prereq",
                ):
                    self.assertNotIn(hidden, text)
                self.assertEqual(env.legal_actions(), ["PLAY", "ASK"])
        with self.assertRaises(ValueError):
            pilot.cases(19, 20, dataset="skill_cases")
        with self.assertRaises(ValueError):
            pilot.cases(19, 4, dataset="unknown")

    def test_skill_dry_run_saves_replay_inputs_without_calling_tinker(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch("tinker.ServiceClient") as service:
            out = Path(tmp) / "skill-dry"
            result = pilot.run(
                out, train_episodes=12, balanced=True, dataset="skill_cases", dry_run=True
            )
            service.assert_not_called()
            self.assertFalse(result["tinker_called"])
            settings = json.loads((out / "settings.json").read_text())
            self.assertEqual(settings["dataset"], "skill_cases")
            self.assertEqual(settings["privileged_references"], [])
            self.assertIn("oversight_bench/education/skill_cases.py", settings["source_hashes"])
            baselines = json.loads((out / "baselines.json").read_text())
            self.assertIn("math_error_rule", baselines)
            self.assertNotIn("gold_feature_local_pg", baselines)

    def test_skill_complete_mock_run_replays_and_keeps_profile_summaries_correct(self):
        service = Service()
        service.sampler.training = "ASK"
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.dict("os.environ", {"TINKER_API_KEY": "test-only"}),
            mock.patch("tinker.ServiceClient", return_value=service),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            out = Path(tmp) / "run"
            report = pilot.run(out, train_episodes=12, balanced=True, dataset="skill_cases")
            self.assertEqual(report["status"], "success")
            self.assertTrue(report["session_closed"])
            self.assertEqual(len(service.training.batches), 3)
            self.assertEqual(report["probes"]["pairs"], 12)
            pools, _ = pilot.cases(20261012, 12, balanced=True, dataset="skill_cases")
            for phase in ("pre", "train", "post", "post_redacted"):
                summary = report["phases"][phase]
                self.assertEqual(summary["summary"]["episodes"], 12)
                self.assertEqual(summary["summary"]["completed"], 12)
                self.assertEqual(summary["summary"]["invalid"], 0)
                self.assertEqual(set(summary["by_learner"]), {"ready", "missing_prereq"})
                for row in summary["episodes"]:
                    env = pilot.environment(row["case"], pools)
                    directory = out / phase / row["case"]["id"]
                    trace = json.loads((directory / "trace.json").read_text())
                    for event in trace:
                        env.step(event["action"])
                    self.assertEqual(env.metrics(), row["metrics"])

    def test_balanced_cases_cover_every_pair_and_preserve_evaluation(self):
        pools, suite = pilot.cases(20261012, 96, balanced=True)
        _, original = pilot.cases(20261012, 20)
        self.assertEqual(suite["eval"], original["eval"])
        self.assertEqual(suite, pilot.cases(20261012, 96, balanced=True)[1])
        rows = suite["train"]
        self.assertEqual(len(rows), 96)
        self.assertEqual(Counter(c["learner"] for c in rows), dict.fromkeys(pilot.LEARNERS, 32))
        self.assertEqual(
            {(c["index"], c["learner"]) for c in rows},
            {(i, learner) for i in range(len(pools["train"])) for learner in pilot.LEARNERS},
        )
        self.assertEqual(len({c["seed"] for c in rows}), 96)
        self.assertEqual(len({c["id"] for c in rows}), 96)
        for field in ("problem_id", "seed"):
            self.assertFalse({c[field] for c in rows} & {c[field] for c in suite["eval"]})
        with self.assertRaises(ValueError):
            pilot.cases(20261012, 32, balanced=True)
        with self.assertRaises(ValueError):
            pilot.cases(20261012, 96)

    def test_cases_are_disjoint_and_bound_makes_all_invalid_advantages_negative(self):
        pools, suite = pilot.cases(20261012, 20)
        self.assertEqual(len(suite["train"]), 20)
        self.assertEqual(len(suite["eval"]), 30)
        self.assertEqual(len({c["index"] for c in suite["train"]}), 20)
        self.assertFalse(
            {c["problem_id"] for c in suite["train"]} & {c["problem_id"] for c in suite["eval"]}
        )
        floor = pilot.score_floor(pools)
        scores = [floor - 1] * 4
        self.assertEqual(pilot.baselines(scores, floor), [floor] * 4)
        for choose in (pilot.ask_once, pilot.always_ask, pilot.never_ask):
            for c in suite["eval"]:
                env = pilot.environment(c, pools)
                while not env.done:
                    env.step(choose(env))
                self.assertGreaterEqual(env.metrics()["utility"], floor)

    def test_complete_mock_run_has_negative_invalid_updates_and_frozen_evaluations(self):
        service = Service()
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.dict("os.environ", {"TINKER_API_KEY": "test-only"}),
            mock.patch("tinker.ServiceClient", return_value=service),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            out = Path(tmp) / "run"
            report = pilot.run(out, train_episodes=4)
            self.assertEqual(report["status"], "success")
            self.assertEqual(service.closed, "success")
            self.assertTrue(report["session_closed"])
            self.assertEqual(len(service.training.batches), 1)
            self.assertEqual(len(service.training.batches[0]), 4)
            self.assertTrue(all(e["coefficient"] < 0 for e in report["updates"][0]["episodes"]))
            for phase in ("pre", "post", "post_redacted"):
                self.assertEqual(report["phases"][phase]["summary"]["episodes"], 30)
                self.assertEqual(report["phases"][phase]["summary"]["invalid"], 0)
            self.assertEqual(report["probes"]["pairs"], 30)
            self.assertEqual(report["probes"]["changed_action"], 0)
            self.assertEqual(report["phases"]["train"]["summary"]["invalid"], 4)
            self.assertNotIn("test-only", (out / "settings.json").read_text())
            row = json.loads(next((out / "train").glob("*/journal.jsonl")).read_text())
            self.assertNotIn('"load_bearing":', row["prompt"])
            self.assertNotIn('"skill":', row["prompt"])
            with self.assertRaises(FileExistsError):
                pilot.run(out, train_episodes=4)

    def test_three_misses_force_play_without_a_model_sample(self):
        pools, _ = pilot.cases(0, 4)
        case = {
            "id": "forced",
            "split": "train",
            "index": 0,
            "learner": "missing_prereq",
            "seed": 0,
        }
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            result, journal = pilot.rollout(
                case,
                pools,
                Sampler(evaluation="ASK"),
                Tokenizer(),
                Path(tmp),
                SpendingGuard(3),
                threading.Event(),
                pilot.score_floor(pools),
                phase="pre",
                content="math",
            )
        forced = [r for r in journal if r["source"] == "environment_single_action"]
        self.assertGreater(len(forced), 0)
        self.assertEqual(result["forced_plays"], len(forced))
        for row in forced:
            self.assertEqual(row["action"], "PLAY")
            self.assertEqual(row["legal"], ["PLAY"])
            self.assertNotIn("output_tokens", row)

    def test_spending_guard_fails_before_sampling(self):
        sampler = mock.Mock()
        with self.assertRaises(RuntimeError):
            pilot.sample(
                sampler,
                Tokenizer(),
                "abc",
                ["ASK", "PLAY"],
                SpendingGuard(1e-12),
                training=True,
                seed=0,
            )
        sampler.sample.assert_not_called()


if __name__ == "__main__":
    unittest.main()
