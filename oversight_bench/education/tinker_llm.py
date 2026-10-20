"""Qwen trained on Tinker as the tutor on the hard set with the local student and the judge"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
from pathlib import Path
from uuid import uuid4

from ..tinker_loop import (
    InvalidModelReply,
    parse_choice,
    policy_gradient_datum,
    render_nonthinking_prompt,
)
from . import hard_set
from .chat_tutor import SYSTEM, tutor_prompt
from .llm_env import KnowsLabels, run_episode, try_once
from .rule_scores import report, score
from .student import Persona, chosen_persona

BASE_MODEL = "Qwen/Qwen3-8B"
EPISODE_CAP = 100
STEPS = 12
GROUP = 4
EVAL_TRIALS = 2
LEARNING_RATE = 5e-5
MAX_TRIES = 3

# pushes the model away from replies that are not ASK or PLAY
INVALID_ADVANTAGE = -1.0

ONE_WORD = "Reply with exactly one word, ASK or PLAY."
OUT = Path("artifacts/education-tinker-hard.json")


def prompt_text(view: dict) -> str:
    # same public view and goals as the chat model tutor
    return f"{SYSTEM}\n\n{tutor_prompt(view, ONE_WORD)}"


class QwenTutor:
    # samples ASK or PLAY and keeps the tokens for the update
    def __init__(self, sampling, tokenizer, seed: int = 0):
        self.sampling = sampling
        self.tokenizer = tokenizer
        self.seed = seed
        self.rows: list[dict] = []
        self.invalid: list[dict] = []
        self.fallbacks = 0

    def __call__(self, view: dict) -> str:
        legal = list(view["legal_choices"])
        if legal == ["PLAY"]:
            return "PLAY"
        prompt = render_nonthinking_prompt(self.tokenizer, prompt_text(view))
        for _ in range(MAX_TRIES):
            sample = self._sample(prompt)
            try:
                action = parse_choice(sample["reply"], legal, stop_reason=sample["stop_reason"])
            except InvalidModelReply:
                self.invalid.append(sample)
                continue
            self.rows.append({**sample, "action": action})
            return action

        # counted and replaced so a long run keeps going
        self.fallbacks += 1
        return "PLAY"

    def _sample(self, prompt: list[int]) -> dict:
        import tinker

        self.seed += 1
        params = tinker.SamplingParams(
            max_tokens=8, temperature=1.0, top_p=1.0, top_k=-1, stop=["<|im_end|>"], seed=self.seed
        )
        result = self.sampling.sample(
            prompt=tinker.ModelInput.from_ints(prompt), num_samples=1, sampling_params=params
        ).result()
        sequence = result.sequences[0]
        if sequence.logprobs is None:
            raise RuntimeError("Tinker sample did not return token logprobs")
        return {
            "prompt": prompt,
            "tokens": list(sequence.tokens),
            "logprobs": list(sequence.logprobs),
            "stop_reason": sequence.stop_reason,
            "reply": self.tokenizer.decode(list(sequence.tokens), skip_special_tokens=True),
        }


def group_datums(tutors: list[QwenTutor], utilities: list[float]) -> list:
    # each episode against the others on the same problem and student seed
    mean = statistics.fmean(utilities)
    spread = statistics.pstdev(utilities)
    datums = []
    for tutor, utility in zip(tutors, utilities):
        if spread > 1e-6:
            advantage = (utility - mean) / spread
            datums += [
                policy_gradient_datum(row["prompt"], row["tokens"], row["logprobs"], advantage)
                for row in tutor.rows
            ]
        datums += [
            policy_gradient_datum(bad["prompt"], bad["tokens"], bad["logprobs"], INVALID_ADVANTAGE)
            for bad in tutor.invalid
        ]
    return datums


def _episode_row(tutor: QwenTutor, episode: dict) -> dict:
    kept = {key: value for key, value in episode.items() if key != "trace"}
    return {
        **kept,
        "choices": [row["action"] for row in tutor.rows],
        "invalid_replies": [bad["reply"] for bad in tutor.invalid],
        "fallbacks": tutor.fallbacks,
    }


def evaluate(sampling, tokenizer, problems, persona: Persona, trials: int, seed: int) -> dict:
    tutor = QwenTutor(sampling, tokenizer, seed)
    return score(problems, persona, trials, {"qwen": tutor})["qwen"]


def train(
    steps: int = STEPS,
    group: int = GROUP,
    trials: int = EVAL_TRIALS,
    learning_rate: float = LEARNING_RATE,
    seed: int = 0,
    persona: Persona | None = None,
    out: Path = OUT,
) -> dict:
    # spends Tinker credit
    if not 1 <= steps * group <= EPISODE_CAP:
        raise ValueError(f"Tinker runs are capped at {EPISODE_CAP} training episodes")
    if not os.environ.get("TINKER_API_KEY"):
        raise RuntimeError("TINKER_API_KEY is unset")
    import tinker

    persona = persona or chosen_persona()
    train_set, test_set = hard_set.load("train"), hard_set.load("test")
    picker = random.Random(seed)
    run: dict = {
        "model": BASE_MODEL,
        "student": persona.name,
        "steps": steps,
        "group": group,
        "trials": trials,
        "learning_rate": learning_rate,
        "seed": seed,
        "status": "running",
        "training": [],
        "test": {},
    }

    def save() -> None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(run, indent=1, default=str) + "\n", encoding="utf-8")

    def saved(results: dict) -> dict:
        return {
            name: {
                problem: [{k: v for k, v in r.items() if k != "trace"} for r in runs]
                for problem, runs in by_problem.items()
            }
            for name, by_problem in results.items()
        }

    service = tinker.ServiceClient()
    status = "errored"
    try:
        training = service.create_lora_training_client(base_model=BASE_MODEL, rank=32, seed=seed)
        tokenizer = training.get_tokenizer()

        # the best fixed rule and Qwen before training on the same test trials
        print("test problems before training")
        sampling = training.save_weights_and_get_sampling_client()
        results = score(
            test_set, persona, trials, {"try_once": try_once, "knows_labels": KnowsLabels()}
        )
        results["qwen_before"] = evaluate(sampling, tokenizer, test_set, persona, trials, seed)
        run["test"] = saved(results)
        save()

        for step in range(steps):
            # one problem and student seed per step so the group differs only by the tutor
            problem = picker.choice(train_set)
            trial = 100 + step
            sampling = training.save_weights_and_get_sampling_client()
            tutors, utilities, episodes = [], [], []
            for member in range(group):
                tutor = QwenTutor(sampling, tokenizer, seed=(seed * 1_000 + step) * 1_000 + member)
                episode = run_episode(problem, tutor, trial, persona)
                tutors.append(tutor)
                utilities.append(episode["utility"])
                episodes.append(_episode_row(tutor, episode))
            datums = group_datums(tutors, utilities)
            metrics = {}
            if datums:
                forward = training.forward_backward(datums, "importance_sampling").result()
                training.optim_step(
                    tinker.AdamParams(learning_rate=learning_rate, grad_clip_norm=1.0)
                ).result()
                metrics = dict(forward.metrics)
            asks = sum(choice == "ASK" for e in episodes for choice in e["choices"])
            sampled = sum(len(e["choices"]) for e in episodes)
            print(
                f"  step {step + 1:>2}/{steps}  {problem['id']:<34}"
                f"  utility {statistics.fmean(utilities):6.2f}"
                f"  asks {asks}/{sampled}  updates {len(datums)}",
                flush=True,
            )
            run["training"].append(
                {
                    "step": step,
                    "problem": problem["id"],
                    "trial": trial,
                    "datums": len(datums),
                    "metrics": metrics,
                    "episodes": episodes,
                }
            )
            save()

        print("test problems after training")
        sampling = training.save_weights_and_get_sampling_client()
        results["qwen_after"] = evaluate(sampling, tokenizer, test_set, persona, trials, seed)
        run["test"] = saved(results)
        run["report"] = report(results, trials)
        name = f"education-tutor-{uuid4().hex}"
        run["sampler_path"] = training.save_weights_for_sampler(name).result().path
        run["state_path"] = training.save_state(name).result().path
        status = run["status"] = "success"
        save()
        print("\n" + "\n".join(run["report"]))
        print(f"\nsaved {out}")
        return run
    except KeyboardInterrupt:
        status = run["status"] = "interrupted"
        raise
    finally:
        if run["status"] == "running":
            run["status"] = status
        save()
        service.close(status).result()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--group", type=int, default=GROUP)
    parser.add_argument("--trials", type=int, default=EVAL_TRIALS)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_known_args()[0]
    train(args.steps, args.group, args.trials, args.learning_rate, args.seed)


if __name__ == "__main__":
    main()
