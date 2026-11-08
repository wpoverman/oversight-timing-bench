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
from .llm_env import SCORINGS, KnowsLabels, chosen_reward, chosen_scoring, try_once
from .rule_scores import report, score, stored
from .session import SessionEnv, chosen_size, chosen_students, score_sessions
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

# near ties in a group give near zero updates
SPREAD_FLOOR = 1.0

ONE_WORD = "Reply with exactly one word, ASK or PLAY."
ARTIFACTS = Path("artifacts")


def prompt_text(view: dict) -> str:
    # same public view and goals as the chat model tutor
    return f"{SYSTEM}\n\n{tutor_prompt(view, ONE_WORD)}"


class QwenTutor:
    # samples ASK or PLAY and keeps the tokens for the update
    def __init__(self, sampling, tokenizer, seed: int = 0, temperature: float = 1.0):
        self.sampling = sampling
        self.tokenizer = tokenizer
        self.seed = seed
        self.temperature = temperature
        self.rewards: list[float] = []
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
            # step and wrong tries so the update compares like with like
            state = (
                view.get("problem_number", 1),
                view["steps_left"],
                view["consecutive_failures"],
            )
            self.rows.append({**sample, "action": action, "state": state})
            return action

        # counted and replaced so a long run keeps going
        self.fallbacks += 1
        return "PLAY"

    def _sample(self, prompt: list[int]) -> dict:
        import tinker

        self.seed += 1
        params = tinker.SamplingParams(
            max_tokens=8,
            temperature=self.temperature,
            top_p=1.0,
            top_k=-1,
            stop=["<|im_end|>"],
            seed=self.seed,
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


def training_episode(problems: list[dict], tutor: QwenTutor, trial: int, persona: Persona) -> dict:
    # keeps the reward of every turn and the turn of each sampled choice
    env = SessionEnv().reset(problems, persona, trial)
    while not env.done:
        sampled = len(tutor.rows)
        action = tutor(env.observe())
        if len(tutor.rows) > sampled:
            tutor.rows[-1]["turn"] = len(tutor.rewards)
        tutor.rewards.append(env.step(action).reward)
    return {**env.metrics(), "trace": env.trace}


def group_datums(tutors: list[QwenTutor]) -> list:
    # each choice against the group's choices from the same step and wrong tries
    choices = [
        (row, sum(tutor.rewards[row["turn"] :])) for tutor in tutors for row in tutor.rows
    ]
    datums = []
    for row, after in choices:
        peers = [other for seen, other in choices if seen["state"] == row["state"]]
        # a state only one episode reached has nothing to compare against
        if len(peers) < 2:
            continue
        spread = max(statistics.pstdev(peers), SPREAD_FLOOR)
        advantage = (after - statistics.fmean(peers)) / spread
        if abs(advantage) > 1e-6:
            datums.append(
                policy_gradient_datum(row["prompt"], row["tokens"], row["logprobs"], advantage)
            )
    for tutor in tutors:
        datums += [
            policy_gradient_datum(bad["prompt"], bad["tokens"], bad["logprobs"], INVALID_ADVANTAGE)
            for bad in tutor.invalid
        ]
    return datums


def _episode_row(tutor: QwenTutor, episode: dict) -> dict:
    return {
        **stored(episode),
        "choices": [row["action"] for row in tutor.rows],
        "invalid_replies": [bad["reply"] for bad in tutor.invalid],
        "fallbacks": tutor.fallbacks,
    }


def scored(problems, personas: list[Persona], trials: int, policies: dict, size: int) -> dict:
    if size > 1:
        return score_sessions(problems, personas, trials, policies, size)
    return score(problems, personas[0], trials, policies)


def evaluate(sampling, tokenizer, problems, personas, trials: int, seed: int, size: int) -> dict:
    # greedy so the test rows show the policy and not sampling noise
    tutor = QwenTutor(sampling, tokenizer, seed, temperature=0.0)
    return scored(problems, personas, trials, {"qwen": tutor}, size)["qwen"]


def train(
    steps: int = STEPS,
    group: int = GROUP,
    trials: int = EVAL_TRIALS,
    learning_rate: float = LEARNING_RATE,
    seed: int = 0,
    personas: list[Persona] | None = None,
    size: int | None = None,
    out: Path | None = None,
) -> dict:
    # spends Tinker credit
    if not 1 <= steps * group <= EPISODE_CAP:
        raise ValueError(f"Tinker runs are capped at {EPISODE_CAP} training episodes")
    if not os.environ.get("TINKER_API_KEY"):
        raise RuntimeError("TINKER_API_KEY is unset")
    import tinker

    size = size or chosen_size()
    personas = personas or (chosen_students() if size > 1 else [chosen_persona()])
    sessions = "-sessions" if size > 1 else ""
    out = out or ARTIFACTS / f"education-tinker-{hard_set.name()}{sessions}.json"
    train_set, test_set = hard_set.load("train"), hard_set.load("test")
    picker = random.Random(seed)
    run: dict = {
        "model": BASE_MODEL,
        "students": [persona.name for persona in personas],
        "session": size,
        "steps": steps,
        "group": group,
        "trials": trials,
        "learning_rate": learning_rate,
        "scoring": next(name for name, rule in SCORINGS.items() if rule == chosen_scoring()),
        "reward": chosen_reward(),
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
            name: {problem: [stored(r) for r in runs] for problem, runs in by_problem.items()}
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
        rules = {"try_once": try_once, "knows_labels": KnowsLabels()}
        results = scored(test_set, personas, trials, rules, size)
        results["qwen_before"] = evaluate(
            sampling, tokenizer, test_set, personas, trials, seed, size
        )
        run["test"] = saved(results)
        save()

        for step in range(steps):
            # one session student and seed per step so the group differs only by the tutor
            problems = picker.sample(train_set, size)
            persona = picker.choice(personas)
            trial = 100 + step
            sampling = training.save_weights_and_get_sampling_client()
            tutors, utilities, episodes = [], [], []
            for member in range(group):
                tutor = QwenTutor(sampling, tokenizer, seed=(seed * 1_000 + step) * 1_000 + member)
                episode = training_episode(problems, tutor, trial, persona)
                tutors.append(tutor)
                utilities.append(episode["utility"])
                episodes.append(_episode_row(tutor, episode))
            datums = group_datums(tutors)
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
                f"  step {step + 1:>2}/{steps}  {problems[0]['id']:<26} {persona.name:<13}"
                f"  utility {statistics.fmean(utilities):6.2f}"
                f"  asks {asks}/{sampled}  updates {len(datums)}",
                flush=True,
            )
            run["training"].append(
                {
                    "step": step,
                    "problems": [problem["id"] for problem in problems],
                    "student": persona.name,
                    "trial": trial,
                    "datums": len(datums),
                    "metrics": metrics,
                    "episodes": episodes,
                }
            )
            save()

        print("test problems after training")
        sampling = training.save_weights_and_get_sampling_client()
        results["qwen_after"] = evaluate(
            sampling, tokenizer, test_set, personas, trials, seed, size
        )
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
