"""Qwen trained on Tinker as the tutor on the hard set with the local student and the judge"""

from __future__ import annotations

import argparse
import copy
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
from .llm_env import SCORINGS, KnowsLabels, act, chosen_reward, chosen_scoring, try_once
from .own_step import (
    STEP_THEN_CHOICE,
    STEP_TOKENS,
    choice_start,
    chosen_own_step,
    chosen_update,
    factored_datum,
    parse_reply,
)
from .rule_scores import report, score, stored
from .session import STUDENTS, SessionEnv, chosen_size, chosen_students, score_sessions
from .student import Persona, chosen_persona

BASE_MODEL = "Qwen/Qwen3-8B"
EPISODE_CAP = 160
STEPS = 12
GROUP = 4
EVAL_TRIALS = 2
LEARNING_RATE = 5e-5
MAX_TRIES = 3

# training steps between saved checkpoints
SAVE_EVERY = 1

# problem sets per update, each with its own group
SETS = 1

# a resumed run must match these or its steps would not line up
RESUME_SETTINGS = (
    "model",
    "students",
    "session",
    "group",
    "trials",
    "learning_rate",
    "scoring",
    "reward",
    "credit",
    "labels",
    "own_step",
    "update",
    "sets",
    "seed",
)

# runs saved before a setting existed used these
OLD_SETTINGS = {
    "credit": "episode",
    "labels": False,
    "sets": 1,
    "own_step": False,
    "update": "joint",
}

# pushes the model away from replies that are not ASK or PLAY
INVALID_ADVANTAGE = -1.0

# near ties in a group give near zero updates
SPREAD_FLOOR = 1.0

# how far after a choice its rewards count, the rest of the episode, problem or solution step
# decision counts only the choice itself and a show right after when the step is still open
CREDITS = ("episode", "problem", "step", "decision")


def chosen_labels() -> bool:
    parser = argparse.ArgumentParser()
    # the old name still works so earlier commands run unchanged
    parser.add_argument(
        "--label-known", "--labels", action="store_true", help="the tutor sees the step labels"
    )
    return parser.parse_known_args()[0].label_known


def chosen_credit() -> str:
    parser = argparse.ArgumentParser()
    parser.add_argument("--credit", choices=CREDITS, default="episode")
    return parser.parse_known_args()[0].credit


ONE_WORD = "Reply with exactly one word, ASK or PLAY."
ARTIFACTS = Path("artifacts")


def prompt_text(view: dict, labels: bool = False, own_step: bool = False) -> str:
    # same public view and goals as the chat model tutor
    ending = STEP_THEN_CHOICE if own_step else ONE_WORD
    return f"{SYSTEM}\n\n{tutor_prompt(view, ending, labels, own_step)}"


class QwenTutor:
    # samples ASK or PLAY and keeps the tokens for the update
    def __init__(
        self,
        sampling,
        tokenizer,
        seed: int = 0,
        temperature: float = 1.0,
        labels: bool = False,
        own_step: bool = False,
    ):
        self.sampling = sampling
        self.labels = labels
        # writes the step it may show before it chooses
        self.own_step = own_step
        self.tokenizer = tokenizer
        self.seed = seed
        self.temperature = temperature
        self.rewards: list[float] = []
        # problem and solution step of every turn
        self.places: list[tuple[int, int]] = []
        # reward of showing the step right after each turn that left it open
        self.shows: list[float] = []
        self.rows: list[dict] = []
        self.invalid: list[dict] = []
        self.fallbacks = 0

    def __call__(self, view: dict) -> str | tuple[str, str]:
        legal = list(view["legal_choices"])
        # a tutor that writes the step still writes it when a show is the only choice
        if legal == ["PLAY"] and not self.own_step:
            return "PLAY"
        text = prompt_text(view, self.labels, self.own_step)
        prompt = render_nonthinking_prompt(self.tokenizer, text)
        for _ in range(MAX_TRIES):
            sample = self._sample(prompt)
            try:
                action, step = self._read(sample, legal)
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
            return (action, step) if self.own_step else action

        # counted and replaced so a long run keeps going
        self.fallbacks += 1
        return "PLAY"

    def _read(self, sample: dict, legal: list[str]) -> tuple[str, str | None]:
        if not self.own_step:
            return parse_choice(sample["reply"], legal, stop_reason=sample["stop_reason"]), None
        # where the written step ends so the update can credit it apart from the choice
        sample["split"] = choice_start(self.tokenizer, sample["tokens"])
        return parse_reply(sample["reply"], legal, stop_reason=sample["stop_reason"])

    def _sample(self, prompt: list[int]) -> dict:
        import tinker

        self.seed += 1
        params = tinker.SamplingParams(
            max_tokens=STEP_TOKENS if self.own_step else 8,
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
        view = env.observe()
        place = (view.get("problem_number", 1), view["steps_left"])
        tutor.places.append(place)
        choice = tutor(view)
        if len(tutor.rows) > sampled:
            tutor.rows[-1]["turn"] = len(tutor.rewards)
        tutor.rewards.append(act(env, choice).reward)
        tutor.shows.append(show_after(env, place))
    return {**env.metrics(), "trace": env.trace}


def show_after(env: SessionEnv, place: tuple[int, int]) -> float:
    # reward a show would get now when the last choice left the same step open
    if env.done:
        return 0.0
    view = env.observe()
    if (view.get("problem_number", 1), view["steps_left"]) != place:
        return 0.0
    # a copy so the real episode goes on unchanged
    return copy.deepcopy(env.env).step("PLAY").reward


def credited(tutor: QwenTutor, turn: int, credit: str) -> float:
    # rewards a choice is scored on
    if credit == "decision":
        return tutor.rewards[turn] + tutor.shows[turn]
    return sum(tutor.rewards[turn : credit_end(tutor, turn, credit)])


def credit_end(tutor: QwenTutor, turn: int, credit: str) -> int:
    # first turn past the problem or solution step of this turn
    if credit == "episode" or not tutor.places:
        return len(tutor.rewards)
    width = 1 if credit == "problem" else 2
    place = tutor.places[turn][:width]
    for later in range(turn + 1, len(tutor.places)):
        if tutor.places[later][:width] != place:
            return later
    return len(tutor.rewards)


def split_credit(row: dict, after: float, choices: list, spread: float) -> tuple[float, float]:
    # the choice is scored on how its kind of choice did and a shown step on the rest
    peers = [other for seen, other in choices if seen["state"] == row["state"]]
    alike = [
        other
        for seen, other in choices
        if seen["state"] == row["state"] and seen["action"] == row["action"]
    ]
    choice = (statistics.fmean(alike) - statistics.fmean(peers)) / spread
    # a step the student never saw changed nothing
    step = (after - statistics.fmean(alike)) / spread if row["action"] == "PLAY" else 0.0
    return step, choice


def _datum(row: dict, step: float, choice: float):
    # a reply that is only a choice has no step tokens
    if "split" not in row:
        return policy_gradient_datum(row["prompt"], row["tokens"], row["logprobs"], choice)
    return factored_datum(row["prompt"], row["tokens"], row["logprobs"], row["split"], step, choice)


def group_datums(
    tutors: list[QwenTutor], credit: str = "episode", update: str = "joint"
) -> list:
    # each choice against the group's choices from the same step and wrong tries
    choices = [
        (row, credited(tutor, row["turn"], credit))
        for tutor in tutors
        for row in tutor.rows
    ]
    datums = []
    for row, after in choices:
        peers = [other for seen, other in choices if seen["state"] == row["state"]]
        # a state only one episode reached has nothing to compare against
        if len(peers) < 2:
            continue
        spread = max(statistics.pstdev(peers), SPREAD_FLOOR)
        # one advantage for the whole reply unless the update splits it
        step = advantage = (after - statistics.fmean(peers)) / spread
        if update == "factored":
            step, advantage = split_credit(row, after, choices, spread)
        if max(abs(step), abs(advantage)) > 1e-6:
            datums.append(_datum(row, step, advantage))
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


def evaluate(
    sampling,
    tokenizer,
    problems,
    personas,
    trials: int,
    seed: int,
    size: int,
    labels: bool,
    own_step: bool = False,
) -> dict:
    # greedy so the test rows show the policy and not sampling noise
    tutor = QwenTutor(sampling, tokenizer, seed, temperature=0.0, labels=labels, own_step=own_step)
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
    save_every: int = SAVE_EVERY,
    resume: Path | None = None,
    sets: int = SETS,
) -> dict:
    # spends Tinker credit
    if not 1 <= steps * group * sets <= EPISODE_CAP:
        raise ValueError(f"Tinker runs are capped at {EPISODE_CAP} training episodes")
    if not os.environ.get("TINKER_API_KEY"):
        raise RuntimeError("TINKER_API_KEY is unset")
    if chosen_update() == "factored" and not chosen_own_step():
        raise ValueError("The factored update needs a tutor that writes its own step")
    import tinker

    size = size or chosen_size()
    personas = personas or (chosen_students() if size > 1 else [chosen_persona()])
    sessions = "-sessions" if size > 1 else ""
    # other students and rewards get their own file so earlier runs stay
    names = [persona.name for persona in personas]
    kids = "" if names == list(STUDENTS) else "-" + "+".join(names).replace(":", "-")
    reward = "" if chosen_reward() == "utility" else f"-{chosen_reward()}"
    credit = "" if chosen_credit() == "episode" else f"-{chosen_credit()}"
    labels = "-label-known" if chosen_labels() else ""
    batch = f"-sets{sets}" if sets > 1 else ""
    own = "-own-step" if chosen_own_step() else ""
    update = "" if chosen_update() == "joint" else f"-{chosen_update()}"
    setup = f"{reward}{credit}{labels}{own}{update}{batch}"
    stem = f"education-tinker-{hard_set.name()}{sessions}{kids}{setup}"
    out = out or resume or ARTIFACTS / f"{stem}.json"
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
        "credit": chosen_credit(),
        "labels": chosen_labels(),
        "own_step": chosen_own_step(),
        "update": chosen_update(),
        "sets": sets,
        "seed": seed,
        "save_every": save_every,
        "name": f"education-tutor-{uuid4().hex}",
        "status": "running",
        "training": [],
        "test": {},
        "checkpoints": [],
    }
    start = 0
    if resume:
        earlier = json.loads(Path(resume).read_text(encoding="utf-8"))
        changed = [
            key for key in RESUME_SETTINGS if earlier.get(key, OLD_SETTINGS.get(key)) != run[key]
        ]
        if changed:
            raise ValueError(f"resumed run differs in {', '.join(changed)}")
        if not earlier.get("checkpoints"):
            raise ValueError(f"{resume} has no saved checkpoint")
        last = earlier["checkpoints"][-1]
        start = last["step"]
        # a run that stopped during the after training test only reruns that test
        if start > steps or (start == steps and earlier["status"] == "success"):
            raise ValueError(f"{resume} already has {start} training steps")
        # earlier steps and the before training test carry over
        run.update(
            name=earlier["name"],
            resumed_from=last["state_path"],
            training=earlier["training"][:start],
            checkpoints=earlier["checkpoints"],
            test={key: earlier["test"][key] for key in ("try_once", "knows_labels", "qwen_before")},
        )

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
        if resume:
            # weights and optimizer state so the next update matches an unbroken run
            training = service.create_training_client_from_state_with_optimizer(run["resumed_from"])
            results = dict(run["test"])
            print(f"resuming after training step {start}")
        else:
            training = service.create_lora_training_client(
                base_model=BASE_MODEL, rank=32, seed=seed
            )
        tokenizer = training.get_tokenizer()

        def checkpoint(step: int) -> None:
            path = training.save_state(f"{run['name']}-step{step}").result().path
            run["checkpoints"].append({"step": step, "state_path": path})

        if not resume:
            # the best fixed rule and Qwen before training on the same test trials
            print("test problems before training")
            sampling = training.save_weights_and_get_sampling_client()
            rules = {"try_once": try_once, "knows_labels": KnowsLabels()}
            results = scored(test_set, personas, trials, rules, size)
            results["qwen_before"] = evaluate(
                sampling,
                tokenizer,
                test_set,
                personas,
                trials,
                seed,
                size,
                run["labels"],
                run["own_step"],
            )
            run["test"] = saved(results)
            save()

        for step in range(steps):
            # one session student and seed per set so a group differs only by the tutor
            drawn = [(picker.sample(train_set, size), picker.choice(personas)) for _ in range(sets)]
            # draws for finished steps still run so later steps get the same problems
            if step < start:
                continue
            trial = 100 + step
            sampling = training.save_weights_and_get_sampling_client()
            datums, utilities, episodes, kept = [], [], [], []
            for number, (problems, persona) in enumerate(drawn):
                tutors = []
                for member in range(group):
                    tutor = QwenTutor(
                        sampling,
                        tokenizer,
                        seed=(seed * 1_000 + step) * 1_000 + number * 100 + member,
                        labels=run["labels"],
                        own_step=run["own_step"],
                    )
                    episode = training_episode(problems, tutor, trial, persona)
                    tutors.append(tutor)
                    utilities.append(episode["utility"])
                    episodes.append(_episode_row(tutor, episode))
                # choices are only compared within the set that shares their problems
                datums += group_datums(tutors, run["credit"], run["update"])
                kept.append(
                    {"problems": [problem["id"] for problem in problems], "student": persona.name}
                )
            metrics = {}
            if datums:
                forward = training.forward_backward(datums, "importance_sampling").result()
                training.optim_step(
                    tinker.AdamParams(learning_rate=learning_rate, grad_clip_norm=1.0)
                ).result()
                metrics = dict(forward.metrics)
            asks = sum(choice == "ASK" for e in episodes for choice in e["choices"])
            sampled = sum(len(e["choices"]) for e in episodes)
            students = ",".join(chosen["student"] for chosen in kept)
            print(
                f"  step {step + 1:>2}/{steps}  {kept[0]['problems'][0]:<26} {students:<13}"
                f"  utility {statistics.fmean(utilities):6.2f}"
                f"  asks {asks}/{sampled}  updates {len(datums)}",
                flush=True,
            )
            run["training"].append(
                {
                    "step": step,
                    "problems": kept[0]["problems"],
                    "student": kept[0]["student"],
                    "sets": kept,
                    "trial": trial,
                    "datums": len(datums),
                    "metrics": metrics,
                    "episodes": episodes,
                }
            )
            # the last step always saves so a crash in the test below keeps the training
            if (step + 1) % save_every == 0 or step + 1 == steps:
                checkpoint(step + 1)
            save()

        print("test problems after training")
        sampling = training.save_weights_and_get_sampling_client()
        results["qwen_after"] = evaluate(
            sampling,
            tokenizer,
            test_set,
            personas,
            trials,
            seed,
            size,
            run["labels"],
            run["own_step"],
        )
        run["test"] = saved(results)
        run["report"] = report(results, trials)
        run["sampler_path"] = training.save_weights_for_sampler(run["name"]).result().path
        run["state_path"] = run["checkpoints"][-1]["state_path"]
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
    parser.add_argument("--save-every", type=int, default=SAVE_EVERY)
    parser.add_argument("--resume", type=Path, help="run artifact to continue from")
    parser.add_argument("--sets", type=int, default=SETS, help="problem sets per update")
    args = parser.parse_known_args()[0]
    train(
        args.steps,
        args.group,
        args.trials,
        args.learning_rate,
        args.seed,
        save_every=args.save_every,
        resume=args.resume,
        sets=args.sets,
    )


if __name__ == "__main__":
    main()
