"""Qwen trained on Tinker as the tutor on the hard set with the local student and the judge"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import statistics
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from ..tinker_loop import (
    InvalidModelReply,
    parse_choice,
    policy_gradient_datum,
    render_nonthinking_prompt,
)
from . import hard_set, judge
from .chat_tutor import SYSTEM, tutor_prompt
from .hints import chosen_hint_model
from .llm_env import (
    KEY_CREDIT,
    SCORINGS,
    KnowsLabels,
    chosen_key_credit,
    chosen_reward,
    chosen_scoring,
    never_ask,
    try_once,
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
    "key_credit",
    "hints",
    "credit",
    "labels",
    "sets",
    "seed",
)

# runs saved before a setting existed used these
OLD_SETTINGS = {
    "credit": "episode",
    "labels": False,
    "sets": 1,
    "key_credit": KEY_CREDIT,
    "hints": None,
}
RUN_VERSION = 2


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _protocol(train_set, test_set, personas) -> dict:
    """Bind continuation to actual data and semantics, not just a file name."""
    folder = Path(__file__).parent
    sources = sorted(folder.glob("*.py")) + [folder.parent / "tinker_loop.py"]
    return {
        "run_version": RUN_VERSION,
        "train_digest": _digest(train_set),
        "test_digest": _digest(test_set),
        "students": [asdict(persona) for persona in personas],
        "judge": judge.chosen_model(),
        "source_digest": _digest(
            {
                str(p.relative_to(folder.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sources
            }
        ),
    }


def _atomic_save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(
            json.dumps(payload, indent=1, allow_nan=False) + "\n", encoding="utf-8"
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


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


def prompt_text(view: dict, labels: bool = False) -> str:
    # same public view and goals as the chat model tutor
    return f"{SYSTEM}\n\n{tutor_prompt(view, ONE_WORD, labels)}"


class QwenTutor:
    # samples ASK or PLAY and keeps the tokens for the update
    def __init__(
        self, sampling, tokenizer, seed: int = 0, temperature: float = 1.0, labels: bool = False
    ):
        self.sampling = sampling
        self.labels = labels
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

    def __call__(self, view: dict) -> str:
        legal = list(view["legal_choices"])
        if legal == ["PLAY"]:
            return "PLAY"
        prompt = render_nonthinking_prompt(self.tokenizer, prompt_text(view, self.labels))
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
        if (
            not sequence.tokens
            or sequence.logprobs is None
            or len(sequence.tokens) != len(sequence.logprobs)
            or any(not math.isfinite(p) or p > 0 for p in sequence.logprobs)
        ):
            raise RuntimeError("Tinker sample returned invalid token logprobs")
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
        action = tutor(view)
        if len(tutor.rows) > sampled:
            tutor.rows[-1]["turn"] = len(tutor.rewards)
        tutor.rewards.append(env.step(action).reward)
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


def group_datums(tutors: list[QwenTutor], credit: str = "episode") -> list:
    # Other trajectories are the peers. Repeated visits in one trajectory are
    # correlated and cannot supply their own baseline or masquerade as a group.
    choices = [
        (index, row, credited(tutor, row["turn"], credit))
        for index, tutor in enumerate(tutors)
        for row in tutor.rows
    ]
    datums = []
    for index, row, after in choices:
        peer_visits: dict[int, list[float]] = {}
        for other_index, seen, value in choices:
            if other_index != index and seen["state"] == row["state"]:
                peer_visits.setdefault(other_index, []).append(value)
        peers = [statistics.fmean(values) for values in peer_visits.values()]
        if not peers:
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
    if size > 1 or len(personas) > 1:
        return score_sessions(problems, personas, trials, policies, size)
    return score(problems, personas[0], trials, policies)


def evaluate(
    sampling, tokenizer, problems, personas, trials: int, seed: int, size: int, labels: bool
) -> dict:
    # greedy so the test rows show the policy and not sampling noise
    tutor = QwenTutor(sampling, tokenizer, seed, temperature=0.0, labels=labels)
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
    for name, value in (
        ("steps", steps),
        ("group", group),
        ("sets", sets),
        ("trials", trials),
        ("save_every", save_every),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if not 1 <= steps * group * sets <= EPISODE_CAP:
        raise ValueError(f"Tinker runs are capped at {EPISODE_CAP} training episodes")
    if not os.environ.get("TINKER_API_KEY"):
        raise RuntimeError("TINKER_API_KEY is unset")
    import tinker

    size = chosen_size() if size is None else size
    if type(size) is not int or size < 1:
        raise ValueError("session size must be a positive integer")
    personas = (
        (chosen_students() if size > 1 else [chosen_persona()]) if personas is None else personas
    )
    if not personas or len({p.name for p in personas}) != len(personas):
        raise ValueError("Provide at least one student, with unique student names")
    sessions = "-sessions" if size > 1 else ""
    # other students and rewards get their own file so earlier runs stay
    names = [persona.name for persona in personas]
    kids = "" if names == list(STUDENTS) else "-" + "+".join(names).replace(":", "-")
    reward = "" if chosen_reward() == "utility" else f"-{chosen_reward()}"
    key = "" if chosen_key_credit() == KEY_CREDIT else f"-key{chosen_key_credit():g}"
    hints = "-hints" if chosen_hint_model() else ""
    credit = "" if chosen_credit() == "episode" else f"-{chosen_credit()}"
    labels = "-label-known" if chosen_labels() else ""
    batch = f"-sets{sets}" if sets > 1 else ""
    settings = f"{reward}{key}{hints}{credit}{labels}{batch}"
    stem = f"education-tinker-{hard_set.name()}{sessions}{kids}{settings}"
    out = Path(out or resume or ARTIFACTS / f"{stem}.json")
    if out.exists() and (resume is None or out.resolve() != Path(resume).resolve()):
        raise ValueError("Output already exists; use --resume or a new output path")
    train_set, test_set = hard_set.load("train"), hard_set.load("test")
    if len(train_set) < size or not test_set:
        raise ValueError(
            "Need enough training problems for the session and nonempty evaluation data"
        )
    train_ids, test_ids = ({p["id"] for p in pool} for pool in (train_set, test_set))
    if len(train_ids) != len(train_set) or len(test_ids) != len(test_set) or train_ids & test_ids:
        raise ValueError("Training and evaluation problem IDs must be unique and disjoint")
    picker = random.Random(seed)
    run: dict = {
        "model": BASE_MODEL,
        "protocol": _protocol(train_set, test_set, personas),
        "students": [persona.name for persona in personas],
        "session": size,
        "steps": steps,
        "group": group,
        "trials": trials,
        "learning_rate": learning_rate,
        "scoring": next(name for name, rule in SCORINGS.items() if rule == chosen_scoring()),
        "reward": chosen_reward(),
        "key_credit": chosen_key_credit(),
        "hints": chosen_hint_model(),
        "credit": chosen_credit(),
        "labels": chosen_labels(),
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
        if _digest(earlier.get("protocol")) != _digest(run["protocol"]):
            raise ValueError(
                "Resume requires matching data, student/judge configuration, and source version; legacy runs without provenance cannot be resumed"
            )
        if earlier.get("session_closed") is not True:
            raise ValueError("Previous provider session has not been confirmed closed")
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
            test={
                key: earlier["test"][key]
                for key in ("never_ask", "try_once", "knows_labels", "qwen_before")
            },
        )
        # Keep received work that happened after the checkpoint as an audit trail,
        # without claiming its optimizer update was restored.
        run["abandoned_after_checkpoint"] = {
            "training": earlier["training"][start:],
            "active_step": earlier.get("active_step"),
            "previous": earlier.get("abandoned_after_checkpoint"),
        }

    def save() -> None:
        _atomic_save(out, run)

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
            rules = {"never_ask": never_ask, "try_once": try_once, "knows_labels": KnowsLabels()}
            results = scored(test_set, personas, trials, rules, size)
            results["qwen_before"] = evaluate(
                sampling, tokenizer, test_set, personas, trials, seed, size, run["labels"]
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
            run["active_step"] = {
                "step": step,
                "episodes": episodes,
                "sets": kept,
                "optimizer_status": "not_started",
            }
            save()
            for number, (problems, persona) in enumerate(drawn):
                tutors = []
                for member in range(group):
                    tutor = QwenTutor(
                        sampling,
                        tokenizer,
                        seed=(seed * 1_000 + step) * 1_000 + number * 100 + member,
                        labels=run["labels"],
                    )
                    episode = training_episode(problems, tutor, trial, persona)
                    tutors.append(tutor)
                    utilities.append(episode["utility"])
                    episodes.append(_episode_row(tutor, episode))
                    save()
                # choices are only compared within the set that shares their problems
                datums += group_datums(tutors, run["credit"])
                kept.append(
                    {"problems": [problem["id"] for problem in problems], "student": persona.name}
                )
            metrics = {}
            if datums:
                run["active_step"]["optimizer_status"] = "submitted"
                save()
                forward = training.forward_backward(datums, "importance_sampling").result()
                training.optim_step(
                    tinker.AdamParams(learning_rate=learning_rate, grad_clip_norm=1.0)
                ).result()
                metrics = dict(forward.metrics)
                run["active_step"]["optimizer_status"] = "completed"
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
            run.pop("active_step", None)
            save()

        print("test problems after training")
        sampling = training.save_weights_and_get_sampling_client()
        results["qwen_after"] = evaluate(
            sampling, tokenizer, test_set, personas, trials, seed, size, run["labels"]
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
        try:
            save()
        finally:
            try:
                service.close(status).result()
            except BaseException as exc:
                # A close failure must not leave a successful-looking artifact or
                # discard earlier paid work. Never persist arbitrary SDK text.
                run["status"] = "close_failed"
                run["close_error_type"] = type(exc).__name__
                save()
                raise
            run["session_closed"] = True
            save()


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
