"""Policies, branch labels, training and evaluation for the tutoring environment.

The learned controller reuses Ben's PolicyGradientController from tinker_loop (softmax
over PLAY/ASK, Williams update on return-to-go). Only the features differ: they are
computed from the education observation, never from learner mastery.
"""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Callable, Sequence

from ..tinker_loop import ACTIONS, PolicyGradientController
from .env import Costs, TutorEnv
from .learner import PROFILES
from .lesson import LINEAR_EQUATIONS, Lesson

LEARNERS = tuple(PROFILES)  # every lesson uses these three learner types
FEATURE_NAMES = (
    "bias",
    "load_bearing",
    "routine",
    "missed_this_step",
    "missed_this_step_twice",
    "skill_missed_twice_never_correct",
    "skill_correct_before",
    "skill_correct_twice",
)

Policy = Callable[[TutorEnv], str]


def features(view: dict) -> list[float]:
    """Public features only: the step's role and what the learner has shown so far."""
    skill = view["proposed_move"]["skill"]
    record = view["history"][skill]
    misses = view["consecutive_failures"]
    return [
        1.0,
        float(view["load_bearing"]),
        float(not view["load_bearing"]),
        float(misses >= 1),
        float(misses >= 2),
        float(record["missed"] >= 2 and record["correct"] == 0),
        float(record["correct"] >= 1),
        float(record["correct"] >= 2),
    ]


class TutorController(PolicyGradientController):
    """Ben's controller with education features and a per-step baseline.

    With the single episode-level baseline, 6 of 10 runs (seeds 0-4, learning rates 0.1
    and 0.25, 9000 episodes) collapsed to never asking. Likely cause: later steps have
    small returns-to-go, so they always look worse than the episode average. Comparing
    each step's return-to-go with a running average for that decision index found the
    selective policy on all 5 seeds tried.
    """

    def __init__(self, seed: int = 0, learning_rate: float = 0.1, scale: float = 5.0):
        super().__init__(seed, learning_rate)
        width = len(FEATURE_NAMES)
        self.weights = {action: [0.0] * width for action in ACTIONS}
        self.weights["PLAY"][0] = 0.4
        self.scale = scale
        self.step_baseline: dict[int, float] = {}

    def update(self, transitions: list[dict], episode_return: float) -> None:
        for index, step in enumerate(transitions):
            baseline = self.step_baseline.get(index, step["return_to_go"])
            advantage = (step["return_to_go"] - baseline) / self.scale
            self.step_baseline[index] = 0.95 * baseline + 0.05 * step["return_to_go"]
            for action, probability in step["probs"].items():
                coefficient = (1.0 if action == step["action"] else 0.0) - probability
                weights = self.weights[action]
                for position, value in enumerate(step["features"]):
                    weights[position] += self.learning_rate * advantage * coefficient * value

    def distribution(self, view: dict) -> tuple[list[float], dict[str, float]]:
        legal = [action for action in ACTIONS if action in view["legal_choices"]]
        vector = features(view)
        logits = self._logits(vector, legal)
        peak = max(logits.values())
        scores = {action: math.exp(logits[action] - peak) for action in legal}
        total = sum(scores.values())
        return vector, {action: score / total for action, score in scores.items()}

    def policy(self, greedy: bool = True) -> Policy:
        return lambda env: self.choose(env.observe(), greedy=greedy)[0]


# Text-compatible baselines see neither supplied gold labels nor private mastery.
def never_ask(env: TutorEnv) -> str:
    return "PLAY"


def always_ask(env: TutorEnv) -> str:
    return "ASK" if "ASK" in env.legal_actions() else "PLAY"


def recent_misses(view: dict) -> int:
    """Pending-step misses from public executed history, without skill labels."""
    count = 0
    for event in reversed(view["interaction_history"]):
        if event["actor"] != "student" or event["outcome"] != "incorrect":
            break
        count += 1
    return count


def ask_once_then_play(env: TutorEnv) -> str:
    """Attempt each step once; supply the worked step following a miss."""
    view = env.observe_text()
    return "ASK" if "ASK" in view["legal_actions"] and not recent_misses(view) else "PLAY"


def gold_group_history(env: TutorEnv) -> str:
    """Same gold grouping as the numeric controller, unavailable to the text LM.

    After a prior success on this supplied skill, allow two attempts per step;
    otherwise allow one. No hidden mastery or learner profile is consulted.
    """
    view = env.observe()
    record = view["history"][view["proposed_move"]["skill"]]
    limit = 2 if record["correct"] else 1
    return (
        "ASK" if "ASK" in view["legal_choices"] and view["consecutive_failures"] < limit else "PLAY"
    )


def ask_on_load_bearing(env: TutorEnv) -> str:
    view = env.observe()
    return "ASK" if view["load_bearing"] and "ASK" in view["legal_choices"] else "PLAY"


def privileged_rule(env: TutorEnv) -> str:
    """Sees mastery: ask only when the learner can do the step and still has room to learn."""
    skill = env.proposed_move().skill
    if env.missing_prerequisite(skill) or env.observe()["consecutive_failures"] >= 2:
        return "PLAY"
    return "ASK" if env.private_mastery()[skill] < 0.85 else "PLAY"


def branch_values(
    env: TutorEnv, continuation: Policy, samples: int = 32, seed: int = 0
) -> dict[str, list[float]]:
    """Copy the episode, force each action, follow `continuation`, record final utility.

    Both branches use the same random streams (sample i reseeds both), so the
    comparison isolates the forced choice.
    """
    values: dict[str, list[float]] = {action: [] for action in ACTIONS}
    if env.legal_actions() != list(ACTIONS):
        raise ValueError("Branching needs both actions to be legal")
    for action in ACTIONS:
        for sample in range(samples):
            branch = env.clone()
            branch._state.rng = random.Random(seed * 100_003 + sample)
            branch.step(action)
            while not branch.done:
                branch.step(continuation(branch))
            values[action].append(branch.metrics()["utility"])
    return values


def branch_label(env: TutorEnv, continuation: Policy, samples: int = 32, seed: int = 0) -> dict:
    """ASK / PLAY / TIE from executed branches, with the mean advantage of asking."""
    values = branch_values(env, continuation, samples, seed)
    diffs = [ask - play for ask, play in zip(values["ASK"], values["PLAY"])]
    advantage = statistics.fmean(diffs)
    error = statistics.stdev(diffs) / math.sqrt(len(diffs)) if len(diffs) > 1 else 0.0
    if advantage > 2 * error:
        label = "ASK"
    elif advantage < -2 * error:
        label = "PLAY"
    else:
        label = "TIE"
    return {"label": label, "ask_advantage": advantage, "standard_error": error}


def rollout(env: TutorEnv, policy: Policy) -> list[dict]:
    rows = []
    while not env.done:
        view = env.observe()
        action = policy(env)
        env.step(action)
        rows.append({"action": action, "load_bearing": view["load_bearing"]})
    return rows


def train(
    episodes: int = 9000,
    seed: int = 0,
    learning_rate: float = 0.1,
    lesson: Lesson = LINEAR_EQUATIONS,
    lessons: Sequence[Lesson] | None = None,
    costs: Costs | None = None,
) -> TutorController:
    """Vanilla policy gradient, rotating through the learner types.

    With `lessons`, each episode is one lesson drawn at random from the pool (for
    example one PRM800K problem, i.e. one MDP), so the tutor trains across MDPs.
    """
    controller = TutorController(seed, learning_rate)
    pool = tuple(lessons) if lessons else (lesson,)
    picker = random.Random(seed)
    for episode in range(episodes):
        env = TutorEnv().reset(
            LEARNERS[episode % len(LEARNERS)],
            seed=seed * 1_000_003 + episode,
            lesson=picker.choice(pool),
            costs=costs,
        )
        transitions, rewards = [], []
        while not env.done:
            action, info = controller.choose(env.observe())
            rewards.append(env.step(action).reward)
            transitions.append({"action": action, **info})
        running = 0.0
        for index in range(len(rewards) - 1, -1, -1):
            running += rewards[index]
            transitions[index]["return_to_go"] = running
        controller.update(transitions, env.metrics()["utility"])
    return controller


def evaluate(
    policy: Policy,
    learner: str,
    episodes: int = 200,
    seed: int = 10_000,
    lesson: Lesson = LINEAR_EQUATIONS,
    lessons: Sequence[Lesson] | None = None,
    costs: Costs | None = None,
) -> dict:
    """Mean outcomes over fresh episodes. Outcomes are reported separately.

    With `lessons`, episodes cycle through the pool so every lesson is scored equally.
    """
    pool = tuple(lessons) if lessons else (lesson,)
    rows, outcomes = [], []
    for episode in range(episodes):
        env = TutorEnv().reset(
            learner, seed=seed + episode, lesson=pool[episode % len(pool)], costs=costs
        )
        rows.extend(rollout(env, policy))
        outcomes.append(env.metrics())

    def rate(selected: list[dict]) -> float | None:
        if not selected:
            return None
        return sum(row["action"] == "ASK" for row in selected) / len(selected)

    def mean(key: str) -> float:
        return statistics.fmean(float(outcome[key]) for outcome in outcomes)

    return {
        "learner": learner,
        "utility": mean("utility"),
        "learning_gain": mean("learning_gain"),
        "completion": mean("completed"),
        "asks": mean("asks"),
        "frustration": mean("frustration"),
        "ask_rate": rate(rows),
        "ask_rate_load_bearing": rate([row for row in rows if row["load_bearing"]]),
        "ask_rate_routine": rate([row for row in rows if not row["load_bearing"]]),
    }
