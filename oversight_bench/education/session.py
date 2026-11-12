"""Several problems in a row with one student so the tutor can learn who it is teaching"""

from __future__ import annotations

import argparse

from .env import StepResult
from .llm_env import LLMTutorEnv, Scoring, act, chosen_scoring
from .student import DEFAULT, PERSONAS, Persona

SIZE = 3

STUDENTS = ("qwen2.5:1.5b",)

AVERAGED = (
    "utility",
    "utility_key",
    "tutor",
    "utility_tutor",
    "utility_key_tutor",
    "reward",
    "asks",
    "plays",
    "play_cost",
    "misses",
    "rejected",
    "frustration",
    "student_steps",
    "student_key_steps",
)


def chosen_size() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", type=int, default=SIZE)
    return parser.parse_known_args()[0].session


def chosen_students() -> list[Persona]:
    parser = argparse.ArgumentParser()
    parser.add_argument("--students", default=",".join(STUDENTS))
    return [PERSONAS[name] for name in parser.parse_known_args()[0].students.split(",")]


def sessions(problems: list[dict], size: int) -> list[list[dict]]:
    # each problem starts one session so every problem shows up at every position
    count = len(problems)
    return [[problems[(start + k) % count] for k in range(size)] for start in range(count)]


def summary(number: int, trace: list[dict]) -> str:
    # what the tutor saw happen, never the labels or the student's identity
    first: dict[int, dict] = {}
    for event in trace:
        first.setdefault(event["step"], event)
    tried = {e["step"] for e in trace if e["action"] == "ASK"}
    right_first = sum(e["action"] == "ASK" and bool(e.get("correct")) for e in first.values())
    right_later = sum(
        any(e["action"] == "ASK" and e["step"] == step and e.get("correct") for e in trace)
        for step in tried
    ) - right_first
    misses = sum(e["action"] == "ASK" and not e.get("correct") for e in trace)
    shown = sum(e["action"] == "PLAY" and e.get("correct") is not False for e in trace)
    wrong = sum(e["action"] == "PLAY" and e.get("correct") is False for e in trace)
    # only a tutor that writes its own steps can have one rejected
    own = f" You wrote {wrong} more steps that had a mistake and were not shown." if wrong else ""
    return (
        f"Problem {number}: the student tried {len(tried)} steps, got {right_first} right on "
        f"the first try and {right_later} after a wrong try, and was wrong {misses} times. "
        f"You showed {shown} steps.{own}"
    )


class SessionEnv:
    def reset(
        self,
        problems: list[dict],
        persona: Persona = DEFAULT,
        trial: int = 0,
        scoring: Scoring | None = None,
    ) -> SessionEnv:
        self.problems = problems
        self.persona = persona
        self.trial = trial
        self.scoring = scoring or chosen_scoring()
        self.index = 0
        self.finished: list[dict] = []
        self.earlier: list[str] = []
        self._trace: list[dict] = []
        self._start()
        return self

    def _start(self) -> None:
        problem = self.problems[self.index]
        self.env = LLMTutorEnv().reset(problem, self.persona, self.trial, self.scoring)

    @property
    def problem(self) -> dict:
        return self.problems[min(self.index, len(self.problems) - 1)]

    @property
    def done(self) -> bool:
        return self.index >= len(self.problems)

    def observe(self) -> dict:
        if self.done:
            return {"legal_choices": []}
        return {
            **self.env.observe(),
            "earlier": list(self.earlier),
            "problem_number": self.index + 1,
            "problems_in_session": len(self.problems),
        }

    def step(self, action: str, text: str | None = None) -> StepResult:
        result = self.env.step(action, text)
        event = {**result.info, "problem": self.index}
        self._trace.append(event)
        if self.env.done:
            trace = self.env.trace
            self.finished.append({**self.env.metrics(), "id": self.problem["id"]})
            self.earlier.append(summary(self.index + 1, trace))
            self.index += 1
            if not self.done:
                self._start()
        return StepResult(result.reward, self.done, event)

    def metrics(self) -> dict:
        # averages per problem so sessions and single problems share a scale
        runs = self.finished + ([] if self.done else [self.env.metrics()])
        per = {key: sum(run[key] for run in runs) / len(runs) for key in AVERAGED}
        return {
            **per,
            "solved": all(run["solved"] for run in runs) and self.done,
            "truncated": any(run["truncated"] for run in runs),
            "decisions": sum(run["decisions"] for run in runs),
            "student": self.persona.name,
            "problems": [run.get("id", self.problem["id"]) for run in runs],
            "by_problem": [run["utility"] for run in runs],
        }

    @property
    def trace(self) -> list[dict]:
        return list(self._trace)


def run_session(
    problems: list[dict], policy, trial: int = 0, persona: Persona = DEFAULT
) -> dict:
    env = SessionEnv().reset(problems, persona, trial)
    # a tutor with memory starts each episode fresh
    if hasattr(policy, "reset"):
        policy.reset()
    current, chosen = None, policy
    while not env.done:
        # a rule that reads labels gets the labels of the problem in front of it
        if hasattr(policy, "for_problem") and env.problem is not current:
            current = env.problem
            chosen = policy.for_problem(current)
        act(env, chosen(env.observe()))
    return {**env.metrics(), "trace": env.trace}


def score_sessions(
    problems: list[dict], personas: list[Persona], trials: int, policies: dict, size: int
) -> dict:
    # every tutor sees the same sessions students and trial numbers
    results: dict = {name: {} for name in policies}
    units = [(i, s, p) for i, s in enumerate(sessions(problems, size), 1) for p in personas]
    for number, (index, session, persona) in enumerate(units, start=1):
        key = f"session {index:02d} {persona.name}"
        for name, policy in policies.items():
            results[name][key] = [
                run_session(session, policy, trial, persona) for trial in range(trials)
            ]
        means = "  ".join(
            f"{name} {sum(r['utility'] for r in results[name][key]) / trials:6.2f}"
            for name in policies
        )
        print(f"  {number:>2}/{len(units)}  {key:<36} {means}", flush=True)
    return results
