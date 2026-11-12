"""Off the shelf chat model as the tutor choosing ASK or PLAY from the public view"""

from __future__ import annotations

from .llm import ask

MAX_TOKENS = 200

# plain goals with no reward weights like the shared actor view
SYSTEM = """You are a math tutor working one on one with a middle school student who \
finds math hard. You work through a problem together one step at a time, and before \
each step you decide who does it.

ASK means the student tries the next step. If the try is wrong, the step stays open \
and you decide again.
PLAY means you write the next step yourself and show it to the student.

You want the student to finish the problem and to do the parts that matter most for \
their learning on their own. Every try takes the student's time, and wrong tries in a \
row frustrate them."""


REASON_THEN_CHOICE = (
    "Say why in one or two sentences. Then end with a last line that is only ASK or PLAY."
)


LABELS = {
    True: "Teachers marked this step as key, one the student should learn to do on their own",
    False: "Teachers marked this step as routine, one that is fine to show",
}


def tutor_prompt(
    view: dict, ending: str = REASON_THEN_CHOICE, labels: bool = False, own_step: bool = False
) -> str:
    work = "\n".join(
        f"{number}. ({who}) {text}" for number, (who, text) in enumerate(view["work"], start=1)
    )
    retry = ""
    if view["last_try"] is not None:
        retry = f"""

The student's last try at this step was marked wrong
{view["last_try"]}
Wrong tries in a row {view["consecutive_failures"]}"""

    earlier = ""
    if view.get("earlier"):
        # the same student on earlier problems in this session
        lines = "\n".join(view["earlier"])
        earlier = f"""Earlier problems with this student
{lines}

This is problem {view["problem_number"]} of {view["problems_in_session"]}

"""

    label = f"\n{LABELS[view['key_step']]}" if labels and "key_step" in view else ""
    reference = f"""

The next step of a correct solution, which the student cannot see
{view["next_step"]}{label}"""
    if own_step:
        # the tutor writes the next step itself so the reference stays hidden
        reference = "\n" + label.replace("this step", "the next step") if label else ""
        if view.get("last_show") is not None:
            reference += f"""

The last step you wrote had a mistake and was not shown
{view["last_show"]}"""

    return f"""{earlier}The problem
{view["problem"]}

Work so far
{work or "(nothing yet)"}{reference}{retry}

Steps left {view["steps_left"]}
Decisions left {view["decisions_left"]}
Choices {" or ".join(view["legal_choices"])}

{ending}"""


class ChatTutor:
    def __init__(self, model: str):
        self.model = model
        self.invalid = 0

    def __call__(self, view: dict) -> str:
        # same view gives the same cached choice
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": tutor_prompt(view)},
        ]
        reply = ask(messages, self.model, 0, 0, MAX_TOKENS)
        choice = (reply.splitlines() or [""])[-1].strip(" *.").upper()
        if choice in view["legal_choices"]:
            return choice

        # counted and replaced so a long run keeps going
        self.invalid += 1
        return "PLAY"


class HistoryChatTutor(ChatTutor):
    # one conversation per episode so the model sees its earlier views and replies
    def __init__(self, model: str):
        super().__init__(model)
        self.messages: list[dict] = []

    def reset(self) -> None:
        self.messages = [{"role": "system", "content": SYSTEM}]

    def __call__(self, view: dict) -> str:
        if not self.messages:
            self.reset()
        self.messages.append({"role": "user", "content": tutor_prompt(view)})
        reply = ask(list(self.messages), self.model, 0, 0, MAX_TOKENS)
        self.messages.append({"role": "assistant", "content": reply})
        choice = (reply.splitlines() or [""])[-1].strip(" *.").upper()
        if choice in view["legal_choices"]:
            return choice
        self.invalid += 1
        return "PLAY"
