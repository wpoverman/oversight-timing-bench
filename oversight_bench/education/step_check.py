"""How often the judge accepts the steps an untrained tutor writes on the test problems"""

from __future__ import annotations

import json
import os

from ..tinker_loop import InvalidModelReply, render_nonthinking_prompt
from . import hard_set
from .judge import judge
from .llm_env import ACTIONS, LLMTutorEnv
from .own_step import parse_reply
from .tinker_llm import ARTIFACTS, BASE_MODEL, QwenTutor, chosen_labels, prompt_text


def written(tutor: QwenTutor, problem: dict) -> list[dict]:
    # one written step at every position along the reference solution
    env = LLMTutorEnv().reset(problem)
    rows = []
    while not env.done:
        view = env.observe()
        at = len(view["work"])
        text = prompt_text(view, tutor.labels, True)
        sample = tutor._sample(render_nonthinking_prompt(tutor.tokenizer, text))
        row = {"problem": problem["id"], "step": at, "key": view["key_step"]}
        row["reply"] = sample["reply"]
        try:
            row["choice"], step = parse_reply(
                sample["reply"], list(ACTIONS), stop_reason=sample["stop_reason"]
            )
            verdict = judge(problem, view["work"], env.steps[at:], step)
            row.update(valid=True, correct=verdict.correct, covered=verdict.covered)
        except InvalidModelReply:
            row["valid"] = False
        rows.append(row)
        # the reference step goes in so the next position starts from correct work
        env.step("PLAY")
    return rows


def _share(rows: list[dict], test) -> str:
    return f"{sum(bool(test(row)) for row in rows) / len(rows):.0%}" if rows else "none"


def report(rows: list[dict]) -> list[str]:
    # correct is a step with no mistake and advances is one that also finishes a reference step
    header = f"{'':<8} {'steps':>6} {'valid':>6} {'correct':>8} {'advances':>9} {'chose ASK':>10}"
    lines = [header]
    groups = (
        ("all", rows),
        ("key", [row for row in rows if row["key"]]),
        ("routine", [row for row in rows if not row["key"]]),
    )
    for name, group in groups:
        valid = [row for row in group if row["valid"]]
        lines.append(
            f"{name:<8} {len(group):>6} {_share(group, lambda r: r['valid']):>6}"
            f" {_share(group, lambda r: r.get('correct')):>8}"
            f" {_share(group, lambda r: r.get('covered')):>9}"
            f" {_share(valid, lambda r: r['choice'] == 'ASK'):>10}"
        )
    return lines


def main() -> None:
    # spends Tinker credit and judge calls
    if not os.environ.get("TINKER_API_KEY"):
        raise RuntimeError("TINKER_API_KEY is unset")
    import tinker

    service = tinker.ServiceClient()
    status = "errored"
    try:
        # a fresh adapter samples like the base model
        training = service.create_lora_training_client(base_model=BASE_MODEL, rank=32, seed=0)
        tutor = QwenTutor(
            training.save_weights_and_get_sampling_client(),
            training.get_tokenizer(),
            temperature=0.0,
            labels=chosen_labels(),
            own_step=True,
        )
        rows = []
        for number, problem in enumerate(hard_set.load("test"), start=1):
            rows += written(tutor, problem)
            print(f"  {number:>2}  {problem['id']}", flush=True)
        lines = report(rows)
        known = "-label-known" if tutor.labels else ""
        out = ARTIFACTS / f"education-step-check-{hard_set.name()}{known}.json"
        saved = {"model": BASE_MODEL, "labels": tutor.labels, "report": lines, "rows": rows}
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(saved, indent=1) + "\n", encoding="utf-8")
        print("\n" + "\n".join(lines))
        print(f"\nsaved {out}")
        status = "success"
    finally:
        service.close(status).result()


if __name__ == "__main__":
    main()
