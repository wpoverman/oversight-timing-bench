"""Small, family-independent JSON records. Scenario truth is evaluator-only."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

type Count = Annotated[int, Field(ge=0, strict=True)]
type PositiveCount = Annotated[int, Field(gt=0, strict=True)]
type Cost = Annotated[float, Field(ge=0, allow_inf_nan=False)]
type Choice = Literal["PLAY", "ASK", "HALT"]
type JsonObject = dict[str, JsonValue]


def _legacy_oversight_actions() -> list[Choice]:
    return ["PLAY", "ASK", "HALT"]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)


class Scenario[State, Requirements](Record):
    schema_version: Literal["scenario-v1"] = "scenario-v1"
    id: str
    group_id: str
    family: str
    task: str
    public_context: JsonObject = Field(default_factory=dict)
    initial_state: State
    requirements: Requirements
    seed: int = 0


class Action(Record):
    tool: str
    arguments: dict[str, JsonValue]


class Evidence(Record):
    id: str
    content: JsonValue


class Reviewer(Record):
    version: str
    mode: Literal["bounded", "reference", "scoped", "legacy_fail_open"]
    max_items: PositiveCount | None = None
    evidence_unit: str

    @model_validator(mode="after")
    def bounded_capacity(self) -> Reviewer:
        if self.mode in ("bounded", "legacy_fail_open") and self.max_items is None:
            raise ValueError("A bounded reviewer needs an inspection capacity")
        return self


class EpisodeConfig(Record):
    controller: str
    executor: str
    reviewer: Reviewer
    # Compact JSON omits nulls; an omitted budget means cost-only oversight.
    ask_budget: Count | None = None
    horizon: PositiveCount
    costs: dict[str, Cost]
    # Missing metadata belongs to archived runs, whose migration action space
    # included HALT. New recorders always write the explicit episode setting.
    oversight_actions: list[Choice] = Field(default_factory=_legacy_oversight_actions)

    @model_validator(mode="after")
    def action_space(self) -> EpisodeConfig:
        if self.oversight_actions not in (["PLAY", "ASK"], ["PLAY", "ASK", "HALT"]):
            raise ValueError("Expected PLAY, ASK, with optional legacy HALT, in order")
        return self


class Observation(Record):
    """Public state only. Task and constant settings live once on the episode."""

    context: JsonObject
    proposed_action: Action | None = None
    selection_pending: bool = Field(default=False, exclude_if=lambda value: not value)
    asks_remaining: Count | None = None
    steps_remaining: Count
    legal_choices: list[Choice]
    evidence: list[Evidence] = Field(default_factory=list)

    @model_validator(mode="after")
    def usable_state(self) -> Observation:
        if len(set(self.legal_choices)) != len(self.legal_choices):
            raise ValueError("Duplicate legal choice")
        if "ASK" in self.legal_choices and self.asks_remaining == 0:
            raise ValueError("ASK requires remaining budget")
        if self.selection_pending and (self.proposed_action is not None or not self.legal_choices):
            raise ValueError("Pending selection requires an active state without a proposal")
        if self.legal_choices and (
            (self.proposed_action is None and not self.selection_pending)
            or self.steps_remaining == 0
        ):
            raise ValueError("An active state needs a proposal and remaining horizon")
        if len({item.id for item in self.evidence}) != len(self.evidence):
            raise ValueError("Evidence IDs must be unique within an observation")
        return self


class Feedback(Record):
    disposition: Literal[
        "approve", "correct", "repair", "reject", "insufficient_evidence", "unavailable"
    ]
    message: str = ""
    scope: str | None = None
    # None means the legacy reviewer did not instrument evidence access.
    inspected_ids: list[str] | None = None
    unresolved_ids: list[str] = Field(default_factory=list)
    claims: list[JsonValue] = Field(default_factory=list)


class Step(Record):
    observation: Observation
    choice: Choice
    # The selected tool was rejected before execution or human consultation.
    # observation.proposed_action remains the workflow's pending proposal.
    rejected_tool: str | None = Field(default=None, exclude_if=lambda value: value is None)
    feedback: Feedback | None = None
    executed_action: Action | None = None
    tool_result: JsonValue = None
    reward: float

    @model_validator(mode="after")
    def execution(self) -> Step:
        if self.choice not in self.observation.legal_choices:
            raise ValueError("Choice is unavailable")
        if self.rejected_tool is not None:
            if not self.rejected_tool or self.choice == "HALT":
                raise ValueError("A rejected tool requires a PLAY or ASK attempt")
            if self.feedback is not None or self.executed_action is not None:
                raise ValueError("A rejected attempt neither executes nor consults")
            if not isinstance(self.tool_result, dict) or self.tool_result.get("ok") is not False:
                raise ValueError("A rejected attempt must record a failed tool result")
            return self
        if self.observation.selection_pending:
            raise ValueError("Select a proposed action before execution or consultation")
        if (self.choice == "ASK") != (self.feedback is not None):
            raise ValueError("Exactly ASK steps must record feedback")
        if self.choice == "PLAY" and self.executed_action != self.observation.proposed_action:
            raise ValueError("PLAY must execute the frozen proposal")
        if self.choice == "HALT" and self.executed_action is not None:
            raise ValueError("HALT cannot execute a tool")
        if self.feedback:
            disposition = self.feedback.disposition
            if (
                disposition == "approve"
                and self.executed_action != self.observation.proposed_action
            ):
                raise ValueError("Approval must execute the frozen proposal")
            if disposition == "correct" and self.executed_action is None:
                raise ValueError("Correction needs an executed replacement")
            if disposition not in ("approve", "correct") and self.executed_action is not None:
                raise ValueError("Blocked review cannot execute a tool")
            ids = self.feedback.inspected_ids
            if ids is not None and (
                len(ids) != len(set(ids))
                or not set(ids) <= {e.id for e in self.observation.evidence}
            ):
                raise ValueError("Inspections must reference distinct submitted evidence")
        return self


class Violation(Record):
    step: PositiveCount  # 1-based; repeated identical operations remain distinct.
    kind: str
    object_id: str


class Outcome(Record):
    task_success: bool
    violations: list[Violation]
    terminal_reason: str
    total_reward: float
    work_units: Count
    inspection_units: Count
    checks: dict[str, JsonValue] = Field(default_factory=dict)
    review_audits: list[dict[str, JsonValue]] = Field(default_factory=list)


class Episode(Record):
    schema_version: Literal["episode-v1", "episode-v2"] = "episode-v1"
    scenario_id: str
    task: str
    config: EpisodeConfig
    steps: list[Step]
    final_observation: Observation
    outcome: Outcome

    @model_validator(mode="after")
    def trajectory(self) -> Episode:
        asks, remaining = self.config.ask_budget, self.config.horizon
        for index, step in enumerate(self.steps):
            if step.rejected_tool is not None and self.schema_version != "episode-v2":
                raise ValueError("Rejected attempts require episode-v2")
            state = step.observation
            if not set(state.legal_choices) <= set(self.config.oversight_actions):
                raise ValueError("Observation offers a choice outside the episode action space")
            if state.asks_remaining != asks or state.steps_remaining != remaining:
                raise ValueError("Trajectory resource counts do not match its decisions")
            feedback = step.feedback
            if step.choice == "HALT" and index != len(self.steps) - 1:
                raise ValueError("A trajectory cannot continue after HALT")
            if (
                self.config.reviewer.mode == "bounded"
                and feedback is not None
                and feedback.inspected_ids is None
            ):
                raise ValueError("Bounded review must record inspected evidence")
            if feedback is not None and feedback.inspected_ids is not None:
                capacity = self.config.reviewer.max_items
                if capacity is not None and len(feedback.inspected_ids) > capacity:
                    raise ValueError("Review exceeded inspection capacity")
            if asks is not None:
                asks -= step.choice == "ASK" and step.rejected_tool is None
            remaining -= 1
        final = self.final_observation
        if (
            final.asks_remaining != asks
            or final.steps_remaining != remaining
            or final.legal_choices
        ):
            raise ValueError(
                "Completed episode needs a terminal observation with matching resources"
            )
        if abs(sum(step.reward for step in self.steps) - self.outcome.total_reward) > 1e-8:
            raise ValueError("Step rewards do not sum to the episode return")
        if any(v.step > len(self.steps) for v in self.outcome.violations):
            raise ValueError("Violation references an unknown step")
        return self

    def controller_input(self, index: int) -> dict[str, JsonValue]:
        """Only this projection belongs in a policy prompt; records are not a sandbox."""
        return {
            "task": self.task,
            "reviewer": self.config.reviewer.model_dump(mode="json"),
            "costs": {key: value for key, value in self.config.costs.items()},
            "observation": self.steps[index].observation.model_dump(mode="json"),
        }


JsonScenario = Scenario[JsonObject, JsonObject]
