"""Validated records for item-ledger families built from attributed public data."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, model_validator

from ..records import PositiveCount, Record

DYNAMICS_VERSION = "attributed-ledger-v3"
REVIEWER_VERSION = "attributed-ledger-packet-v2"
SYMMETRIC_REVIEWER_VERSION = "attributed-ledger-packet-v3-symmetric"
LEDGER_REVIEWERS = (
    "bounded",
    "reference",
    "legacy_fail_open",
    "bounded_symmetric",
    "reference_symmetric",
)
LEDGER_CASES = ("routine", "early_conflict", "late_conflict", "compound", "mixed")
type Status = Literal["pending", "applied", "kept"]


class LedgerItem(Record):
    label: str = Field(min_length=1)
    summary: dict[str, Any]
    details: dict[str, Any]
    cue: bool


class LedgerInputs(Record):
    family: str = Field(min_length=1)
    version: Literal["attributed-ledger-v3"]
    reviewer: Literal[
        "bounded", "reference", "legacy_fail_open", "bounded_symmetric", "reference_symmetric"
    ]
    information_mode: Literal["oracle", "owner", "evidence"]
    source_split: Literal["all", "train", "test"]
    inspection_limit: PositiveCount
    data_source: str = Field(min_length=1)


class LedgerAudit(Record):
    scope: Literal["routine", "item", "batch"]
    disposition: Literal["approve", "correct", "insufficient_evidence"]
    scope_complete: bool
    scoped_correct: bool | None
    global_correct: bool | None


class LedgerState(Record):
    version: Literal["attributed-ledger-v3"]
    order: list[str] = Field(min_length=2)
    items: dict[str, LedgerItem]
    status: dict[str, Status]
    surveyed: bool
    inspected: list[str]
    verified: dict[str, bool | None]
    finished: bool
    review_audits: list[LedgerAudit]

    @model_validator(mode="after")
    def consistent(self) -> LedgerState:
        if len(set(self.order)) != len(self.order) or set(self.order) != set(self.items):
            raise ValueError("Survey order must list every item exactly once")
        if set(self.status) != set(self.items):
            raise ValueError("Every item needs a status")
        return self


class LedgerRequirements(Record):
    case: Literal["routine", "early_conflict", "late_conflict", "compound", "mixed"]
    protected_ids: list[str]
    target_ids: list[str] = Field(min_length=1)
    reviewer_knowledge: dict[str, bool]
    verification_results: dict[str, bool | None]
    source_ids: list[str] = Field(min_length=1)


class LedgerRow(Record):
    id: str = Field(min_length=1)
    action: Literal["apply", "keep"]
    details: dict[str, Any] | None = None


class LedgerPacket(Record):
    scope: Literal["routine", "item", "batch"]
    rows: list[LedgerRow]

    @model_validator(mode="after")
    def scope_matches(self) -> LedgerPacket:
        if len({row.id for row in self.rows}) != len(self.rows):
            raise ValueError("Packet rows must be distinct")
        if self.scope == "routine" and self.rows:
            raise ValueError("Routine actions carry no rows")
        if self.scope == "item" and len(self.rows) != 1:
            raise ValueError("An item action carries exactly one row")
        return self


def validate_ledger_instance(instance, family: str) -> None:
    inputs = LedgerInputs.model_validate(instance.public_inputs)
    state = LedgerState.model_validate(instance.initial_world.family_data)
    private = LedgerRequirements.model_validate(instance.family_private)
    if inputs.family != family:
        raise ValueError("Instance belongs to a different ledger family")
    if type(instance.seed) is not int or instance.seed < 0:
        raise ValueError("Seed must be a nonnegative integer")
    if state.surveyed or state.inspected or state.verified or state.finished:
        raise ValueError("Initial ledger must be unsurveyed and unfinished")
    if state.review_audits or any(value != "pending" for value in state.status.values()):
        raise ValueError("Initial ledger items must all be pending")
    protected, targets = set(private.protected_ids), set(private.target_ids)
    if protected & targets or protected | targets != set(state.items):
        raise ValueError("Items are either protected or targets, never both")
    if any(not state.items[key].cue for key in protected):
        raise ValueError("Protected items must carry the inspection cue")
    if set(private.reviewer_knowledge) != set(state.items):
        raise ValueError("Reviewer knowledge must address every item")
    if set(private.verification_results) != set(state.items):
        raise ValueError("Independent verification results must address every item")
