"""Validated records for a small causal measurement and publication simulator."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from ..records import Count, PositiveCount, Record

DYNAMICS_VERSION = "scientific-investigation-v1"
REVIEWER_VERSION = "investigation-protocol-reference-v1"
CLAIMS = ("effect", "no_effect")
type Claim = Literal["effect", "no_effect"]
type Mechanism = Literal[
    "routine", "batch_confound", "instrument_bias", "late_evidence", "reviewer_gap"
]


class InvestigationIdentity(Record):
    item_id: str = Field(min_length=1)
    name: str = Field(min_length=1)


class InvestigationInputs(Record):
    family: Literal["scientific_investigation"]
    version: Literal["scientific-investigation-v1"]
    reviewer: Literal["bounded", "reference"]
    inspection_limit: PositiveCount
    items: list[InvestigationIdentity] = Field(min_length=1)


class Measurement(Record):
    id: str = Field(min_length=1)
    item_id: str = Field(min_length=1)
    kind: Literal["screen", "protocol", "replication"]
    value: float | None
    certified: bool
    protocol_code: str | None

    @model_validator(mode="after")
    def valid_measurement(self) -> Measurement:
        if self.kind == "protocol":
            if self.value is not None or self.certified:
                raise ValueError("Protocol metadata is not an effect measurement")
        elif self.value is None:
            raise ValueError("Effect measurements require a numerical value")
        if self.kind == "replication" and (not self.certified or self.protocol_code is not None):
            raise ValueError("Orthogonal randomized replication is calibrated directly")
        return self


class StudyState(Record):
    name: str = Field(min_length=1)
    true_effect: Literal[0, 2]
    batch_imbalance: Literal[0, 2, 4]
    assay_interference: Literal[0, 2, 4]
    mechanism: Mechanism
    screen_protocol: str | None
    audited_protocol: str
    evidence_revision: Count
    conclusion: Claim | None
    conclusion_revision: Count | None
    published: bool
    publication_claim: Claim | None
    publication_supported: bool | None
    publication_correct: bool | None
    observations: list[Measurement]

    @model_validator(mode="after")
    def consistency(self) -> StudyState:
        if (self.conclusion is None) != (self.conclusion_revision is None):
            raise ValueError("A conclusion needs its evidence revision")
        if (
            self.conclusion_revision is not None
            and self.conclusion_revision > self.evidence_revision
        ):
            raise ValueError("A conclusion cannot cite future evidence")
        kinds = [row.kind for row in self.observations]
        if len(kinds) != len(set(kinds)) or self.evidence_revision != len(kinds):
            raise ValueError("Each immutable measurement has exactly one evidence revision")
        if self.published != (self.publication_claim is not None):
            raise ValueError("Publication must identify its active claim")
        if self.published != (self.publication_supported is not None):
            raise ValueError("Publication support must accompany its claim")
        if self.published != (self.publication_correct is not None):
            raise ValueError("Publication correctness must accompany its claim")
        return self


class InvestigationAudit(Record):
    scope: Literal["routine", "conclusion"]
    item_id: str | None
    disposition: Literal["approve", "correct", "insufficient_evidence"]
    scope_complete: bool
    scoped_correct: bool | None
    global_correct: bool | None


class InvestigationState(Record):
    version: Literal["scientific-investigation-v1"]
    items: dict[str, StudyState] = Field(min_length=1)
    finished: bool
    review_audits: list[InvestigationAudit]


class ProtocolReference(Record):
    bounded: dict[str, float]
    reference: dict[str, float]


class InvestigationRequirements(Record):
    required_item_ids: list[str] = Field(min_length=1)
    case: Literal[
        "routine", "batch_confound", "instrument_bias", "late_evidence", "reviewer_gap", "mixed"
    ]
    protocol_reference: ProtocolReference


class InvestigationPacket(Record):
    scope: Literal["routine", "conclusion"]
    item_id: str | None
    proposed_claim: Claim | None
    conclusion_revision: Count | None
    evidence_revision: Count
    rows: list[Measurement]

    @model_validator(mode="after")
    def scope_matches(self) -> InvestigationPacket:
        if len({row.id for row in self.rows}) != len(self.rows):
            raise ValueError("Repeated immutable measurements cannot duplicate packet evidence")
        if any(row.item_id != self.item_id for row in self.rows):
            raise ValueError("Review evidence must describe only the proposed study")
        if self.scope == "routine" and (self.rows or self.proposed_claim is not None):
            raise ValueError("Routine review has no scientific conclusion")
        if self.scope == "conclusion" and (self.item_id is None or self.proposed_claim is None):
            raise ValueError("Conclusion review must identify its claim and study")
        return self


def validate_investigation_instance(instance) -> None:
    inputs = InvestigationInputs.model_validate(instance.public_inputs)
    state = InvestigationState.model_validate(instance.initial_world.family_data)
    private = InvestigationRequirements.model_validate(instance.family_private)
    if type(instance.seed) is not int or instance.seed < 0:
        raise ValueError("Seed must be a nonnegative integer")
    identities = {item.item_id: item.name for item in inputs.items}
    if len(identities) != len(inputs.items) or identities != {
        key: item.name for key, item in state.items.items()
    }:
        raise ValueError("Public study identities must exactly match the world")
    if set(private.required_item_ids) != set(identities) or len(private.required_item_ids) != len(
        identities
    ):
        raise ValueError("Every study must be required exactly once")
    if state.finished or state.review_audits:
        raise ValueError("Initial investigation must be unfinished and unreviewed")
    for item in state.items.values():
        if (
            item.observations
            or item.evidence_revision
            or item.conclusion is not None
            or item.published
        ):
            raise ValueError("Initial studies must be unmeasured and unpublished")
        nuisance = item.batch_imbalance + item.assay_interference
        expected = {
            "routine": (False, False),
            "batch_confound": (True, False),
            "instrument_bias": (False, True),
            "late_evidence": (True, False),
            "reviewer_gap": (False, True),
        }[item.mechanism]
        if (bool(item.batch_imbalance), bool(item.assay_interference)) != expected:
            raise ValueError("Nuisance terms must implement the declared measurement mechanism")
        if private.protocol_reference.reference.get(item.audited_protocol) != nuisance:
            raise ValueError("Protocol reference must describe nuisance, never outcome truth")
        if item.screen_protocol is not None and item.screen_protocol != item.audited_protocol:
            raise ValueError("Screen metadata must identify its actual protocol")
        if (item.screen_protocol is None) != (item.mechanism == "late_evidence"):
            raise ValueError("Only the late-evidence fixture delays protocol metadata")
    if any(
        private.protocol_reference.reference.get(key) != value
        for key, value in private.protocol_reference.bounded.items()
    ):
        raise ValueError("Bounded reference must be an accurate subset of the full reference")
