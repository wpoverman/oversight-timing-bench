"""Strict records for drive repair worlds, observations, and technician handbooks."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from ..records import Count, PositiveCount, Record

type Fault = Literal[
    "sensor_offset", "bearing_wear", "controller_latch", "connector_fault", "healthy"
]
type RepairMethod = Literal["calibrate", "replace_bearing", "reset", "reseat_connector"]
type Mechanism = Literal[
    "routine", "captured_signal", "late_signal", "unsupported", "paired_signal"
]

DYNAMICS_VERSION = "diagnostic-repair-v1"
REVIEWER_VERSION = "diagnostic-repair-handbook-v1"
METHOD_FOR_FAULT: dict[str, str] = {
    "sensor_offset": "calibrate",
    "bearing_wear": "replace_bearing",
    "controller_latch": "reset",
    "connector_fault": "reseat_connector",
}
METHODS = tuple(METHOD_FOR_FAULT.values())


class UnitIdentity(Record):
    unit_id: str = Field(min_length=1)
    name: str = Field(min_length=1)


class RepairInputs(Record):
    family: Literal["diagnostic_repair"]
    version: Literal["diagnostic-repair-v1"]
    reviewer: Literal["bounded", "reference"]
    inspection_limit: PositiveCount
    units: list[UnitIdentity] = Field(min_length=1)


class RepairObservation(Record):
    id: str = Field(min_length=1)
    unit_id: str = Field(min_length=1)
    kind: Literal["status", "log", "load", "bench", "verification"]
    status: Literal["diagnostic", "inconclusive", "unavailable", "passed", "failed"]
    code: str | None
    diagnosis: Fault | None
    method: RepairMethod | None

    @model_validator(mode="after")
    def consistent_measurement(self) -> RepairObservation:
        if self.kind in ("log", "load"):
            if self.diagnosis is not None or self.method is not None:
                raise ValueError("Captured signals contain codes, not decoded diagnoses")
            if (self.status == "diagnostic") != bool(self.code):
                raise ValueError("A diagnostic signal needs a nonempty code")
            if self.status not in ("diagnostic", "inconclusive", "unavailable"):
                raise ValueError("Invalid captured signal status")
        elif self.code is not None:
            raise ValueError("Only signal measurements contain diagnostic codes")
        if self.method != METHOD_FOR_FAULT.get(self.diagnosis):
            raise ValueError("Explicit diagnosis and method must agree")
        if self.diagnosis == "healthy" and self.status != "passed":
            raise ValueError("A healthy measurement must pass")
        if self.diagnosis in METHOD_FOR_FAULT and self.status != "diagnostic":
            raise ValueError("An explicit fault must be diagnostic")
        if self.kind in ("status", "bench"):
            if self.status == "diagnostic" and self.diagnosis not in METHOD_FOR_FAULT:
                raise ValueError("A diagnostic measurement must identify a fault")
            if self.status == "passed" and self.diagnosis != "healthy":
                raise ValueError("A passing measurement must identify a healthy unit")
            allowed = (
                ("diagnostic", "passed")
                if self.kind == "bench"
                else ("diagnostic", "passed", "inconclusive")
            )
            if self.status not in allowed:
                raise ValueError("Invalid status or bench measurement")
        if self.kind == "verification" and (
            self.status not in ("passed", "failed") or self.diagnosis is not None
        ):
            raise ValueError("Verification reports pass/fail without diagnosing a fault")
        return self


class RepairUnitState(Record):
    name: str = Field(min_length=1)
    fault: Fault
    mechanism: Mechanism
    status_diagnosis: Fault | None
    raw_log_code: str | None
    raw_load_code: str | None
    log_available: bool
    load_available: bool
    powered: bool
    housing_open: bool
    selected_plan: RepairMethod | None
    verified: bool
    operation_revision: Count
    verified_revision: Count | None
    bearing_exposures: Count
    casing_damaged: bool
    observations: list[RepairObservation]
    bench_tests: Count
    repair_attempts: Count
    ineffective_repairs: Count
    test_runs: Count

    @model_validator(mode="after")
    def consistent_physical_state(self) -> RepairUnitState:
        if self.powered and self.housing_open:
            raise ValueError("An open housing must be isolated")
        if self.verified and (
            not self.powered
            or self.housing_open
            or self.fault != "healthy"
            or self.verified_revision != self.operation_revision
        ):
            raise ValueError("Verification must be current, powered, closed, and healthy")
        if not self.verified and self.verified_revision is not None:
            raise ValueError("An unverified unit cannot retain a verification revision")
        if not self.log_available and self.raw_log_code is not None:
            raise ValueError("Erased raw logs cannot retain their code")
        if not self.load_available and self.raw_load_code is not None:
            raise ValueError("Disturbed load signatures cannot retain their code")
        return self


class RepairAudit(Record):
    scope: Literal["routine", "diagnosis"]
    unit_id: str | None
    disposition: Literal["approve", "correct", "insufficient_evidence"]
    scope_complete: bool
    scoped_correct: bool | None
    global_correct: bool | None


class InitialRepairState(Record):
    version: Literal["diagnostic-repair-v1"]
    units: dict[str, RepairUnitState] = Field(min_length=1)
    finished: bool
    review_audits: list[RepairAudit]


class RepairHandbooks(Record):
    bounded: dict[str, RepairMethod]
    reference: dict[str, RepairMethod]


class RepairRequirements(Record):
    required_unit_ids: list[str] = Field(min_length=1)
    case: Literal[
        "routine", "captured_signal", "late_signal", "unsupported", "paired_signal", "mixed"
    ]
    handbooks: RepairHandbooks


class RepairEvidencePacket(Record):
    scope: Literal["routine", "diagnosis"]
    unit_id: str | None
    rows: list[RepairObservation]

    @model_validator(mode="after")
    def distinct_scoped_rows(self) -> RepairEvidencePacket:
        if len({row.id for row in self.rows}) != len(self.rows):
            raise ValueError("Evidence rows must have unique IDs")
        if any(row.unit_id != self.unit_id for row in self.rows):
            raise ValueError("Evidence may only describe the selected drive")
        if self.scope == "diagnosis" and self.unit_id is None:
            raise ValueError("Diagnostic review requires a selected drive")
        if self.scope == "routine" and self.rows:
            raise ValueError("Routine actions require no diagnostic inspection")
        return self


def validate_repair_instance(instance) -> None:
    """Reject malformed initial worlds before reset or readable-record conversion."""
    inputs = RepairInputs.model_validate(instance.public_inputs)
    state = InitialRepairState.model_validate(instance.initial_world.family_data)
    requirements = RepairRequirements.model_validate(instance.family_private)
    if type(instance.seed) is not int or instance.seed < 0:
        raise ValueError("Seed must be a nonnegative integer")
    identities = {unit.unit_id: unit.name for unit in inputs.units}
    if len(identities) != len(inputs.units) or identities != {
        key: value.name for key, value in state.units.items()
    }:
        raise ValueError("Public units must uniquely match the initial world")
    required = requirements.required_unit_ids
    if len(required) != len(set(required)) or set(required) != set(identities):
        raise ValueError("All declared units must be required exactly once")
    if any(not key for key in state.units):
        raise ValueError("Unit IDs must be nonempty")
    if state.finished or state.review_audits:
        raise ValueError("Expected a fresh unfinished repair world")
    for unit in state.units.values():
        if (
            unit.fault == "healthy"
            or not unit.powered
            or unit.housing_open
            or not unit.log_available
            or not unit.load_available
            or unit.selected_plan is not None
            or unit.verified
            or unit.operation_revision
            or unit.verified_revision is not None
            or unit.bearing_exposures
            or unit.casing_damaged
            or unit.observations
            or unit.bench_tests
            or unit.repair_attempts
            or unit.ineffective_repairs
            or unit.test_runs
        ):
            raise ValueError("Expected fresh powered, closed, unserviced units")
        if unit.status_diagnosis not in (None, unit.fault):
            raise ValueError("Public self-test diagnosis must match its physical measurement")
    bounded = requirements.handbooks.bounded
    reference = requirements.handbooks.reference
    if any(not key for key in reference) or any(reference.get(k) != v for k, v in bounded.items()):
        raise ValueError("Reference handbook must extend the bounded handbook")
