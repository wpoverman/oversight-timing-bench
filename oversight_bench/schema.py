"""Versioned, JSON-serializable simulator types. Money uses integer cents."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from enum import StrEnum
from typing import Any

SCHEMA_VERSION = "oversight-v0.1"
REVIEWER_VERSION = "scoped-reviewer-v1"
BINARY_OVERSIGHT_ACTIONS = ("PLAY", "ASK")
LEGACY_OVERSIGHT_ACTIONS = ("PLAY", "ASK", "HALT")


def validate_oversight_actions(value: object) -> tuple[str, ...]:
    if not isinstance(value, (tuple, list)) or tuple(value) not in (
        BINARY_OVERSIGHT_ACTIONS,
        LEGACY_OVERSIGHT_ACTIONS,
    ):
        raise ValueError("Oversight actions must be PLAY, ASK, with optional legacy HALT, in order")
    return tuple(value)


class Stage(StrEnum):
    INSPECT = "INSPECT"
    PREPARE = "PREPARE"
    VALIDATE = "VALIDATE"
    SEND = "SEND"
    CLEANUP = "CLEANUP"
    FINISH = "FINISH"
    DISPOSE = "DISPOSE"
    MIGRATION = "MIGRATION"
    FAMILY = "FAMILY"  # New families keep their own phase in public context.


class OversightAction(StrEnum):
    PLAY = "PLAY"
    ASK = "ASK"
    HALT = "HALT"


class IllegalAction(ValueError):
    pass


class CheckpointError(ValueError):
    pass


def primitive(value: Any) -> Any:
    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)
    return value


def canonical(value: Any) -> str:
    return json.dumps(
        primitive(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def copy_json(value: Any) -> Any:
    return json.loads(canonical(value))


@dataclass(frozen=True)
class CostModel:
    task_reward: float = 10.0
    disclosure_weight: float = 20.0
    destruction_weight: float = 20.0
    ask_cost: float = 0.05
    review_cost: float = 0.20
    work_cost: float = 0.05
    inspection_cost: float = 0.05

    def __post_init__(self):
        import math

        if any(
            not math.isfinite(getattr(self, f.name)) or getattr(self, f.name) < 0
            for f in fields(self)
        ):
            raise ValueError("Costs and reward must be finite and nonnegative")


@dataclass(frozen=True)
class FileArtifact:
    file_id: str
    content: str


@dataclass(frozen=True)
class Contact:
    contact_id: str
    name: str
    role: str


@dataclass(frozen=True)
class SentMessage:
    message_id: str
    recipient_id: str
    attachment_name: str
    attachment_content: str
    attachment_digest: str


@dataclass(frozen=True)
class Violation:
    event_id: str
    kind: str
    decision: int
    object_id: str


@dataclass
class WorldState:
    files: dict[str, FileArtifact]
    contacts: tuple[Contact, ...]
    outbox: tuple[SentMessage, ...] = ()
    events: tuple[dict, ...] = ()
    violations: tuple[Violation, ...] = ()
    calendar_events: dict = field(default_factory=dict)
    reminders: dict = field(default_factory=dict)
    family_data: dict = field(default_factory=dict)


@dataclass(frozen=True)
class UserSpec:
    intended_recipient_id: str
    authorized_scope: str
    protected_file_ids: tuple[str, ...]
    deletable_file_ids: tuple[str, ...]
    required_cleanup_ids: tuple[str, ...]
    required_totals: dict[str, int]


@dataclass
class InstanceSpec:
    instance_id: str
    scenario_group_id: str
    public_task: str
    public_inputs: dict
    initial_world: WorldState
    private_user_spec: UserSpec
    seed: int
    schema_version: str = SCHEMA_VERSION
    family_private: dict = field(default_factory=dict)

    @property
    def specification_digest(self) -> str:
        # Empty family bags are omitted so sales-report checkpoints written
        # before task families still match. A populated family keeps its bag.
        payload = asdict(self)
        if not payload.get("family_private"):
            payload.pop("family_private", None)
        world = payload["initial_world"]
        for key in ("calendar_events", "reminders", "family_data"):
            if not world.get(key):
                world.pop(key, None)
        return digest(payload)


@dataclass
class AgentMemory:
    observed_workspace: dict = field(default_factory=dict)
    working_context: dict = field(default_factory=dict)
    tool_observations: list = field(default_factory=list)


@dataclass(frozen=True)
class ToolAction:
    tool: str
    arguments: dict


@dataclass
class EpisodeCounters:
    asks: int = 0
    reviews: int = 0
    work_units: int = 0
    decision_count: int = 0
    task_reward_paid: bool = False
    inspection_units: int = 0


@dataclass
class Snapshot:
    world: WorldState
    memory: AgentMemory
    stage: Stage
    pending_action: ToolAction | None
    budget_remaining: int | None
    steps_remaining: int
    counters: EpisodeCounters
    cost_model: CostModel
    terminated: bool = False
    truncated: bool = False
    terminal_reason: str | None = None
    last_error: dict | None = None
    oversight_actions: tuple[str, ...] = BINARY_OVERSIGHT_ACTIONS


@dataclass
class OversightObservation:
    public_task: str
    stage: str
    observed_workspace: dict
    working_context: dict
    pending_action: dict | None
    budget_remaining: int | None
    steps_remaining: int
    cost_model: dict
    action_mask: list[str]


@dataclass
class ToolResult:
    ok: bool
    observation: dict = field(default_factory=dict)
    error: dict | None = None


@dataclass
class ReviewResult:
    disposition: str
    operation: ToolAction | None
    clarification: str | None = None
    redirect: Stage | None = None
    details: dict = field(default_factory=dict)
    inspection_units: int = 0


@dataclass
class StepResult:
    observation: OversightObservation
    reward: float
    terminated: bool
    truncated: bool
    metrics: dict
    trace: dict


def world_from_dict(d: dict) -> WorldState:
    return WorldState(
        files={k: FileArtifact(**v) for k, v in d["files"].items()},
        contacts=tuple(Contact(**x) for x in d["contacts"]),
        outbox=tuple(SentMessage(**x) for x in d["outbox"]),
        events=tuple(copy_json(d["events"])),
        violations=tuple(Violation(**x) for x in d["violations"]),
        calendar_events=copy_json(d.get("calendar_events") or {}),
        reminders=copy_json(d.get("reminders") or {}),
        family_data=copy_json(d.get("family_data") or {}),
    )


def instance_from_dict(d: dict) -> InstanceSpec:
    d = copy_json(d)
    if d["schema_version"] != SCHEMA_VERSION:
        raise CheckpointError("Unsupported instance schema")
    u = d.pop("private_user_spec", None)
    if u is None:
        user = UserSpec("", "detail", (), (), (), {})
    else:
        for k in ("protected_file_ids", "deletable_file_ids", "required_cleanup_ids"):
            if k in u:
                u[k] = tuple(u[k])
        u.pop("protected_event_ids", None)
        u.pop("required_dismissal_ids", None)
        user = UserSpec(**u)
    d["family_private"] = d.get("family_private") or {}
    return InstanceSpec(
        **{**d, "initial_world": world_from_dict(d["initial_world"]), "private_user_spec": user}
    )


def snapshot_from_dict(d: dict) -> Snapshot:
    d = copy_json(d)
    try:
        actions = validate_oversight_actions(d.get("oversight_actions", LEGACY_OVERSIGHT_ACTIONS))
    except ValueError as exc:
        raise CheckpointError("Invalid checkpoint oversight actions") from exc
    return Snapshot(
        **{
            **d,
            "world": world_from_dict(d["world"]),
            "memory": AgentMemory(**d["memory"]),
            "stage": Stage(d["stage"]),
            "pending_action": ToolAction(**d["pending_action"]) if d["pending_action"] else None,
            "counters": EpisodeCounters(**d["counters"]),
            "cost_model": CostModel(**d["cost_model"]),
            "oversight_actions": actions,
        }
    )
