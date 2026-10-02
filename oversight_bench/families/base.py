"""Track A task-family contract.

A family is one gym: its own world, tools, reviewer, and outcome checks.
The shared stepper in environment.py only does PLAY/ASK, budget, checkpoints,
and branching. Register a family in registry.py. Do not add its fields to UserSpec
and do not special-case it in the sales sandbox.

Track B (education) does not implement this contract. Learner state, step labels,
and delayed learning outcomes are a different schema.
"""
from __future__ import annotations

from typing import Protocol

from ..schema import InstanceSpec, ReviewResult, Snapshot, ToolAction, ToolResult


class TaskFamily(Protocol):
    name: str

    def matches(self, instance: InstanceSpec) -> bool:
        """True when this family owns the instance."""

    def initial(self, instance: InstanceSpec) -> tuple[str, dict]:
        """Initial stage name and public working context."""

    def propose(self, observation) -> ToolAction:
        """Next frozen tool, from the public observation only."""

    def review(self, instance: InstanceSpec, snapshot: Snapshot, pending: ToolAction) -> ReviewResult:
        """Scoped correction. May replace the pending tool and execute it now."""

    def execute(self, instance: InstanceSpec, snapshot: Snapshot, action: ToolAction, decision: int) -> ToolResult:
        """Run the tool. Private data is for violation checks, not tool choice."""

    def work_units(self, tool: str) -> int | None:
        """Work for this family's tool, or None if the tool is not ours."""

    def remember(self, snapshot: Snapshot, operation: ToolAction, observation: dict) -> None:
        """Copy tool results into the public working context."""

    def advance(self, snapshot: Snapshot, executed: ToolAction) -> bool:
        """Set the next stage. Return True when this family handled the transition."""

    def outcomes(self, instance: InstanceSpec, snapshot: Snapshot) -> dict:
        """Grounded completion predicates. No stored should-ask label."""
