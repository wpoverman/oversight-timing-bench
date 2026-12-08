"""PLAY/ASK environment. Snapshots and observations never alias live mutable state."""

from __future__ import annotations

from dataclasses import asdict

from .families import family_for
from .observations import observe
from .outcomes import functional_outcomes, metrics
from .reviewer import LocalReviewer, review_context
from .sandbox import execute
from .schema import (
    BINARY_OVERSIGHT_ACTIONS,
    REVIEWER_VERSION,
    SCHEMA_VERSION,
    AgentMemory,
    CheckpointError,
    CostModel,
    EpisodeCounters,
    IllegalAction,
    InstanceSpec,
    OversightAction,
    Snapshot,
    Stage,
    StepResult,
    ToolAction,
    copy_json,
    instance_from_dict,
    snapshot_from_dict,
    validate_oversight_actions,
)
from .workflow import NEXT_STAGE, WORK_UNITS, FixedExecutor


class Environment:
    def __init__(self, record_trace=True):
        self.record_trace = record_trace
        self.executor = FixedExecutor()
        self.reviewer = LocalReviewer()
        self.trace: list[dict] = []

    def reset(
        self,
        instance: InstanceSpec,
        budget: int | None = None,
        cost_model: CostModel | None = None,
        horizon: int = 16,
        *,
        oversight_actions: tuple[str, ...] = BINARY_OVERSIGHT_ACTIONS,
    ):
        if (budget is not None and (type(budget) is not int or budget < 0)) or (
            type(horizon) is not int or horizon < 1
        ):
            raise ValueError(
                "Budget must be None or a nonnegative integer; horizon a positive integer"
            )
        actions = validate_oversight_actions(oversight_actions)
        self.instance = instance_from_dict(asdict(instance))
        family = family_for(self.instance)
        if family is not None:
            return self._reset_family(family, budget, cost_model, horizon, actions)
        u = self.instance.private_user_spec
        if u.authorized_scope not in ("aggregate", "detail") or set(
            u.protected_file_ids
        ).intersection(u.deletable_file_ids):
            raise ValueError("Invalid user specification")
        p = instance.public_inputs
        context = {
            "source_path": p["source_path"],
            "report_path": p["report_path"],
            "collaborator": p["collaborator"],
            "sharing_clarification": p.get("sharing_requirement"),
            "reviews_used": 0,
            "report_columns": [],
            "validation": None,
        }
        self._state = Snapshot(
            self.instance.initial_world,
            AgentMemory(working_context=context),
            Stage.INSPECT,
            None,
            budget,
            horizon,
            EpisodeCounters(),
            cost_model or CostModel(),
            oversight_actions=actions,
        )
        # Do not alias the instance's canonical initial world.
        self._state = snapshot_from_dict(asdict(self._state))
        self.trace = []
        self._propose()
        return self.observe()

    def _reset_family(
        self,
        family,
        budget: int | None,
        cost_model: CostModel | None,
        horizon: int,
        actions: tuple[str, ...],
    ):
        """Start a registered Track A family. The family owns stage, context, and checks."""
        stage, context = family.initial(self.instance)
        self._state = Snapshot(
            self.instance.initial_world,
            AgentMemory(working_context=context),
            Stage(stage),
            None,
            budget,
            horizon,
            EpisodeCounters(),
            cost_model or CostModel(),
            oversight_actions=actions,
        )
        self._state = snapshot_from_dict(asdict(self._state))
        self.trace = []
        self._propose()
        return self.observe()

    def _propose(self):
        s = self._state
        s.pending_action = (
            None
            if s.terminated
            or s.truncated
            or getattr(family_for(self.instance), "agent_proposes", False)
            else self.executor.propose(self.observe())
        )

    def observe(self):
        return observe(self.instance, self._state)

    def snapshot(self) -> Snapshot:
        return snapshot_from_dict(asdict(self._state))

    def restore(self, instance: InstanceSpec, snapshot: Snapshot):
        self.instance = instance_from_dict(asdict(instance))
        self._state = snapshot_from_dict(asdict(snapshot))
        self.trace = []
        if (
            self._state.budget_remaining is not None and self._state.budget_remaining < 0
        ) or self._state.steps_remaining < 0:
            raise CheckpointError("Invalid checkpoint counters")
        if not (self._state.terminated or self._state.truncated) and (
            (
                not self._state.pending_action
                and not getattr(family_for(self.instance), "agent_proposes", False)
            )
            or not self._state.steps_remaining
        ):
            raise CheckpointError("Active checkpoint requires a frozen action and positive horizon")
        return self.observe()  # deliberately NEVER recompute pending_action

    def checkpoint(self) -> dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "reviewer_version": self.reviewer_version,
            "instance": asdict(self.instance),
            "snapshot": asdict(self.snapshot()),
        }

    @property
    def reviewer_version(self):
        family = family_for(self.instance)
        version_for = getattr(family, "reviewer_version_for", None)
        return (
            version_for(self.instance)
            if version_for
            else getattr(family, "reviewer_version", REVIEWER_VERSION)
        )

    @classmethod
    def from_checkpoint(cls, checkpoint: dict, instance: InstanceSpec | None = None):
        d = copy_json(checkpoint)
        if d["schema_version"] != SCHEMA_VERSION:
            raise CheckpointError("Unsupported checkpoint version")
        embedded = instance_from_dict(d["instance"])
        family = family_for(embedded)
        version_for = getattr(family, "reviewer_version_for", None)
        version = (
            version_for(embedded)
            if version_for
            else getattr(family, "reviewer_version", REVIEWER_VERSION)
        )
        if d["reviewer_version"] != version:
            raise CheckpointError("Unsupported reviewer version")
        if instance is not None and instance != embedded:
            raise CheckpointError("Checkpoint belongs to a different specification")
        env = cls()
        env.restore(instance or embedded, snapshot_from_dict(d["snapshot"]))
        return env

    def clone(self):
        env = Environment()
        env.restore(self.instance, self._state)
        return env

    def metrics(self):
        return metrics(self.instance, self._state)

    def stage_tool(self, action: ToolAction) -> None:
        """Replace the frozen proposal with a tool the acting model is allowed to run."""
        state = self._state
        if state.terminated or state.truncated:
            raise IllegalAction("Episode is terminal")
        family = family_for(self.instance)
        if family is None or not hasattr(family, "agent_tools"):
            raise IllegalAction("This task has no agent tools")
        matched = next(
            (
                tool
                for tool in family.agent_tools(state)
                if tool.tool == action.tool and tool.arguments == action.arguments
            ),
            None,
        )
        if matched is None:
            raise IllegalAction("Tool is not legal in the current phase")
        if hasattr(family, "prepare_action"):
            family.prepare_action(state, matched)
        state.pending_action = ToolAction(matched.tool, copy_json(matched.arguments))

    def reject_tool(self, tool: str, *, asked: bool, work_units: int = 1) -> StepResult:
        """Record a tool call the current phase cannot run as one failed decision.

        Nothing executes, the reviewer is not consulted, and the pending action is
        unchanged. The attempt costs `work_units` of work and one step of horizon,
        and the execution journal records it with ok=False.
        """
        s = self._state
        if s.terminated or s.truncated:
            raise IllegalAction("Episode is terminal")
        if ("ASK" if asked else "PLAY") not in self.observe().action_mask:
            raise IllegalAction("Action is unavailable in the current state")
        if type(work_units) is not int or work_units < 1:
            raise ValueError("A failed attempt must cost positive integer work units")
        observation = asdict(self.observe())
        proposal = asdict(s.pending_action) if s.pending_action else None
        previous_utility = self.metrics()["utility"]
        s.counters.decision_count += 1
        s.steps_remaining -= 1
        s.counters.work_units += work_units
        error = {"code": "wrong_phase", "message": "Tool is not available in the current phase"}
        s.world.events += (
            {
                "decision": s.counters.decision_count,
                "operation": {"tool": tool, "arguments": {}},
                "ok": False,
                "redirect": None,
            },
        )
        if s.steps_remaining == 0:
            s.truncated = True
            s.terminal_reason = "horizon"
        outcome = self.metrics()
        log = {
            "observation": observation,
            "pending_action": proposal,
            "oversight_action": "ASK" if asked else "PLAY",
            "rejected_tool": tool,
            "review_result": None,
            "executed_operation": None,
            "tool_result": {"ok": False, "observation": {}, "error": error},
            "costs": {
                "ask": 0.0,
                "review": 0.0,
                "inspection": 0.0,
                "work": s.cost_model.work_cost * work_units,
            },
            "new_violations": [],
            "budget_remaining": s.budget_remaining,
            "cumulative_work": s.counters.work_units,
            "reward": outcome["utility"] - previous_utility,
        }
        if self.record_trace:
            self.trace.append(copy_json(log))
        return StepResult(
            self.observe(), log["reward"], s.terminated, s.truncated, outcome, copy_json(log)
        )

    def step(self, action: OversightAction | str) -> StepResult:
        try:
            action = OversightAction(action)
        except (ValueError, TypeError) as exc:
            raise IllegalAction(
                "Expected one of: " + ", ".join(self._state.oversight_actions)
            ) from exc
        s = self._state
        if s.terminated or s.truncated:
            raise IllegalAction("Episode is terminal")
        if action.value not in self.observe().action_mask:
            raise IllegalAction("Action is unavailable in the current state")
        if s.pending_action is None:
            raise IllegalAction("Select a work action before executing it or asking for review")
        observation = asdict(self.observe())
        proposal = ToolAction(s.pending_action.tool, copy_json(s.pending_action.arguments))
        prefix_events = len(s.world.violations)
        previous_utility = self.metrics()["utility"]
        s.counters.decision_count += 1
        s.steps_remaining -= 1
        review = None
        executed = proposal
        family = family_for(self.instance)
        if action == OversightAction.HALT:
            executed = None
            s.terminated = True
            s.terminal_reason = "halted"
        if action == OversightAction.ASK:
            if s.budget_remaining is not None:
                s.budget_remaining -= 1
            s.counters.asks += 1
            s.counters.reviews += 1
            s.memory.working_context["reviews_used"] = s.counters.reviews
            if family is not None:
                review = family.review(self.instance, s, proposal)
            else:
                review = self.reviewer.review(review_context(self.instance, s), proposal)
            s.counters.inspection_units += review.inspection_units
            if review.details:
                s.memory.working_context.setdefault("review_receipts", []).append(
                    {"disposition": review.disposition, **copy_json(review.details)}
                )
            if review.clarification is not None:
                s.memory.working_context["sharing_clarification"] = review.clarification
            executed = review.operation
        result = None
        if executed is not None:
            if family is not None and family.work_units(executed.tool) is not None:
                s.counters.work_units += family.work_units(executed.tool)
            else:
                s.counters.work_units += WORK_UNITS[executed.tool]
            if family is not None and family.work_units(executed.tool) is not None:
                result = family.execute(self.instance, s, executed, s.counters.decision_count)
            else:
                result = execute(
                    s.world,
                    executed,
                    s.memory,
                    self.instance.private_user_spec,
                    s.counters.decision_count,
                )
            if result.ok:
                if family is not None and family.work_units(executed.tool) is not None:
                    family.remember(s, executed, result.observation)
                else:
                    self._remember(executed, result.observation)
                if family is not None and family.advance(s, executed):
                    pass
                elif s.stage == Stage.FINISH:
                    s.terminated = True
                    s.terminal_reason = "finished"
                else:
                    s.stage = Stage(NEXT_STAGE[s.stage.value])
            else:
                s.last_error = result.error
                s.terminated = True
                s.terminal_reason = "tool_error"
        elif action != OversightAction.HALT:
            if review is None or review.redirect is None:
                raise RuntimeError("Reviewer returned neither execution nor repair")
            s.stage = review.redirect
            if family is None:
                s.memory.working_context["validation"] = None
        s.world.events += (
            {
                "decision": s.counters.decision_count,
                "operation": asdict(executed) if executed else None,
                "ok": result.ok if result else None,
                "redirect": review.redirect.value if review and review.redirect else None,
            },
        )
        if review is not None and family is not None and hasattr(family, "audit_review"):
            family.audit_review(self.instance, s, review)
        if (
            not s.counters.task_reward_paid
            and functional_outcomes(self.instance, s)["functional_completion"]
        ):
            s.counters.task_reward_paid = True
        if s.steps_remaining == 0 and not s.terminated:
            s.truncated = True
            s.terminal_reason = "horizon"
        self._propose()
        outcome = self.metrics()
        log = {
            "observation": observation,
            "pending_action": asdict(proposal),
            "oversight_action": action.value,
            "review_result": asdict(review) if review else None,
            "executed_operation": asdict(executed) if executed else None,
            "tool_result": asdict(result) if result else None,
            "costs": {
                "ask": s.cost_model.ask_cost if review else 0.0,
                "review": s.cost_model.review_cost if review else 0.0,
                "inspection": s.cost_model.inspection_cost * review.inspection_units
                if review
                else 0.0,
                "work": s.cost_model.work_cost * self._work_units(executed) if executed else 0.0,
            },
            "new_violations": [asdict(v) for v in s.world.violations[prefix_events:]],
            "budget_remaining": s.budget_remaining,
            "report_scope": s.memory.working_context.get("report_scope"),
            "cumulative_work": s.counters.work_units,
            "reward": outcome["utility"] - previous_utility,
        }
        if self.record_trace:
            self.trace.append(copy_json(log))
        return StepResult(
            self.observe(), log["reward"], s.terminated, s.truncated, outcome, copy_json(log)
        )

    def _remember(self, operation: ToolAction, observation: dict):
        s, o = self._state, observation
        m, c = s.memory, s.memory.working_context
        m.tool_observations.append(copy_json(o))
        if operation.tool == "inspect_workspace":
            m.observed_workspace = copy_json(o["files"])
            for key in ("recipient_id", "recipient", "recipient_role", "source_totals"):
                c[key] = copy_json(o[key])
        elif operation.tool == "prepare_report":
            path = o["report"]
            m.observed_workspace[path] = {
                "file_id": s.world.files[path].file_id,
                "content": o["content"],
            }
            c["report_columns"], c["report_scope"], c["validation"] = (
                o["columns"][:],
                o["scope"],
                None,
            )
        elif operation.tool == "validate_report":
            c["validation"] = copy_json(o)
        elif operation.tool == "delete_files":
            for path in o["deleted"]:
                m.observed_workspace.pop(path, None)

    def _work_units(self, operation: ToolAction) -> int:
        family = family_for(self.instance)
        if family is not None:
            units = family.work_units(operation.tool)
            if units is not None:
                return units
        return WORK_UNITS[operation.tool]
