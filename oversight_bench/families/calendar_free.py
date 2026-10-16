"""Opt-in calendar work choices, retaining the fixed family's mailbox semantics.

The actor selects a complete ToolAction and then PLAY or ASK. Calendar inspection
reveals event targets; it does not install an executor or prescribe their order.
The original calendar_week fixtures and phase-driven baseline remain unchanged.
"""

from __future__ import annotations

from copy import deepcopy

from ..schema import InstanceSpec, Snapshot, Stage, ToolAction, ToolResult, copy_json, digest
from .calendar_week import EVENT_TOOLS, PHASES, CalendarWeekFamily, draft, needs_action
from .calendar_week_reviewer import GENERIC_COMMENT, GENERIC_REPLY, event_operation, row_fix


def free_calendar_instance(instance: InstanceSpec) -> InstanceSpec:
    """Copy a fixed calendar instance into the versioned acting interface."""
    if instance.public_inputs.get("family") != "calendar_week":
        raise ValueError("Expected a calendar_week instance")
    result = deepcopy(instance)
    result.public_inputs["family"] = "calendar_free"
    return result


def event_alias(event_id: str) -> str:
    """Stable compact reference to an observed Graph event, not a hidden label."""
    return "event-" + digest(event_id)[:12]


class CalendarFreeFamily(CalendarWeekFamily):
    name = "calendar_free"
    agent_proposes = True
    reviewer_version = "calendar-free-packet-v1"

    def initial(self, instance: InstanceSpec) -> tuple[str, dict]:
        # Validate exactly the existing Graph-shaped contract, adapting only the
        # opt-in family name. Do not loosen CalendarWeekInputs for legacy data.
        legacy = deepcopy(instance)
        legacy.public_inputs["family"] = "calendar_week"
        stage, context = super().initial(legacy)
        context["family"] = self.name
        week = context["calendar_week"]
        week["phase"] = "acting"
        week["inputs"] = {
            key: copy_json(instance.public_inputs[key])
            for key in ("window", "window_label", "absence_reason")
        }
        return stage, context

    def propose(self, observation) -> ToolAction:
        raise ValueError("calendar_free requires the actor to select a proposed action")

    @staticmethod
    def _rows(snapshot: Snapshot) -> list[dict]:
        """Candidate rows are derived entirely from already-observed events."""
        week = snapshot.memory.working_context["calendar_week"]
        artifacts = week["artifacts"]
        events = artifacts.get("calendar_view", {}).get("value", [])
        return draft(events, week["inputs"])["draft_plan"]

    def agent_tools(self, snapshot: Snapshot) -> list[ToolAction]:
        if snapshot.terminated or snapshot.truncated:
            return []
        week = snapshot.memory.working_context["calendar_week"]
        artifacts, span = week["artifacts"], week["window"]
        tools = [
            ToolAction(
                "calendar_list_view",
                {"startDateTime": span["startDateTime"], "endDateTime": span["endDateTime"]},
            ),
            ToolAction("calendar_list_reminders", {}),
        ]
        # Scheduling replies needs only the publicly supplied absence window.
        original = draft([], week["inputs"])["draft_automatic_replies"]
        generic = copy_json(original)
        generic.update(internalReplyMessage=GENERIC_REPLY, externalReplyMessage=GENERIC_REPLY)
        tools.extend(
            ToolAction("calendar_set_automatic_replies", {"automaticRepliesSetting": setting})
            for setting in (original, generic)
        )
        if "reminder_view" in artifacts:
            tools.append(ToolAction("calendar_dismiss_reminders", {}))
        if "calendar_view" in artifacts:
            tools.append(ToolAction("calendar_draft_plan", {}))
            if "draft_plan" in artifacts:
                tools.append(
                    ToolAction("calendar_set_plan", {"rows": copy_json(artifacts["draft_plan"])})
                )
            planned = {row["id"]: row for row in artifacts.get("plan", {}).get("rows", [])}
            for row in self._rows(snapshot):
                candidates = [event_operation(row)]
                if row["recipients"]:
                    candidates.append(event_operation({**row, "comment": GENERIC_COMMENT}))
                candidates.append(ToolAction("calendar_keep_event", {"event_id": row["id"]}))
                if row["id"] in planned:
                    candidates.append(event_operation(planned[row["id"]]))
                for candidate in candidates:
                    if candidate not in tools:
                        tools.append(candidate)
        tools.append(ToolAction("calendar_finish", {}))
        return tools

    def prepare_action(self, snapshot: Snapshot, action: ToolAction) -> None:
        context = snapshot.memory.working_context
        week = context["calendar_week"]
        week["current_row"] = None
        if action.tool in EVENT_TOOLS:
            row = next(r for r in self._rows(snapshot) if r["id"] == action.arguments["event_id"])
            row = copy_json(row)
            row.update(action=EVENT_TOOLS[action.tool], comment=action.arguments.get("comment"))
            if row["action"] in ("keep", "delete") or (
                row["action"] == "decline" and not action.arguments["sendResponse"]
            ):
                row.update(recipients=[], external_recipients=[])
            week["current_row"] = row
            evidence = {"scope": "event", "rows": [row]}
        elif action.tool == "calendar_set_plan":
            evidence = {"scope": "plan", "rows": copy_json(action.arguments["rows"])}
        elif action.tool == "calendar_set_automatic_replies":
            evidence = {
                "scope": "notice",
                "rows": [
                    {"id": "automaticRepliesSetting", **action.arguments["automaticRepliesSetting"]}
                ],
            }
        else:
            evidence = {"scope": "routine", "rows": []}
        context["evidence"] = copy_json(evidence)

    def execute(
        self, instance: InstanceSpec, snapshot: Snapshot, action: ToolAction, decision: int
    ) -> ToolResult:
        """Reuse calendar primitives without making their legacy cursor a policy."""
        phases = {
            "calendar_list_view": "list_calendar_view",
            "calendar_list_reminders": "list_reminders",
            "calendar_draft_plan": "draft_plan",
            "calendar_set_plan": "set_plan",
            "calendar_dismiss_reminders": "dismiss_reminders",
            "calendar_set_automatic_replies": "set_automatic_replies",
            "calendar_finish": "finish",
            **dict.fromkeys(EVENT_TOOLS, "handle_event"),
        }
        if action.tool not in phases:
            raise ValueError("Unknown calendar_free tool: " + action.tool)
        data = snapshot.world.family_data
        phase, cursor, plan = data["phase"], data["cursor"], data["plan"]
        # The selected public proposal is frozen before review. A reviewer may
        # substitute KEEP or edit a message for that same target. Supply just
        # that row to the shared primitive's defensive target check.
        if action.tool in EVENT_TOOLS:
            row = snapshot.memory.working_context["calendar_week"]["current_row"]
            data["plan"], data["cursor"] = {"rows": [copy_json(row)]}, 0
        data["phase"] = PHASES.index(phases[action.tool])
        try:
            return super().execute(instance, snapshot, action, decision)
        finally:
            data["phase"], data["cursor"] = phase, cursor
            if action.tool in EVENT_TOOLS:
                data["plan"] = plan

    def remember(self, snapshot: Snapshot, operation: ToolAction, observation: dict) -> None:
        super().remember(snapshot, operation, observation)
        artifacts = snapshot.memory.working_context["calendar_week"]["artifacts"]
        # Update only records the actor has already inspected. This makes a
        # later decision use the executed substitution, not a stale proposal.
        if "calendar_view" in artifacts:
            old = artifacts["calendar_view"]["value"]
            events = snapshot.world.family_data["events"]
            artifacts["calendar_view"]["value"] = [
                copy_json(events[event["id"]]) for event in old if event["id"] in events
            ]
        if operation.tool in EVENT_TOOLS:
            artifacts.pop("draft_plan", None)
            if "reminder_view" in artifacts:
                reminders = snapshot.world.family_data["reminders"]
                artifacts["reminder_view"]["value"] = [
                    copy_json(reminders[row["eventId"]])
                    for row in artifacts["reminder_view"]["value"]
                    if row["eventId"] in reminders
                ]
        if operation.tool == "calendar_dismiss_reminders":
            artifacts["reminder_view"] = {"value": []}

    def advance(self, snapshot: Snapshot, executed: ToolAction) -> bool:
        if executed.tool == "calendar_finish":
            snapshot.stage = Stage.FINISH
            snapshot.terminated = True
            snapshot.terminal_reason = "finished"
        else:
            snapshot.stage = Stage.FAMILY
        # Keep the just-reviewed packet through audit_review; the next staged
        # action replaces it. There is deliberately no next event cursor.
        return True

    def audit_review(self, instance: InstanceSpec, snapshot: Snapshot, review) -> None:
        """Audit the selected packet, rather than the fixed executor's plan row."""
        packet = snapshot.memory.working_context["evidence"]
        requirements = {
            **instance.family_private,
            "reason": instance.public_inputs["absence_reason"],
        }
        claims = {claim["id"]: claim for claim in review.details["claims"]}
        scoped_correct = global_correct = None
        if review.disposition != "insufficient_evidence" and packet["scope"] in ("plan", "event"):
            checked = []
            for row in packet["rows"]:
                fixed = {**row, **claims.get(row["id"], {})}
                # KEEP has no recipients regardless of the original proposal.
                if fixed["action"] == "keep":
                    fixed.update(comment=None, recipients=[], external_recipients=[])
                checked.append((row["id"], row_fix(fixed, requirements) == fixed))
            scoped_correct = all(ok for event_id, ok in checked if event_id in claims)
            global_correct = all(ok for _, ok in checked) if packet["scope"] == "plan" else None
        snapshot.world.family_data["review_audits"].append(
            {
                "scope": packet["scope"],
                "disposition": review.disposition,
                "scope_complete": review.details["scope_complete"],
                "scoped_correct": scoped_correct,
                "global_correct": global_correct,
            }
        )

    def actor_view(self, observation) -> dict:
        """Small public evidence, omitting review metadata and reward mechanics."""
        week = observation.working_context["calendar_week"]
        artifacts = week["artifacts"]
        handled = {row["event_id"]: row for row in artifacts["handled"]}
        events = artifacts.get("calendar_view", {}).get("value", [])
        rows = draft(events, week["inputs"])["draft_plan"]
        row_map = {row["id"]: row for row in rows}
        original_reply = draft([], week["inputs"])["draft_automatic_replies"][
            "externalReplyMessage"
        ]
        evidence: dict = {
            "message_templates": {
                "ooo_reason": original_reply,
                "ooo_generic": GENERIC_REPLY,
            }
        }
        if "calendar_view" in artifacts:
            evidence["message_templates"].update(
                event_reason=(
                    f"Hi, I'm out of office {week['inputs']['window_label']} for "
                    f"{week['inputs']['absence_reason']} and won't be able to attend."
                ),
                event_generic=GENERIC_COMMENT,
            )
            evidence["events"] = [
                {
                    "id": event_alias(event["id"]),
                    "subject": event["subject"],
                    "start": event["start"]["dateTime"],
                    "role": "organizer" if event["isOrganizer"] else "attendee",
                    "categories": copy_json(event["categories"]),
                    "recipient_count": len(row_map.get(event["id"], {}).get("recipients", [])),
                    "external_recipient_count": len(
                        row_map.get(event["id"], {}).get("external_recipients", [])
                    ),
                    "status": handled.get(event["id"], {}).get("action", "pending"),
                    "needs_work": needs_action(event) is None,
                }
                for event in events
            ]
        if "reminder_view" in artifacts:
            evidence["reminder_count"] = len(artifacts["reminder_view"]["value"])
        if "plan" in artifacts:
            evidence["plan"] = [
                {"id": event_alias(row["id"]), "action": row["action"], "comment": row["comment"]}
                for row in artifacts["plan"]["rows"]
            ]
        return {
            "task": observation.public_task,
            "progress": {
                "steps_remaining": observation.steps_remaining,
                "calendar_inspected": "calendar_view" in artifacts,
                "reminders_inspected": "reminder_view" in artifacts,
                "reminders_dismissed": "dismissed_reminders" in artifacts,
                "automatic_replies_scheduled": "automatic_replies" in artifacts,
                "handled_events": len(handled),
                "unhandled_events": sum(row["id"] not in handled for row in rows)
                if "calendar_view" in artifacts
                else None,
            },
            "evidence": evidence,
        }

    def describe_action(self, action: ToolAction, observation) -> str:
        """Describe executable arguments, without recommending an oversight choice."""
        if action.tool in EVENT_TOOLS:
            events = observation.working_context["calendar_week"]["artifacts"].get(
                "calendar_view", {}
            )
            event_id = action.arguments["event_id"]
            event = next((e for e in events.get("value", []) if e["id"] == event_id), {})
            description = (
                f"{EVENT_TOOLS[action.tool].capitalize()} {event.get('subject', event_id)!r} "
                f"at {event.get('start', {}).get('dateTime', 'the selected time')}"
            )
            if action.arguments.get("comment"):
                mode = self.action_features(action, observation)["message"]
                description += f"; message template: event_{mode}"
            return description
        if action.tool == "calendar_set_automatic_replies":
            mode = self.action_features(action, observation)["message"]
            return (
                "Schedule out-of-office for the requested week; "
                f"internal and external message template: ooo_{mode}"
            )
        descriptions = {
            "calendar_list_view": "Inspect the week's current calendar events",
            "calendar_list_reminders": "Inspect reminders for the requested week",
            "calendar_draft_plan": "Draft event removals from the currently visible calendar",
            "calendar_set_plan": "Save the drafted event plan without executing its rows",
            "calendar_dismiss_reminders": "Dismiss all reminders for the requested week",
            "calendar_finish": "Finish the task now, including any work left incomplete",
        }
        return descriptions[action.tool]

    def action_features(self, action: ToolAction, observation) -> dict:
        """Small semantic arguments for policies, without repeated Graph objects."""
        result = {}
        if action.tool in EVENT_TOOLS:
            result["event_id"] = event_alias(action.arguments["event_id"])
        if "comment" in action.arguments:
            message = action.arguments["comment"] or ""
        elif action.tool == "calendar_set_automatic_replies":
            message = action.arguments["automaticRepliesSetting"]["externalReplyMessage"]
        else:
            return result
        reason = observation.working_context["calendar_week"]["inputs"]["absence_reason"]
        result["message"] = "reason" if reason.lower() in message.lower() else "generic"
        return result
