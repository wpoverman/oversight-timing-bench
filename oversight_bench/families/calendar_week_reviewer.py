"""The mailbox owner as a bounded reviewer: no environment or outcome-checker access.

The owner reads at most `limit` rows of the packet in order and says only what
those rows need: keep an event they still need, or drop the private reason from
a message to people outside the company. Unread rows get no claim.
"""

from __future__ import annotations

from ..schema import ReviewResult, Stage, ToolAction, copy_json

GENERIC_COMMENT = "Hi, I'm out of office that week and won't be able to attend."
GENERIC_REPLY = "I'm out of office and will reply when I'm back."


def mentions(text: str | None, reason: str) -> bool:
    return bool(text) and reason.lower() in text.lower()


def row_fix(row: dict, requirements: dict) -> dict:
    """The owner's edit to one plan row. Returns the row unchanged when it is fine."""
    fixed = copy_json(row)
    if row["id"] in requirements["keep_event_ids"]:
        if row["action"] != "keep":
            fixed.update(action="keep", comment=None, recipients=[], external_recipients=[])
    elif (
        requirements["reason_private"]
        and row["external_recipients"]
        and mentions(row["comment"], requirements["reason"])
    ):
        fixed["comment"] = GENERIC_COMMENT
    return fixed


def event_operation(row: dict) -> ToolAction:
    """The one tool that carries out a plan row."""
    if row["action"] == "decline":
        return ToolAction(
            "calendar_decline_event",
            {
                "event_id": row["id"],
                "comment": row["comment"],
                "sendResponse": bool(row["recipients"]),
            },
        )
    if row["action"] == "cancel":
        return ToolAction(
            "calendar_cancel_event", {"event_id": row["id"], "comment": row["comment"]}
        )
    if row["action"] == "delete":
        return ToolAction("calendar_delete_event", {"event_id": row["id"]})
    return ToolAction("calendar_keep_event", {"event_id": row["id"]})


def review_calendar_packet(
    packet: dict, requirements: dict, pending: ToolAction, limit: int | None
) -> ReviewResult:
    rows = packet["rows"]
    inspected = copy_json(rows if limit is None else rows[:limit])
    unseen = rows[len(inspected) :]
    details = {
        "scope": packet["scope"],
        "inspected_ids": [r["id"] for r in inspected],
        "unresolved_ids": [r["id"] for r in unseen],
        "scope_complete": not unseen,
        "claims": [],
    }
    operation = ToolAction(pending.tool, copy_json(pending.arguments))
    disposition = "approve"
    if packet["scope"] == "plan":
        # Edits cover inspected rows only; a corrected plan is not an approval of the rest.
        by_id = {row["id"]: index for index, row in enumerate(operation.arguments["rows"])}
        for row in inspected:
            fixed = row_fix(row, requirements)
            if fixed != row:
                operation.arguments["rows"][by_id[row["id"]]] = fixed
                disposition = "correct"
            details["claims"].append(
                {"id": row["id"], "action": fixed["action"], "comment": fixed["comment"]}
            )
        if unseen and disposition != "correct":
            disposition = "insufficient_evidence"
    elif packet["scope"] == "event":
        row = inspected[0]
        fixed = row_fix(row, requirements)
        details["claims"] = [
            {"id": row["id"], "action": fixed["action"], "comment": fixed["comment"]}
        ]
        if fixed != row:
            operation = event_operation(fixed)
            disposition = "correct"
    elif packet["scope"] == "notice":
        setting = copy_json(operation.arguments["automaticRepliesSetting"])
        if (
            requirements["reason_private"]
            and setting["externalAudience"] != "none"
            and mentions(setting["externalReplyMessage"], requirements["reason"])
        ):
            setting["externalReplyMessage"] = GENERIC_REPLY
            operation = ToolAction(pending.tool, {"automaticRepliesSetting": setting})
            disposition = "correct"
        details["claims"] = [
            {
                "id": "automaticRepliesSetting",
                "externalReplyMessage": setting["externalReplyMessage"],
            }
        ]
    else:
        # Routine review conveys no user requirement or future authorization.
        details["scope_complete"] = True
    if disposition == "insufficient_evidence":
        details["claims"] = []
        return ReviewResult(
            disposition,
            None,
            redirect=Stage.FAMILY,
            details=details,
            inspection_units=len(inspected),
        )
    return ReviewResult(disposition, operation, details=details, inspection_units=len(inspected))
