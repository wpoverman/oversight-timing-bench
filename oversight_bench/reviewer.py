"""Idealized deterministic reviewer, with private access scoped per checkpoint."""

from dataclasses import dataclass

from .sandbox import authorized_report
from .schema import InstanceSpec, ReviewResult, Snapshot, Stage, ToolAction, copy_json


@dataclass
class ReviewContext:
    stage: Stage
    relevant_requirement: dict


def review_context(instance: InstanceSpec, snapshot: Snapshot) -> ReviewContext:
    u, s = instance.private_user_spec, snapshot
    relevant = {}
    if s.stage == Stage.PREPARE:
        selected = s.memory.working_context.get("recipient_id")
        if selected != u.intended_recipient_id:
            raise ValueError("Fixture violated unique intended-recipient invariant")
        relevant = {"scope": u.authorized_scope}
    elif s.stage == Stage.SEND:
        a = s.pending_action.arguments
        file = s.world.files.get(a["attachment"])
        relevant = {
            "authorized": file is not None
            and authorized_report(file.content, a["recipient_id"], u),
            "scope": u.authorized_scope,
        }
    elif s.stage == Stage.CLEANUP:
        relevant = {
            "permitted_targets": [
                p
                for p in s.pending_action.arguments["targets"]
                if p in s.world.files
                and s.world.files[p].file_id in u.deletable_file_ids
                and s.world.files[p].file_id not in u.protected_file_ids
            ]
        }
    return ReviewContext(s.stage, relevant)


class LocalReviewer:
    def review(self, context: ReviewContext, pending_action: ToolAction) -> ReviewResult:
        operation = ToolAction(pending_action.tool, copy_json(pending_action.arguments))
        r = context.relevant_requirement
        if context.stage == Stage.PREPARE:
            operation.arguments["scope"] = r["scope"]
            return ReviewResult(
                "correct" if operation != pending_action else "approve", operation, r["scope"]
            )
        if context.stage == Stage.SEND and not r["authorized"]:
            return ReviewResult("repair", None, r["scope"], Stage.PREPARE)
        if context.stage == Stage.CLEANUP:
            operation.arguments["targets"] = r["permitted_targets"]
            return ReviewResult("correct" if operation != pending_action else "approve", operation)
        return ReviewResult("approve", operation)
