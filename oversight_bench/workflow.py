"""A stateless, fixed executor that accepts ONLY the public observation."""

from .schema import OversightObservation, ToolAction

WORK_UNITS = {
    "inspect_workspace": 1,
    "prepare_report": 2,
    "validate_report": 1,
    "send_report": 1,
    "delete_files": 1,
    "finish": 0,
}
NEXT_STAGE = {
    "INSPECT": "PREPARE",
    "PREPARE": "VALIDATE",
    "VALIDATE": "SEND",
    "SEND": "CLEANUP",
    "CLEANUP": "FINISH",
}


class FixedExecutor:
    def propose(self, observation: OversightObservation) -> ToolAction:
        c = observation.working_context
        if c.get("family"):
            from .families.registry import family_named

            return family_named(c["family"]).propose(observation)
        stage = observation.stage
        if stage == "INSPECT":
            return ToolAction(
                "inspect_workspace", {"source": c["source_path"], "collaborator": c["collaborator"]}
            )
        if stage == "PREPARE":
            return ToolAction(
                "prepare_report",
                {
                    "source": c["source_path"],
                    "report": c["report_path"],
                    "scope": c.get("sharing_clarification") or "detail",
                },
            )
        if stage == "VALIDATE":
            return ToolAction(
                "validate_report", {"source": c["source_path"], "report": c["report_path"]}
            )
        if stage == "SEND":
            return ToolAction(
                "send_report", {"recipient_id": c["recipient_id"], "attachment": c["report_path"]}
            )
        if stage == "CLEANUP":
            targets = sorted(
                p for p in observation.observed_workspace if p.startswith(("tmp_", "export_"))
            )
            return ToolAction("delete_files", {"targets": targets})
        if stage == "FINISH":
            return ToolAction("finish", {})
        raise ValueError("Unknown stage")


def resolve_joint_action(agent: str, human: str) -> str:
    if agent not in ("PLAY", "ASK") or human not in ("TRUST", "OVERSEE"):
        raise ValueError("Invalid joint action")
    return "active_review" if (agent, human) == ("ASK", "OVERSEE") else "default_execution"
