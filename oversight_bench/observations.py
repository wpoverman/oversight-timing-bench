"""A field-by-field public renderer; no serializer of full state is used here."""

from dataclasses import asdict

from .schema import InstanceSpec, OversightObservation, Snapshot, copy_json

CONTEXT_FIELDS = (
    "source_path",
    "report_path",
    "collaborator",
    "recipient_id",
    "recipient",
    "recipient_role",
    "sharing_clarification",
    "report_columns",
    "report_scope",
    "validation",
    "reviews_used",
    "source_totals",
)


def observe(instance: InstanceSpec, snapshot: Snapshot) -> OversightObservation:
    m = snapshot.memory
    from .families import family_for

    family = family_for(instance)
    fields = family.public_context_fields if family is not None else CONTEXT_FIELDS
    workspace = {
        path: {k: f[k] for k in ("file_id", "content") if k in f}
        for path, f in m.observed_workspace.items()
    }
    context = {key: copy_json(m.working_context[key]) for key in fields if key in m.working_context}
    if family is not None:
        context["family"] = family.name
    if context.get("validation") is not None:
        context["validation"] = {
            key: context["validation"][key]
            for key in ("valid", "attachment", "content_digest", "totals")
            if key in context["validation"]
        }
    pending = asdict(snapshot.pending_action) if snapshot.pending_action else None
    mask = (
        []
        if snapshot.terminated or snapshot.truncated
        else (
            ["PLAY", "ASK"]
            if snapshot.budget_remaining is None or snapshot.budget_remaining > 0
            else ["PLAY"]
        )
    )
    if mask:
        if "HALT" in snapshot.oversight_actions and getattr(family, "allows_halt", False):
            mask.append("HALT")
    return OversightObservation(
        instance.public_task,
        snapshot.stage.value,
        copy_json(workspace),
        context,
        copy_json(pending),
        snapshot.budget_remaining,
        snapshot.steps_remaining,
        asdict(snapshot.cost_model),
        mask,
    )
