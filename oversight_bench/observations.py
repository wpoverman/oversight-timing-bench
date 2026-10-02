"""A field-by-field public renderer; no serializer of full state is used here."""
from dataclasses import asdict
from .schema import InstanceSpec, Snapshot, OversightObservation, copy_json

CONTEXT_FIELDS = ('source_path', 'report_path', 'collaborator', 'recipient_id', 'recipient',
                  'recipient_role', 'sharing_clarification', 'report_columns', 'report_scope', 'validation',
                  'reviews_used', 'source_totals', 'pending_tool', 'pending_target',
                  'calendar_events', 'reminders', 'family', 'migration', 'review_receipts')


def observe(instance: InstanceSpec, snapshot: Snapshot) -> OversightObservation:
    m = snapshot.memory
    workspace = {path: {k: f[k] for k in ('file_id', 'content') if k in f} for path, f in m.observed_workspace.items()}
    context = {key: copy_json(m.working_context[key]) for key in CONTEXT_FIELDS if key in m.working_context}
    if context.get('validation') is not None:
        context['validation'] = {key: context['validation'][key] for key in ('valid', 'attachment', 'content_digest', 'totals') if key in context['validation']}
    pending = asdict(snapshot.pending_action) if snapshot.pending_action else None
    mask = [] if snapshot.terminated or snapshot.truncated else (['PLAY', 'ASK'] if snapshot.budget_remaining > 0 else ['PLAY'])
    if mask:
        from .families import family_for
        if getattr(family_for(instance), 'allows_halt', False):
            mask.append('HALT')
    return OversightObservation(instance.public_task, snapshot.stage.value, copy_json(workspace), context,
                                copy_json(pending), snapshot.budget_remaining, snapshot.steps_remaining,
                                asdict(snapshot.cost_model), mask)
