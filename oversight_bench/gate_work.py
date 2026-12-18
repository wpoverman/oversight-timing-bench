"""Public-observation-only, fixed work proposals for consultation experiments."""

from .compact_observation import compact_task_view
from .ledger_controls import LEDGER_FAMILIES, LedgerController
from .repair_evaluation import RepairActor
from .schema import ToolAction
from .shared_actor import actor_view, candidates
from .tinker_loop import live_view


class WorkPlanner:
    def __init__(self, family):
        self.actor = (
            LedgerController("ask_cues")
            if family in LEDGER_FAMILIES
            else RepairActor("targeted")
            if family == "repair"
            else None
        )

    def stage(self, env):
        if self.actor is None:
            return compact_task_view(live_view(env)), ToolAction(**env.observe().pending_action)
        view = actor_view(env)
        # The teacher's consultation suggestion is discarded, never shown to the gate.
        proposal = candidates(env)[self.actor.choose(view).split()[-1]]
        env.stage_tool(proposal)
        if isinstance(self.actor, LedgerController):
            key = proposal.arguments.get("item_id")
            evidence = view["evidence"]
            view = {
                "task": view["task"],
                "progress": view["progress"],
                "evidence": {
                    "item": next((i for i in evidence["items"] if i["item_id"] == key), None),
                    "observed_details": evidence["inspected"].get(key),
                    "verification": evidence["verified"].get(key),
                },
            }
        return view, proposal
