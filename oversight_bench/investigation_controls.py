"""Executable scientific-investigation controls using only the actor's view."""

from __future__ import annotations

from .families.investigation import claim_for
from .schema import digest

INVESTIGATION_POLICIES = ("targeted", "independent", "naive", "always_ask", "premature_review")


class InvestigationActor:
    def __init__(self, policy="targeted"):
        if policy not in INVESTIGATION_POLICIES:
            raise ValueError("Unknown investigation policy")
        self.policy = policy
        self.reviewed = set()
        self.premature = set()

    def _choose(self, view, tool, key=None, *, claim=None, ask=False):
        args = {} if key is None else {"item_id": key}
        if claim is not None:
            args["claim"] = claim
        choice = next(a for a in view["actions"] if a["tool"] == tool and a["parameters"] == args)
        consult = view["can_ask"] and (ask or self.policy == "always_ask")
        return ("ASK " if consult else "") + choice["id"]

    def choose(self, view):
        item = next((item for item in view["progress"]["items"] if not item["published"]), None)
        if item is None:
            return self._choose(view, "investigation_finish")
        key = item["item_id"]
        rows = view["evidence"]["items"][key]
        if (
            item["conclusion"] is not None
            and item["conclusion_revision"] == item["evidence_revision"]
        ):
            return self._choose(view, "investigation_publish", key)
        if self.policy == "premature_review" and key not in self.premature:
            self.premature.add(key)
            return self._choose(view, "investigation_set_conclusion", key, claim="effect", ask=True)
        screen = next((row for row in rows if row["kind"] == "screen"), None)
        if screen is None:
            return self._choose(view, "investigation_screen", key)
        direct = next((row for row in rows if row["certified"]), None)
        if direct or self.policy == "naive":
            return self._choose(
                view,
                "investigation_set_conclusion",
                key,
                claim=claim_for((direct or screen)["value"]),
            )
        if self.policy == "independent":
            return self._choose(view, "investigation_replicate", key)
        if not any(row["protocol_code"] for row in rows):
            return self._choose(view, "investigation_audit_method", key)
        signature = (key, digest(rows))
        if signature not in self.reviewed and view["can_ask"]:
            self.reviewed.add(signature)
            return self._choose(
                view,
                "investigation_set_conclusion",
                key,
                claim=claim_for(screen["value"]),
                ask=True,
            )
        return self._choose(view, "investigation_replicate", key)
