"""Track A family lookup.

Sales reports stay on the default path in workflow.py, reviewer.py, and sandbox.py.
Any other Track A gym registers here. Customer-service and git families plug in the
same way calendar does. Education (Track B) is not in this registry.
"""
from __future__ import annotations

from ..schema import InstanceSpec
from .calendar import CalendarFamily

_FAMILIES = (CalendarFamily(),)


def family_for(instance: InstanceSpec):
    for family in _FAMILIES:
        if family.matches(instance):
            return family
    return None


def registered_families() -> tuple[str, ...]:
    return tuple(family.name for family in _FAMILIES)
