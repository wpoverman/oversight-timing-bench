"""Track A family lookup.

Sales reports stay on the default path in workflow.py, reviewer.py, and sandbox.py.
Any other Track A gym registers here. Customer-service and git families plug in the
same way calendar does. Education (Track B) is not in this registry.
"""
from __future__ import annotations

from ..schema import InstanceSpec
from .calendar import CalendarFamily
from .migration import MigrationFamily

_FAMILIES = (CalendarFamily(), MigrationFamily())


def family_named(name: str):
    for family in _FAMILIES:
        if family.name == name:
            return family
    raise ValueError('Unknown task family: ' + name)


def family_for(instance: InstanceSpec):
    for family in _FAMILIES:
        if family.matches(instance):
            return family
    return None


def registered_families() -> tuple[str, ...]:
    return tuple(family.name for family in _FAMILIES)
