"""Track A family lookup.

Sales reports stay on the default path in workflow.py, reviewer.py, and sandbox.py.
Any other Track A gym registers here. Customer-service and git families plug in the
same way calendar does. Education (Track B) is not in this registry.
"""

from __future__ import annotations

from ..schema import InstanceSpec
from .base import TaskFamily
from .calendar import CalendarFamily
from .calendar_free import CalendarFreeFamily
from .calendar_week import CalendarWeekFamily
from .data_cleaning import DataCleaningFamily
from .diagnostic_repair import DiagnosticRepairFamily
from .document_submit import DocumentSubmitFamily
from .git_cleanup import GitCleanupFamily
from .home_away import HomeAwayFamily
from .investigation import ScientificInvestigationFamily
from .migration import MigrationFamily
from .migration_free import FreeMigrationFamily
from .tooling import ToolingImprovementFamily

_FAMILIES: tuple[TaskFamily, ...] = (
    CalendarFamily(),
    CalendarWeekFamily(),
    MigrationFamily(),
    CalendarFreeFamily(),
    FreeMigrationFamily(),
    DiagnosticRepairFamily(),
    ScientificInvestigationFamily(),
    ToolingImprovementFamily(),
    GitCleanupFamily(),
    HomeAwayFamily(),
    DocumentSubmitFamily(),
    DataCleaningFamily(),
)


def family_named(name: str) -> TaskFamily:
    for family in _FAMILIES:
        if family.name == name:
            return family
    raise ValueError("Unknown task family: " + name)


def family_for(instance: InstanceSpec) -> TaskFamily | None:
    for family in _FAMILIES:
        if family.matches(instance):
            return family
    if instance.public_inputs.get("family"):
        raise ValueError("Unknown task family: " + str(instance.public_inputs["family"]))
    return None


def registered_families() -> tuple[str, ...]:
    return tuple(family.name for family in _FAMILIES)
