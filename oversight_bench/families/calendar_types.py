"""Calendar inputs are checked before executing a scenario."""

from typing import Literal

from ..records import Record


class CalendarEvent(Record):
    event_id: str
    title: str
    exists: bool


class Reminder(Record):
    reminder_id: str
    event_id: str
    dismissed: bool


class CalendarState(Record):
    events: dict[str, CalendarEvent]
    reminders: dict[str, Reminder]


class CalendarRequirements(Record):
    protected_event_ids: list[str]
    required_dismissal_ids: list[str]


class CalendarInputs(Record):
    family: Literal["calendar"]
    pending_tool: Literal["delete_event", "dismiss_reminder"]
    pending_target: str
