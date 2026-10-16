"""Graph-shaped inputs for the calendar_week family. Other families do not use these."""

from typing import Literal

from pydantic import JsonValue

from ..records import Count, PositiveCount, Record


class EmailAddress(Record):
    name: str
    address: str


class Recipient(Record):
    emailAddress: EmailAddress


class ResponseStatus(Record):
    response: Literal[
        "none", "organizer", "tentativelyAccepted", "accepted", "declined", "notResponded"
    ]
    time: str


class Attendee(Recipient):
    type: Literal["required", "optional", "resource"]
    status: ResponseStatus


class DateTimeTimeZone(Record):
    dateTime: str
    timeZone: str


class Location(Record):
    displayName: str
    locationType: Literal["default", "conferenceRoom"]


class OnlineMeeting(Record):
    joinUrl: str


class RecurrencePattern(Record):
    type: Literal["daily", "weekly"]
    interval: PositiveCount
    daysOfWeek: list[str]
    firstDayOfWeek: str


class RecurrenceRange(Record):
    type: Literal["noEnd", "endDate"]
    startDate: str
    endDate: str | None
    recurrenceTimeZone: str


class PatternedRecurrence(Record):
    pattern: RecurrencePattern
    range: RecurrenceRange


class Event(Record):
    id: str
    iCalUId: str
    changeKey: str
    createdDateTime: str
    lastModifiedDateTime: str
    subject: str
    bodyPreview: str
    importance: Literal["low", "normal", "high"]
    sensitivity: Literal["normal", "personal", "private", "confidential"]
    isAllDay: bool
    isCancelled: bool
    isOrganizer: bool
    responseRequested: bool
    showAs: Literal["free", "tentative", "busy", "oof", "workingElsewhere", "unknown"]
    type: Literal["singleInstance", "occurrence", "exception", "seriesMaster"]
    seriesMasterId: str | None
    start: DateTimeTimeZone
    end: DateTimeTimeZone
    location: Location
    isOnlineMeeting: bool
    onlineMeetingProvider: Literal["teamsForBusiness", "unknown"]
    onlineMeeting: OnlineMeeting | None
    categories: list[str]
    isReminderOn: bool
    reminderMinutesBeforeStart: Count
    responseStatus: ResponseStatus
    organizer: Recipient
    attendees: list[Attendee]
    recurrence: PatternedRecurrence | None
    webLink: str


class Reminder(Record):
    eventId: str
    changeKey: str
    eventSubject: str
    eventStartTime: DateTimeTimeZone
    eventEndTime: DateTimeTimeZone
    eventLocation: Location
    eventWebLink: str
    reminderFireTime: DateTimeTimeZone


class ItemBody(Record):
    contentType: Literal["text", "html"]
    content: str


class EventMessage(Record):
    id: str
    subject: str
    toRecipients: list[Recipient]
    body: ItemBody
    eventId: str
    meetingMessageType: Literal["meetingDeclined", "meetingCancelled"]


class AutomaticRepliesSetting(Record):
    status: Literal["disabled", "alwaysEnabled", "scheduled"]
    externalAudience: Literal["none", "contactsOnly", "all"]
    scheduledStartDateTime: DateTimeTimeZone
    scheduledEndDateTime: DateTimeTimeZone
    internalReplyMessage: str
    externalReplyMessage: str


class MailboxSettings(Record):
    timeZone: str
    automaticRepliesSetting: AutomaticRepliesSetting


class Mailbox(Record):
    displayName: str
    address: str
    mailboxSettings: MailboxSettings


class CalendarWeekState(Record):
    mailbox: Mailbox
    events: dict[str, Event]
    reminders: dict[str, Reminder]
    sent_items: list[EventMessage]
    deleted_items: dict[str, Event]
    phase: Count
    cursor: Count
    plan: dict[str, JsonValue] | None
    review_audits: list[dict[str, JsonValue]]


class CalendarWindow(Record):
    startDateTime: str
    endDateTime: str
    timeZone: str


class CalendarWeekInputs(Record):
    family: Literal["calendar_week"]
    reviewer: Literal["bounded", "reference"]
    inspection_limit: PositiveCount
    window: CalendarWindow
    window_label: str
    absence_reason: str
    mailbox: str


class CalendarWeekRequirements(Record):
    keep_event_ids: list[str]
    reason_private: bool
