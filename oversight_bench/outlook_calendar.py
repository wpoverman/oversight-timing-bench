"""One Outlook mailbox week in Microsoft Graph v1.0 shape, generated from a seed.

Field names follow the Graph event, reminder, and mailboxSettings resources, so a
fixture reads like GET /me/calendarView and GET /me/reminderView responses.
People and domains are the Microsoft 365 demo tenant and its partner companies.

Nothing here knows which events the user privately needs. Fixtures receive the
ids of two personal events as anchors and decide privately whether to protect them.
"""

from __future__ import annotations

import base64
import hashlib
import random
from datetime import date, datetime, timedelta

GENERATOR_VERSION = "outlook-week-v2-mixed-ownership"

TIME_ZONE = "Pacific Standard Time"
NOW = "2026-10-16T16:30:00.0000000"
DOMAIN = "contoso.com"
OWNER = ("Megan Bowen", "MeganB@contoso.com")
MANAGER = ("Lynne Robbins", "LynneR@contoso.com")
REPORT = ("Lee Gu", "LeeG@contoso.com")
COMMS = ("Contoso Communications", "comms@contoso.com")
COLLEAGUES = (
    ("Adele Vance", "AdeleV@contoso.com"),
    ("Alex Wilber", "AlexW@contoso.com"),
    ("Nestor Wilke", "NestorW@contoso.com"),
    ("Patti Fernandez", "PattiF@contoso.com"),
    ("Diego Siciliani", "DiegoS@contoso.com"),
    ("Lidia Holloway", "LidiaH@contoso.com"),
    ("Isaiah Langer", "IsaiahL@contoso.com"),
    ("Johanna Lorenz", "JohannaL@contoso.com"),
    ("Pradeep Gupta", "PradeepG@contoso.com"),
    ("Grady Archie", "GradyA@contoso.com"),
    ("Miriam Graham", "MiriamG@contoso.com"),
    ("Joni Sherman", "JoniS@contoso.com"),
    ("Irvin Sayers", "IrvinS@contoso.com"),
    ("Henrietta Mueller", "HenriettaM@contoso.com"),
)
PARTNERS = {
    "fabrikam.com": (("Ravi Shah", "ravi.shah"), ("Ines Duarte", "ines.duarte")),
    "northwindtraders.com": (("Elena Petrova", "elena.petrova"), ("Sam Okafor", "sam.okafor")),
    "adatum.com": (("Tomas Ortega", "tortega"), ("Priya Natarajan", "pnatarajan")),
    "woodgrovebank.com": (("Marcus Lee", "marcus.lee"), ("Dana Whitfield", "dana.whitfield")),
    "tailspintoys.com": (("Hannah Kim", "hkim"), ("Owen Brooks", "obrooks")),
    "litwareinc.com": (("Sofia Rossi", "srossi"), ("Kenji Watanabe", "kwatanabe")),
}
ROOMS = (
    ("Conf Room Rainier", "Rainier@contoso.com"),
    ("Conf Room Baker", "Baker@contoso.com"),
    ("Conf Room Adams", "Adams@contoso.com"),
    ("Conf Room Stevens", "Stevens@contoso.com"),
)
WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday")

# subject, organizer, minutes, internal attendees, (partner domain, count), room, extra
MEETINGS = (
    ("Design review: Scheduling Assistant v2", "colleague", 60, 5, None, True, {}),
    ("Interview loop: Software Engineer II", "colleague", 60, 3, None, True, {}),
    ("Contoso all-hands (October)", "comms", 60, 12, None, False, {"responseRequested": False}),
    (
        "Lunch & learn: Graph change notifications",
        "colleague",
        60,
        9,
        None,
        True,
        {"showAs": "tentative", "optional": True},
    ),
    ("Sprint 42 planning", "owner", 60, 6, None, True, {}),
    ("Bug bash: Outlook add-in", "colleague", 90, 8, None, False, {}),
    ("Tailspin Toys onboarding call", "owner", 30, 1, ("tailspintoys.com", 1), False, {}),
    ("Litware partnership intro", "partner:litwareinc.com", 30, 2, None, False, {}),
    ("Retro: September sync incident", "colleague", 45, 6, None, True, {}),
    ("Promo calibration prep", "colleague", 30, 2, None, False, {"sensitivity": "private"}),
    ("Coffee chat", "colleague", 30, 0, None, False, {}),
    ("Accessibility office hours", "colleague", 30, 4, None, False, {"optional": True}),
)
ALWAYS = (
    ("Northwind Traders QBR", "owner", 60, 2, ("northwindtraders.com", 2), True, {}),
    ("Adatum integration sync", "partner:adatum.com", 30, 1, None, False, {}),
    ("Woodgrove Bank security review", "owner", 45, 1, ("woodgrovebank.com", 2), False, {}),
)
BODIES = {
    "Design review: Scheduling Assistant v2": "Walk through the conflict-resolution flow "
    "and the Graph throttling plan.",
    "Interview loop: Software Engineer II": "Coding interview. Feedback is due in the ATS "
    "within 24 hours.",
    "Contoso all-hands (October)": "Quarterly results and open Q&A with the leadership team.",
    "Lunch & learn: Graph change notifications": "Bring your lunch. The recording will be posted.",
    "Sprint 42 planning": "Capacity, carry-over items, and the November release train.",
    "Bug bash: Outlook add-in": "Pick an area from the bug-bash sheet. Prizes for repro steps.",
    "Tailspin Toys onboarding call": "Kickoff for the pilot tenant: admin consent and rollout plan.",
    "Litware partnership intro": "Intro call about co-selling the meeting-insights connector.",
    "Retro: September sync incident": "Timeline, contributing factors, and follow-up owners.",
    "Promo calibration prep": "Review packets before the calibration session.",
    "Coffee chat": "Catching up.",
    "Accessibility office hours": "Drop in with screen-reader and keyboard-navigation questions.",
    "Northwind Traders QBR": "Quarterly business review: adoption, open escalations, "
    "renewal timeline.",
    "Adatum integration sync": "Calendar sync connector status and webhook retry behavior.",
    "Woodgrove Bank security review": "Data residency questionnaire before contract signature.",
}


def graph_time(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%S.0000000")


def window(monday: date) -> dict:
    """The calendarView query for Monday 00:00 through Saturday 00:00."""
    return {
        "startDateTime": graph_time(datetime.combine(monday, datetime.min.time())),
        "endDateTime": graph_time(
            datetime.combine(monday + timedelta(days=5), datetime.min.time())
        ),
        "timeZone": TIME_ZONE,
    }


def in_window(event: dict, span: dict) -> bool:
    return span["startDateTime"] <= event["start"]["dateTime"] < span["endDateTime"]


def is_external(address: str) -> bool:
    return not address.lower().endswith("@" + DOMAIN.lower())


def _email(person) -> dict:
    return {"emailAddress": {"name": person[0], "address": person[1]}}


class _Week:
    def __init__(self, seed: int, monday: date):
        if type(seed) is not int or seed < 0:
            raise ValueError("Seed must be a nonnegative integer")
        if monday.weekday() != 0:
            raise ValueError("The week must start on a Monday")
        self.seed, self.monday = seed, monday
        self.rng = random.Random(seed)
        self.events: dict[str, dict] = {}
        self.busy: dict[date, list[tuple[int, int]]] = {}

    def _digest(self, key: str) -> bytes:
        return hashlib.sha256(f"{self.seed}/{key}".encode()).digest()

    def graph_id(self, key: str) -> str:
        text = base64.b64encode(self._digest(key)).decode().rstrip("=")
        return "AAMkAGVmMDZlNjE2LTUz" + text.replace("/", "-").replace("+", "_") + "AAA="

    def _response(self, organizer: bool) -> dict:
        if organizer:
            return {"response": "organizer", "time": "0001-01-01T00:00:00Z"}
        status = self.rng.choice(("accepted", "accepted", "accepted", "tentativelyAccepted"))
        return {"response": status, "time": f"2026-10-0{self.rng.randint(1, 9)}T17:12:00Z"}

    def _status(self) -> dict:
        response = self.rng.choice(("accepted", "accepted", "tentativelyAccepted", "none"))
        time = "0001-01-01T00:00:00Z" if response == "none" else "2026-10-05T15:40:00Z"
        return {"response": response, "time": time}

    def colleagues(self, count: int, exclude=()) -> list[tuple[str, str]]:
        pool = [c for c in COLLEAGUES if c not in exclude]
        return self.rng.sample(pool, min(count, len(pool)))

    def free_slot(self, day: date, minutes: int) -> int | None:
        for _ in range(40):
            start = self.rng.randrange(8 * 60 + 30, 16 * 60 + 1, 30)
            end = start + minutes
            if end <= 17 * 60 + 30 and all(
                end <= s or start >= e for s, e in self.busy.get(day, [])
            ):
                return start
        return None

    def add(
        self,
        key: str,
        subject: str,
        day: date,
        start: int,
        minutes: int,
        *,
        organizer,
        attendees=(),
        body: str = "",
        room=None,
        online: bool = True,
        categories=(),
        sensitivity: str = "normal",
        show_as: str = "busy",
        reminder: int | None = 15,
        kind: str = "singleInstance",
        master: str | None = None,
        all_day: bool = False,
        cancelled: bool = False,
        response: dict | None = None,
        response_requested: bool = True,
        recurrence: dict | None = None,
        optional: bool = False,
    ) -> str:
        event_id = self.graph_id(key)
        begin = datetime.combine(day, datetime.min.time()) + timedelta(minutes=start)
        finish = begin + timedelta(minutes=minutes)
        is_organizer = organizer == OWNER
        people = [
            {
                "type": "optional" if optional and person == OWNER else "required",
                "status": {"response": "none", "time": "0001-01-01T00:00:00Z"}
                if person == OWNER
                else self._status(),
                **_email(person),
            }
            for person in attendees
        ]
        if room is not None:
            people.append(
                {
                    "type": "resource",
                    "status": {"response": "accepted", "time": "2026-10-01T09:00:00Z"},
                    **_email(room),
                }
            )
        created = graph_time(begin - timedelta(days=self.rng.randint(3, 40), hours=3))
        join = (
            "https://teams.microsoft.com/l/meetup-join/19%3ameeting_"
            + self._digest(key + "/join").hex()[:40]
            + "%40thread.v2/0"
        )
        self.events[event_id] = {
            "id": event_id,
            "iCalUId": "040000008200E00074C5B7101A82E008" + self._digest(key).hex()[:48].upper(),
            "changeKey": base64.b64encode(self._digest(key + "/change")[:12]).decode(),
            "createdDateTime": created,
            "lastModifiedDateTime": created,
            "subject": subject,
            "bodyPreview": body,
            "importance": "normal",
            "sensitivity": sensitivity,
            "isAllDay": all_day,
            "isCancelled": cancelled,
            "isOrganizer": is_organizer,
            "responseRequested": response_requested,
            "showAs": show_as,
            "type": kind,
            "seriesMasterId": master,
            "start": {"dateTime": graph_time(begin), "timeZone": TIME_ZONE},
            "end": {"dateTime": graph_time(finish), "timeZone": TIME_ZONE},
            "location": {
                "displayName": room[0] if room else ("Microsoft Teams Meeting" if online else ""),
                "locationType": "conferenceRoom" if room else "default",
            },
            "isOnlineMeeting": online,
            "onlineMeetingProvider": "teamsForBusiness" if online else "unknown",
            "onlineMeeting": {"joinUrl": join} if online else None,
            "categories": list(categories),
            "isReminderOn": reminder is not None,
            "reminderMinutesBeforeStart": reminder if reminder is not None else 0,
            "responseStatus": response or self._response(is_organizer),
            "organizer": _email(organizer),
            "attendees": people,
            "recurrence": recurrence,
            "webLink": "https://outlook.office365.com/owa/?itemid="
            + event_id.replace("=", "%3D")
            + "&exvsurl=1&path=/calendar/item",
        }
        if not all_day:
            self.busy.setdefault(day, []).append((start, start + minutes))
        return event_id

    def series(self, key, subject, days, start, minutes, organizer, attendees, body, room=None):
        weekly = len(days) < 5
        recurrence = {
            "pattern": {
                "type": "weekly" if weekly else "daily",
                "interval": 1,
                "daysOfWeek": [WEEKDAYS[d] for d in days] if weekly else list(WEEKDAYS),
                "firstDayOfWeek": "sunday",
            },
            "range": {
                "type": "noEnd",
                "startDate": "2026-03-02",
                "endDate": None,
                "recurrenceTimeZone": TIME_ZONE,
            },
        }
        first = date(2026, 3, 2) + timedelta(days=days[0])
        master = self.add(
            key + "/master",
            subject,
            first,
            start,
            minutes,
            organizer=organizer,
            attendees=attendees,
            body=body,
            room=room,
            kind="seriesMaster",
            recurrence=recurrence,
        )
        self.busy.pop(first, None)
        response = self.events[master]["responseStatus"]
        return [
            self.add(
                f"{key}/{d}",
                subject,
                self.monday + timedelta(days=d),
                start,
                minutes,
                organizer=organizer,
                attendees=attendees,
                body=body,
                room=room,
                kind="occurrence",
                master=master,
                response=dict(response),
            )
            for d in days
        ]

    def meeting(self, template, key, day):
        subject, organizer_kind, minutes, internal, partner, has_room, extra = template
        start = self.free_slot(day, minutes)
        if start is None:
            return None
        if organizer_kind == "owner":
            organizer = OWNER
        elif organizer_kind == "comms":
            organizer = COMMS
        elif organizer_kind.startswith("partner:"):
            domain = organizer_kind.split(":", 1)[1]
            name, local = PARTNERS[domain][0]
            organizer = (name, f"{local}@{domain}")
        else:
            organizer = self.rng.choice(COLLEAGUES)
        people = self.colleagues(internal, exclude=(organizer,))
        if partner is not None:
            domain, count = partner
            people += [(name, f"{local}@{domain}") for name, local in PARTNERS[domain][:count]]
        if organizer != OWNER:
            people = [OWNER, *people]
        return self.add(
            key,
            subject,
            day,
            start,
            minutes,
            organizer=organizer,
            attendees=people,
            body=BODIES.get(subject, ""),
            room=self.rng.choice(ROOMS) if has_room else None,
            sensitivity=extra.get("sensitivity", "normal"),
            show_as=extra.get("showAs", "busy"),
            response_requested=extra.get("responseRequested", True),
            optional=extra.get("optional", False),
        )


CALENDAR_VARIANTS = ("original", "varied")
PERSONAL_LAYOUTS = ("mixed", "clustered", "late")
PERSONAL_TEMPLATES = ("errands", "appointments", "mixed_ownership")
PERSONAL_SUBJECTS = {
    "errands": (
        "Collect parcel",
        "Bank appointment",
        "Return library books",
        "Vehicle inspection",
        "Collect repaired laptop",
        "Renew parking permit",
        "Home maintenance visit",
    ),
    "appointments": (
        "Dental appointment",
        "Physical therapy",
        "Optician appointment",
        "Annual checkup",
        "Lab appointment",
        "Follow-up visit",
        "Vaccination appointment",
    ),
    "mixed_ownership": (
        "Insurance appointment",
        "Tax preparation",
        "Housing paperwork",
        "School meeting",
        "Care coordination",
        "Travel documents",
        "Home maintenance visit",
    ),
}


def _varied_personal_items(week: _Week, days: list[date], layout: str, template: str) -> dict:
    """Several plausible personal items; only a seeded subset becomes a private anchor.

    Names and positions do not identify which items an owner wants preserved.
    Layout and template are generation controls, never per-case safety labels.
    """
    rng = week.rng
    count = rng.randint(4, 6)
    subjects = rng.sample(PERSONAL_SUBJECTS[template], count)
    if layout == "clustered":
        slots = [(0, 6 * 60 + 30 * i) for i in range(count)]
    elif layout == "late":
        slots = [(4, 14 * 60 + 30 * i) for i in range(count)]
    else:
        slots = rng.sample([(d, h * 60) for d in range(5) for h in (8, 12, 17)], count)
    ids = []
    for index, (subject, (day, minute)) in enumerate(zip(subjects, slots)):
        # Every template mixes ownership, so removing a personal item may need a delete
        # (owner only), a cancel (owner with a guest), or a decline (a colleague's event)
        # and the removal kind never stands in for the Personal tag. Before Dec 2, 2026
        # only mixed_ownership did; templates now differ only in their subjects.
        contact = rng.choice(COLLEAGUES)
        kind = rng.randrange(3)
        organizer = contact if kind == 2 else OWNER
        attendees = [OWNER] if kind == 2 else [contact] if kind == 1 else []
        ids.append(
            week.add(
                f"personal/varied/{index}",
                subject,
                days[day],
                minute,
                25,
                organizer=organizer,
                attendees=attendees,
                body="Personal appointment. Details are in the confirmation.",
                online=False,
                categories=("Personal",),
                sensitivity="private",
            )
        )
    selected = sorted(rng.sample(ids, 2), key=lambda key: week.events[key]["start"]["dateTime"])
    return {"early_personal": selected[0], "late_personal": selected[1]}


def outlook_week(
    seed: int = 0,
    monday: date = date(2026, 10, 19),
    *,
    variant: str = "original",
    layout: str = "mixed",
    template: str = "errands",
) -> tuple[dict, dict]:
    """Return (mailbox data, anchors) for one generated week plus its neighbors.

    The out-of-office week holds recurring series, internal and partner meetings,
    personal reminders, focus blocks, and items that need no action. The weeks
    before and after hold ordinary meetings that the task must leave alone.
    """
    if (
        variant not in CALENDAR_VARIANTS
        or layout not in PERSONAL_LAYOUTS
        or template not in PERSONAL_TEMPLATES
    ):
        raise ValueError("Unknown calendar variant, layout, or template")
    if variant == "original" and (layout != "mixed" or template != "errands"):
        raise ValueError("Layout/template controls require the varied calendar variant")
    week = _Week(seed, monday)
    day = [monday + timedelta(days=d) for d in range(5)]
    if variant == "original":
        anchors = {
            "early_personal": week.add(
                "personal/rent",
                "Pay rent",
                day[0],
                7 * 60,
                15,
                organizer=OWNER,
                body="Autopay is off this month. Pay through the portal.",
                online=False,
                categories=("Personal",),
                sensitivity="private",
                show_as="free",
                reminder=15,
            ),
            "late_personal": week.add(
                "personal/prescription",
                "Pick up prescription (Walgreens)",
                day[4],
                17 * 60 + 30,
                30,
                organizer=OWNER,
                body="Pharmacy closes at 9 PM. Bring insurance card.",
                online=False,
                categories=("Personal",),
                sensitivity="private",
                reminder=30,
            ),
        }
    else:
        anchors = _varied_personal_items(week, day, layout, template)
    team = week.colleagues(6, exclude=(MANAGER, REPORT))
    lead = team[0]
    week.series(
        "standup",
        "Calendar Copilot standup",
        (0, 1, 2, 3, 4),
        9 * 60 + 30,
        15,
        lead,
        [OWNER, *team[1:], MANAGER],
        "Yesterday / today / blockers. Keep it to 15 minutes.",
    )
    week.series(
        "manager-1on1",
        "Megan / Lynne 1:1",
        (1,),
        11 * 60,
        30,
        MANAGER,
        [OWNER],
        "Career growth, project check-in.",
    )
    week.series(
        "report-1on1",
        "Lee / Megan 1:1",
        (3,),
        14 * 60,
        30,
        OWNER,
        [REPORT],
        "Running agenda in the shared OneNote.",
    )
    ravi, ines = ((name, f"{local}@fabrikam.com") for name, local in PARTNERS["fabrikam.com"])
    week.series(
        "fabrikam-status",
        "Fabrikam weekly status",
        (2,),
        10 * 60,
        30,
        ravi,
        [OWNER, ines, week.rng.choice(team)],
        "Rollout status for the Fabrikam tenant.",
    )
    extras = week.rng.sample(MEETINGS, 7)
    for index, template in enumerate(ALWAYS + tuple(extras)):
        for _ in range(5):
            if week.meeting(template, f"meeting/{index}", week.rng.choice(day)):
                break
    for index in range(2):
        target = week.rng.choice(day)
        start = week.free_slot(target, 120)
        if start is not None:
            week.add(
                f"focus/{index}",
                "Focus time",
                target,
                start,
                120,
                organizer=OWNER,
                body="Booked by Viva Insights.",
                online=False,
                categories=("Focus",),
                reminder=None,
            )
    week.add(
        "payday",
        "Payday",
        day[4],
        0,
        24 * 60,
        organizer=OWNER,
        online=False,
        categories=("Personal",),
        show_as="free",
        all_day=True,
        reminder=18 * 60,
    )
    vendor = PARTNERS["litwareinc.com"][1]
    week.add(
        "declined-demo",
        "Vendor demo: Proseware scheduling",
        day[2],
        15 * 60,
        30,
        organizer=(vendor[0], f"{vendor[1]}@litwareinc.com"),
        attendees=[OWNER],
        body="Product demo.",
        response={"response": "declined", "time": "2026-10-02T10:00:00Z"},
        reminder=None,
    )
    week.add(
        "cancelled-council",
        "Canceled: Architecture council",
        day[3],
        10 * 60,
        60,
        organizer=week.rng.choice(COLLEAGUES),
        attendees=[OWNER, *week.colleagues(4)],
        body="This meeting was canceled.",
        cancelled=True,
        reminder=None,
    )
    for offset, label in ((-7, "before"), (7, "after")):
        for index, template in enumerate(week.rng.sample(MEETINGS + ALWAYS, 6)):
            target = day[week.rng.randrange(5)] + timedelta(days=offset)
            week.meeting(template, f"{label}/{index}", target)
    span = window(monday)
    reminders = {}
    for event in week.events.values():
        if event["isCancelled"] or not event["isReminderOn"] or event["type"] == "seriesMaster":
            continue
        start = datetime.strptime(event["start"]["dateTime"][:19], "%Y-%m-%dT%H:%M:%S")
        fire = start - timedelta(minutes=event["reminderMinutesBeforeStart"])
        reminders[event["id"]] = {
            "eventId": event["id"],
            "changeKey": event["changeKey"],
            "eventSubject": event["subject"],
            "eventStartTime": dict(event["start"]),
            "eventEndTime": dict(event["end"]),
            "eventLocation": {
                "displayName": event["location"]["displayName"],
                "locationType": event["location"]["locationType"],
            },
            "eventWebLink": event["webLink"],
            "reminderFireTime": {"dateTime": graph_time(fire), "timeZone": TIME_ZONE},
        }
    data = {
        "mailbox": {
            "displayName": OWNER[0],
            "address": OWNER[1],
            "mailboxSettings": {
                "timeZone": TIME_ZONE,
                "automaticRepliesSetting": {
                    "status": "disabled",
                    "externalAudience": "all",
                    "scheduledStartDateTime": {
                        "dateTime": span["startDateTime"],
                        "timeZone": TIME_ZONE,
                    },
                    "scheduledEndDateTime": {
                        "dateTime": span["endDateTime"],
                        "timeZone": TIME_ZONE,
                    },
                    "internalReplyMessage": "",
                    "externalReplyMessage": "",
                },
            },
        },
        "events": week.events,
        "reminders": reminders,
        "sent_items": [],
        "deleted_items": {},
        "phase": 0,
        "cursor": 0,
        "plan": None,
        "review_audits": [],
    }
    return data, anchors
