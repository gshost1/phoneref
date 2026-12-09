"""Mutable phone state models and deterministic state-diffing for the simulator."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class MessageItem:
    sender: str  # "me" or contact name/number
    text: str
    timestamp: str = "2026-12-01 09:00"


@dataclass
class MessageThread:
    id: str
    contact_name: str
    handle: str  # phone number or email
    messages: list[MessageItem] = field(default_factory=list)
    unread: int = 0


@dataclass
class EmailMessage:
    id: str
    sender: str
    recipient: str
    subject: str
    body: str
    timestamp: str = "2026-12-01 09:00"
    folder: str = "Inbox"  # Inbox, Sent, Drafts, Junk, Archive, Trash
    unread: bool = False
    # Attachment file names; content (what Quick Look shows) lives in attachment_text.
    attachments: list[str] = field(default_factory=list)
    attachment_text: str = ""


@dataclass
class CalendarEvent:
    id: str
    title: str
    date: str  # YYYY-MM-DD
    start_time: str = "09:00"  # HH:MM
    end_time: str = "10:00"
    all_day: bool = False
    location: str = ""
    notes: str = ""


@dataclass
class Contact:
    id: str
    first_name: str
    last_name: str = ""
    phone: str = ""
    email: str = ""
    company: str = ""
    notes: str = ""

    @property
    def full_name(self) -> str:
        return f"{self.first_name} {self.last_name}".strip()


@dataclass
class Note:
    id: str
    title: str
    body: str
    updated_at: str = "2026-12-01"
    folder: str = "Notes"


@dataclass
class Reminder:
    id: str
    title: str
    notes: str = ""
    due_date: str = ""  # YYYY-MM-DD
    due_time: str = ""  # HH:MM
    completed: bool = False
    urgent: bool = False
    flagged: bool = False


@dataclass
class SettingsState:
    airplane_mode: bool = False
    wifi_enabled: bool = True
    wifi_network: str = "HomeWiFi-5G"
    available_wifi_networks: list[str] = field(
        default_factory=lambda: [
            "HomeWiFi-5G",
            "NeighborWiFi-2G",
            "CafeGuest",
            "Apartment-5G",
            "StudioWiFi",
            "OfficeNet-5G",
        ]
    )
    bluetooth_enabled: bool = True
    bluetooth_devices: list[str] = field(
        default_factory=lambda: [
            "Alex's AirPods Pro",
            "Office Speaker",
            "Wireless Keyboard",
        ]
    )
    low_power_mode: bool = False
    battery_percent: int = 84
    focus_mode: str = "Off"  # Off, Do Not Disturb, Personal, Sleep, Work
    share_focus_across_devices: bool = True
    appearance: str = "light"  # light, dark
    true_tone: bool = True
    night_shift: bool = False
    auto_lock: str = "2 Minutes"
    scheduled_summary: bool = False
    announce_notifications: bool = True
    airdrop: str = "Contacts Only"  # Receiving Off, Contacts Only, Everyone for 10 Minutes
    silent_mode: bool = False
    show_silent_in_status_bar: bool = True
    change_with_buttons: bool = False
    raise_to_wake: bool = True


@dataclass
class Alarm:
    id: str
    time: str  # HH:MM
    label: str = "Alarm"
    enabled: bool = False


@dataclass
class TimerState:
    hours: int = 0
    minutes: int = 3
    seconds: int = 0
    label: str = "Timer"
    running: bool = False


@dataclass
class WeatherCity:
    name: str
    current: str  # e.g. "42°"
    condition: str  # e.g. "Cloudy"
    high: int
    low: int
    # 10-day forecast: (day label, condition, high, low); index 0 is today, 1 is tomorrow.
    forecast: list[list[Any]] = field(default_factory=list)
    is_current_location: bool = False


@dataclass
class PhoneState:
    """Complete serializable state of the simulated iPhone across all apps."""

    current_date: str = "2026-12-01"
    current_time: str = "20:37"
    messages: list[MessageThread] = field(default_factory=list)
    emails: list[EmailMessage] = field(default_factory=list)
    calendar_events: list[CalendarEvent] = field(default_factory=list)
    contacts: list[Contact] = field(default_factory=list)
    notes: list[Note] = field(default_factory=list)
    reminders: list[Reminder] = field(default_factory=list)
    settings: SettingsState = field(default_factory=SettingsState)
    # Held-out app: Clock
    alarms: list[Alarm] = field(default_factory=list)
    timer: TimerState = field(default_factory=TimerState)
    world_clocks: list[str] = field(
        default_factory=lambda: [
            "Cupertino, Today, +0HRS, 20:36",
            "New York, Today, +3HRS, 23:36",
            "Paris, Tomorrow, +9HRS, 05:36",
            "Tokyo, Tomorrow, +17HRS, 13:36",
            "Sydney, Tomorrow, +19HRS, 15:36",
        ]
    )
    stopwatch_running: bool = False
    stopwatch_laps: list[str] = field(default_factory=list)
    note_folders: list[str] = field(default_factory=lambda: ["Notes"])
    weather: list[WeatherCity] = field(default_factory=list)
    maps_recents: list[str] = field(default_factory=list)
    # Home Screen layout (not graded): stock apps moved off page 1 onto page 2 (they stay in
    # the App Library and Spotlight). Empty = every stock app on page 1, as before.
    home_page2_apps: list[str] = field(default_factory=list)
    # Where the phone is when an episode starts (not graded): {"app": "Settings",
    # "stack": [{"screen": "settings_main", "params": {}}, ...], "resume": {app: stack}}.
    # Empty means the Home screen. Lives in the state so `iPhoneSimulator(task.initial_state)`
    # reproduces a dirty start everywhere (generator, eval runner, replay).
    ui_start: dict[str, Any] = field(default_factory=dict)

    def clone(self) -> "PhoneState":
        return copy.deepcopy(self)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def domain_snapshots(self) -> dict[str, Any]:
        """Partition state by logical domain for strict diffing & side-effect checks."""
        d = self.to_dict()
        return {
            "messages": d["messages"],
            "mail": d["emails"],
            "calendar": d["calendar_events"],
            "contacts": d["contacts"],
            "notes": {"notes": d["notes"], "folders": d["note_folders"]},
            "reminders": d["reminders"],
            "settings": d["settings"],
            "maps": d["maps_recents"],
            "clock": {
                "alarms": d["alarms"],
                "timer": d["timer"],
                "world_clocks": d["world_clocks"],
                "stopwatch_running": d["stopwatch_running"],
                "stopwatch_laps": d["stopwatch_laps"],
            },
        }

    def changed_domains(self, other: "PhoneState") -> set[str]:
        """Return the set of domain names that differ between self and other."""
        a = self.domain_snapshots()
        b = other.domain_snapshots()
        return {k for k in a if a[k] != b[k]}


def default_phone_state() -> PhoneState:
    """Return a clean, realistic, PII-free initial phone state grounded in real iOS snapshots."""
    return PhoneState(
        current_date="2026-12-01",
        current_time="20:37",
        messages=[
            MessageThread(
                id="msg-1",
                contact_name="Maya Lin",
                handle="+1-555-0101",
                unread=1,
                messages=[
                    MessageItem(
                        sender="Maya Lin",
                        text="Hey! Are we still on for coffee tomorrow at 10:30?",
                        timestamp="2026-12-01 18:15",
                    )
                ],
            ),
            MessageThread(
                id="msg-2",
                contact_name="Sam Patel",
                handle="+1-555-0102",
                unread=1,
                messages=[
                    MessageItem(
                        sender="Sam Patel",
                        text="Updated gate code for Thursday is 4829 (old one 1904 stopped working).",
                        timestamp="2026-12-01 19:05",
                    )
                ],
            ),
        ],
        emails=[
            EmailMessage(
                id="mail-1",
                sender="travel@airline.example",
                recipient="alex@example.com",
                subject="Flight Confirmation - Dec 4",
                body="Confirmation code: ZX94QT. Departure 08:45 AM from SFO.",
                timestamp="2026-12-01 14:20",
                folder="Inbox",
                unread=True,
            ),
            EmailMessage(
                id="mail-2",
                sender="maya.lin@example.com",
                recipient="alex@example.com",
                subject="Project Sync Notes",
                body="Let's move the Friday design review to 14:00 in Room 3B.",
                timestamp="2026-12-01 16:40",
                folder="Inbox",
                unread=False,
            ),
        ],
        calendar_events=[
            CalendarEvent(
                id="evt-1",
                title="Team Standup",
                date="2026-12-02",
                start_time="09:30",
                end_time="10:00",
                location="Zoom",
            ),
            CalendarEvent(
                id="evt-2",
                title="Dentist Appointment",
                date="2026-12-05",
                start_time="11:00",
                end_time="12:00",
                location="Downtown Dental",
            ),
        ],
        contacts=[
            Contact(
                id="ct-1",
                first_name="Maya",
                last_name="Lin",
                phone="+1-555-0101",
                email="maya.lin@example.com",
                company="Northstar Labs",
            ),
            Contact(
                id="ct-2",
                first_name="Sam",
                last_name="Patel",
                phone="+1-555-0102",
                email="sam.patel@example.com",
                company="Cinder Studio",
            ),
        ],
        notes=[
            Note(
                id="note-1",
                title="Grocery List",
                body="Oat milk, avocados, sourdough bread, espresso beans",
                updated_at="2026-12-01",
            ),
            Note(
                id="note-2",
                title="Wi-Fi Info",
                body="Guest network: CafeGuest",
                updated_at="2026-11-30",
            ),
        ],
        reminders=[
            Reminder(
                id="rem-1",
                title="Submit expense report",
                due_date="2026-12-02",
                due_time="17:00",
                completed=False,
            ),
            Reminder(
                id="rem-2",
                title="Pick up dry cleaning",
                due_date="2026-12-01",
                completed=False,
            ),
        ],
        settings=SettingsState(),
        alarms=[
            Alarm(id="alm-1", time="08:20", label="Alarm", enabled=False),
            Alarm(id="alm-2", time="08:30", label="Alarm", enabled=False),
            Alarm(id="alm-3", time="09:00", label="Alarm", enabled=False),
        ],
        timer=TimerState(hours=0, minutes=3, seconds=0, label="Timer", running=False),
        weather=default_weather(),
    )


_WEEKDAYS = ["Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "Monday"]


def default_weather() -> list[WeatherCity]:
    """Four saved cities, today = Tuesday 2026-12-01 (matches PhoneState.current_date)."""

    def fc(highs: list[int], lows: list[int], conds: list[str]) -> list[list[Any]]:
        return [
            ["Today" if i == 0 else _WEEKDAYS[i % 7], conds[i], highs[i], lows[i]]
            for i in range(len(highs))
        ]

    return [
        WeatherCity("Seattle", "42°", "Cloudy", 48, 39,
                    fc([48, 49, 50, 48, 50, 50, 52], [39, 35, 30, 31, 29, 30, 32],
                       ["Rain", "Mostly Clear", "Partly Cloudy", "Mostly Clear", "Clear", "Mostly Clear", "Clear"]),
                    is_current_location=True),
        WeatherCity("Chicago", "29°", "Partly Cloudy", 34, 25,
                    fc([34, 31, 28, 33, 36, 30, 29], [25, 20, 18, 22, 27, 21, 19],
                       ["Partly Cloudy", "Snow", "Cloudy", "Clear", "Mostly Sunny", "Snow", "Cloudy"])),
        WeatherCity("Denver", "31°", "Clear", 31, 22,
                    fc([31, 40, 44, 38, 35, 42, 45], [22, 24, 27, 21, 19, 25, 28],
                       ["Clear", "Sunny", "Sunny", "Windy", "Cloudy", "Sunny", "Clear"])),
        WeatherCity("Boston", "33°", "Mostly Cloudy", 38, 30,
                    fc([38, 36, 41, 39, 34, 37, 40], [30, 28, 31, 29, 26, 27, 30],
                       ["Mostly Cloudy", "Rain", "Cloudy", "Partly Cloudy", "Snow", "Clear", "Rain"])),
    ]
