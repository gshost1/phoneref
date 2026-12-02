"""Stateful Python iPhone simulator package."""

from phoneref.sim.simulator import iPhoneSimulator
from phoneref.sim.state import (
    Alarm,
    CalendarEvent,
    Contact,
    EmailMessage,
    MessageItem,
    MessageThread,
    Note,
    PhoneState,
    Reminder,
    SettingsState,
    TimerState,
    default_phone_state,
)

__all__ = [
    "Alarm",
    "CalendarEvent",
    "Contact",
    "EmailMessage",
    "MessageItem",
    "MessageThread",
    "Note",
    "PhoneState",
    "Reminder",
    "SettingsState",
    "TimerState",
    "default_phone_state",
    "iPhoneSimulator",
]
