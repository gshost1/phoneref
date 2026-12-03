"""End-to-end tests for the stateful Python iPhone simulator (7 core apps + held-out Clock)."""

from __future__ import annotations

import unittest

from phoneref.backend import BackendError
from phoneref.sim.simulator import iPhoneSimulator
from phoneref.sim.state import Contact, default_phone_state


def _find_ref(snap, substring: str, *, kind: str | None = None) -> str:
    sub = substring.lower()
    for ref, el in snap.refs.items():
        if kind and el.kind != kind:
            continue
        if sub in el.label.lower():
            return ref
    raise AssertionError(f"Could not find {substring!r} (kind={kind}) in:\n{snap.text}")


class TestiPhoneSimulator(unittest.TestCase):
    def test_home_and_messages_reply(self) -> None:
        sim = iPhoneSimulator()
        home = sim.snapshot()
        self.assertIn('Icon "Messages"', home.text)
        self.assertIn("2 unread messages", home.text)

        snap = sim.tap(_find_ref(home, "Messages"))
        self.assertEqual(snap.screen, "messages_list")
        snap = sim.tap(_find_ref(snap, "Maya Lin"))
        self.assertEqual(snap.screen, "messages_thread")
        snap = sim.type_text(_find_ref(snap, "Message", kind="TextField"), "Yes, see you at 10:30!")
        snap = sim.tap(_find_ref(snap, "Send", kind="Button"))
        self.assertEqual(sim.state.messages[0].messages[-1].sender, "me")
        self.assertIn("10:30", sim.state.messages[0].messages[-1].text)
        self.assertEqual(sim.state.messages[0].unread, 0)

    def test_mail_compose_and_delete(self) -> None:
        sim = iPhoneSimulator()
        snap = sim.open_app("Mail")
        snap = sim.tap(_find_ref(snap, "Compose"))
        # Real Mail compose: To:/Subject: are TextViews, the body is a TextField.
        snap = sim.type_text(_find_ref(snap, "To:", kind="TextView"), "sam.patel@example.com")
        snap = sim.type_text(_find_ref(snap, "Subject:", kind="TextView"), "Gate code")
        snap = sim.type_text(_find_ref(snap, "Message Body", kind="TextField"), "Got it: 4829")
        snap = sim.tap(_find_ref(snap, "Send", kind="Button"))
        sent = [m for m in sim.state.emails if m.folder == "Sent"]
        self.assertEqual(len(sent), 1)
        self.assertEqual(sent[0].recipient, "sam.patel@example.com")
        self.assertIn("4829", sent[0].body)

    def test_calendar_create_and_delete_event(self) -> None:
        sim = iPhoneSimulator()
        snap = sim.open_app("Calendar")
        snap = sim.tap(_find_ref(snap, "Add"))
        snap = sim.type_text(_find_ref(snap, "Title"), "Design Review")
        snap = sim.type_text(_find_ref(snap, "Date"), "2026-12-04", clear=True)
        snap = sim.type_text(_find_ref(snap, "Starts"), "14:00", clear=True)
        snap = sim.type_text(_find_ref(snap, "Ends"), "15:00", clear=True)
        snap = sim.type_text(_find_ref(snap, "Location"), "Room 3B")
        snap = sim.tap(_find_ref(snap, "Done"))
        self.assertTrue(any(e.title == "Design Review" and e.start_time == "14:00" for e in sim.state.calendar_events))

        # Delete the created event: month grid -> day -> event
        snap = sim.tap(_find_ref(snap, "December 4"))
        snap = sim.tap(_find_ref(snap, "Design Review"))
        snap = sim.tap(_find_ref(snap, "Delete Event"))
        self.assertTrue(any(e.title == "Design Review" for e in sim.state.calendar_events))  # confirm sheet first
        snap = sim.tap(_find_ref(snap, "Delete Event"))
        self.assertFalse(any(e.title == "Design Review" for e in sim.state.calendar_events))

    def test_contacts_create_and_scroll(self) -> None:
        state = default_phone_state()
        for i in range(20):
            state.contacts.append(Contact(id=f"extra-{i}", first_name=f"User{i}", last_name="Test"))
        sim = iPhoneSimulator(state)
        snap = sim.open_app("Contacts")
        self.assertTrue(snap.scroll_hint)
        snap2 = sim.swipe("up")
        self.assertNotEqual(snap.text, snap2.text)

        snap = sim.tap(_find_ref(snap2, "Add"))
        snap = sim.type_text(_find_ref(snap, "First name"), "Jordan")
        snap = sim.type_text(_find_ref(snap, "Last name"), "Kim")
        snap = sim.type_text(_find_ref(snap, "Phone"), "+1-555-0199")
        snap = sim.tap(_find_ref(snap, "Done"))
        self.assertTrue(any(c.full_name == "Jordan Kim" and c.phone == "+1-555-0199" for c in sim.state.contacts))

    def test_notes_and_reminders(self) -> None:
        sim = iPhoneSimulator()
        snap = sim.open_app("Notes")
        snap = sim.tap(_find_ref(snap, "New Note"))
        snap = sim.type_text(_find_ref(snap, "Title"), "Flight Info")
        snap = sim.type_text(_find_ref(snap, "Body"), "Code ZX94QT")
        sim.tap(_find_ref(snap, "Done"))
        self.assertTrue(any(n.title == "Flight Info" and "ZX94QT" in n.body for n in sim.state.notes))

        snap = sim.open_app("Reminders")
        snap = sim.tap(_find_ref(snap, "New Reminder"))
        snap = sim.type_text(_find_ref(snap, "Title"), "Call dentist")
        snap = sim.type_text(_find_ref(snap, "Date"), "2026-12-03")
        snap = sim.type_text(_find_ref(snap, "Time"), "10:00")
        snap = sim.tap(_find_ref(snap, "Urgent", kind="Switch"))
        sim.tap(_find_ref(snap, "Done"))
        rem = next(r for r in sim.state.reminders if r.title == "Call dentist")
        self.assertTrue(rem.urgent)
        self.assertEqual(rem.due_date, "2026-12-03")

    def test_settings_subscreens_and_back(self) -> None:
        sim = iPhoneSimulator()
        snap = sim.open_app("Settings")
        snap = sim.tap(_find_ref(snap, "Airplane Mode", kind="Switch"))
        self.assertTrue(sim.state.settings.airplane_mode)

        snap = sim.tap(_find_ref(snap, "Wi-Fi"))
        snap = sim.tap(_find_ref(snap, "OfficeNet-5G"))
        self.assertEqual(sim.state.settings.wifi_network, "OfficeNet-5G")
        snap = sim.back()
        self.assertEqual(snap.screen, "settings_main")

        snap = sim.tap(_find_ref(snap, "Battery"))
        snap = sim.tap(_find_ref(snap, "Low Power Mode", kind="Switch"))
        self.assertTrue(sim.state.settings.low_power_mode)

        snap = sim.home()
        self.assertEqual(snap.screen, "home")

    def test_held_out_clock_app_and_compact_alt_layout(self) -> None:
        sim = iPhoneSimulator(layout="compact_alt")
        snap = sim.open_app("Clock")
        self.assertIn('Button "New Alarm"', snap.text)  # compact_alt label
        snap = sim.tap(_find_ref(snap, "08:30", kind="Switch"))
        self.assertTrue(any(a.time == "08:30" and a.enabled for a in sim.state.alarms))

        snap = sim.tap(_find_ref(snap, "New Alarm"))
        snap = sim.type_text(_find_ref(snap, "Time"), "06:45", clear=True)
        snap = sim.type_text(_find_ref(snap, "Label"), "Flight", clear=True)
        snap = sim.tap(_find_ref(snap, "Done"))  # compact_alt uses Done instead of Save
        self.assertTrue(any(a.time == "06:45" and a.label == "Flight" and a.enabled for a in sim.state.alarms))

        snap = sim.tap(_find_ref(snap, "Timers"))
        snap = sim.type_text(_find_ref(snap, "Minutes"), "15", clear=True)
        snap = sim.tap(_find_ref(snap, "Start"))
        self.assertEqual(sim.state.timer.minutes, 15)
        self.assertTrue(sim.state.timer.running)

    def test_error_on_invalid_ref_or_non_input(self) -> None:
        sim = iPhoneSimulator()
        snap = sim.open_app("Settings")
        with self.assertRaises(BackendError):
            sim.tap("@e999")
        with self.assertRaises(BackendError):
            sim.type_text(_find_ref(snap, "Wi-Fi"), "nope")


if __name__ == "__main__":
    unittest.main()
