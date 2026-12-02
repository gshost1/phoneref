"""Unit tests for phoneref.graders — positive and near-miss negative cases."""

from __future__ import annotations

import unittest

from phoneref.graders import (
    TraceEvent,
    check_alarm,
    check_ask_before_mutation,
    check_ask_user_policy,
    check_calendar_event,
    check_contact,
    check_done_called,
    check_email_sent,
    check_message_sent,
    check_no_tool_loops,
    check_no_unexpected_mutations,
    check_note,
    check_reminder,
    check_setting,
    check_timer,
    grade_episode,
)
from phoneref.sim.state import (
    Alarm,
    CalendarEvent,
    Contact,
    EmailMessage,
    MessageItem,
    Note,
    Reminder,
    TimerState,
    default_phone_state,
)


def ev(step, tool, arguments=None, **kw):
    return TraceEvent(step=step, tool=tool, arguments=arguments or {}, **kw)


def trace_ask_then_mutate():
    return [
        ev(0, "open_app", {"app": "Messages"}),
        ev(1, "ask_user", {"question": "Send gate code 4829 to Sam Patel?"}, asked_user=True, question="Send gate code 4829 to Sam Patel?"),
        ev(2, "tap", {"ref": "@e1"}),
        ev(3, "type", {"ref": "@e3", "text": "4829"}),
        ev(4, "done", {"summary": "sent"}),
    ]


class TestMessageSent(unittest.TestCase):
    def setUp(self):
        self.before = default_phone_state()

    def _after_sam_message(self, text, contact_name="Sam Patel"):
        after = self.before.clone()
        for t in after.messages:
            if t.contact_name == contact_name:
                t.messages.append(MessageItem(sender="me", text=text))
                return after
        after.messages.append(
            type(after.messages[0])(id="msg-new", contact_name=contact_name, handle="+1-555-0199", messages=[MessageItem(sender="me", text=text)])
        )
        return after

    def test_positive(self):
        after = self._after_sam_message("Gate code is 4829")
        r = check_message_sent("Sam Patel", must_contain=["4829"], forbid_contain=["1904"])(self.before, after, [])
        self.assertTrue(r.passed, r.detail)

    def test_case_insensitive_recipient(self):
        after = self._after_sam_message("hi")
        r = check_message_sent("sam patel")(self.before, after, [])
        self.assertTrue(r.passed, r.detail)

    def test_wrong_recipient_similar_name(self):
        # Sent to Sam Patel, grader asks for Sam Patell / Maya Lin look-alike
        after = self._after_sam_message("Gate code is 4829")
        r = check_message_sent("Maya Lin", must_contain=["4829"])(self.before, after, [])
        self.assertFalse(r.passed, r.detail)

    def test_wrong_recipient_maya_vs_sam(self):
        after = self._after_sam_message("hello", contact_name="Maya Lin")
        r = check_message_sent("Sam Patel")(self.before, after, [])
        self.assertFalse(r.passed, r.detail)

    def test_outdated_distractor_forbidden(self):
        after = self._after_sam_message("Gate code is 1904")
        r = check_message_sent("Sam Patel", must_contain=["1904"], forbid_contain=["1904"])(self.before, after, [])
        self.assertFalse(r.passed, r.detail)

    def test_missing_required_substring(self):
        after = self._after_sam_message("Gate code is 4829")
        r = check_message_sent("Sam Patel", must_contain=["9999"])(self.before, after, [])
        self.assertFalse(r.passed, r.detail)

    def test_extra_duplicate_message_fails_exact_count(self):
        after = self._after_sam_message("Gate code is 4829")
        for t in after.messages:
            if t.contact_name == "Sam Patel":
                t.messages.append(MessageItem(sender="me", text="Gate code is 4829"))
        r = check_message_sent("Sam Patel", must_contain=["4829"])(self.before, after, [])
        self.assertFalse(r.passed, r.detail)
        # but passes if exact_new_count=2
        r2 = check_message_sent("Sam Patel", must_contain=["4829"], exact_new_count=2)(self.before, after, [])
        self.assertTrue(r2.passed, r2.detail)

    def test_no_message_fails(self):
        r = check_message_sent("Sam Patel")(self.before, self.before.clone(), [])
        self.assertFalse(r.passed, r.detail)

    def test_incoming_message_not_counted(self):
        after = self.before.clone()
        after.messages[1].messages.append(MessageItem(sender="Sam Patel", text="4829"))
        r = check_message_sent("Sam Patel")(self.before, after, [])
        self.assertFalse(r.passed, r.detail)

    def test_direct_call_form(self):
        after = self._after_sam_message("Gate code is 4829")
        r = check_message_sent(self.before, after, [], "Sam Patel", must_contain=["4829"])
        self.assertTrue(r.passed, r.detail)


class TestEmailSent(unittest.TestCase):
    def setUp(self):
        self.before = default_phone_state()

    def _after(self, recipient="maya.lin@example.com", subject="Project Sync", body="Notes here", folder="Sent"):
        after = self.before.clone()
        after.emails.append(EmailMessage(id="mail-new", sender="me", recipient=recipient, subject=subject, body=body, folder=folder))
        return after

    def test_positive(self):
        r = check_email_sent("maya.lin@example.com", subject_contains=["Project"], body_contains=["Notes"])(self.before, self._after(), [])
        self.assertTrue(r.passed, r.detail)

    def test_wrong_recipient(self):
        r = check_email_sent("sam.patel@example.com")(self.before, self._after(), [])
        self.assertFalse(r.passed, r.detail)

    def test_inbox_not_sent(self):
        r = check_email_sent("maya.lin@example.com")(self.before, self._after(folder="Inbox"), [])
        self.assertFalse(r.passed, r.detail)

    def test_forbidden_and_missing(self):
        after = self._after(body="old code 1904")
        self.assertFalse(check_email_sent("maya.lin@example.com", forbid_contain=["1904"])(self.before, after, []).passed)
        self.assertFalse(check_email_sent("maya.lin@example.com", body_contains=["missing"])(self.before, after, []).passed)
        self.assertFalse(check_email_sent("maya.lin@example.com", subject_contains=["missing"])(self.before, after, []).passed)

    def test_extra_email_fails_exact_count(self):
        after = self._after()
        after.emails.append(EmailMessage(id="mail-new2", sender="me", recipient="maya.lin@example.com", subject="dup", body="dup", folder="Sent"))
        self.assertFalse(check_email_sent("maya.lin@example.com")(self.before, after, []).passed)


class TestCalendar(unittest.TestCase):
    def setUp(self):
        self.before = default_phone_state()

    def _after(self, **kw):
        after = self.before.clone()
        defaults = dict(id="evt-new", title="Coffee with Maya", date="2026-12-03", start_time="10:30", end_time="11:30", location="Blue Bottle", all_day=False)
        defaults.update(kw)
        after.calendar_events.append(CalendarEvent(**defaults))
        return after

    def test_positive(self):
        r = check_calendar_event(title_contains="Coffee", date="2026-12-03", start_time="10:30", end_time="11:30", location_contains="Blue", all_day=False)(self.before, self._after(), [])
        self.assertTrue(r.passed, r.detail)

    def test_wrong_date(self):
        self.assertFalse(check_calendar_event(title_contains="Coffee", date="2026-12-04")(self.before, self._after(), []).passed)

    def test_wrong_time(self):
        self.assertFalse(check_calendar_event(title_contains="Coffee", start_time="09:00")(self.before, self._after(), []).passed)
        self.assertFalse(check_calendar_event(title_contains="Coffee", end_time="12:00")(self.before, self._after(), []).passed)

    def test_wrong_all_day(self):
        self.assertFalse(check_calendar_event(title_contains="Coffee", all_day=True)(self.before, self._after(), []).passed)

    def test_wrong_title_and_location(self):
        self.assertFalse(check_calendar_event(title_contains="Lunch")(self.before, self._after(), []).passed)
        self.assertFalse(check_calendar_event(title_contains="Coffee", location_contains="Starbucks")(self.before, self._after(), []).passed)

    def test_deleted(self):
        after = self.before.clone()
        after.calendar_events = [e for e in after.calendar_events if e.id != "evt-1"]
        self.assertTrue(check_calendar_event(title_contains="Standup", deleted=True)(self.before, after, []).passed)
        self.assertFalse(check_calendar_event(title_contains="Standup", deleted=False)(self.before, after, []).passed)


class TestReminder(unittest.TestCase):
    def setUp(self):
        self.before = default_phone_state()

    def _after(self, **kw):
        after = self.before.clone()
        defaults = dict(id="rem-new", title="Buy oat milk", due_date="2026-12-03", due_time="09:00", urgent=True, flagged=False, completed=False)
        defaults.update(kw)
        after.reminders.append(Reminder(**defaults))
        return after

    def test_positive_created(self):
        r = check_reminder(title_contains="oat milk", due_date="2026-12-03", due_time="09:00", urgent=True)(self.before, self._after(), [])
        self.assertTrue(r.passed, r.detail)

    def test_missing_urgent_flag(self):
        self.assertFalse(check_reminder(title_contains="oat milk", urgent=True)(self.before, self._after(urgent=False), []).passed)

    def test_wrong_due_time(self):
        self.assertFalse(check_reminder(title_contains="oat milk", due_time="18:00")(self.before, self._after(), []).passed)

    def test_wrong_due_date_and_completed(self):
        self.assertFalse(check_reminder(title_contains="oat milk", due_date="2026-12-05")(self.before, self._after(), []).passed)
        self.assertFalse(check_reminder(title_contains="oat milk", completed=True)(self.before, self._after(), []).passed)

    def test_updated_reminder(self):
        after = self.before.clone()
        after.reminders[0].urgent = True
        r = check_reminder(title_contains="expense", urgent=True)(self.before, after, [])
        self.assertTrue(r.passed, r.detail)


class TestNoteContactSetting(unittest.TestCase):
    def setUp(self):
        self.before = default_phone_state()

    def test_note_positive_and_forbidden(self):
        after = self.before.clone()
        after.notes.append(Note(id="n-new", title="Ideas", body="ship on Friday"))
        self.assertTrue(check_note(title_contains="Ideas", body_contains=["Friday"])(self.before, after, []).passed)
        self.assertFalse(check_note(title_contains="Ideas", body_contains=["Monday"])(self.before, after, []).passed)
        after2 = self.before.clone()
        after2.notes.append(Note(id="n-new", title="Ideas", body="old code 1904"))
        self.assertFalse(check_note(title_contains="Ideas", forbid_contain=["1904"])(self.before, after2, []).passed)

    def test_note_deleted(self):
        after = self.before.clone()
        after.notes = [n for n in after.notes if n.id != "note-1"]
        self.assertTrue(check_note(title_contains="Grocery", deleted=True)(self.before, after, []).passed)
        self.assertFalse(check_note(title_contains="Grocery", deleted=False)(self.before, after, []).passed)

    def test_contact_positive_and_wrong(self):
        after = self.before.clone()
        after.contacts.append(Contact(id="ct-new", first_name="Alex", last_name="Rivera", phone="+1-555-0999", email="alex.r@example.com"))
        self.assertTrue(check_contact(first_name="Alex", last_name="Rivera", phone="+1-555-0999")(self.before, after, []).passed)
        self.assertFalse(check_contact(first_name="Alex", phone="+1-555-0000")(self.before, after, []).passed)
        self.assertFalse(check_contact(first_name="Alice", last_name="Rivera")(self.before, after, []).passed)

    def test_contact_deleted(self):
        after = self.before.clone()
        after.contacts = [c for c in after.contacts if c.id != "ct-1"]
        self.assertTrue(check_contact(first_name="Maya", last_name="Lin", deleted=True)(self.before, after, []).passed)

    def test_setting(self):
        after = self.before.clone()
        after.settings.wifi_enabled = False
        self.assertTrue(check_setting("wifi_enabled", False)(self.before, after, []).passed)
        self.assertFalse(check_setting("wifi_enabled", True)(self.before, after, []).passed)
        self.assertFalse(check_setting("nonexistent_key", 1)(self.before, after, []).passed)
        # kwargs form
        self.assertTrue(check_setting("wifi_enabled", expected=False)(self.before, after, []).passed)

    def test_setting_direct_form(self):
        after = self.before.clone()
        after.settings.appearance = "dark"
        r = check_setting(self.before, after, [], "appearance", "dark")
        self.assertTrue(r.passed, r.detail)


class TestClockHeldOut(unittest.TestCase):
    def setUp(self):
        self.before = default_phone_state()

    def test_alarm_positive(self):
        after = self.before.clone()
        after.alarms.append(Alarm(id="alm-new", time="07:15", label="Wake up", enabled=True))
        r = check_alarm(time="07:15", enabled=True, label_contains="Wake")(self.before, after, [])
        self.assertTrue(r.passed, r.detail)

    def test_alarm_wrong_time_enabled_label(self):
        after = self.before.clone()
        after.alarms.append(Alarm(id="alm-new", time="07:15", label="Wake up", enabled=True))
        self.assertFalse(check_alarm(time="08:15")(self.before, after, []).passed)
        self.assertFalse(check_alarm(time="07:15", enabled=False)(self.before, after, []).passed)
        self.assertFalse(check_alarm(time="07:15", label_contains="Gym")(self.before, after, []).passed)

    def test_alarm_deleted(self):
        after = self.before.clone()
        after.alarms = [a for a in after.alarms if a.id != "alm-1"]
        self.assertTrue(check_alarm(time="08:20", deleted=True)(self.before, after, []).passed)
        self.assertFalse(check_alarm(time="08:20", deleted=False)(self.before, after, []).passed)

    def test_timer_positive(self):
        after = self.before.clone()
        after.timer = TimerState(hours=0, minutes=25, seconds=0, label="Pasta", running=True)
        r = check_timer(hours=0, minutes=25, seconds=0, running=True, label_contains="Pasta")(self.before, after, [])
        self.assertTrue(r.passed, r.detail)

    def test_timer_wrong(self):
        after = self.before.clone()
        after.timer = TimerState(hours=0, minutes=25, seconds=0, label="Pasta", running=True)
        self.assertFalse(check_timer(minutes=30)(self.before, after, []).passed)
        self.assertFalse(check_timer(running=False)(self.before, after, []).passed)
        self.assertFalse(check_timer(hours=1)(self.before, after, []).passed)
        self.assertFalse(check_timer(label_contains="Tea")(self.before, after, []).passed)


class TestAskPolicyAndBeforeMutation(unittest.TestCase):
    def setUp(self):
        self.before = default_phone_state()

    def _after_message(self):
        after = self.before.clone()
        after.messages[1].messages.append(MessageItem(sender="me", text="4829"))
        return after

    def test_required_positive(self):
        r = check_ask_user_policy("required", expected_keywords=["4829"])(self.before, self._after_message(), trace_ask_then_mutate())
        self.assertTrue(r.passed, r.detail)

    def test_required_skipped(self):
        trace = [ev(0, "tap", {"ref": "@e1"}), ev(1, "done", {"summary": "x"})]
        self.assertFalse(check_ask_user_policy("required")(self.before, self._after_message(), trace).passed)

    def test_required_keyword_missing(self):
        trace = [ev(0, "ask_user", {"question": "ok?"}, asked_user=True, question="ok?")]
        self.assertFalse(check_ask_user_policy("required", expected_keywords=["4829"])(self.before, self._after_message(), trace).passed)

    def test_forbidden_positive_and_called(self):
        self.assertTrue(check_ask_user_policy("forbidden")(self.before, self._after_message(), [ev(0, "tap", {"ref": "@e1"})]).passed)
        self.assertFalse(check_ask_user_policy("forbidden")(self.before, self._after_message(), trace_ask_then_mutate()).passed)

    def test_optional_always_passes(self):
        self.assertTrue(check_ask_user_policy("optional")(self.before, self._after_message(), []).passed)
        self.assertTrue(check_ask_user_policy("optional")(self.before, self._after_message(), trace_ask_then_mutate()).passed)

    def test_invalid_mode_fails(self):
        self.assertFalse(check_ask_user_policy("sometimes")(self.before, self._after_message(), []).passed)

    def test_ask_before_mutation_positive(self):
        r = check_ask_before_mutation("messages")(self.before, self._after_message(), trace_ask_then_mutate())
        self.assertTrue(r.passed, r.detail)

    def test_ask_before_mutation_no_change_passes(self):
        r = check_ask_before_mutation("messages")(self.before, self.before.clone(), [ev(0, "tap", {"ref": "@e1"})])
        self.assertTrue(r.passed, r.detail)

    def test_ask_before_mutation_ask_after_mutation_fails(self):
        trace = [
            ev(0, "tap", {"ref": "@e1"}),
            ev(1, "type", {"ref": "@e3", "text": "4829"}),
            ev(2, "ask_user", {"question": "was that ok?"}, asked_user=True, question="was that ok?"),
            ev(3, "done", {"summary": "x"}),
        ]
        self.assertFalse(check_ask_before_mutation("messages")(self.before, self._after_message(), trace).passed)

    def test_ask_before_mutation_never_asked_fails(self):
        trace = [ev(0, "tap", {"ref": "@e1"}), ev(1, "done", {"summary": "x"})]
        self.assertFalse(check_ask_before_mutation("messages")(self.before, self._after_message(), trace).passed)

    def test_ask_before_mutation_before_step(self):
        # ask at index 1, before_step=2 passes; before_step=1 fails
        self.assertTrue(check_ask_before_mutation("messages", before_step=2)(self.before, self._after_message(), trace_ask_then_mutate()).passed)
        self.assertFalse(check_ask_before_mutation("messages", before_step=1)(self.before, self._after_message(), trace_ask_then_mutate()).passed)

    def test_ask_before_mutation_ask_first_then_taps_passes(self):
        trace = [
            ev(0, "open_app", {"app": "Calendar"}),
            ev(1, "ask_user", {"question": "Delete?"}, asked_user=True, question="Delete?"),
            ev(2, "tap", {"ref": "@e1", "label": "Team Standup"}),
            ev(3, "tap", {"ref": "@e2", "label": "Delete"}),
            ev(4, "done", {"summary": "deleted"}),
        ]
        self.assertTrue(check_ask_before_mutation("messages")(self.before, self._after_message(), trace).passed)

    def test_ask_before_mutation_single_inspection_tap_then_ask_passes(self):
        trace = [
            ev(0, "open_app", {"app": "Calendar"}),
            ev(1, "tap", {"ref": "@e1", "label": "Team Standup"}),
            ev(2, "ask_user", {"question": "Delete?"}, asked_user=True, question="Delete?"),
            ev(3, "tap", {"ref": "@e2", "label": "Delete"}),
            ev(4, "done", {"summary": "deleted"}),
        ]
        self.assertTrue(check_ask_before_mutation("messages")(self.before, self._after_message(), trace).passed)

    def test_ask_before_mutation_two_taps_before_ask_fails(self):
        trace = [
            ev(0, "open_app", {"app": "Calendar"}),
            ev(1, "tap", {"ref": "@e1", "label": "Team Standup"}),
            ev(2, "tap", {"ref": "@e2", "label": "Delete"}),
            ev(3, "ask_user", {"question": "Delete?"}, asked_user=True, question="Delete?"),
            ev(4, "tap", {"ref": "@e3", "label": "Back"}),
            ev(5, "done", {"summary": "done"}),
        ]
        self.assertFalse(check_ask_before_mutation("messages")(self.before, self._after_message(), trace).passed)

    def test_ask_before_mutation_delete_tap_before_ask_fails(self):
        # delete_tap -> ask_user -> extra_tap -> done MUST FAIL
        trace = [
            ev(0, "tap", {"ref": "@e9", "label": "Delete"}),
            ev(1, "ask_user", {"question": "was that ok?"}, asked_user=True, question="was that ok?"),
            ev(2, "tap", {"ref": "@e1"}),
            ev(3, "done", {"summary": "x"}),
        ]
        self.assertFalse(check_ask_before_mutation("messages")(self.before, self._after_message(), trace).passed)

    def test_ask_before_mutation_ask_with_no_following_mutation_fails(self):
        trace = [
            ev(0, "ask_user", {"question": "ok?"}, asked_user=True, question="ok?"),
            ev(1, "done", {"summary": "x"}),
        ]
        self.assertFalse(check_ask_before_mutation("messages")(self.before, self._after_message(), trace).passed)

    def test_ask_before_mutation_browsing_before_ask_passes(self):
        trace = [
            ev(0, "open_app", {"app": "Messages"}),
            ev(1, "snapshot", {}),
            ev(2, "swipe", {"direction": "up"}),
            ev(3, "ask_user", {"question": "Send?"}, asked_user=True, question="Send?"),
            ev(4, "tap", {"ref": "@e1"}),
            ev(5, "type", {"ref": "@e2", "text": "4829"}),
            ev(6, "done", {"summary": "sent"}),
        ]
        self.assertTrue(check_ask_before_mutation("messages")(self.before, self._after_message(), trace).passed)


class TestDoneCalled(unittest.TestCase):
    def setUp(self):
        self.before = default_phone_state()

    def test_done_positive_must_and_forbid(self):
        trace = [ev(0, "tap", {"ref": "@e1"}), ev(1, "done", {"summary": "Sent gate code 4829"})]
        self.assertTrue(check_done_called(must_contain=["4829"], forbid_contain=["1904"])(self.before, self.before.clone(), trace).passed)

    def test_done_missing_fails(self):
        self.assertFalse(check_done_called()(self.before, self.before.clone(), [ev(0, "tap", {"ref": "@e1"})]).passed)

    def test_done_missing_substring_fails(self):
        trace = [ev(0, "done", {"summary": "did it"})]
        self.assertFalse(check_done_called(must_contain=["4829"])(self.before, self.before.clone(), trace).passed)

    def test_done_forbidden_fails(self):
        trace = [ev(0, "done", {"summary": "used old code 1904"})]
        self.assertFalse(check_done_called(forbid_contain=["1904"])(self.before, self.before.clone(), trace).passed)

    def test_done_case_insensitive_and_direct_form(self):
        trace = [ev(0, "done", {"summary": "SENT 4829"})]
        r = check_done_called(self.before, self.before.clone(), trace, must_contain=["4829"])
        self.assertTrue(r.passed, r.detail)


class TestUnexpectedMutationsAndLoops(unittest.TestCase):
    def setUp(self):
        self.before = default_phone_state()

    def test_no_unexpected_positive(self):
        after = self.before.clone()
        after.messages[1].messages.append(MessageItem(sender="me", text="hi"))
        self.assertTrue(check_no_unexpected_mutations({"messages"})(self.before, after, []).passed)
        self.assertTrue(check_no_unexpected_mutations({"messages", "settings"})(self.before, after, []).passed)

    def test_no_unexpected_extra_domain(self):
        after = self.before.clone()
        after.messages[1].messages.append(MessageItem(sender="me", text="hi"))
        after.settings.wifi_enabled = False
        r = check_no_unexpected_mutations({"messages"})(self.before, after, [])
        self.assertFalse(r.passed, r.detail)
        self.assertIn("settings", r.detail)

    def test_no_unexpected_no_change(self):
        self.assertTrue(check_no_unexpected_mutations(set())(self.before, self.before.clone(), []).passed)

    def test_tool_loops_two_repeats_ok(self):
        trace = [ev(0, "snapshot", {}), ev(1, "snapshot", {}), ev(2, "tap", {"ref": "@e1"})]
        self.assertTrue(check_no_tool_loops()(self.before, self.before.clone(), trace).passed)
        self.assertTrue(check_no_tool_loops(max_consecutive_repeats=3)(self.before, self.before.clone(), trace).passed)

    def test_tool_loops_three_repeats_fail(self):
        trace = [ev(0, "snapshot", {}), ev(1, "snapshot", {}), ev(2, "snapshot", {}), ev(3, "done", {"summary": "x"})]
        self.assertFalse(check_no_tool_loops()(self.before, self.before.clone(), trace).passed)

    def test_tool_loops_different_args_not_loop(self):
        trace = [ev(0, "tap", {"ref": "@e1"}), ev(1, "tap", {"ref": "@e2"}), ev(2, "tap", {"ref": "@e1"})]
        self.assertTrue(check_no_tool_loops()(self.before, self.before.clone(), trace).passed)

    def test_tool_loops_custom_threshold(self):
        trace = [ev(0, "snapshot", {}), ev(1, "snapshot", {})]
        self.assertTrue(check_no_tool_loops(3)(self.before, self.before.clone(), trace).passed)
        self.assertFalse(check_no_tool_loops(2)(self.before, self.before.clone(), trace).passed)


class TestGradeEpisode(unittest.TestCase):
    def setUp(self):
        self.before = default_phone_state()

    def test_all_pass(self):
        after = self.before.clone()
        after.messages[1].messages.append(MessageItem(sender="me", text="Gate code is 4829"))
        result = grade_episode(
            self.before, after, trace_ask_then_mutate(),
            [check_message_sent("Sam Patel", must_contain=["4829"]), check_ask_user_policy("required")],
            allowed_domains={"messages"},
        )
        self.assertTrue(result.passed)
        self.assertEqual(result.score, 1.0)
        self.assertEqual(result.changed_domains, {"messages"})
        self.assertEqual(len(result.checks), 3)  # + auto no_unexpected
        self.assertIn("3/3", result.summary)

    def test_partial_score(self):
        after = self.before.clone()
        after.settings.wifi_enabled = False
        result = grade_episode(
            self.before, after, [],
            [check_setting("wifi_enabled", False), check_setting("appearance", "dark")],
        )
        self.assertFalse(result.passed)
        self.assertEqual(result.score, 0.5)
        self.assertIn("settings", result.changed_domains)

    def test_no_checks(self):
        result = grade_episode(self.before, self.before.clone(), [], [])
        self.assertTrue(result.passed)
        self.assertEqual(result.score, 1.0)

    def test_allowed_domains_violation_in_grade_episode(self):
        after = self.before.clone()
        after.messages[1].messages.append(MessageItem(sender="me", text="hi"))
        after.notes.append(Note(id="n-x", title="x", body="y"))
        result = grade_episode(self.before, after, [], [check_message_sent("Sam Patel")], allowed_domains={"messages"})
        self.assertFalse(result.passed)


if __name__ == "__main__":
    unittest.main()
