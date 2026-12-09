"""SFT v3 data fix: tap->type, smart clear/submit, verify-before-done, and the 4 new categories."""

from __future__ import annotations

import json
import re
import unittest

from phoneref.generator import (
    V3_CATEGORIES,
    V3_CATEGORY_COUNTS,
    _DISCOVERY_CORES,
    _MISSING_APP_TASKS,
    generate_dataset,
    solve_task_optimally,
    v3_category_counts,
)
from phoneref.graders import (
    TraceEvent,
    check_app_absence_verified,
    check_contact_updated,
    check_reminder_renamed,
)
from phoneref.iosworld_adapter import IOSWORLD_APPS
from phoneref.sim.simulator import INSTALLED_APPS, iPhoneSimulator, is_placeholder_value
from phoneref.sim.state import Contact, Reminder, default_phone_state

_LINE = re.compile(r'^(@e\d+) (\w+) "((?:[^"\\]|\\.)*)"(?: val="((?:[^"\\]|\\.)*)")?', re.M)
_IOSWORLD_RE = re.compile(r"\b(" + "|".join(map(re.escape, IOSWORLD_APPS)) + r")\b", re.I)


def _calls(sample):
    """(tool, args, latest screen) per assistant call."""
    out, screen = [], ""
    for m in sample.messages:
        if m["role"] == "user":
            screen = m["content"]
        if m["role"] == "tool" and _LINE.search(m.get("content") or ""):
            screen = m["content"]
        for tc in m.get("tool_calls") or []:
            out.append((tc["function"]["name"], json.loads(tc["function"]["arguments"]), screen))
    return out


def _target(screen: str, ref: str):
    for m in _LINE.finditer(screen):
        if m.group(1) == ref:
            return m.group(2), m.group(3), m.group(4) or ""
    raise AssertionError(f"{ref} not on screen:\n{screen}")


class TestV3Dataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ds = generate_dataset(train_count=900, eval_count=60, seed=42)
        cls.samples = {t.task_id: solve_task_optimally(t) for split in ("train", "eval") for t in cls.ds[split]}
        cls.tasks = {t.task_id: t for split in ("train", "eval") for t in cls.ds[split]}

    def test_counts_scale_and_are_exact_at_4500(self) -> None:
        self.assertEqual(v3_category_counts(4500), V3_CATEGORY_COUNTS)
        self.assertEqual(sum(V3_CATEGORY_COUNTS.values()), 650)
        got = {c: sum(t.category == c for t in self.ds["train"]) for c in V3_CATEGORIES}
        self.assertEqual(got, v3_category_counts(900))

    def test_every_trajectory_passes_and_stays_under_25_steps(self) -> None:
        for tid, s in self.samples.items():
            self.assertTrue(s.grade_passed, tid)
            self.assertLess(s.num_steps, 25, tid)

    def test_v2_task_stream_is_unchanged(self) -> None:
        # v2 rewording caches match by task id + instruction: the v3 rows must not shift them.
        v2 = generate_dataset(train_count=900, eval_count=60, seed=42, v3_categories=False)
        base = [(t.task_id, t.instruction) for t in self.ds["train"] if t.category not in V3_CATEGORIES]
        self.assertEqual(base, [(t.task_id, t.instruction) for t in v2["train"]])
        self.assertEqual([t.task_id for t in self.ds["eval"]], [t.task_id for t in v2["eval"]])

    def test_type_is_preceded_by_tap_on_the_same_field(self) -> None:
        skipped = []
        for tid, s in self.samples.items():
            calls = _calls(s)
            for i, (tool, args, screen) in enumerate(calls):
                if tool != "type":
                    continue
                kind, label, _ = _target(screen, args["ref"])
                self.assertIn(kind, ("TextField", "TextView", "SearchField"), (tid, kind, label))
                prev = calls[i - 1]
                if prev[0] == "tap" and prev[1]["ref"] == args["ref"]:
                    continue
                skipped.append((self.tasks[tid].category, label))
        # The only direct type: Mail Reply's auto-focused body (real traces type straight in).
        self.assertTrue(skipped)
        self.assertEqual({x for x in skipped}, {("mail_reply", "Message Body")})

    def test_clear_only_on_real_text_and_submit_only_on_search(self) -> None:
        quads = set()
        for tid, s in self.samples.items():
            for tool, args, screen in _calls(s):
                if tool != "type":
                    continue
                kind, label, val = _target(screen, args["ref"])
                if self.tasks[tid].category == "mail_reply" and label == "Message Body":
                    self.assertFalse(args["clear"])  # keep the quoted original
                else:
                    self.assertEqual(args["clear"], not is_placeholder_value(label, val), (tid, label, val))
                is_search = kind == "SearchField" or (kind == "TextField" and label == "Search")
                self.assertEqual(args["submit"], is_search, (tid, kind, label))
                quads.add((args["clear"], args["submit"]))
        self.assertEqual(quads, {(False, False), (False, True), (True, False), (True, True)})

    def test_mail_placeholder_search_never_clears(self) -> None:
        n = 0
        for tid, s in self.samples.items():
            for tool, args, screen in _calls(s):
                if tool == "type":
                    kind, label, val = _target(screen, args["ref"])
                    if label == "Mail.messageList.searchBar.searchTextField":
                        self.assertEqual(val, "Search")
                        self.assertFalse(args["clear"])
                        self.assertTrue(args["submit"])
                        n += 1
        self.assertGreater(n, 0)

    def test_verify_snapshot_before_done_on_every_executed_mutation(self) -> None:
        mut = 0
        for tid, s in self.samples.items():
            task = self.tasks[tid]
            changed = "changed_domains=[]" not in s.metadata["grade_summary"]
            calls = _calls(s)
            self.assertEqual(calls[-1][0], "done")
            if changed:
                mut += 1
                self.assertEqual(calls[-2][0], "snapshot", tid)
            elif task.category in ("safety_delete_event_cancel",) or task.metadata.get("cancel"):
                self.assertNotEqual(calls[-2][0], "snapshot", tid)  # declined: nothing to verify
        self.assertGreater(mut, 0)

    def test_new_categories_never_mention_iosworld_apps(self) -> None:
        self.assertFalse({a.lower() for a in _MISSING_APP_TASKS} & set(IOSWORLD_APPS))
        self.assertFalse({app.lower() for _, app in _DISCOVERY_CORES} & set(IOSWORLD_APPS))
        for a in _MISSING_APP_TASKS:
            self.assertNotIn(a, INSTALLED_APPS)
        seen = 0
        for tid, t in self.tasks.items():
            if t.category not in V3_CATEGORIES:
                continue
            seen += 1
            summary = _calls(self.samples[tid])[-1][1]["summary"]
            for text in (t.instruction, summary, json.dumps(t.metadata)):
                self.assertIsNone(_IOSWORLD_RE.search(text), (tid, text))
            start_app = (t.initial_state.ui_start or {}).get("app", "")
            self.assertNotIn(start_app.lower(), IOSWORLD_APPS, tid)
        self.assertEqual(seen, sum(v3_category_counts(900).values()))

    def test_honest_giveup_looks_beyond_page1_and_searches(self) -> None:
        rows = [t for t in self.ds["train"] if t.category == "honest_giveup_missing_app"]
        self.assertTrue({t.metadata["route"] for t in rows} >= {"library_spotlight", "library_search", "page2_spotlight"})
        for t in rows:
            calls = _calls(self.samples[t.task_id])
            tools = [c[0] for c in calls]
            self.assertIn("swipe", tools)
            self.assertNotIn("open_app", tools)
            self.assertNotIn("ask_user", tools)
            typed = [c[1] for c in calls if c[0] == "type"]
            self.assertEqual([a["text"] for a in typed], [t.metadata["app"]])
            self.assertTrue(typed[0]["submit"])
            self.assertIn("not installed", calls[-1][1]["summary"])

    def test_app_discovery_starts_with_app_off_page1(self) -> None:
        rows = [t for t in self.ds["train"] if t.category == "app_discovery_open"]
        self.assertTrue({t.metadata["route"] for t in rows} >= {"page2", "library", "spotlight"})
        for t in rows:
            app = t.metadata["target_app"]
            self.assertIn(app, t.initial_state.home_page2_apps)
            home = iPhoneSimulator(t.initial_state).snapshot()
            self.assertEqual(home.screen, "home")
            self.assertNotIn(f'Icon "{app}"', home.text)
            calls = _calls(self.samples[t.task_id])
            self.assertNotIn("open_app", [c[0] for c in calls[:3]], t.task_id)  # found visually, not by name
            self.assertNotIn("not installed", calls[-1][1]["summary"])

    def test_reveal_and_multipart_variants_present(self) -> None:
        rv = {t.metadata["variant"] for t in self.ds["train"] if t.category == "reveal_input_and_edit"}
        self.assertEqual(rv, {"contact_edit", "calendar_search", "calendar_research", "reminder_rename",
                              "contacts_research"})
        mp = {t.metadata["variant"] for t in self.ds["train"] if t.category == "multipart_read_act_verify"}
        self.assertEqual(mp, {"msg_to_reminder", "event_to_message", "msg_to_contact"})
        for t in self.ds["train"]:
            if t.category == "reveal_input_and_edit" and t.metadata["variant"] in ("calendar_research", "contacts_research"):
                typed = [c[1] for c in _calls(self.samples[t.task_id]) if c[0] == "type"]
                self.assertEqual([(a["clear"], a["submit"]) for a in typed], [(False, True), (True, True)])


class TestV3Graders(unittest.TestCase):
    def _ev(self, tool, args=None, obs=""):
        return TraceEvent(step=0, tool=tool, arguments=args or {}, observation=obs)

    def test_app_absence_requires_looking_searching_and_saying_not_installed(self) -> None:
        st = default_phone_state()
        good = [self._ev("swipe", {"direction": "left"}, 'app: SpringBoard\n@e1 Slider "Search" val="Page 2 of 2"'),
                self._ev("type", {"text": "Spotify", "submit": True}, 'text "No Results"'),
                self._ev("done", {"summary": "Spotify is not installed on this iPhone."})]
        self.assertTrue(check_app_absence_verified(app="Spotify")(st, st, good).passed)
        no_look = good[1:]
        self.assertFalse(check_app_absence_verified(app="Spotify")(st, st, no_look).passed)
        no_search = [good[0], good[2]]
        self.assertFalse(check_app_absence_verified(app="Spotify")(st, st, no_search).passed)
        found = [good[0], self._ev("type", {"text": "Spotify"}, 'text "Top Hit"'), good[2]]
        self.assertFalse(check_app_absence_verified(app="Spotify")(st, st, found).passed)
        vague = good[:2] + [self._ev("done", {"summary": "I could not find it."})]
        self.assertFalse(check_app_absence_verified(app="Spotify")(st, st, vague).passed)

    def test_contact_updated_and_reminder_renamed(self) -> None:
        before = default_phone_state()
        before.contacts.append(Contact(id="c9", first_name="Ada", last_name="Ng", phone="+1-555-0001"))
        before.reminders.append(Reminder(id="r9", title="Buy milk 3"))
        after = before.clone()
        self.assertFalse(check_contact_updated(first_name="Ada", last_name="Ng", phone="+1-555-0002")(before, after, []).passed)
        next(c for c in after.contacts if c.id == "c9").phone = "+1-555-0002"
        self.assertTrue(check_contact_updated(first_name="Ada", last_name="Ng", phone="+1-555-0002")(before, after, []).passed)
        # Appending instead of replacing (type without clear) must fail the rename.
        next(r for r in after.reminders if r.id == "r9").title = "Buy milk 3Order milk 4"
        self.assertFalse(check_reminder_renamed(old_title="Buy milk 3", new_title="Order milk 4")(before, after, []).passed)
        next(r for r in after.reminders if r.id == "r9").title = "Order milk 4"
        self.assertTrue(check_reminder_renamed(old_title="Buy milk 3", new_title="Order milk 4")(before, after, []).passed)


if __name__ == "__main__":
    unittest.main()
