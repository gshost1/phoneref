"""SFT v3 simulator features: Home page 2 / App Library, Spotlight app search, focus, placeholders."""

from __future__ import annotations

import unittest

from phoneref.sim.simulator import (
    HOME_PAGE2_APPS,
    INSTALLED_APPS,
    iPhoneSimulator,
    is_placeholder_value,
)
from phoneref.sim.state import Contact, default_phone_state
from phoneref.tasks import phone_state_from_dict


def _ref(snap, *, label=None, kind=None, startswith=None) -> str:
    for ref, el in snap.refs.items():
        if kind and el.kind != kind:
            continue
        if label is not None and el.label != label:
            continue
        if startswith is not None and not el.label.startswith(startswith):
            continue
        return ref
    raise AssertionError(f"no element label={label!r} kind={kind!r} startswith={startswith!r} in:\n{snap.text}")


def _icons(snap) -> list[str]:
    return [el.label for el in snap.refs.values() if el.kind == "Icon"]


class TestHomePages(unittest.TestCase):
    def test_swipe_left_reaches_page2_then_app_library_and_right_goes_back(self) -> None:
        sim = iPhoneSimulator()
        home = sim.snapshot()
        self.assertIn("Page 1 of 2", home.text)
        self.assertNotIn("Calculator", _icons(home))
        p2 = sim.swipe("left")
        self.assertEqual(p2.screen, "home_page2")
        self.assertIn("Page 2 of 2", p2.text)
        for app in HOME_PAGE2_APPS:
            self.assertIn(app, _icons(p2))
        lib = sim.swipe("left")
        self.assertEqual(lib.screen, "app_library")
        self.assertIn('SearchField "App Library"', lib.text)
        self.assertIn("Utilities", lib.text)
        self.assertEqual(sim.swipe("left").screen, "app_library")  # last page: no further paging
        self.assertEqual(sim.swipe("right").screen, "home_page2")
        self.assertEqual(sim.swipe("right").screen, "home")

    def test_moved_app_leaves_page1_and_opens_from_page2(self) -> None:
        st = default_phone_state()
        st.home_page2_apps = ["Reminders"]
        sim = iPhoneSimulator(st)
        home = sim.snapshot()
        self.assertNotIn("Reminders", _icons(home))
        p2 = sim.swipe("left")
        self.assertEqual(_icons(p2)[0], "Reminders")  # moved apps come first on page 2
        snap = sim.tap(_ref(p2, label="Reminders", kind="Icon"))
        self.assertEqual(sim.bundle_id, "com.apple.reminders")
        self.assertEqual(snap.screen, "reminders_list")
        sim.home()
        self.assertEqual(sim.current.screen, "home")

    def test_app_library_lists_moved_app_and_search_filters(self) -> None:
        st = default_phone_state()
        st.home_page2_apps = ["Contacts"]
        sim = iPhoneSimulator(st)
        sim.swipe("left")
        lib = sim.swipe("left")
        self.assertIn('Button "Contacts"', lib.text)
        lib = sim.tap(_ref(lib, label="App Library", kind="SearchField"))
        lib = sim.type_text(_ref(lib, label="App Library", kind="SearchField"), "Spotify", submit=True)
        self.assertIn("No Results", lib.text)
        lib = sim.type_text(_ref(lib, label="App Library", kind="SearchField"), "Cont", clear=True, submit=True)
        snap = sim.tap(_ref(lib, label="Contacts", kind="Button"))
        self.assertEqual(snap.screen, "contacts_list")

    def test_home_page2_apps_round_trips_through_task_json(self) -> None:
        st = default_phone_state()
        st.home_page2_apps = ["Calendar", "Settings"]
        again = phone_state_from_dict(st.to_dict())
        self.assertEqual(again.home_page2_apps, ["Calendar", "Settings"])
        # Layout is not graded state.
        self.assertEqual(st.changed_domains(default_phone_state()), set())


class TestSpotlightAppSearch(unittest.TestCase):
    def _spotlight(self, sim: iPhoneSimulator):
        home = sim.snapshot()
        return sim.tap(_ref(home, label="Search", kind="Slider"))

    def test_installed_app_is_top_hit_even_when_moved_to_page2(self) -> None:
        st = default_phone_state()
        st.home_page2_apps = ["Settings"]
        sim = iPhoneSimulator(st)
        sp = self._spotlight(sim)
        field = _ref(sp, label="Search", kind="TextField")
        self.assertTrue(sim.is_focused(field))  # Spotlight opens with the keyboard up
        sp = sim.type_text(field, "Settings", submit=True)
        self.assertIn("Top Hit", sp.text)
        snap = sim.tap(_ref(sp, label="Settings", kind="Button"))
        self.assertEqual(snap.screen, "settings_main")

    def test_uninstalled_app_returns_no_results(self) -> None:
        for app in ("Spotify", "Slack", "Notion", "Venmo", "Uber", "WhatsApp", "Discord", "Strava", "Duolingo",
                    "Instagram"):
            self.assertNotIn(app, INSTALLED_APPS)
            sim = iPhoneSimulator()
            sp = self._spotlight(sim)
            sp = sim.type_text(_ref(sp, label="Search", kind="TextField"), app, submit=True)
            self.assertIn("No Results", sp.text, app)
            self.assertNotIn("Top Hit", sp.text, app)

    def test_page2_only_app_is_found_but_not_openable(self) -> None:
        sim = iPhoneSimulator()
        sp = self._spotlight(sim)
        sp = sim.type_text(_ref(sp, label="Search", kind="TextField"), "Calc", submit=True)
        self.assertIn('Button "Calculator"', sp.text)


class TestFocusAndPlaceholders(unittest.TestCase):
    def test_placeholder_values(self) -> None:
        self.assertTrue(is_placeholder_value("Mail.messageList.searchBar.searchTextField", "Search"))
        self.assertTrue(is_placeholder_value("Search", "Search"))
        self.assertTrue(is_placeholder_value("Search Maps", "Search Maps"))
        self.assertTrue(is_placeholder_value("Notes", "Add Note"))
        self.assertTrue(is_placeholder_value("Title", ""))
        self.assertFalse(is_placeholder_value("Date", "2026-12-01"))
        self.assertFalse(is_placeholder_value("Search", "Jordan"))

    def test_mail_search_placeholder_needs_no_clear_but_real_query_appends(self) -> None:
        sim = iPhoneSimulator()
        snap = sim.open_app("Mail")
        field = _ref(snap, kind="SearchField")
        self.assertEqual(snap.refs[field].value, "Search")  # placeholder, not typed text
        snap = sim.tap(field)
        self.assertTrue(sim.is_focused(_ref(snap, kind="SearchField")))
        snap = sim.type_text(_ref(snap, kind="SearchField"), "Flight", submit=True)
        self.assertEqual(sim.current.params["query"], "Flight")
        self.assertIn("Flight Confirmation", snap.text)
        self.assertFalse(sim.current.params.get("_kb"))  # Search key dismissed the keyboard
        # A real query is dirty state: typing without clear appends, clear replaces.
        snap = sim.type_text(_ref(snap, kind="SearchField"), "Project", submit=True)
        self.assertEqual(sim.current.params["query"], "FlightProject")
        self.assertIn("No Results", snap.text)
        snap = sim.type_text(_ref(snap, kind="SearchField"), "Project", clear=True, submit=True)
        self.assertEqual(sim.current.params["query"], "Project")
        self.assertIn("Project Sync Notes", snap.text)

    def test_tap_focuses_only_the_tapped_field(self) -> None:
        sim = iPhoneSimulator()
        snap = sim.open_app("Contacts")
        snap = sim.tap(_ref(snap, label="Add", kind="Button"))
        first = _ref(snap, label="First name")
        self.assertFalse(sim.is_focused(first))
        snap = sim.tap(first)
        self.assertTrue(sim.is_focused(_ref(snap, label="First name")))
        self.assertFalse(sim.is_focused(_ref(snap, label="Last name")))
        snap = sim.tap(_ref(snap, label="Add photo"))  # tapping a non-input drops focus
        self.assertFalse(sim.is_focused(_ref(snap, label="First name")))

    def test_edit_contact_form_is_prefilled_and_clear_replaces(self) -> None:
        st = default_phone_state()
        st.contacts.append(Contact(id="ct-x", first_name="Priya", last_name="Okafor", phone="+1-555-0300",
                                   email="priya.okafor@example.com"))
        sim = iPhoneSimulator(st)
        snap = sim.open_app("Contacts")
        snap = sim.tap(_ref(snap, label="Priya Okafor", kind="Button"))
        snap = sim.tap(_ref(snap, label="Edit", kind="Button"))
        phone = _ref(snap, label="Phone", kind="TextField")
        self.assertEqual(snap.refs[phone].value, "+1-555-0300")
        snap = sim.tap(phone)
        snap = sim.type_text(_ref(snap, label="Phone", kind="TextField"), "+1-555-0999", clear=True)
        sim.tap(_ref(snap, label="Done", kind="Button"))
        c = next(c for c in sim.state.contacts if c.id == "ct-x")
        self.assertEqual(c.phone, "+1-555-0999")

    def test_mail_reply_body_is_auto_focused(self) -> None:
        sim = iPhoneSimulator()
        snap = sim.open_app("Mail")
        snap = sim.tap(_ref(snap, kind="Cell", startswith="maya.lin"))
        snap = sim.tap(_ref(snap, label="More actions"))
        snap = sim.tap(_ref(snap, label="Reply", kind="Cell"))
        self.assertTrue(sim.is_focused(_ref(snap, label="Message Body", kind="TextField")))
        self.assertFalse(sim.is_focused(_ref(snap, label="Subject:", kind="TextView")))


if __name__ == "__main__":
    unittest.main()
