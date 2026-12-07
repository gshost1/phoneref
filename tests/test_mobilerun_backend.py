"""MobilerunBackend + `phoneref run --backend mobilerun --policy openai` tests (no network: fake transport)."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from phoneref.backend import BackendError
from phoneref.cli import build_parser, main
from phoneref.mobilerun_backend import (
    DEFAULT_BASE_URL,
    MobilerunBackend,
    resolve_api_key,
)

SECRET = "dr_sk_TESTSECRET0123456789"
DEVICE = "c5fdc76c-bce5-49de-87e4-1c0ef86222cc"
BASE = DEFAULT_BASE_URL


def node(cls, text="", desc=None, box=(0, 0, 10, 10), **flags):
    """A node shaped like a real Mobilerun iOS ui-state node (isClickable is True on everything)."""
    left, top, right, bottom = box
    n = {
        "boundsInScreen": {"left": left, "top": top, "right": right, "bottom": bottom},
        "className": cls,
        "resourceId": "",
        "text": text,
        "contentDescription": text if desc is None else desc,
        "packageName": "com.apple.springboard",
        "isCheckable": False,
        "isChecked": False,
        "isClickable": True,
        "isEnabled": True,
        "isFocusable": True,
        "isFocused": False,
        "isScrollable": False,
        "isLongClickable": False,
        "isPassword": False,
        "isSelected": False,
        "children": [],
    }
    n.update(flags)
    return n


def ui_state(children, package="com.apple.springboard", current="", keyboard=False):
    root = node("Application", " ", " ", (0, 0, 393, 852))
    root["children"] = children
    return {
        "a11y_tree": root,
        "ime_tree": {"className": "", "children": None},
        "phone_state": {"keyboardVisible": keyboard, "packageName": package, "currentApp": current, "isEditable": False},
        "device_context": {"screen_bounds": {"width": 393, "height": 852}},
    }


# Trimmed copy of a real home-screen response (springboard).
HOME = ui_state(
    [
        node("StaticText", "Weather Unavailable", box=(40, 63, 123, 99)),
        node("Other", "MONDAY, DECEMBER 07", box=(18, 18, 68, 69)),
        node("Button", "Calendar", box=(24, 275, 96, 366)),
        node("Button", "Settings", box=(26, 560, 105, 662)),
        node("Other", "Search", box=(158, 683, 236, 713)),
        node("Button", "Safari", box=(119, 751, 187, 819)),
    ],
    current=" ",
)

# Trimmed copy of a real Settings response (iPhone Storage page): back button is labelled with the previous title.
SETTINGS = ui_state(
    [
        node("Button", "General", box=(16, 59, 60, 103)),
        node("StaticText", "iPhone Storage", box=(136, 71, 257, 91)),
        node("StaticText", "21.79 GB of 128 GB used", box=(172, 163, 361, 183)),
        node("Button", "Podcasts, 133.2 MB", box=(16, 321, 377, 373)),
        node("SearchField", "Applications", "", box=(28, 786, 365, 814)),
    ],
    package="com.apple.Preferences",
    current="Settings",
)

NO_BACK = ui_state(
    [node("StaticText", "General", box=(150, 60, 250, 90)), node("Button", "About", box=(16, 200, 377, 252))],
    package="com.apple.Preferences",
    current="Settings",
)


class FakeTransport:
    """Records every request; `states` feeds successive ui-state reads (the last one repeats)."""

    def __init__(self, states, extra=None):
        self.states = list(states)
        self.calls = []
        self.extra = extra or {}

    def __call__(self, method, url, headers, body, timeout):
        path = url[len(BASE):]
        data = json.loads(body) if body else None
        self.calls.append((method, path, data, dict(headers)))
        if path.startswith(f"/devices/{DEVICE}/ui-state"):
            state = self.states[0] if len(self.states) == 1 else self.states.pop(0)
            return 200, json.dumps(state).encode()
        handler = self.extra.get((method, path))
        if handler is not None:
            return handler(data) if callable(handler) else handler
        return 204, b""

    def actions(self):
        return [(m, p.replace(f"/devices/{DEVICE}", ""), d) for m, p, d, _h in self.calls if "ui-state" not in p]


def make(states, **kw):
    transport = FakeTransport(states, kw.pop("extra", None))
    kw.setdefault("settle", 0)
    kw.setdefault("launch_settle", 0)
    kw.setdefault("settle_polls", 0)
    backend = MobilerunBackend(DEVICE, api_key=SECRET, transport=transport, **kw)
    return backend, transport


class SnapshotTests(unittest.TestCase):
    def test_home_snapshot_renders_compact_refs(self):
        backend, t = make([HOME])
        snap = backend.snapshot()
        self.assertEqual(t.calls[0][:2], ("GET", f"/devices/{DEVICE}/ui-state?filter=true"))
        lines = snap.text.splitlines()
        self.assertEqual(lines[0], "app: Home")
        self.assertIn('@e1 Button "Calendar"', snap.text)
        self.assertIn('@e2 Button "Settings"', snap.text)
        self.assertIn('@e3 Button "Safari"', snap.text)
        # StaticText/Other with no toggle value stay as plain text lines, never refs, despite isClickable=true.
        self.assertIn('text "Weather Unavailable"', snap.text)
        self.assertIn('text "Search"', snap.text)
        self.assertEqual(set(snap.refs), {"@e1", "@e2", "@e3"})
        self.assertNotIn("Application", snap.text)

    def test_tap_target_is_element_center_in_points(self):
        backend, _ = make([HOME])
        el = backend.snapshot().refs["@e2"]  # Settings [26,560,105,662]
        self.assertEqual((el.x, el.y, el.w, el.h), (65, 611, 79, 102))

    def test_settings_app_and_search_field(self):
        backend, _ = make([SETTINGS])
        snap = backend.snapshot()
        self.assertEqual(snap.bundle_id, "com.apple.Preferences")
        self.assertEqual(snap.text.splitlines()[0], "app: Settings")
        self.assertIn('SearchField "Applications"', snap.text)

    def test_filter_text(self):
        backend, _ = make([HOME])
        snap = backend.snapshot(filter_text="safari")
        self.assertIn("Safari", snap.text)
        self.assertNotIn("Calendar", snap.text)

    def test_switch_value_from_checked_flag_and_disabled(self):
        state = ui_state(
            [
                node("Switch", "Airplane Mode", isCheckable=True, isChecked=True, box=(300, 100, 350, 130)),
                node("Switch", "Wi-Fi", isCheckable=True, box=(300, 200, 350, 230)),
                node("Button", "Locked", isEnabled=False, box=(10, 300, 100, 340)),
            ],
            package="com.apple.Preferences",
            current="Settings",
        )
        snap = make([state])[0].snapshot()
        self.assertIn('@e1 Switch "Airplane Mode" [on]', snap.text)
        self.assertIn('@e2 Switch "Wi-Fi" [off]', snap.text)
        self.assertIn('@e3 Button "Locked" [disabled]', snap.text)

    def test_input_value_when_text_differs_from_label(self):
        state = ui_state([node("TextField", "hello", "Name", box=(10, 100, 380, 140))])
        snap = make([state])[0].snapshot()
        self.assertIn('@e1 TextField "Name" val="hello"', snap.text)

    def test_keyboard_keys_dropped_and_ime_tree_ignored(self):
        state = ui_state(
            [
                node("SearchField", "Search", "", box=(10, 100, 380, 140)),
                node("Button", "q", box=(5, 600, 35, 650)),
                node("Button", "return", box=(300, 760, 380, 810)),
                node("Button", "Cancel", box=(300, 100, 380, 140)),
            ],
            keyboard=True,
        )
        snap = make([state])[0].snapshot()
        self.assertNotIn('"q"', snap.text)
        self.assertNotIn('"return"', snap.text)
        self.assertIn('Button "Cancel"', snap.text)

    def test_bad_response_is_backend_error(self):
        backend, _ = make([{"nope": 1}])
        with self.assertRaises(BackendError):
            backend.snapshot()

    def test_clickable_list_rows_in_notes_and_contacts_become_cells(self):
        notes = ui_state(
            [
                node("StaticText", "Notes", isClickable=False, box=(16, 100, 120, 134)),
                node("StaticText", "1 Note", isClickable=False, box=(160, 790, 230, 810)),
                node(
                    "StaticText",
                    "Trip Packing List, modified 8:21 AM, passport, charger, adapter",
                    isClickable=True,
                    box=(16, 170, 377, 238),
                ),
            ],
            package="com.apple.mobilenotes",
            current="Notes",
        )
        snap = make([notes])[0].snapshot()
        self.assertIn('text "Notes"', snap.text)
        self.assertIn('text "1 Note"', snap.text)
        self.assertIn('@e1 Cell "Trip Packing List, modified 8:21 AM, passport, charger, adapter"', snap.text)
        self.assertEqual(set(snap.refs), {"@e1"})

        contacts = ui_state(
            [
                node("StaticText", "Contacts", isClickable=True, box=(150, 62, 240, 88)),  # nav bar title (cy=75 < 11%)
                node("StaticText", "Alex Kim", isClickable=True, box=(16, 160, 120, 196)),
                node("StaticText", "Alex Rivera", isClickable=True, box=(16, 204, 140, 240)),
            ],
            package="com.apple.MobileAddressBook",
            current="Contacts",
        )
        csnap = make([contacts])[0].snapshot()
        self.assertIn('text "Contacts"', csnap.text)
        self.assertIn('@e1 Cell "Alex Kim"', csnap.text)
        self.assertIn('@e2 Cell "Alex Rivera"', csnap.text)
        self.assertEqual(set(csnap.refs), {"@e1", "@e2"})

    def test_cell_promotion_excludes_readouts_unknown_offscreen_and_nested_children(self):
        # Generic wide clickable row in another list app promotes to Cell.
        other_app = ui_state(
            [
                node("StaticText", "Wide Row", isClickable=True, box=(16, 200, 350, 248)),
                node("StaticText", "Disabled Row", isClickable=True, isEnabled=False, box=(16, 260, 350, 308)),
                node("StaticText", "Offscreen Row", isClickable=True, box=(16, 900, 350, 948)),
                node("StaticText", "Zero Size", isClickable=True, box=(16, 320, 16, 320)),
                node(
                    "Cell",
                    "Parent Row",
                    isClickable=True,
                    box=(16, 360, 350, 410),
                    children=[node("StaticText", "Child Label", isClickable=True, box=(20, 365, 340, 405))],
                ),
            ],
            package="com.example.listapp",
            current="List",
        )
        snap = make([other_app])[0].snapshot()
        self.assertIn('@e1 Cell "Wide Row"', snap.text)
        self.assertIn('@e2 Cell "Parent Row"', snap.text)
        self.assertNotIn('Cell "Disabled Row"', snap.text)
        self.assertNotIn('Cell "Offscreen Row"', snap.text)
        self.assertNotIn('Cell "Zero Size"', snap.text)
        self.assertNotIn('Cell "Child Label"', snap.text)

        # Clock / Calculator / unknown readouts must NOT promote to Cell.
        for pkg, label in (
            ("com.apple.mobiletimer", "00:00.00"),
            ("com.apple.calculator", "816"),
            ("unknown", "Settings Row"),
            ("Settings", "Settings Row"),
        ):
            st = ui_state(
                [node("StaticText", label, isClickable=True, box=(0, 200, 393, 305))],
                package=pkg,
                current=pkg,
            )
            s = make([st])[0].snapshot()
            self.assertNotIn("Cell", s.text, f"unexpected Cell promotion in {pkg!r}")


class ActionTests(unittest.TestCase):
    def test_tap_posts_center_and_returns_fresh_snapshot(self):
        backend, t = make([HOME, SETTINGS])
        backend.snapshot()
        snap = backend.tap("@e2")
        self.assertEqual(t.actions(), [("POST", "/tap", {"x": 65, "y": 611})])
        self.assertEqual(snap.bundle_id, "com.apple.Preferences")

    def test_tap_without_prior_snapshot_resnapshots(self):
        backend, t = make([HOME])
        backend.tap("@e1")
        self.assertEqual(t.actions(), [("POST", "/tap", {"x": 60, "y": 320})])

    def test_tap_unknown_ref(self):
        backend, _ = make([HOME])
        with self.assertRaises(KeyError):
            backend.tap("@e99")

    def test_type_text_taps_field_then_types(self):
        backend, t = make([SETTINGS])
        backend.snapshot()
        backend.type_text("@e3", "about", clear=True)
        self.assertEqual(
            t.actions(),
            [("POST", "/tap", {"x": 196, "y": 800}), ("POST", "/keyboard", {"text": "about", "clear": True})],
        )

    def test_type_text_skips_tap_when_field_already_focused(self):
        focused = ui_state(
            [node("SearchField", "Search", "", box=(10, 100, 380, 140), isFocused=True)], keyboard=True
        )
        backend, t = make([focused])
        backend.snapshot()
        backend.type_text("@e1", "abc")
        self.assertEqual(t.actions(), [("POST", "/keyboard", {"text": "abc", "clear": False})])

    def test_submit_taps_return_key_when_listed(self):
        state = ui_state(
            [
                node("SearchField", "Search", "", box=(10, 100, 380, 140)),
                node("Button", "search", box=(300, 760, 380, 810)),
            ],
            keyboard=True,
        )
        backend, t = make([state])
        backend.snapshot()
        backend.type_text("@e1", "wifi", submit=True)
        self.assertEqual(
            t.actions(),
            [
                ("POST", "/tap", {"x": 195, "y": 120}),
                ("POST", "/keyboard", {"text": "wifi", "clear": False}),
                ("POST", "/tap", {"x": 340, "y": 785}),
            ],
        )

    def test_submit_falls_back_to_enter_keycode(self):
        backend, t = make([SETTINGS])
        backend.snapshot()
        backend.type_text("@e3", "wifi", submit=True)
        self.assertEqual(t.actions()[-1], ("PUT", "/keyboard", {"key": 66}))

    def test_swipe_all_directions(self):
        expected = {
            "up": (196, 613, 196, 238),
            "down": (196, 238, 196, 613),
            "left": (322, 426, 70, 426),
            "right": (70, 426, 322, 426),
        }
        for direction, (x1, y1, x2, y2) in expected.items():
            backend, t = make([HOME])
            backend.swipe(direction)
            self.assertEqual(
                t.actions(),
                [("POST", "/swipe", {"startX": x1, "startY": y1, "endX": x2, "endY": y2, "duration": 300})],
                direction,
            )

    def test_swipe_rejects_bad_direction(self):
        with self.assertRaises(ValueError):
            make([HOME])[0].swipe("diagonal")

    def test_open_app_uses_bundle_map_and_empty_object_body(self):
        backend, t = make([SETTINGS])
        backend.open_app("Settings")
        self.assertEqual(t.actions(), [("PUT", "/apps/com.apple.Preferences", {})])

    def test_open_app_bundle_id_passthrough(self):
        backend, t = make([SETTINGS])
        backend.open_app("com.apple.Preferences")
        self.assertEqual(t.actions(), [("PUT", "/apps/com.apple.Preferences", {})])

    def test_open_app_falls_back_to_device_app_list(self):
        apps = [
            {"packageName": "com.apple.Maps", "label": "Maps"},
            {"packageName": "com.example.Notely", "label": "Notely"},
        ]
        backend, t = make([HOME], extra={("GET", f"/devices/{DEVICE}/apps"): (200, json.dumps(apps).encode())})
        backend.open_app("notely")
        self.assertEqual(
            t.actions(), [("GET", "/apps", None), ("PUT", "/apps/com.example.Notely", {})]
        )

    def test_open_app_unknown_is_backend_error(self):
        backend, _ = make([HOME], extra={("GET", f"/devices/{DEVICE}/apps"): (200, b"[]")})
        with self.assertRaises(BackendError):
            backend.open_app("Nonexistent")

    def test_open_app_springboard_goes_home(self):
        backend, t = make([HOME])
        backend.open_app("Home")
        self.assertEqual(t.actions(), [("POST", "/global", {"action": 2})])

    def test_open_app_rejects_control_chars(self):
        with self.assertRaises(ValueError):
            make([HOME])[0].open_app("Set\x00tings")

    def test_home(self):
        backend, t = make([HOME])
        snap = backend.home()
        self.assertEqual(t.actions(), [("POST", "/global", {"action": 2})])
        self.assertEqual(snap.bundle_id, "com.apple.springboard")

    def test_back_taps_top_left_nav_button(self):
        backend, t = make([SETTINGS])
        backend.snapshot()
        backend.back()
        self.assertEqual(t.actions(), [("POST", "/tap", {"x": 38, "y": 81})])

    def test_back_prefers_named_back_button(self):
        state = ui_state(
            [node("Button", "Edit", box=(16, 59, 60, 103)), node("Button", "Back", box=(200, 500, 260, 540))],
            package="com.apple.Preferences",
            current="Settings",
        )
        backend, t = make([state])
        backend.back()
        self.assertEqual(t.actions(), [("POST", "/tap", {"x": 230, "y": 520})])

    def test_back_ignores_disabled_back_button_and_springboard(self):
        springboard_with_back = ui_state([node("Button", "Back", box=(16, 59, 60, 103))])
        backend, t = make([springboard_with_back])
        backend.back()
        self.assertEqual(t.actions()[0][1], "/swipe")

        disabled_back = ui_state(
            [node("Button", "Back", box=(16, 59, 60, 103), isEnabled=False)],
            package="com.apple.Preferences",
            current="Settings",
        )
        backend2, t2 = make([disabled_back])
        backend2.back()
        self.assertEqual(t2.actions()[0][1], "/swipe")

    def test_back_falls_back_to_left_edge_swipe(self):
        backend, t = make([NO_BACK])
        backend.back()
        self.assertEqual(
            t.actions(),
            [("POST", "/swipe", {"startX": 12, "startY": 426, "endX": 255, "endY": 426, "duration": 300})],
        )

    def test_back_works_after_filtered_snapshot(self):
        backend, t = make([SETTINGS])
        snap = backend.snapshot(filter_text="General")
        self.assertIn("General", snap.text)
        backend.back()
        self.assertEqual(t.actions(), [("POST", "/tap", {"x": 38, "y": 81})])

    def test_back_on_springboard_never_taps_a_top_left_icon(self):
        state = ui_state([node("Button", "Weather", box=(16, 59, 60, 103))])
        backend, t = make([state])
        backend.back()
        self.assertEqual(t.actions()[0][1], "/swipe")

    def test_repoll_when_screen_unchanged(self):
        backend, t = make([HOME, HOME, SETTINGS], settle_polls=1, settle_interval=0)
        backend.snapshot()
        snap = backend.tap("@e2")
        self.assertEqual(snap.bundle_id, "com.apple.Preferences")  # second poll saw the change

    def test_execute_dispatch_through_tool_schema(self):
        backend, _ = make([SETTINGS])
        out = backend.execute("open_app", {"app": "Settings"})
        self.assertIn("app: Settings", out.observation)


class HelperTests(unittest.TestCase):
    def test_list_devices_and_screenshot_and_recording(self):
        devices = {"items": [{"id": DEVICE, "name": "x"}]}
        extra = {
            ("GET", "/devices"): (200, json.dumps(devices).encode()),
            ("POST", f"/devices/{DEVICE}/screenshots"): (200, b"\x89PNG"),
            ("POST", f"/devices/{DEVICE}/recordings"): (201, b'{"id": "rec-1"}'),
            ("POST", f"/devices/{DEVICE}/recordings/rec-1"): (200, b'{"id": "rec-1", "state": "stopped"}'),
        }
        backend, _ = make([HOME], extra=extra)
        self.assertEqual(backend.list_devices()[0]["id"], DEVICE)
        self.assertEqual(backend.screenshot_bytes(), b"\x89PNG")
        self.assertEqual(backend.start_recording("demo"), "rec-1")
        self.assertEqual(backend.stop_recording()["state"], "stopped")
        with self.assertRaises(BackendError):
            backend.stop_recording()

    def test_list_recordings_shapes_and_stop_other_id_keeps_active(self):
        extra = {
            ("GET", f"/devices/{DEVICE}/recordings"): (200, b'{"recordings": [{"id": "r1", "state": "completed"}]}'),
            ("POST", f"/devices/{DEVICE}/recordings"): (201, b'{"id": "rec-active"}'),
            ("POST", f"/devices/{DEVICE}/recordings/rec-orphan"): (200, b'{"id": "rec-orphan", "status": "stopped"}'),
            ("POST", f"/devices/{DEVICE}/recordings/rec-active"): (200, b'{"id": "rec-active", "status": "stopped"}'),
        }
        backend, _ = make([HOME], extra=extra)
        self.assertEqual(backend.list_recordings(), [{"id": "r1", "state": "completed"}])
        self.assertEqual(backend.start_recording("demo"), "rec-active")
        # Stopping an explicit different recording id must NOT clear self._recording_id.
        backend.stop_recording("rec-orphan")
        self.assertEqual(backend.stop_recording()["id"], "rec-active")

        # Malformed non-list JSON returns [] instead of crashing.
        bad_backend, _ = make(
            [HOME],
            extra={("GET", f"/devices/{DEVICE}/recordings"): (200, b'{"items": 123}')},
        )
        self.assertEqual(bad_backend.list_recordings(), [])


class AuthAndSafetyTests(unittest.TestCase):
    def setUp(self):
        self._env = mock.patch.dict(os.environ, {}, clear=False)
        self._env.start()
        for k in ("MOBILERUN_API_KEY", "MOBILERUN_API_KEY_FILE", "MOBILERUN_DEVICE_ID", "MOBILERUN_BASE_URL"):
            os.environ.pop(k, None)

    def tearDown(self):
        self._env.stop()

    def test_key_resolution_order(self):
        with tempfile.TemporaryDirectory() as d:
            kf = Path(d) / "k"
            kf.write_text("  filekey \n")
            kf2 = Path(d) / "k2"
            kf2.write_text("envfilekey\n")
            self.assertEqual(resolve_api_key("explicit", kf), "explicit")
            self.assertEqual(resolve_api_key(None, kf), "filekey")
            os.environ["MOBILERUN_API_KEY"] = "envkey"
            os.environ["MOBILERUN_API_KEY_FILE"] = str(kf2)
            # Explicit key_file argument overrides MOBILERUN_API_KEY; env key beats env key_file.
            self.assertEqual(resolve_api_key(None, kf), "filekey")
            self.assertEqual(resolve_api_key(), "envkey")
            self.assertEqual(resolve_api_key("explicit", kf), "explicit")
            del os.environ["MOBILERUN_API_KEY"]
            self.assertEqual(resolve_api_key(), "envfilekey")

    def test_api_key_rejects_control_chars_and_invalid_key_files(self):
        for bad in ("abc\r\nX-Injected: 1", "line1\nline2", "tok\x00en"):
            with self.assertRaisesRegex(BackendError, "control characters") as cm:
                resolve_api_key(bad)
            self.assertNotIn("abc", str(cm.exception))
            self.assertNotIn("line1", str(cm.exception))
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(BackendError, "regular file"):
                resolve_api_key(None, d)
            bad_utf8 = Path(d) / "bin.key"
            bad_utf8.write_bytes(b"\xff\xfe\xfd")
            with self.assertRaisesRegex(BackendError, "unreadable"):
                resolve_api_key(None, bad_utf8)

    def test_missing_or_empty_key_is_clear_error(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(BackendError, "not found"):
                resolve_api_key(None, Path(d) / "absent")
            empty = Path(d) / "empty"
            empty.write_text("\n")
            with self.assertRaisesRegex(BackendError, "empty"):
                resolve_api_key(None, empty)

    def test_device_id_required_and_env_fallback(self):
        with self.assertRaisesRegex(BackendError, "device id"):
            MobilerunBackend(None, api_key=SECRET, transport=FakeTransport([HOME]))
        os.environ["MOBILERUN_DEVICE_ID"] = DEVICE
        self.assertEqual(MobilerunBackend(api_key=SECRET, transport=FakeTransport([HOME])).device_id, DEVICE)

    def test_path_id_validation_blocks_traversal_and_control_chars(self):
        for bad in (".", "..", "a/b", "a\\b", "id\r\n"):
            with self.assertRaises(BackendError, msg=bad):
                MobilerunBackend(bad, api_key=SECRET)
        backend, _ = make([HOME])
        for bad in (".", "..", "rec/1", "rec\n1"):
            with self.assertRaises(BackendError, msg=bad):
                backend.stop_recording(bad)

    def test_base_url_validation(self):
        bad_urls = (
            "ftp://x/v1",
            "api.mobilerun.ai/v1",
            "http://api.mobilerun.ai/v1",
            "https://u:p@host/v1",
            "https://api.mobilerun.ai/v1?foo=1",
            "https://api.mobilerun.ai/v1#frag",
            "https://api.mobilerun.ai:99999/v1",
            "https://api.mobilerun.ai/v1\r\n",
        )
        for bad in bad_urls:
            with self.assertRaises(BackendError, msg=bad):
                MobilerunBackend(DEVICE, api_key=SECRET, base_url=bad)
        ok = MobilerunBackend(DEVICE, api_key=SECRET, base_url="http://127.0.0.1:9/v1/")
        self.assertEqual(ok.base_url, "http://127.0.0.1:9/v1")
        os.environ["MOBILERUN_BASE_URL"] = "https://example.test/v9"
        self.assertEqual(MobilerunBackend(DEVICE, api_key=SECRET).base_url, "https://example.test/v9")

    def test_device_id_is_url_encoded(self):
        backend = MobilerunBackend("dev?c#1", api_key=SECRET)
        self.assertEqual(backend._dev("/tap"), "/devices/dev%3Fc%231/tap")

    def test_bearer_header_sent(self):
        backend, t = make([HOME])
        backend.snapshot()
        self.assertEqual(t.calls[0][3]["Authorization"], f"Bearer {SECRET}")

    def test_secret_never_in_repr_or_http_errors(self):
        leaky = lambda *_a: (401, f'{{"error": "bad key {SECRET}"}}'.encode())  # noqa: E731
        backend, _ = make([HOME], extra={("POST", f"/devices/{DEVICE}/tap"): leaky})
        backend.snapshot()
        self.assertNotIn(SECRET, repr(backend))
        self.assertNotIn(SECRET, str(backend))
        with self.assertRaises(BackendError) as cm:
            backend.tap("@e1")
        self.assertNotIn(SECRET, str(cm.exception))
        self.assertIn("HTTP 401", str(cm.exception))

    def test_secret_never_in_transport_failures(self):
        import urllib.error

        def boom(method, url, headers, body, timeout):
            raise urllib.error.URLError(f"connection refused for Bearer {SECRET}")

        backend = MobilerunBackend(DEVICE, api_key=SECRET, transport=boom)
        with self.assertRaises(BackendError) as cm:
            backend.snapshot()
        self.assertNotIn(SECRET, str(cm.exception))
        self.assertNotIn(SECRET, repr(cm.exception.__cause__))

        def slow(method, url, headers, body, timeout):
            raise TimeoutError(SECRET)

        with self.assertRaises(BackendError) as cm:
            MobilerunBackend(DEVICE, api_key=SECRET, transport=slow).snapshot()
        self.assertIn("timed out", str(cm.exception))
        self.assertNotIn(SECRET, str(cm.exception))

    def test_key_file_missing_error_names_path_not_content(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(BackendError) as cm:
                MobilerunBackend(DEVICE, key_file=Path(d) / "nope")
            self.assertIn("nope", str(cm.exception))

    def test_secret_spanning_error_truncation_boundary_is_redacted(self):
        body = ("x" * 290 + SECRET + "tail").encode()
        backend, _ = make([HOME], extra={("POST", f"/devices/{DEVICE}/tap"): (500, body)})
        backend.snapshot()
        with self.assertRaises(BackendError) as cm:
            backend.tap("@e1")
        self.assertNotIn(SECRET[:12], str(cm.exception))
        self.assertIn("***", str(cm.exception))

    def test_empty_post_sets_content_length_zero(self):
        backend, t = make(
            [HOME],
            extra={
                ("POST", f"/devices/{DEVICE}/screenshots"): (200, b"\x89PNG"),
                ("POST", f"/devices/{DEVICE}/recordings/rec-1"): (200, b"{}"),
            },
        )
        backend.screenshot_bytes()
        backend.stop_recording("rec-1")
        self.assertEqual(t.calls[0][3].get("Content-Length"), "0")
        self.assertEqual(t.calls[1][3].get("Content-Length"), "0")

    def test_urllib_transport_blocks_redirects_without_leaking_auth(self):
        from http.server import BaseHTTPRequestHandler, HTTPServer
        import threading

        seen_paths = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                seen_paths.append((self.path, self.headers.get("Authorization")))
                if self.path.endswith("/ui-state?filter=true"):
                    self.send_response(302)
                    self.send_header("Location", "/stolen")
                    self.end_headers()
                else:
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"{}")

            def log_message(self, *_args):
                return

        srv = HTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            backend = MobilerunBackend(DEVICE, api_key=SECRET, base_url=f"http://127.0.0.1:{port}/v1")
            with self.assertRaisesRegex(BackendError, "HTTP 302"):
                backend.snapshot()
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=2)
        self.assertEqual([p for p, _ in seen_paths], [f"/v1/devices/{DEVICE}/ui-state?filter=true"])

    def test_snapshot_handles_malformed_bounds_small_screen_keyboard_and_filter_kb(self):
        small_kb = {
            "a11y_tree": {
                "className": "Application",
                "boundsInScreen": {"left": 0, "top": 0, "right": 375, "bottom": 667},
                "children": [
                    {"className": "Button", "text": "NoBounds"},
                    {"className": "Button", "text": "BadBounds", "boundsInScreen": "oops"},
                    node("Button", "Save", box=(300, 50, 360, 90)),
                    node("Button", "q", box=(5, 450, 40, 490)),
                ],
            },
            "phone_state": {"keyboardVisible": True, "packageName": "com.apple.mobilenotes"},
            "device_context": {"screen_bounds": {"width": 375, "height": 667}},
        }
        backend, _ = make([small_kb])
        snap = backend.snapshot(filter_text="Save")
        self.assertTrue(backend._keyboard_visible)
        self.assertIn("Save", snap.text)
        self.assertNotIn('"q"', snap.text)
        self.assertNotIn("NoBounds", snap.text)
        self.assertNotIn("BadBounds", snap.text)

        neg = {
            "a11y_tree": {"className": "Application", "children": []},
            "phone_state": "invalid",
            "device_context": {"screen_bounds": {"width": -10, "height": 0}},
        }
        backend2, _ = make([neg])
        backend2.snapshot()
        self.assertEqual((backend2.screen_w, backend2.screen_h), (393, 852))


class CliWiringTests(unittest.TestCase):
    def test_flags_parse_and_defaults(self):
        parser = build_parser()
        args = parser.parse_args(
            ["run", "--backend", "mobilerun", "--device-id", DEVICE, "--task", "t", "--policy", "openai",
             "--base-url", "http://127.0.0.1:8089/v1", "--model", "m", "--api-key-env", "K", "--extra-body", "{}"]
        )
        self.assertEqual((args.backend, args.device_id, args.policy, args.model), ("mobilerun", DEVICE, "openai", "m"))
        for cmd in ("snapshot", "mcp"):
            ns = parser.parse_args([cmd, "--backend", "mobilerun", "--device-id", DEVICE, "--mobilerun-key-file", "/x"])
            self.assertEqual((ns.device_id, ns.mobilerun_key_file), (DEVICE, "/x"))
        ns = parser.parse_args(["record", "--backend", "mobilerun", "--out", "o.jsonl"])
        self.assertEqual(ns.backend, "mobilerun")

    def test_make_backend_builds_mobilerun_without_network(self):
        from phoneref.cli import _make_backend

        with tempfile.TemporaryDirectory() as d:
            kf = Path(d) / "key"
            kf.write_text(SECRET + "\n")
            backend = _make_backend("mobilerun", device_id=DEVICE, key_file=str(kf))
        self.assertIsInstance(backend, MobilerunBackend)
        self.assertNotIn(SECRET, repr(backend))
        with self.assertRaises(ValueError):
            _make_backend("nope")

    def test_run_openai_policy_drives_mobilerun_backend(self):
        backend, t = make([HOME, SETTINGS])
        replies = iter(
            [
                {"choices": [{"message": {"content": None, "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "tap", "arguments": '{"ref": "@e2"}'}}]}}]},
                {"choices": [{"message": {"content": None, "tool_calls": [
                    {"id": "c2", "type": "function", "function": {"name": "done", "arguments": '{"summary": "opened"}'}}]}}]},
            ]
        )
        requests = []

        def fake_post(url, body, headers, timeout=60.0):
            requests.append((url, body, headers))
            return next(replies)

        buf = io.StringIO()
        argv = ["run", "--backend", "mobilerun", "--device-id", DEVICE, "--task", "Open Settings",
                "--policy", "openai", "--base-url", "http://127.0.0.1:8089/v1", "--model", "default_model",
                "--api-key-env", "PHONEREF_TEST_NO_SUCH_KEY", "--max-steps", "4"]
        with mock.patch("phoneref.cli._make_backend", return_value=backend) as mk, \
                mock.patch("phoneref.chat.post_json", side_effect=fake_post), mock.patch("sys.stdout", buf):
            rc = main(argv)
        self.assertEqual(rc, 0)
        mk.assert_called_once_with("mobilerun", device_id=DEVICE, key_file=None)
        out = json.loads(buf.getvalue())
        self.assertTrue(out["completed"])
        self.assertEqual([s["tool"] for s in out["steps"]], ["tap", "done"])
        self.assertEqual(requests[0][0], "http://127.0.0.1:8089/v1/chat/completions")
        self.assertEqual(requests[0][1]["model"], "default_model")
        self.assertNotIn("Authorization", requests[0][2])
        self.assertIn(("POST", "/tap", {"x": 65, "y": 611}), t.actions())

    def test_run_openai_requires_model(self):
        buf = io.StringIO()
        with mock.patch("phoneref.cli._make_backend", return_value=make([HOME])[0]), \
                mock.patch.dict(os.environ, {"OPENAI_MODEL": ""}), mock.patch("sys.stderr", buf):
            rc = main(["run", "--backend", "sim", "--task", "x", "--policy", "openai"])
        self.assertEqual(rc, 2)
        self.assertIn("--model", buf.getvalue())

    def test_script_default_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            script = Path(d) / "s.json"
            script.write_text(json.dumps([{"tool": "done", "arguments": {"summary": "ok"}}]))
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                rc = main(["run", "--backend", "sim", "--task", "x", "--script", str(script)])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(buf.getvalue())["summary"], "ok")

    def test_script_conflicts_with_openai_policy(self):
        buf = io.StringIO()
        with mock.patch("phoneref.cli._make_backend", return_value=make([HOME])[0]), mock.patch("sys.stderr", buf):
            rc = main(["run", "--backend", "sim", "--task", "x", "--script", "a.json", "--policy", "openai"])
        self.assertEqual(rc, 2)
        self.assertIn("--script", buf.getvalue())

    def test_non_mobilerun_backend_calls_one_arg_factory(self):
        buf = io.StringIO()
        with mock.patch("phoneref.cli._make_backend", return_value=make([HOME])[0]) as mk, mock.patch("sys.stdout", buf):
            rc = main(["snapshot", "--backend", "sim"])
        self.assertEqual(rc, 0)
        mk.assert_called_once_with("sim")


if __name__ == "__main__":
    unittest.main()
