"""Stateful Python iPhone simulator grounded in real iOS 27 accessibility trees.

Implements `PhoneBackend` across the core apps (Messages, Mail, Calendar, Contacts,
Notes, Reminders, Settings, Phone, Weather, Maps, Spotlight on the Home screen) plus
1 held-out app (`Clock`) and an optional held-out layout variant (`layout="compact_alt"`).

Screens follow the element kinds, labels and ids of `data/real_ios/snapshots/` (raw
`iphone_list_elements` lines): `Cell` rows in Mail/Reminders, nav and tab bars,
descriptive static text, switches with on/off values, and the on-screen keyboard
while a text input is focused. Apps resume where they were left (real iOS: Settings
reopens on the last page you visited), and `PhoneState.ui_start` can start an episode
inside an app or with a background app parked on a sub-page.
"""

from __future__ import annotations

import datetime as _dt
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable

from phoneref.backend import BackendError, PhoneBackend
from phoneref.schema import resolve_bundle_id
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
    default_phone_state,
)
from phoneref.tree import Element, Snapshot, _is_noise, render_snapshot

SPRINGBOARD = "com.apple.springboard"

# Root navigation stack per app (what a cold launch shows).
APP_ROOTS: dict[str, list[tuple[str, dict[str, Any]]]] = {
    "com.apple.MobileSMS": [("messages_list", {})],
    "com.apple.mobilemail": [("mail_mailboxes", {}), ("mail_list", {"folder": "Inbox"})],
    "com.apple.mobilecal": [("calendar_main", {})],
    "com.apple.MobileAddressBook": [("contacts_list", {})],
    "com.apple.mobilenotes": [("notes_folders", {}), ("notes_list", {"folder": "Notes"})],
    "com.apple.reminders": [("reminders_main", {}), ("reminders_list", {"list": "Reminders"})],
    "com.apple.Preferences": [("settings_main", {})],
    "com.apple.mobiletimer": [("clock_alarms", {})],
    "com.apple.mobilephone": [("phone_calls", {})],
    "com.apple.weather": [("weather_list", {})],
    "com.apple.Maps": [("maps_main", {})],
}

MAIL_FOLDERS = ("Inbox", "VIP", "Drafts", "Sent", "Junk", "Archive", "Trash")

# Apps the simulator can open (an Icon tap launches them); every other icon is decoration.
SUPPORTED_APPS: tuple[str, ...] = ("Messages", "Mail", "Calendar", "Contacts", "Notes", "Reminders", "Settings",
                                   "Clock", "Weather", "Maps", "Phone")
# Home Screen page 1 in on-screen order: (app, badge/value). Apps listed in
# `PhoneState.home_page2_apps` move from here to page 2 (real iOS: dragged off page 1).
HOME_PAGE1_APPS: tuple[str, ...] = ("Messages", "Mail", "Calendar", "Contacts", "Notes", "Reminders", "Settings",
                                    "Clock", "Weather", "Maps", "Photos", "Camera", "App Store", "Wallet", "Health",
                                    "Files")
DOCK_APPS: tuple[str, ...] = ("Phone", "Safari", "Music")
# Stock apps that always live on page 2 (the "Page 1 of 2" indicator on page 1).
HOME_PAGE2_APPS: tuple[str, ...] = ("Books", "Podcasts", "Translate", "Shortcuts", "Find My", "Calculator",
                                    "Freeform", "Journal", "Tips", "Stocks", "Voice Memos", "Measure", "Compass",
                                    "Magnifier")
# App Library folders (real iOS groups every installed app by category).
APP_LIBRARY_FOLDERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Suggestions", ("Settings", "Messages", "Calendar", "Phone")),
    ("Productivity & Finance", ("Mail", "Calendar", "Reminders", "Notes", "Files", "Wallet", "Stocks", "Shortcuts",
                                "Freeform")),
    ("Social", ("Messages", "Phone", "Contacts")),
    ("Utilities", ("Settings", "Clock", "Calculator", "Find My", "Measure", "Compass", "Magnifier", "Voice Memos",
                   "Translate")),
    ("Information & Reading", ("Weather", "Maps", "Books", "Tips", "Journal")),
    ("Creativity", ("Photos", "Camera")),
    ("Entertainment", ("Music", "Podcasts", "App Store", "Safari", "Health")),
)
INSTALLED_APPS: tuple[str, ...] = tuple(dict.fromkeys(HOME_PAGE1_APPS + DOCK_APPS + HOME_PAGE2_APPS))

# Grey placeholder text iOS reports as an empty field's AX value (Mail's search bar reads
# value "Search" while it is empty). Typing into such a field never needs `clear`.
PLACEHOLDER_VALUES = frozenset({"search", "search maps", "search for a city or airport", "add note", "app library"})


def is_placeholder_value(label: str, value: str) -> bool:
    """True when an input's AX value is empty or only its placeholder (not real typed text)."""
    v = (value or "").strip()
    return not v or v == (label or "").strip() or v.lower() in PLACEHOLDER_VALUES


def _focus_key(kind: str, label: str, element_id: str = "") -> str:
    return f"{kind}|{label}|{element_id}"


def _unfocus(params: dict[str, Any]) -> None:
    params.pop("_kb", None)
    params.pop("_focus", None)

# Keyboard rows as dumped by iphone-control (y = 602/656/710/764 on a 393x852 screen).
_KEY_ROWS: list[tuple[int, list[tuple[str, int]]]] = [
    (602, [(k, 24 + i * 39) for i, k in enumerate("qwertyuiop")]),
    (656, [(k, 44 + i * 39) for i, k in enumerate("asdfghjkl")]),
    (710, [("shift", 30)] + [(k, 82 + i * 39) for i, k in enumerate("zxcvbnm")] + [("delete", 365)]),
]

# Settings pages without dedicated logic: (title, [(kind, label, value)]).
_STATIC_PAGES: dict[str, tuple[str, list[tuple[str, str, str]]]] = {
    "family": ("Family", [("StaticText", "Family Sharing", ""), ("Other", "Share subscriptions, purchases, location and more with up to five family members.", ""), ("Button", "Add Member", ""), ("Button", "Subscriptions", ""), ("Button", "Purchase Sharing", ""), ("Button", "Location Sharing", "")]),
    "cellular": ("Cellular", [("Switch", "Cellular Data", "1"), ("Button", "Cellular Data Options, Roaming Off", ""), ("Switch", "Personal Hotspot", "0"), ("Other", "CELLULAR DATA", ""), ("Button", "Current Period, 3.2 GB", ""), ("Button", "Current Period Roaming, Zero KB", "")]),
    "hotspot": ("Personal Hotspot", [("Switch", "Allow Others to Join", "0"), ("Button", "Wi-Fi Password, ••••••••", ""), ("Switch", "Maximize Compatibility", "0"), ("Other", "Personal Hotspot on your iPhone can provide internet access to other devices.", "")]),
    "accessibility": ("Accessibility", [("Other", "VISION", ""), ("Button", "VoiceOver, Off", ""), ("Button", "Zoom, Off", ""), ("Button", "Display & Text Size", ""), ("Button", "Motion", ""), ("Button", "Spoken Content", ""), ("Other", "PHYSICAL AND MOTOR", ""), ("Button", "Touch", ""), ("Button", "Face ID & Attention", "")]),
    "action_button": ("Action Button", [("Other", "Press and hold the Action button to switch to Silent Mode.", ""), ("Button", "Silent Mode", ""), ("Button", "Focus", ""), ("Button", "Camera", ""), ("Button", "Flashlight", "")]),
    "camera": ("Camera", [("Button", "Formats", ""), ("Button", "Record Video, 1080p at 30 fps", ""), ("Button", "Record Slo-mo, 1080p at 240 fps", ""), ("Switch", "Grid", "0"), ("Switch", "Mirror Front Camera", "1"), ("Switch", "Scan QR Codes", "1")]),
    "control_center": ("Control Center", [("Switch", "Access Within Apps", "1"), ("Other", "Swipe down from the top-right edge to open Control Center.", ""), ("Button", "Show Home Controls", "")]),
    "home_screen": ("Home Screen & App Library", [("Button", "Add to Home Screen", "1"), ("Button", "App Library Only", "0"), ("Switch", "Show in App Library", "1"), ("Switch", "Show on Home Screen", "1")]),
    "search": ("Search", [("Switch", "Show Recent Searches", "1"), ("Switch", "Show Related Content", "1"), ("Button", "Siri Suggestions", ""), ("Other", "APPS", ""), ("Button", "App Store", ""), ("Button", "Calendar", ""), ("Button", "Mail", "")]),
    "siri": ("Siri", [("Button", "Talk & Type to Siri, Off", ""), ("Button", "Language, English (United States)", ""), ("Button", "Voice, American (Voice 4)", ""), ("Button", "Siri Responses", ""), ("Button", "Messaging with Siri", "")]),
    "standby": ("StandBy", [("Switch", "StandBy", "1"), ("Other", "StandBy shows a full-screen experience when iPhone is charging and on its side.", ""), ("Button", "Display, Automatically", ""), ("Switch", "Show Notifications", "1")]),
    "wallpaper": ("Wallpaper", [("Button", "Add New Wallpaper", ""), ("Button", "Customize", ""), ("Other", "CURRENT", "")]),
    "screen_time": ("Screen Time", [("Button", "App & Website Activity", ""), ("Button", "Downtime", ""), ("Button", "App Limits", ""), ("Button", "Always Allowed", ""), ("Button", "Screen Distance", ""), ("Button", "Content & Privacy Restrictions", ""), ("Button", "Lock Screen Time Settings", "")]),
    "face_id": ("Face ID & Passcode", [("Other", "USE FACE ID FOR:", ""), ("Switch", "iPhone Unlock", "1"), ("Switch", "Apple Pay", "1"), ("Switch", "Password AutoFill", "1"), ("Button", "Set Up an Alternate Appearance", ""), ("Button", "Turn Passcode Off", ""), ("Button", "Change Passcode", "")]),
    "sos": ("Emergency SOS", [("Switch", "Call with Hold and Release", "1"), ("Switch", "Call with 5 Button Presses", "1"), ("Button", "Crash Detection", ""), ("Button", "Emergency Contacts", "")]),
    "privacy": ("Privacy & Security", [("StaticText", "Control which apps can access your data, location, camera, and microphone, and manage safety protections. Learn more…", ""), ("Button", "Location Services, On", ""), ("Button", "Tracking, 0", ""), ("Button", "Bluetooth, 3", ""), ("Button", "Calendars, None", ""), ("Button", "Contacts, None", ""), ("Button", "Files & Folders, None", ""), ("Button", "Focus, None", ""), ("Button", "Health, None", "")]),
    "location": ("Location Services", [("Switch", "Location Services", "1"), ("Button", "Location Alerts", ""), ("Button", "Share My Location", ""), ("Button", "Camera, While Using", ""), ("Button", "Maps, While Using", ""), ("Button", "Weather, Always", "")]),
    "bt_privacy": ("Bluetooth", [("Other", "Apps that have requested access to Bluetooth will appear here.", ""), ("Switch", "AirDrop Helper", "1"), ("Switch", "Fitness", "0")]),
    "about": ("About", [("Button", "Name, Alex’s iPhone", ""), ("StaticText", "iOS Version, 27.2.1", ""), ("StaticText", "Model Name, iPhone 14 Pro", ""), ("StaticText", "Model Number, MQ0J3LL/A", ""), ("StaticText", "Songs, 0", ""), ("StaticText", "Photos, 1,204", ""), ("StaticText", "Capacity, 128 GB", ""), ("StaticText", "Available, 41.3 GB", "")]),
    "software_update": ("Software Update", [("Button", "Automatic Updates, On", ""), ("StaticText", "iOS 27.2.1", ""), ("StaticText", "iOS is up to date", "")]),
    "storage": ("iPhone Storage", [("StaticText", "iPhone, 86.7 GB of 128 GB Used", ""), ("Button", "Photos, 31.2 GB", ""), ("Button", "Messages, 6.4 GB", ""), ("Button", "Mail, 2.1 GB", "")]),
    "battery_health": ("Battery Health & Charging", [("StaticText", "Maximum Capacity, 91%", ""), ("Switch", "Optimized Battery Charging", "1"), ("Switch", "Clean Energy Charging", "1")]),
    "show_previews": ("Show Previews", [("Button", "Always", "0"), ("Button", "When Unlocked", "1"), ("Button", "Never", "0")]),
}

# Main Settings list in on-screen order: (label-or-callable key, element id, page).
_SETTINGS_ROWS: list[tuple[str, str, str]] = [
    ("account", "com.apple.settings.primaryAppleAccount", "family"),
    ("Family", "com.apple.settings.family", "family"),
    ("airplane", "com.apple.settings.airplaneMode", ""),
    ("wifi", "com.apple.settings.wifi", "settings_wifi"),
    ("bluetooth", "com.apple.settings.bluetooth", "settings_bluetooth"),
    ("Cellular", "com.apple.settings.cellular", "cellular"),
    ("Personal Hotspot, Off", "com.apple.settings.personalHotspot", "hotspot"),
    ("Battery", "com.apple.settings.battery", "settings_battery"),
    ("General", "com.apple.settings.general", "settings_general"),
    ("Accessibility", "com.apple.settings.accessibility", "accessibility"),
    ("Action Button", "com.apple.settings.actionButton", "action_button"),
    ("Camera", "com.apple.settings.camera", "camera"),
    ("Control Center", "com.apple.settings.controlCenter", "control_center"),
    ("Display & Brightness", "com.apple.settings.display", "settings_display"),
    ("Home Screen & App Library", "com.apple.settings.homeScreen", "home_screen"),
    ("Search", "com.apple.settings.search", "search"),
    ("Siri", "com.apple.settings.siri", "siri"),
    ("StandBy", "com.apple.settings.standBy", "standby"),
    ("Wallpaper", "com.apple.settings.wallpaper", "wallpaper"),
    ("Notifications", "com.apple.settings.notifications", "settings_notifications"),
    ("Sounds & Haptics", "com.apple.settings.sounds", "settings_sounds"),
    ("Focus", "com.apple.settings.focus", "settings_focus"),
    ("Screen Time", "com.apple.settings.screenTime", "screen_time"),
    ("Face ID & Passcode", "com.apple.settings.faceID", "face_id"),
    ("Emergency SOS", "com.apple.settings.sos", "sos"),
    ("Privacy & Security", "com.apple.settings.privacy", "privacy"),
]

# Settings search index: (result label, breadcrumb, target page). Order = ranking; real
# Settings ranks "Bluetooth, Privacy & Security" above the main Bluetooth page.
_SETTINGS_SEARCH: list[tuple[str, str, str]] = [
    ("Bluetooth", "Privacy & Security", "bt_privacy"),
    ("Bluetooth", "", "settings_bluetooth"),
    ("Wi-Fi", "", "settings_wifi"),
    ("Airplane Mode", "", "settings_main"),
    ("Silent Mode", "Sounds & Haptics", "settings_sounds"),
    ("Sounds & Haptics", "", "settings_sounds"),
    ("Change with Buttons", "Sounds & Haptics", "settings_sounds"),
    ("Low Power Mode", "Battery", "settings_battery"),
    ("Battery", "", "settings_battery"),
    ("Display & Brightness", "", "settings_display"),
    ("Dark", "Display & Brightness", "settings_display"),
    ("True Tone", "Display & Brightness", "settings_display"),
    ("Night Shift", "Display & Brightness", "settings_display"),
    ("Raise to Wake", "Display & Brightness", "settings_display"),
    ("Notifications", "", "settings_notifications"),
    ("Scheduled Summary", "Notifications", "scheduled_summary"),
    ("Announce Notifications", "Notifications", "announce"),
    ("Focus", "", "settings_focus"),
    ("Do Not Disturb", "Focus", "settings_focus"),
    ("Share Across Devices", "Focus", "settings_focus"),
    ("AirDrop", "General", "settings_airdrop"),
    ("General", "", "settings_general"),
    ("About", "General", "about"),
    ("Location Services", "Privacy & Security", "location"),
    ("Wallpaper", "", "wallpaper"),
    ("Add New Wallpaper", "Wallpaper", "wallpaper"),
]


@dataclass
class _ScreenEntry:
    screen: str
    params: dict[str, Any] = field(default_factory=dict)
    scroll: int = 0
    step: int = 1  # rows moved by one swipe (set by the last pagination)


def _stack_from_spec(spec: list[dict[str, Any]]) -> list[_ScreenEntry]:
    return [_ScreenEntry(str(e["screen"]), dict(e.get("params") or {}), int(e.get("scroll", 0))) for e in spec]


class _Builder:
    """Collects raw elements plus tap/type handlers for one screen render."""

    def __init__(self) -> None:
        self.elements: list[Element] = []
        self.taps: dict[tuple[str, str, str, int, int], Callable[[], None]] = {}
        self.types: dict[tuple[str, str, str, int, int], Callable[[str, bool, bool], None]] = {}
        self.inputs: set[tuple[str, str, str, int, int]] = set()
        self.scroll_hint = ""
        self.y = 130

    def __iter__(self):
        # Older callers (tests/test_tree.py) unpack ``raw, *_ = sim._build_screen()``.
        return iter((self.elements, self.taps, self.types))

    def add(
        self,
        kind: str,
        label: str,
        *,
        element_id: str = "",
        value: str = "",
        x: int = 196,
        y: int | None = None,
        w: int = 361,
        h: int = 44,
        on_tap: Callable[[], None] | None = None,
        on_type: Callable[[str, bool, bool], None] | None = None,
        selected: bool = False,
        disabled: bool = False,
    ) -> None:
        if y is None:
            yy = self.y
            self.y += max(h, 20) + 8
        else:
            yy = y
        # Keep (kind, label, id, x, y) unique so handlers never collide.
        while any(
            e.kind == kind and e.label == label and e.element_id == element_id and e.x == x and e.y == yy
            for e in self.elements
        ):
            yy += 1
        el = Element(kind=kind, label=label, element_id=element_id, value=value, x=x, y=yy, w=w, h=h,
                     selected=selected, disabled=disabled)
        self.elements.append(el)
        key = (el.kind, el.label, el.element_id, el.x, el.y)
        if on_tap is not None:
            self.taps[key] = on_tap
        if on_type is not None:
            self.types[key] = on_type
            self.inputs.add(key)


class iPhoneSimulator(PhoneBackend):
    """Deterministic, stateful iPhone accessibility-tree simulator."""

    PAGE_SIZE = 10  # default visible list rows (contacts list); other lists set their own

    def __init__(
        self,
        state: PhoneState | None = None,
        *,
        layout: str = "default",
    ) -> None:
        self.state: PhoneState = state.clone() if state is not None else default_phone_state()
        self.layout: str = layout  # "default" or held-out "compact_alt"
        self.bundle_id: str = SPRINGBOARD
        self._stack: list[_ScreenEntry] = [_ScreenEntry("home")]
        self._resume: dict[str, list[_ScreenEntry]] = {}
        self._id_counter: int = 100
        self._last_snapshot: Snapshot | None = None
        self._tap_handlers: dict[str, Callable[[], None]] = {}
        self._type_handlers: dict[str, Callable[[str, bool, bool], None]] = {}
        self._input_refs: set[str] = set()
        self._apply_ui_start(self.state.ui_start or {})

    def _apply_ui_start(self, spec: dict[str, Any]) -> None:
        for app, stack in (spec.get("resume") or {}).items():
            bundle = resolve_bundle_id(app)
            if stack:
                self._resume[bundle] = _stack_from_spec(stack)
        app = spec.get("app") or ""
        if app:
            bundle = resolve_bundle_id(app)
            if bundle != SPRINGBOARD:
                self.bundle_id = bundle
                self._stack = _stack_from_spec(spec.get("stack") or []) or self._root_stack(bundle)
        elif spec.get("stack"):
            self._stack = _stack_from_spec(spec["stack"])  # e.g. Spotlight open over Home

    def _next_id(self, prefix: str) -> str:
        self._id_counter += 1
        return f"{prefix}-{self._id_counter}"

    @property
    def current(self) -> _ScreenEntry:
        return self._stack[-1]

    @property
    def stack_screens(self) -> list[str]:
        return [e.screen for e in self._stack]

    def _push(self, screen: str, **params: Any) -> None:
        self._stack.append(_ScreenEntry(screen=screen, params=dict(params), scroll=0))

    def _pop(self) -> None:
        if len(self._stack) > 1:
            self._stack.pop()

    def _replace(self, screen: str, **params: Any) -> None:
        self._stack[-1] = _ScreenEntry(screen=screen, params=dict(params), scroll=0)

    def _lbl(self, default_label: str, alt_label: str) -> str:
        return alt_label if self.layout == "compact_alt" else default_label

    @staticmethod
    def _root_stack(bundle: str) -> list[_ScreenEntry]:
        return [_ScreenEntry(s, dict(p)) for s, p in APP_ROOTS[bundle]]

    # ------------------------------------------------------------------
    # PhoneBackend interface
    # ------------------------------------------------------------------

    def snapshot(self, *, filter_text: str = "") -> Snapshot:
        b = self._build_screen()
        snap = render_snapshot(
            b.elements,
            bundle_id=self.bundle_id,
            screen=self.current.screen,
            scroll_hint=b.scroll_hint,
            filter_text=filter_text,
            drop_noise=True,  # same as the real iphone-control backend
        )
        # Map @eN refs to handlers using element identity (kind, label, element_id, x, y)
        self._tap_handlers = {}
        self._type_handlers = {}
        self._input_refs = set()
        for ref, el in snap.refs.items():
            key = (el.kind, el.label, el.element_id, el.x, el.y)
            if key in b.taps:
                self._tap_handlers[ref] = b.taps[key]
            if key in b.types:
                self._type_handlers[ref] = b.types[key]
            if key in b.inputs:
                self._input_refs.add(ref)
        self._last_snapshot = snap
        return snap

    def tap(self, ref: str) -> Snapshot:
        if self._last_snapshot is None:
            self.snapshot()
        assert self._last_snapshot is not None
        if ref not in self._last_snapshot.refs:
            raise BackendError(f"Unknown ref {ref!r} on screen {self.current.screen!r}")
        el = self._last_snapshot.refs[ref]
        if ref in self._input_refs:
            self.current.params["_kb"] = True  # tapping a field focuses it
            self.current.params["_focus"] = _focus_key(el.kind, el.label, el.element_id)
        else:
            _unfocus(self.current.params)
        handler = self._tap_handlers.get(ref)
        if handler is not None:
            handler()
        return self.snapshot()

    def type_text(
        self,
        ref: str,
        text: str,
        *,
        clear: bool = False,
        submit: bool = False,
    ) -> Snapshot:
        if self._last_snapshot is None:
            self.snapshot()
        assert self._last_snapshot is not None
        if ref not in self._last_snapshot.refs:
            raise BackendError(f"Unknown ref {ref!r} on screen {self.current.screen!r}")
        el = self._last_snapshot.refs[ref]
        handler = self._type_handlers.get(ref)
        if handler is None:
            raise BackendError(f"Element {ref} ({el.kind} {el.label!r}) is not a text input")
        entry = self.current
        entry.params["_kb"] = True
        entry.params["_focus"] = _focus_key(el.kind, el.label, el.element_id)
        handler(text, clear, submit)
        if submit:
            # Return/Search dismisses the keyboard (also on a screen the handler pushed).
            _unfocus(entry.params)
            _unfocus(self.current.params)
        return self.snapshot()

    def is_focused(self, ref: str) -> bool:
        """True when `ref` (on the last snapshot) is the text input holding keyboard focus."""
        snap = self._last_snapshot
        if snap is None or ref not in snap.refs or ref not in self._input_refs:
            return False
        params = self.current.params
        el = snap.refs[ref]
        return bool(params.get("_kb")) and params.get("_focus") == _focus_key(el.kind, el.label, el.element_id)

    def swipe(self, direction: str) -> Snapshot:
        _unfocus(self.current.params)
        if direction == "up":
            self.current.scroll += max(1, self.current.step)
        elif direction == "down":
            self.current.scroll = max(0, self.current.scroll - max(1, self.current.step))
        elif direction == "right" and len(self._stack) > 1:
            self._pop()
        elif direction == "left" and self.bundle_id == SPRINGBOARD:
            # Home page 1 -> page 2 -> App Library (real iOS paging; swipe right goes back).
            if self.current.screen == "home":
                self._push("home_page2")
            elif self.current.screen == "home_page2":
                self._push("app_library", query="")
        return self.snapshot()

    def _park(self) -> None:
        if self.bundle_id != SPRINGBOARD:
            for e in self._stack:
                _unfocus(e.params)
            self._resume[self.bundle_id] = self._stack

    def open_app(self, app: str) -> Snapshot:
        bundle_id = resolve_bundle_id(app)
        if bundle_id == SPRINGBOARD:
            return self.home()
        if bundle_id not in APP_ROOTS:
            raise BackendError(f"Simulator does not support bundle_id {bundle_id!r}")
        if bundle_id != self.bundle_id:
            self._park()
            self.bundle_id = bundle_id
            self._stack = self._resume.pop(bundle_id, None) or self._root_stack(bundle_id)
        return self.snapshot()

    def back(self) -> Snapshot:
        top = self.current
        if top.params.get("query") and top.screen in ("settings_main", "mail_list", "notes_list", "contacts_list"):
            top.params["query"] = ""  # Cancel search
            _unfocus(top.params)
        elif len(self._stack) > 1:
            self._pop()
        return self.snapshot()

    def home(self) -> Snapshot:
        self._park()
        self.bundle_id = SPRINGBOARD
        self._stack = [_ScreenEntry("home")]
        return self.snapshot()

    # ------------------------------------------------------------------
    # Builder helpers
    # ------------------------------------------------------------------

    def _paginate(self, items: list[Any], page_size: int | None = None) -> tuple[list[Any], str]:
        size = page_size or self.PAGE_SIZE
        entry = self.current
        entry.step = max(1, size - 2)
        if len(items) <= size:
            entry.scroll = 0
            return items, ""
        max_offset = max(0, len(items) - size)
        if entry.scroll > max_offset:
            entry.scroll = max_offset
        start = entry.scroll
        end = min(len(items), start + size)
        return items[start:end], f"{start + 1}-{end}/{len(items)}"

    @staticmethod
    def _writer(params: dict[str, Any], key: str) -> Callable[[str, bool, bool], None]:
        def _write(text: str, clear: bool, _submit: bool) -> None:
            if clear or not params.get(key):
                params[key] = text
            else:
                params[key] = str(params[key]) + text
        return _write

    def _keyboard(self, b: _Builder, return_key: str = "return") -> None:
        for y, row in _KEY_ROWS:
            for label, x in row:
                b.add("Key", label, x=x, y=y, w=50 if label in ("shift", "delete") else 39, h=54)
        b.add("Key", "numbers", element_id="more", x=29, y=764, w=48, h=54)
        b.add("Key", "Emoji", element_id="emoji", x=77, y=764, w=48, h=54)
        b.add("Key", "space", x=198, y=764, w=193, h=54)
        b.add("Key", return_key, element_id=return_key.capitalize(), x=342, y=764, w=97, h=54)
        b.add("Button", "Next keyboard", value="Emoji", x=42, y=818, w=68, h=69)
        b.add("Button", "Dictate", element_id="dictation", x=350, y=818, w=68, h=69)

    def _nav(self, b: _Builder, back_label: str, title: str = "", *, back_id: str = "BackButton",
             right: list[tuple[str, Callable[[], None] | None]] | None = None) -> None:
        if back_label:
            b.add("Button", back_label, element_id=back_id, x=38, y=81, w=44, h=44, on_tap=self._pop)
        if title:
            b.add("StaticText", title, x=196, y=82, w=160, h=21)
        for i, (lbl, fn) in enumerate(right or []):
            b.add("Button", lbl, x=355 - i * 56, y=81, w=44, h=36, on_tap=fn)

    def _tab_bar(self, b: _Builder, tabs: list[tuple[str, str]], current: str) -> None:
        n = len(tabs)
        for i, (lbl, scr) in enumerate(tabs):
            b.add("Button", lbl, x=int(393 * (i + 0.5) / n), y=800, w=88, h=48, selected=(scr == current),
                  on_tap=lambda s=scr: self._replace(s))

    # ------------------------------------------------------------------
    # Screen dispatch
    # ------------------------------------------------------------------

    def _build_screen(self) -> _Builder:
        b = _Builder()
        screen = self.current.screen
        params = self.current.params
        fn = getattr(self, f"_s_{screen}", None)
        if fn is None:
            if screen in _STATIC_PAGES or screen in ("scheduled_summary", "announce"):
                fn = self._s_settings_page
            elif screen.startswith("clock_"):
                fn = self._s_clock
            else:
                raise BackendError(f"Unknown screen {screen!r}")
        fn(b, params)
        if params.get("_kb"):
            self._keyboard(b, "search" if params.get("_kb_search") else "return")
        # Raw screens carry real-phone noise (Dictate, keyboard keys); the backend renders with
        # drop_noise=True, so strip it here and both render paths agree.
        b.elements = [e for e in b.elements if not _is_noise(e)]
        return b

    # ==================== HOME + SPOTLIGHT ====================

    def _home_values(self) -> dict[str, str]:
        unread_msgs = sum(t.unread for t in self.state.messages)
        unread_mail = sum(1 for m in self.state.emails if m.folder == "Inbox" and m.unread)
        return {
            "Messages": f"{unread_msgs} unread messages" if unread_msgs else "",
            "Mail": f"{unread_mail} unread emails" if unread_mail else "No unread emails",
            "Calendar": self.state.current_date,
            "Clock": self.state.current_time,
        }

    def _app_tap(self, name: str) -> Callable[[], None] | None:
        return (lambda n=name: self.open_app(n)) if name in SUPPORTED_APPS else None

    def _page_pill(self, b: _Builder, page: int) -> None:
        b.add("Slider", "Search", element_id="spotlight-pill", value=f"Page {page} of 2", x=197, y=698, w=78, h=30,
              on_tap=lambda: self._push("spotlight", query="", _kb=True, _focus=_focus_key("TextField", "Search")))

    def _dock(self, b: _Builder) -> None:
        for i, name in enumerate(DOCK_APPS):
            b.add("Icon", name, x=110 + i * 87, y=785, w=68, h=68, on_tap=self._app_tap(name))

    def _s_home(self, b: _Builder, params: dict[str, Any]) -> None:
        moved = set(self.state.home_page2_apps)
        vals = self._home_values()
        apps = [(name, vals.get(name, "")) for name in HOME_PAGE1_APPS if name not in moved]
        if self.layout == "compact_alt":
            apps = list(reversed(apps))
        for i, (name, val) in enumerate(apps):
            ax, ay = 60 + (i % 4) * 91, 124 + (i // 4) * 98
            b.add("Icon", name, value=val, x=ax, y=ay, w=68, h=91, on_tap=self._app_tap(name))
        self._page_pill(b, 1)
        self._dock(b)

    def _s_home_page2(self, b: _Builder, params: dict[str, Any]) -> None:
        vals = self._home_values()
        moved = [a for a in self.state.home_page2_apps if a in HOME_PAGE1_APPS]
        for i, name in enumerate(moved + [a for a in HOME_PAGE2_APPS if a not in moved]):
            ax, ay = 60 + (i % 4) * 91, 124 + (i // 4) * 98
            b.add("Icon", name, value=vals.get(name, ""), x=ax, y=ay, w=68, h=91, on_tap=self._app_tap(name))
        self._page_pill(b, 2)
        self._dock(b)

    def _s_app_library(self, b: _Builder, params: dict[str, Any]) -> None:
        q = str(params.get("query", ""))
        b.add("SearchField", "App Library", value=q or "App Library", x=196, y=70, w=361, h=40,
              on_type=self._writer(params, "query"))
        if q:
            b.add("Button", "Clear text", x=356, y=70, w=24, h=24, on_tap=lambda: params.__setitem__("query", ""))
            hits = sorted(a for a in INSTALLED_APPS if a.lower().startswith(q.lower().strip()))
            b.y = 130
            for name in hits:
                b.add("Button", name, h=50, on_tap=self._app_tap(name))
            if not hits:
                b.add("StaticText", "No Results", y=281)
            return
        b.y = 130
        for folder, members in APP_LIBRARY_FOLDERS:
            b.add("StaticText", folder, h=20)
            for name in members:
                b.add("Button", name, h=30, on_tap=self._app_tap(name))

    def _spotlight_hits(self, q: str) -> tuple[list[Contact], list[CalendarEvent], list[str]]:
        ql = q.lower().strip()
        if not ql:
            return [], [], []
        contacts = [c for c in self.state.contacts if ql in c.full_name.lower()]
        events = [e for e in self.state.calendar_events if ql in e.title.lower()]
        # Every installed app is searchable (wherever it sits); uninstalled apps never match.
        apps = [a for a in INSTALLED_APPS if a.lower().startswith(ql)]
        return contacts, events, apps

    def _s_spotlight(self, b: _Builder, params: dict[str, Any]) -> None:
        q = str(params.get("query", ""))
        contacts, events, apps = self._spotlight_hits(q)
        if not q:
            b.add("StaticText", "Siri Suggestions", x=74, y=80, w=140, h=24)
            b.add("Button", "Show More", x=337, y=80, w=80, h=24)
            for i, a in enumerate(("Calendar", "Phone", "Weather", "Notes")):
                b.add("Button", a, x=64 + i * 88, y=155, w=60, h=80, on_tap=lambda n=a: self.open_app(n))
            b.add("StaticText", "Suggestions before and as you type are personalized. You can adjust this in settings.", y=251, w=353, h=40)
        else:
            top = contacts[0] if contacts else None
            if apps:
                b.add("StaticText", "Top Hit", x=42, y=80, w=70, h=20)
                b.add("Button", apps[0], y=130, h=60, on_tap=self._app_tap(apps[0]))
            elif top is not None:
                b.add("StaticText", "Top Hit", x=42, y=80, w=70, h=20)
                b.add("Button", top.full_name, y=159, h=60, on_tap=lambda c=top: self._push("spotlight_contact", contact_id=c.id))
                b.add("Button", "message", x=293, y=159, w=40, h=40)
                b.add("Button", "Call", x=339, y=159, w=40, h=40)
            b.y = 240
            b.add("StaticText", "Suggestions", x=61, h=20)
            b.add("Other", q, h=40)
            for c in contacts[1:5]:
                b.add("Button", c.full_name, on_tap=lambda cc=c: self._push("spotlight_contact", contact_id=cc.id))
            if events:
                b.add("StaticText", "Calendar", x=49, h=20)
                b.add("Button", "Search in App", x=319, y=b.y - 28, w=90, h=20)
                for ev in events[:3]:
                    when = "all-day" if ev.all_day else f"{ev.start_time} – {ev.end_time}"
                    b.add("Button", f"{ev.title}, {ev.date}, {when}",
                          on_tap=lambda e=ev: self._open_app_at("Calendar", "calendar_detail", event_id=e.id))
            if not (contacts or events or apps):
                b.add("StaticText", "No Results", y=281)
        b.add("TextField", "Search", value=q, x=197, y=519, w=330, h=36,
              on_type=self._writer(params, "query"))
        if q:
            b.add("Button", "Clear text", x=358, y=519, w=24, h=24, on_tap=lambda: params.__setitem__("query", ""))

    def _s_spotlight_contact(self, b: _Builder, params: dict[str, Any]) -> None:
        c = next((x for x in self.state.contacts if x.id == params["contact_id"]), None)
        if c is None:
            b.add("StaticText", "Contact not found")
            return
        b.add("Button", c.full_name, y=172, h=60, on_tap=lambda: self._open_app_at("Contacts", "contacts_detail", contact_id=c.id))
        for i, a in enumerate(("message", "call", "video", "mail", "Info")):
            b.add("Button", a, x=49 + i * 74, y=251, w=60, h=50, disabled=(a == "video"))
        b.add("StaticText", "Contact", x=45, y=448, w=70, h=20)
        if c.phone:
            b.add("Button", f"mobile:, {c.phone}", y=491)
        if c.email:
            b.add("Button", f"home:, {c.email}", y=544)
        b.add("StaticText", "Related Searches", x=79, y=595, w=150, h=20)
        b.add("Other", c.full_name, y=640)
        b.add("TextField", "Search", value=str(params.get("query", c.full_name)), x=197, y=800, w=300, h=36,
              on_type=lambda t, clr, s: (self._pop(), self.current.params.__setitem__("query", t)))

    def _open_app_at(self, app: str, screen: str, **params: Any) -> None:
        self.open_app(app)
        self._push(screen, **params)

    # ==================== MESSAGES ====================

    def _s_messages_list(self, b: _Builder, params: dict[str, Any]) -> None:
        q = params.get("query", "")
        b.add("Button", "Edit", x=38, y=81, w=44, h=36)
        b.add("StaticText", "Messages", x=80, y=128, w=120, h=32)
        b.add("Button", "Filter", x=300, y=81, w=44, h=36)
        b.add("Button", self._lbl("Compose", "New Message"), element_id="compose-button", x=355, y=81, w=36, h=36,
              on_tap=lambda: self._push("messages_compose", to="", body=""))
        b.add("SearchField", "Search", value=q or "Search", y=180, h=36, on_type=self._writer(params, "query"))
        b.y = 230
        ql = str(q).lower()
        filtered = [
            t for t in self.state.messages
            if not ql or ql in t.contact_name.lower() or ql in t.handle.lower()
            or any(ql in m.text.lower() for m in t.messages)
        ]
        page, b.scroll_hint = self._paginate(filtered, 8)
        for t in page:
            last_txt = t.messages[-1].text if t.messages else ""
            unread_tag = f"{t.unread} unread, " if t.unread else ""
            label = f"{t.contact_name} ({t.handle}): {unread_tag}{last_txt}"

            def _open_thread(thread_id: str = t.id) -> None:
                for th in self.state.messages:
                    if th.id == thread_id:
                        th.unread = 0
                        break
                self._push("messages_thread", thread_id=thread_id, draft="")

            b.add("Button", label, element_id=f"thread-{t.id}", h=72, on_tap=_open_thread)
        if not filtered:
            b.add("StaticText", "No Results" if q else "No Messages", y=420)

    def _s_messages_thread(self, b: _Builder, params: dict[str, Any]) -> None:
        thread = next((t for t in self.state.messages if t.id == params["thread_id"]), None)
        unread_other = sum(t.unread for t in self.state.messages)
        b.add("Button", f"{unread_other} unread" if unread_other else "Messages", element_id="BackButton",
              x=56, y=81, w=81, h=44, on_tap=self._pop)
        if thread is None:
            b.add("StaticText", "Conversation not found")
            return
        b.add("Button", f"Contact photo for {thread.contact_name}", x=197, y=89, w=60, h=60)
        b.add("Button", "FaceTime", x=354, y=81, w=31, h=36)
        b.add("StaticText", f"{thread.contact_name} ({thread.handle})", y=132, h=37)
        b.y = 180
        for m in thread.messages[-8:]:
            b.add("StaticText", f"{m.sender} [{m.timestamp}]: {m.text}", h=50)
        if thread.messages and thread.messages[-1].sender == "me":
            b.add("StaticText", "Delivered", x=320, w=75, h=20)
        b.add("Button", "add", x=48, y=800, w=40, h=40)
        b.add("TextField", "Message", element_id="message-input", value=params.get("draft", ""), x=206, y=760,
              w=230, h=48, on_type=self._writer(params, "draft"))

        def _send_reply() -> None:
            txt = str(params.get("draft", "")).strip()
            if txt:
                thread.messages.append(MessageItem(sender="me", text=txt,
                                                   timestamp=f"{self.state.current_date} {self.state.current_time}"))
                params["draft"] = ""

        b.add("Button", "Send", element_id="send-button", x=360, y=760, w=30, h=30, on_tap=_send_reply)

    def _s_messages_compose(self, b: _Builder, params: dict[str, Any]) -> None:
        b.add("Button", "Cancel", element_id="cancel-button", x=38, y=81, w=60, h=36, on_tap=self._pop)
        b.add("StaticText", "New Message", x=196, y=82, w=120, h=24)
        b.add("TextField", "To", element_id="to-field", value=params.get("to", ""), y=130,
              on_type=self._writer(params, "to"))
        b.add("Button", "Add Contact", x=360, y=130, w=30, h=30)
        b.add("TextField", "Message", element_id="message-field", value=params.get("body", ""), y=500,
              on_type=self._writer(params, "body"))

        def _send_new_msg() -> None:
            to_val = str(params.get("to", "")).strip()
            body_val = str(params.get("body", "")).strip()
            if not to_val or not body_val:
                return
            target = None
            for th in self.state.messages:
                if to_val.lower() in (th.contact_name.lower(), th.handle.lower()):
                    target = th
                    break
            if target is None:
                handle, name = to_val, to_val
                for c in self.state.contacts:
                    if to_val.lower() in (c.full_name.lower(), c.phone.lower(), c.email.lower()):
                        name = c.full_name
                        handle = c.phone or c.email or to_val
                        break
                target = MessageThread(id=self._next_id("msg"), contact_name=name, handle=handle)
                self.state.messages.append(target)
            target.messages.append(MessageItem(sender="me", text=body_val,
                                               timestamp=f"{self.state.current_date} {self.state.current_time}"))
            self._replace("messages_thread", thread_id=target.id, draft="")

        b.add("Button", "Send", element_id="send-button", x=360, y=500, w=30, h=30, on_tap=_send_new_msg)

    # ==================== MAIL ====================

    def _folder_unread(self, folder: str) -> int:
        return sum(1 for m in self.state.emails if m.folder == folder and m.unread)

    def _s_mail_mailboxes(self, b: _Builder, params: dict[str, Any]) -> None:
        b.add("Button", "Edit", x=343, y=81, w=60, h=36)
        b.add("StaticText", "Mailboxes", x=110, y=145, w=187, h=48)
        b.add("StaticText", "Updated Just Now", element_id="MailStatusBar", y=177, h=20)
        b.y = 226
        for f_name in MAIL_FOLDERS:
            n = self._folder_unread(f_name)
            val = (f"{n} Unread Message" + ("s" if n != 1 else "")) if n else ("No Unread Messages" if f_name == "Inbox" else "")
            b.add("Cell", f_name, element_id="Mail.mailboxList.cell.isCollapsed", value=val, h=51,
                  on_tap=lambda fn=f_name: self._push("mail_list", folder=fn))
        b.add("Button", self._lbl("Compose", "New Email"), element_id="Mail.mailboxList.composeButton",
              x=341, y=800, w=38, h=38, on_tap=lambda: self._push("mail_compose", to="", subject="", body=""))

    def _mail_cell_label(self, m: EmailMessage, folder: str) -> str:
        who = m.recipient if folder == "Sent" else m.sender
        tag = "Unread, " if m.unread else ""
        att = ", Has attachments, Attachment:" if m.attachments else ""
        preview = m.body[:48]
        return f"{tag}{who}, {m.subject}, {m.timestamp}{att}, {preview}"

    def _s_mail_list(self, b: _Builder, params: dict[str, Any]) -> None:
        folder = params.get("folder", "Inbox")
        q = str(params.get("query", ""))
        scope_all = params.get("scope", "all") == "all"
        if q:
            b.add("Button", "Select", x=332, y=81, w=83, h=36)
            b.add("Button", "All Mailboxes", value="1" if scope_all else "0", x=106, y=131, w=181, h=36,
                  on_tap=lambda: params.__setitem__("scope", "all"))
            b.add("Button", "Current Mailbox", value="0" if scope_all else "1", x=288, y=131, w=181, h=36,
                  on_tap=lambda: params.__setitem__("scope", "current"))
            b.add("StaticText", "Top Results", y=188, w=369, h=23)
        else:
            b.add("Button", "Mailboxes", element_id="BackButton", x=38, y=81, w=44, h=44, on_tap=self._pop)
            b.add("StaticText", folder, x=62, y=145, w=92, h=48)
            b.add("Button", "Select", x=276, y=81, w=83, h=36)
            b.add("Button", "More", element_id="TopOverflowBarButtonItem", x=355, y=81, w=36, h=36)
            b.add("StaticText", "Updated Just Now", element_id="MailStatusBar", y=177, h=20)
            if folder == "Inbox":
                for i, cat in enumerate(("Primary", "Transactions", "Updates", "Promotions")):
                    b.add("Cell", cat, x=82 + i * 89, y=214, w=80, h=46, selected=(i == 0))
        b.y = 270
        ql = q.lower()
        filtered = [
            m for m in self.state.emails
            if (m.folder == folder or (q and scope_all and m.folder != "Trash"))
            and (not ql or ql in m.sender.lower() or ql in m.recipient.lower()
                 or ql in m.subject.lower() or ql in m.body.lower())
        ]
        filtered.sort(key=lambda m: m.timestamp, reverse=True)
        page, b.scroll_hint = self._paginate(filtered, 5)
        for m in page:
            def _open_mail(mid: str = m.id) -> None:
                for em in self.state.emails:
                    if em.id == mid:
                        em.unread = False
                        break
                self._push("mail_detail", mail_id=mid)

            b.add("Cell", self._mail_cell_label(m, m.folder), element_id="Mail.messageList.cell", w=393, h=100,
                  on_tap=_open_mail)
        if not filtered:
            b.add("StaticText", "No Messages" if not q else "No Results", y=426, w=176, h=34)
        b.add("Button", "Toggle Filter", value="off", x=52, y=800, w=38, h=38)
        b.add("SearchField", "Mail.messageList.searchBar.searchTextField", value=q or "Search", x=196, y=800,
              w=217, h=33, on_type=self._writer(params, "query"))
        if q:
            b.add("Button", "Clear text", x=280, y=800, w=25, h=25, on_tap=lambda: params.__setitem__("query", ""))
            b.add("Button", "close", x=341, y=800, w=38, h=38,
                  on_tap=lambda: (params.__setitem__("query", ""), _unfocus(params)))
            params["_kb_search"] = True
        else:
            b.add("Button", "Dictate", x=279, y=800, w=22, h=26)
            b.add("Button", self._lbl("Compose", "New Email"), element_id="Mail.messageList.composeButton",
                  x=341, y=800, w=38, h=38, on_tap=lambda: self._push("mail_compose", to="", subject="", body=""))

    def _s_mail_detail(self, b: _Builder, params: dict[str, Any]) -> None:
        mail = next((m for m in self.state.emails if m.id == params["mail_id"]), None)
        b.add("Button", "Back", element_id="BackButton", x=38, y=81, w=44, h=44, on_tap=self._pop)
        if mail is None:
            b.add("StaticText", "Email not found")
            return
        b.add("Button", "Next message", x=292, y=81, w=44, h=36)
        b.add("Button", "Previous message", x=351, y=81, w=44, h=36)
        b.add("Button", "Summarize", value="1 Message", y=130, w=393, h=35)
        sender_name = mail.sender.split("@")[0].replace(".", " ").title()
        b.add("Button", f"Contact photo for {sender_name}", x=56, y=205, w=64, h=64)
        b.add("Button", f"{mail.sender}, Address", x=163, y=186, w=146, h=33)
        b.add("StaticText", f"To: {mail.recipient}", x=216, y=214, w=236, h=25)
        b.add("StaticText", mail.timestamp, x=330, y=188, w=77, h=26)
        if mail.attachments:
            b.add("Image", "Has attachment", element_id="Mail.messageView.Attachment", x=362, y=216, w=14, h=15)
        b.add("StaticText", mail.subject, x=167, y=278, w=286, h=34)
        b.add("StaticText", mail.body, y=340, w=353, h=60)
        b.y = 404
        for name in mail.attachments:
            b.add("Button", f"{name}, 2.1 MB", w=338, h=92,
                  on_tap=lambda n=name: self._push("mail_attachment", mail_id=mail.id, name=n))

        def _delete_mail() -> None:
            mail.folder = "Trash"
            self._pop()

        b.add("Button", "Delete", element_id="Mail.conversationView.Toolbar.DeleteButton", x=64, y=800, w=46, h=38,
              on_tap=_delete_mail)
        b.add("Button", "Move", element_id="Mail.conversationView.Toolbar.MoveButton", x=128, y=800, w=53, h=38)
        b.add("Button", "More actions", element_id="Mail.conversationView.Toolbar.RevealActionButton", x=193, y=800,
              w=50, h=38, on_tap=lambda: self._push("mail_actions", mail_id=mail.id))
        b.add("Button", self._lbl("Compose", "New Email"), element_id="Mail.conversationView.Toolbar.ComposeButton",
              x=333, y=800, w=38, h=38, on_tap=lambda: self._push("mail_compose", to="", subject="", body=""))

    def _reply_params(self, mail: EmailMessage, *, forward: bool = False) -> dict[str, Any]:
        subj = mail.subject
        prefix = "Fwd: " if forward else "Re: "
        if not subj.startswith(prefix):
            subj = prefix + subj
        quote = f"Sent from my iPhone\n\nOn {mail.timestamp}, {mail.sender} wrote:\n{mail.body}"
        return {"to": "" if forward else mail.sender, "subject": subj, "body": "", "quote": quote}

    def _s_mail_actions(self, b: _Builder, params: dict[str, Any]) -> None:
        mail = next((m for m in self.state.emails if m.id == params["mail_id"]), None)
        if mail is None:
            self._pop()
            return
        b.add("Cell", f"{mail.sender}, {mail.subject}", x=177, y=449, w=308, h=76)
        b.add("Button", "close", x=348, y=440, w=35, h=35, on_tap=self._pop)

        def _reply(forward: bool = False) -> None:
            # Reply/Forward opens with the cursor in the body (keyboard up), as on a real phone.
            self._replace("mail_compose", **self._reply_params(mail, forward=forward), _kb=True,
                          _focus=_focus_key("TextField", "Message Body"))

        def _archive() -> None:
            mail.folder = "Archive"
            self._pop()
            self._pop()

        b.add("Cell", "Reply", element_id="Mail.ActionsViewController.Reply", x=107, y=562, w=168, h=97, on_tap=_reply)
        b.add("Cell", "Reply All", element_id="Mail.ActionsViewController.ReplyAll", x=285, y=562, w=168, h=97,
              on_tap=_reply)
        b.add("Cell", "Forward", element_id="Mail.ActionsViewController.Foward", x=107, y=678, w=168, h=97,
              on_tap=lambda: _reply(True))
        b.add("Cell", "Archive Message", element_id="Mail.ActionsViewController.ArchiveMessage", x=285, y=678, w=168,
              h=97, on_tap=_archive)

    def _s_mail_attachment(self, b: _Builder, params: dict[str, Any]) -> None:
        mail = next((m for m in self.state.emails if m.id == params["mail_id"]), None)
        b.add("Button", "Done", x=355, y=81, w=44, h=36, on_tap=self._pop)
        b.add("StaticText", str(params.get("name", "")), x=196, y=82, w=200, h=21)
        b.add("Button", "Share", x=44, y=800, w=35, h=35)
        b.add("Button", "Markup", x=349, y=800, w=35, h=35)
        b.add("StaticText", "Page 1 of 1", y=130, w=100, h=20)
        b.add("StaticText", (mail.attachment_text if mail else "") or "(empty document)", y=300, w=353, h=200)

    def _s_mail_compose(self, b: _Builder, params: dict[str, Any]) -> None:
        b.add("Button", "Cancel", element_id="Mail.cancelSendButton", x=38, y=97, w=36, h=36, on_tap=self._pop)

        def _send_email() -> None:
            to_val = str(params.get("to", "")).strip()
            if not to_val:
                return
            body = str(params.get("body", "")).strip()
            if params.get("quote"):
                body = (body + "\n\n" + str(params["quote"])).strip()
            self.state.emails.append(EmailMessage(
                id=self._next_id("mail"), sender="alex@example.com", recipient=to_val,
                subject=str(params.get("subject", "")).strip(), body=body,
                timestamp=f"{self.state.current_date} {self.state.current_time}", folder="Sent", unread=False))
            self._pop()

        b.add("Button", "Send", element_id="Mail.sendButton", x=355, y=97, w=36, h=36, on_tap=_send_email,
              disabled=not str(params.get("to", "")).strip())
        b.add("StaticText", str(params.get("subject", "")) or "New Message", y=156, h=50)
        b.add("TextView", "To:", element_id="toField", value=params.get("to", ""), y=220, h=64,
              on_type=self._writer(params, "to"))
        b.add("StaticText", "Cc/Bcc, From:", x=80, y=284, w=128, h=25)
        b.add("StaticText", "alex@example.com", x=272, y=284, w=246, h=25)
        b.add("TextView", "Subject:", element_id="subjectField", value=params.get("subject", ""), y=348, h=65,
              on_type=self._writer(params, "subject"))
        shown = str(params.get("body", ""))
        if params.get("quote"):
            shown = (shown + "\n" + str(params["quote"]))[:60]
        b.add("TextField", "Message Body", value=shown, y=600, w=393, h=300, on_type=self._writer(params, "body"))
        b.add("Button", "Format Text", x=232, y=490, w=31, h=20)
        b.add("Button", "Insert Attachment Actions", x=289, y=490, w=26, h=28)

    # ==================== CALENDAR ====================

    # Real Calendar opens on the month grid: one Button per day ("Saturday, December 5" (1 event)),
    # ~38 refs. A day opens the day view; "Search" and "Details" (list) are the other ways in.
    def _event_label(self, ev: CalendarEvent) -> str:
        when = "all-day" if ev.all_day else f"from {ev.start_time} to {ev.end_time}"
        return f"{ev.title}, {when}, {ev.location or 'Calendar'}"

    def _month_days(self) -> list[_dt.date]:
        today = _dt.date.fromisoformat(self.state.current_date)
        first = today.replace(day=1)
        nxt = (first.replace(day=28) + _dt.timedelta(days=4)).replace(day=1)
        return [first + _dt.timedelta(days=i) for i in range((nxt - first).days)]

    def _day_label(self, d: _dt.date) -> str:
        lbl = f"{d.strftime('%A')}, {d.strftime('%B')} {d.day}"
        return ("Today, " + lbl) if d.isoformat() == self.state.current_date else lbl

    def _calendar_tabs(self, b: _Builder) -> None:
        b.add("Button", "Today", x=40, y=800, w=60, h=38)
        b.add("Button", "Calendars", x=196, y=800, w=90, h=38)
        b.add("Button", "Inbox", x=350, y=800, w=60, h=38)

    def _calendar_header(self, b: _Builder, back_label: str) -> None:
        b.add("Button", back_label, element_id="BackButton", x=50, y=81, w=90, h=44, on_tap=self._pop)
        b.add("Button", "Details", x=246, y=81, w=36, h=36, on_tap=lambda: self._push("calendar_list"))
        b.add("Button", "Search", x=300, y=81, w=36, h=36, on_tap=lambda: self._push("calendar_search", query="", _kb=True,
                                                         _focus=_focus_key("SearchField", "Search")))
        b.add("Button", self._lbl("Add", "New Event"), element_id="add-plus-button", x=354, y=81, w=37, h=36,
              on_tap=lambda: self._push("calendar_new", title="", date=self.state.current_date, start_time="09:00",
                                        end_time="10:00", all_day=False, location=""))

    def _s_calendar_main(self, b: _Builder, params: dict[str, Any]) -> None:
        self._calendar_header(b, str(_dt.date.fromisoformat(self.state.current_date).year))
        days = self._month_days()
        b.add("StaticText", days[0].strftime("%B"), x=60, y=140, w=120, h=30)
        counts = Counter(e.date for e in self.state.calendar_events)
        for i, d in enumerate(days):
            n = counts.get(d.isoformat(), 0)
            b.add("Button", self._day_label(d), value="No events" if not n else f"{n} event{'s' if n > 1 else ''}",
                  x=28 + (d.weekday() + 1) % 7 * 56, y=200 + ((d.day - 1 + (days[0].weekday() + 1) % 7) // 7) * 80, w=48, h=72,
                  on_tap=lambda iso=d.isoformat(): self._push("calendar_day", date=iso))
        self._calendar_tabs(b)

    def _s_calendar_day(self, b: _Builder, params: dict[str, Any]) -> None:
        day = _dt.date.fromisoformat(str(params["date"]))
        self._calendar_header(b, day.strftime("%B"))
        sunday = day - _dt.timedelta(days=(day.weekday() + 1) % 7)
        for i in range(7):
            d = sunday + _dt.timedelta(days=i)
            if d == day:
                b.add("StaticText", self._day_label(d), x=28 + i * 56, y=140, w=48, h=48)
            else:
                b.add("Button", self._day_label(d), x=28 + i * 56, y=140, w=48, h=48,
                      on_tap=lambda iso=d.isoformat(): params.__setitem__("date", iso))
        b.add("StaticText", f"{day.strftime('%A')} – {day.strftime('%b')} {day.day}, {day.year}", y=200, h=24)
        evs = sorted((e for e in self.state.calendar_events if e.date == day.isoformat()), key=lambda e: e.start_time)
        for ev in [e for e in evs if e.all_day]:
            b.add("Button", self._event_label(ev), element_id=f"event-{ev.id}", h=40,
                  on_tap=lambda eid=ev.id: self._push("calendar_detail", event_id=eid))
        for h in range(8, 19):
            b.add("StaticText", f"{h:02d}:00", x=40, w=60, h=20)
            for ev in [e for e in evs if not e.all_day and e.start_time[:2].isdigit() and int(e.start_time[:2]) == h]:
                b.add("Button", self._event_label(ev), element_id=f"event-{ev.id}", x=230, h=40,
                      on_tap=lambda eid=ev.id: self._push("calendar_detail", event_id=eid))
        for ev in [e for e in evs if not e.all_day and not (e.start_time[:2].isdigit() and 8 <= int(e.start_time[:2]) <= 18)]:
            b.add("Button", self._event_label(ev), element_id=f"event-{ev.id}", x=230, h=40,
                  on_tap=lambda eid=ev.id: self._push("calendar_detail", event_id=eid))
        self._calendar_tabs(b)

    def _s_calendar_search(self, b: _Builder, params: dict[str, Any]) -> None:
        q = str(params.get("query", ""))
        b.add("SearchField", "Search", value=q or "Search", x=169, y=80, w=300, h=36, on_type=self._writer(params, "query"))
        if q:
            b.add("Button", "Clear text", x=310, y=80, w=30, h=30, on_tap=lambda: params.__setitem__("query", ""))
        b.add("Button", "Close", element_id="BackButton", x=360, y=80, w=50, h=36, on_tap=self._pop)
        b.y = 140
        if not q:
            return
        ql = q.lower()
        hits = sorted((e for e in self.state.calendar_events
                       if ql in e.title.lower() or ql in e.location.lower() or q in e.date),
                      key=lambda e: (e.date, e.start_time))
        last = ""
        for ev in hits[:8]:
            if ev.date != last:
                b.add("StaticText", self._day_label(_dt.date.fromisoformat(ev.date)).replace("Today, ", ""), h=20)
                last = ev.date
            b.add("Button", self._event_label(ev), element_id=f"event-{ev.id}", h=50,
                  on_tap=lambda eid=ev.id: self._push("calendar_detail", event_id=eid))
        if not hits:
            b.add("StaticText", "No Results")

    def _s_calendar_list(self, b: _Builder, params: dict[str, Any]) -> None:
        """List mode ("Details"): every event with its date, scrollable."""
        b.add("Button", "December", element_id="BackButton", x=50, y=81, w=90, h=44, on_tap=self._pop)
        b.add("StaticText", "Calendar - December 2026", element_id="current-month-year", x=200, y=82, w=200, h=36)
        b.y = 150
        evs = sorted(self.state.calendar_events, key=lambda e: (e.date, e.start_time))
        page, b.scroll_hint = self._paginate(evs, 8)
        for ev in page:
            when = "All-day" if ev.all_day else f"{ev.start_time}-{ev.end_time}"
            loc = f" @ {ev.location}" if ev.location else ""
            b.add("Button", f"{ev.date} {when}: {ev.title}{loc}", element_id=f"event-{ev.id}", h=50,
                  on_tap=lambda eid=ev.id: self._push("calendar_detail", event_id=eid))
        if not evs:
            b.add("StaticText", "No Events")
        self._calendar_tabs(b)

    def _s_calendar_detail(self, b: _Builder, params: dict[str, Any]) -> None:
        ev = next((e for e in self.state.calendar_events if e.id == params["event_id"]), None)
        b.add("Button", "Calendar", element_id="BackButton", x=38, y=81, w=70, h=40, on_tap=self._pop)
        if ev is None:
            b.add("StaticText", "Event not found")
            return
        b.add("Button", "Edit", x=346, y=81, w=44, h=36)
        b.add("StaticText", ev.title, y=186, h=40)
        b.add("StaticText", f"Date: {ev.date}")
        b.add("StaticText", "All-day" if ev.all_day else f"Time: {ev.start_time} - {ev.end_time}")
        if ev.location:
            b.add("StaticText", f"Location: {ev.location}")
        if ev.notes:
            b.add("StaticText", f"Notes: {ev.notes}")
        b.add("StaticText", "Calendar", x=95, w=80, h=20)
        b.add("Other", "Calendar, Home", h=40)
        b.add("Other", "Alert, None", h=40)
        b.add("Other", "Travel Time, None", h=40)
        b.add("Button", "Delete Event", element_id="delete-event-button", y=748,
              on_tap=lambda: self._push("calendar_delete_confirm", event_id=ev.id))

    def _s_calendar_delete_confirm(self, b: _Builder, params: dict[str, Any]) -> None:
        def _del() -> None:
            self.state.calendar_events = [e for e in self.state.calendar_events if e.id != params["event_id"]]
            self._pop()
            self._pop()

        b.add("StaticText", "Are you sure you want to delete this event?", y=655, w=300, h=40)
        b.add("Button", "Delete Event", element_id="confirm-delete-event", y=718, on_tap=_del)
        b.add("Button", "Cancel", y=780, on_tap=self._pop)

    def _s_calendar_new(self, b: _Builder, params: dict[str, Any]) -> None:
        b.add("Button", "Cancel", element_id="cancel-button", x=38, y=97, w=36, h=36, on_tap=self._pop)
        b.add("StaticText", "New Event", x=196, y=97, w=120, h=24)

        def _save_event() -> None:
            title = str(params.get("title", "")).strip()
            if not title:
                return
            self.state.calendar_events.append(CalendarEvent(
                id=self._next_id("evt"), title=title,
                date=str(params.get("date", self.state.current_date)).strip(),
                start_time=str(params.get("start_time", "09:00")).strip(),
                end_time=str(params.get("end_time", "10:00")).strip(),
                all_day=bool(params.get("all_day", False)),
                location=str(params.get("location", "")).strip()))
            self._pop()

        b.add("Button", self._lbl("Done", "Save"), element_id="add-button", x=355, y=97, w=36, h=36, on_tap=_save_event)
        b.y = 150
        b.add("TextView", "Title", element_id="title-field", value=params.get("title", ""),
              on_type=self._writer(params, "title"))
        b.add("TextField", "Location", element_id="location-field", value=params.get("location", ""),
              on_type=self._writer(params, "location"))
        b.add("Switch", "All-day", element_id="all-day-switch-cell", value="1" if params.get("all_day") else "0",
              on_tap=lambda: params.__setitem__("all_day", not bool(params.get("all_day"))))
        b.add("TextField", "Date", element_id="date-field", value=params.get("date", ""),
              on_type=self._writer(params, "date"))
        b.add("TextField", "Starts", element_id="start-time-field", value=params.get("start_time", ""),
              on_type=self._writer(params, "start_time"))
        b.add("TextField", "Ends", element_id="end-time-field", value=params.get("end_time", ""),
              on_type=self._writer(params, "end_time"))
        b.add("Button", "Travel Time, None")
        b.add("Button", "Repeat, Never")
        b.add("Button", "Calendar, Home")
        b.add("Button", "Invitees, None")
        b.add("Button", "Alert, None")

    # ==================== CONTACTS ====================

    def _s_contacts_list(self, b: _Builder, params: dict[str, Any]) -> None:
        q = str(params.get("query", ""))
        b.add("Button", "Lists", x=38, y=81, w=44, h=44)
        b.add("StaticText", "Contacts", x=80, y=128, w=120, h=32)
        b.add("Button", self._lbl("Add", "New Contact"), element_id="add-contact", x=355, y=81, w=36, h=36,
              on_tap=lambda: self._push("contacts_form", contact_id=None, first_name="", last_name="", phone="",
                                        email="", company=""))
        b.add("SearchField", "Search", value=q or "Search", y=180, h=36, on_type=self._writer(params, "query"))
        b.y = 230
        ql = q.lower()
        filtered = [c for c in self.state.contacts
                    if not ql or ql in c.full_name.lower() or ql in c.phone.lower() or ql in c.email.lower()]
        if not q:
            b.add("StaticText", "Alex Rivera, My Card", h=50)
        page, b.scroll_hint = self._paginate(filtered)
        for c in page:
            b.add("Button", c.full_name, element_id=f"contact-{c.id}", h=44,
                  on_tap=lambda cid=c.id: self._push("contacts_detail", contact_id=cid))
        if q and not filtered:
            b.add("StaticText", "No Results")
        if not q:
            b.add("StaticText", f"{len(self.state.contacts)} Contacts", h=20)

    def _contact_card(self, b: _Builder, c: Contact) -> None:
        initials = (c.first_name[:1] + c.last_name[:1]).upper()
        b.add("Other", initials, y=253, w=100, h=100)
        b.add("StaticText", c.full_name, y=412, h=40)
        for i, a in enumerate(("Message", "Call", "Video", "Mail")):
            b.add("Image", a, x=91 + i * 70, y=471, w=60, h=50)
        b.y = 540
        if c.phone:
            b.add("Button", f"mobile, {c.phone}", h=60)
        if c.email:
            b.add("Button", f"home, {c.email}", h=60)
        if c.company:
            b.add("StaticText", f"Company: {c.company}", h=30)
        b.add("StaticText", "Notes", x=52, h=20)
        b.add("TextView", "Notes", value=c.notes, h=40)

    def _s_contacts_detail(self, b: _Builder, params: dict[str, Any]) -> None:
        c = next((x for x in self.state.contacts if x.id == params["contact_id"]), None)
        b.add("Button", "Contacts", element_id="BackButton", x=38, y=81, w=70, h=40, on_tap=self._pop)
        if c is None:
            b.add("StaticText", "Contact not found")
            return
        b.add("Button", "Edit", x=346, y=81, w=44, h=36,
              on_tap=lambda: self._push("contacts_form", contact_id=c.id, first_name=c.first_name,
                                        last_name=c.last_name, phone=c.phone, email=c.email, company=c.company))
        self._contact_card(b, c)
        b.add("Button", "Share Contact")
        b.add("Button", "Add to Favorites")

    def _s_contacts_form(self, b: _Builder, params: dict[str, Any]) -> None:
        is_edit = params.get("contact_id") is not None
        b.add("Button", "Cancel", element_id="cancel-button", x=38, y=97, w=36, h=36, on_tap=self._pop)
        b.add("StaticText", "Edit Contact" if is_edit else "New Contact", x=196, y=98, w=120, h=21)

        def _save_contact() -> None:
            first = str(params.get("first_name", "")).strip()
            last = str(params.get("last_name", "")).strip()
            if not first and not last:
                return
            if is_edit:
                for c in self.state.contacts:
                    if c.id == params["contact_id"]:
                        c.first_name, c.last_name = first, last
                        c.phone = str(params.get("phone", "")).strip()
                        c.email = str(params.get("email", "")).strip()
                        c.company = str(params.get("company", "")).strip()
                        break
            else:
                self.state.contacts.append(Contact(
                    id=self._next_id("ct"), first_name=first, last_name=last,
                    phone=str(params.get("phone", "")).strip(), email=str(params.get("email", "")).strip(),
                    company=str(params.get("company", "")).strip()))
            self._pop()

        b.add("Button", self._lbl("Done", "Save"), x=355, y=97, w=36, h=36, on_tap=_save_contact)
        b.add("Button", "Add photo", y=201, h=60)
        b.y = 300
        b.add("TextField", "First name", value=params.get("first_name", ""), on_type=self._writer(params, "first_name"))
        b.add("TextField", "Last name", value=params.get("last_name", ""), on_type=self._writer(params, "last_name"))
        b.add("TextField", "Company", value=params.get("company", ""), on_type=self._writer(params, "company"))
        b.add("TextField", "Phone", value=params.get("phone", ""), on_type=self._writer(params, "phone"))
        b.add("Button", "add phone")
        b.add("TextField", "Email", value=params.get("email", ""), on_type=self._writer(params, "email"))
        b.add("Button", "add email")
        if is_edit:
            b.add("Button", "Delete Contact", element_id="delete-contact",
                  on_tap=lambda: self._push("contacts_delete_confirm", contact_id=params["contact_id"]))

    def _s_contacts_delete_confirm(self, b: _Builder, params: dict[str, Any]) -> None:
        def _del() -> None:
            self.state.contacts = [x for x in self.state.contacts if x.id != params["contact_id"]]
            # Pop confirm + form + detail back to the list.
            while len(self._stack) > 1 and self.current.screen != "contacts_list":
                self._pop()

        b.add("StaticText", "Delete Contact", y=634, w=180, h=28)
        b.add("StaticText", "Are you sure you want to delete this contact?", y=694, w=180, h=77)
        b.add("Button", "Delete", element_id="confirm-delete-contact", y=778, w=208, h=48, on_tap=_del)
        b.add("Button", "Cancel", y=830, w=208, h=20, on_tap=self._pop)

    # ==================== PHONE ====================

    _PHONE_TABS = [("Calls", "phone_calls"), ("Contacts", "phone_contacts"), ("Keypad", "phone_keypad"),
                   ("Search", "phone_search")]

    def _s_phone_calls(self, b: _Builder, params: dict[str, Any]) -> None:
        b.add("Button", "Edit", x=346, y=81, w=44, h=36)
        b.add("StaticText", "Calls", x=60, y=137, w=80, h=40)
        b.add("StaticText", "No Recents", y=420)
        self._tab_bar(b, self._PHONE_TABS, "phone_calls")

    def _s_phone_contacts(self, b: _Builder, params: dict[str, Any]) -> None:
        b.add("StaticText", "Contacts", x=197, y=81, w=100, h=21)
        b.add("Button", "Add", x=355, y=81, w=36, h=36)
        b.y = 146
        page, b.scroll_hint = self._paginate(list(self.state.contacts), 10)
        for c in page:
            b.add("Button", c.full_name, h=57, on_tap=lambda cid=c.id: self._push("phone_contact", contact_id=cid))
        self._tab_bar(b, self._PHONE_TABS, "phone_contacts")

    def _s_phone_keypad(self, b: _Builder, params: dict[str, Any]) -> None:
        b.add("StaticText", str(params.get("digits", "")), y=150, h=40)
        for i, k in enumerate("123456789*0#"):
            b.add("Button", k, x=100 + (i % 3) * 96, y=250 + (i // 3) * 90, w=78, h=78,
                  on_tap=lambda kk=k: params.__setitem__("digits", str(params.get("digits", "")) + kk))
        b.add("Button", "Call", x=196, y=640, w=78, h=78)
        self._tab_bar(b, self._PHONE_TABS, "phone_keypad")

    def _s_phone_search(self, b: _Builder, params: dict[str, Any]) -> None:
        q = str(params.get("query", ""))
        ql = q.lower()
        hits = [c for c in self.state.contacts
                if ql and (ql in c.full_name.lower() or ql in c.phone.lower() or ql in c.email.lower())]
        if not hits:
            b.add("StaticText", "No Results", y=281)
            b.add("StaticText", "Try a new search.", y=306)
        else:
            b.add("StaticText", "Contacts", y=79, h=20)
            b.y = 134
            for c in hits[:6]:
                b.add("Button", f"{c.full_name}, {c.email or c.phone}", h=60,
                      on_tap=lambda cid=c.id: self._push("phone_contact", contact_id=cid, back="Search"))
        b.add("SearchField", "Search", value=q or "Search", x=169, y=492, w=300, h=36,
              on_type=self._writer(params, "query"))
        if q:
            b.add("Button", "Clear text", x=306, y=492, w=24, h=24, on_tap=lambda: params.__setitem__("query", ""))
        b.add("Button", "Close", x=361, y=492, w=38, h=38, on_tap=lambda: self._replace("phone_calls"))
        if not params.get("_kb_seen"):
            params["_kb"] = True  # the Search tab opens with the field focused
            params["_focus"] = _focus_key("SearchField", "Search")
            params["_kb_seen"] = True
        self._tab_bar(b, self._PHONE_TABS, "phone_search")

    def _s_phone_contact(self, b: _Builder, params: dict[str, Any]) -> None:
        c = next((x for x in self.state.contacts if x.id == params["contact_id"]), None)
        b.add("Button", str(params.get("back", "Contacts")), element_id="BackButton", x=38, y=81, w=60, h=40,
              on_tap=self._pop)
        if c is None:
            b.add("StaticText", "Contact not found")
            return
        b.add("Button", "Edit", x=346, y=81, w=44, h=36)
        self._contact_card(b, c)
        self._tab_bar(b, self._PHONE_TABS, "phone_contacts")

    # ==================== NOTES ====================

    def _s_notes_folders(self, b: _Builder, params: dict[str, Any]) -> None:
        b.add("Button", "New folder", x=281, y=81, w=44, h=36,
              on_tap=lambda: self._push("notes_new_folder", name="", _kb=True, _focus=_focus_key("TextField", "Name")))
        b.add("Button", "Edit", x=346, y=81, w=44, h=36)
        b.add("StaticText", "Folders", x=75, y=137, w=110, h=40)
        b.add("StaticText", "On My iPhone", y=187, h=20)
        b.y = 235
        if len(self.state.note_folders) > 1:
            b.add("Button", f"All on My iPhone, {len(self.state.notes)}",
                  on_tap=lambda: self._push("notes_list", folder="*"))
        for f in self.state.note_folders:
            n = sum(1 for x in self.state.notes if x.folder == f)
            b.add("Button", f"{f}, {n}", on_tap=lambda ff=f: self._push("notes_list", folder=ff))
        b.add("SearchField", "Search", value="Search", x=167, y=800, w=250, h=36,
              on_type=lambda t, c, s: self._push("notes_list", folder="*", query=t, _kb=True,
                                                         _focus=_focus_key("SearchField", "Search")))
        b.add("Button", "Dictate", x=282, y=800, w=22, h=26)
        b.add("Button", self._lbl("New note", "Compose Note"), element_id="new-note", x=341, y=800, w=38, h=38,
              on_tap=lambda: self._push("notes_editor", note_id=None, title="", body="", folder="Notes"))

    def _s_notes_new_folder(self, b: _Builder, params: dict[str, Any]) -> None:
        def _done() -> None:
            name = str(params.get("name", "")).strip()
            if name and name not in self.state.note_folders:
                self.state.note_folders.append(name)
            if name:
                self._pop()

        b.add("Button", "Cancel", x=38, y=97, w=36, h=36, on_tap=self._pop)
        b.add("StaticText", "New Folder", x=197, y=97, w=100, h=21)
        b.add("Button", "Done", x=355, y=97, w=36, h=36, on_tap=_done, disabled=not params.get("name"))
        b.add("TextField", "Name", value=params.get("name", ""), x=201, y=163, w=320, h=40,
              on_type=self._writer(params, "name"))
        b.add("Button", "Clear text", x=354, y=163, w=24, h=24, on_tap=lambda: params.__setitem__("name", ""))
        b.add("Button", "Make Into Smart Folder, Organize using tags and other filters", y=241, h=60)

    def _s_notes_list(self, b: _Builder, params: dict[str, Any]) -> None:
        folder = params.get("folder", "Notes")
        q = str(params.get("query", ""))
        ql = q.lower()
        pool = [n for n in self.state.notes if folder == "*" or n.folder == folder]
        if q:
            b.add("StaticText", "Top Hits", y=79, h=20)
            hits = [n for n in self.state.notes if ql in n.title.lower() or ql in n.body.lower()]
            b.y = 120
            for n in hits[:6]:
                b.add("Button", f"{n.title}, modified {n.updated_at}, {n.body[:40]}, In folder {n.folder}", h=60,
                      on_tap=lambda nt=n: self._push("notes_editor", note_id=nt.id, title=nt.title, body=nt.body,
                                                     folder=nt.folder, back="Search"))
            if not hits:
                b.add("StaticText", "No Results")
            b.add("SearchField", "Search", value=q, x=167, y=490, w=250, h=36, on_type=self._writer(params, "query"))
            b.add("Button", "Clear text", x=302, y=490, w=24, h=24, on_tap=lambda: params.__setitem__("query", ""))
            b.add("Button", "close", x=361, y=490, w=38, h=38,
                  on_tap=lambda: (params.__setitem__("query", ""), _unfocus(params)))
            params["_kb_search"] = True
            return
        title = "All on My iPhone" if folder == "*" else folder
        b.add("Button", "Folders", element_id="BackButton", x=38, y=81, w=44, h=44, on_tap=self._pop)
        b.add("StaticText", title, x=63, y=145, w=150, h=40)
        b.add("Button", "More", x=355, y=81, w=36, h=36)
        b.add("StaticText", f"{len(pool)} Note" + ("" if len(pool) == 1 else "s"), y=174, h=20)
        b.y = 214
        b.add("StaticText", "Today", h=20)
        page, b.scroll_hint = self._paginate(pool, 8)
        for n in page:
            b.add("Button", f"{n.title}, modified {n.updated_at}, {n.body[:40]}", element_id=f"note-{n.id}", h=56,
                  on_tap=lambda nt=n: self._push("notes_editor", note_id=nt.id, title=nt.title, body=nt.body,
                                                 folder=nt.folder))
        b.add("SearchField", "Search", value="Search", x=167, y=800, w=250, h=36,
              on_type=lambda t, c, s: (params.__setitem__("query", t), params.__setitem__("_kb", True),
                                         params.__setitem__("_focus", _focus_key("SearchField", "Search"))))
        b.add("Button", "Dictate", x=282, y=800, w=22, h=26)
        b.add("Button", self._lbl("New note", "Compose Note"), element_id="new-note", x=341, y=800, w=38, h=38,
              on_tap=lambda: self._push("notes_editor", note_id=None, title="", body="",
                                        folder="Notes" if folder == "*" else folder))

    def _s_notes_editor(self, b: _Builder, params: dict[str, Any]) -> None:
        note_id = params.get("note_id")
        b.add("Button", str(params.get("back", "Notes")), element_id="BackButton", x=38, y=81, w=60, h=40,
              on_tap=self._pop)
        b.add("Button", "Share", x=300, y=81, w=39, h=36)
        b.add("Other", f"{self.state.current_date}", y=104, w=393, h=17)

        def _save_note() -> None:
            title = str(params.get("title", "")).strip()
            body = str(params.get("body", "")).strip()
            if not title and not body:
                return
            if note_id is None:
                self.state.notes.append(Note(id=self._next_id("note"), title=title or "Untitled", body=body,
                                             updated_at=self.state.current_date,
                                             folder=str(params.get("folder", "Notes"))))
            else:
                for n in self.state.notes:
                    if n.id == note_id:
                        n.title = title or n.title
                        n.body = body
                        n.updated_at = self.state.current_date
                        break
            self._pop()

        b.add("Button", self._lbl("Done", "Save"), x=355, y=81, w=40, h=36, on_tap=_save_note)
        b.add("TextField", "Title", value=params.get("title", ""), y=150, on_type=self._writer(params, "title"))
        b.add("TextView", "Body", value=params.get("body", ""), y=230, h=200, on_type=self._writer(params, "body"))
        if note_id is not None:
            def _del_note() -> None:
                self.state.notes = [n for n in self.state.notes if n.id != note_id]
                self._pop()

            b.add("Button", "Delete Note", element_id="delete-note", y=460, on_tap=_del_note)
        b.add("Button", "Checklist", value="Off", x=56, y=800, w=46, h=38)
        b.add("Button", "Attachments", x=114, y=800, w=42, h=38)
        b.add("Button", "Handwriting", x=169, y=800, w=42, h=38)

    # ==================== REMINDERS ====================

    def _s_reminders_main(self, b: _Builder, params: dict[str, Any]) -> None:
        rs = self.state.reminders
        today = self.state.current_date
        open_rs = [r for r in rs if not r.completed]
        b.add("Button", "Add List", x=243, y=81, w=40, h=36)
        b.add("Button", "More", element_id="TopOverflowBarButtonItem", x=298, y=81, w=38, h=36)
        b.add("Button", "Search", x=353, y=81, w=40, h=36)
        counts = [
            ("Today", sum(1 for r in open_rs if r.due_date == today), "today"),
            ("Scheduled", sum(1 for r in open_rs if r.due_date), "scheduled"),
            ("All", len(open_rs), "all"),
            ("Flagged", sum(1 for r in open_rs if r.flagged), "flagged"),
            ("Urgent", sum(1 for r in open_rs if r.urgent), "urgent"),
        ]
        for i, (lbl, n, key) in enumerate(counts):
            b.add("Button", f"{lbl}, {n} reminder" + ("" if n == 1 else "s"), x=104 + (i % 2) * 184,
                  y=158 + (i // 2) * 88, w=177, h=79, on_tap=lambda k=key, t=lbl: self._push("reminders_list", list=t, smart=k))
        b.add("Button", "Completed", x=288, y=334, w=177, h=79,
              on_tap=lambda: self._push("reminders_list", list="Completed", smart="completed"))
        b.add("Cell", "My Lists", y=414, h=45)
        b.add("Cell", f"Reminders, {len(open_rs)} reminder" + ("" if len(open_rs) == 1 else "s"),
              value="List badge, bright orange", y=467, h=62,
              on_tap=lambda: self._push("reminders_list", list="Reminders"))
        b.add("Button", self._lbl("New Reminder", "Add Reminder"), element_id="new-reminder", x=341, y=800, w=38,
              h=38, on_tap=self._new_reminder)

    def _new_reminder(self) -> None:
        self._push("reminders_new", title="", notes="", due_date="", due_time="", urgent=False, flagged=False)

    def _s_reminders_list(self, b: _Builder, params: dict[str, Any]) -> None:
        name = params.get("list", "Reminders")
        smart = params.get("smart", "")
        today = self.state.current_date
        b.add("Button", "Lists", element_id="BackButton", x=38, y=81, w=44, h=44, on_tap=self._pop)
        b.add("StaticText", name, x=196, y=80, w=103, h=25)
        b.add("Button", "More", element_id="TopOverflowBarButtonItem", x=290, y=81, w=43, h=36)
        b.add("Button", "Search", x=350, y=81, w=46, h=36)
        items = []
        for r in self.state.reminders:
            if smart == "completed":
                if not r.completed:
                    continue
            elif r.completed and not params.get("show_completed"):
                continue
            if smart == "today" and r.due_date != today:
                continue
            if smart == "scheduled" and not r.due_date:
                continue
            if smart == "flagged" and not r.flagged:
                continue
            if smart == "urgent" and not r.urgent:
                continue
            items.append(r)
        b.y = 186
        page, b.scroll_hint = self._paginate(items, 9)
        for r in page:
            due = f", {r.due_date}" + (f" {r.due_time}" if r.due_time else "") if r.due_date else ""
            urg = ", Urgent" if r.urgent else ""
            state = "Completed" if r.completed else "Incomplete"
            b.add("Cell", f"{r.title}{due}{urg}, {state}", element_id=f"reminder-{r.id}", w=393, h=49,
                  on_tap=lambda rid=r.id: self._push("reminders_item", reminder_id=rid, _kb=True,
                                                         _focus=_focus_key("TextView", "Title")))
        if not items:
            b.add("StaticText", "No Reminders", y=420)
        b.add("Button", self._lbl("New Reminder", "Add Reminder"), element_id="new-reminder", x=341, y=800, w=38,
              h=38, on_tap=self._new_reminder)

    def _s_reminders_item(self, b: _Builder, params: dict[str, Any]) -> None:
        r = next((x for x in self.state.reminders if x.id == params["reminder_id"]), None)
        if r is None:
            self._pop()
            b.add("StaticText", "Reminder not found")
            return
        b.add("Button", "Lists", element_id="BackButton", x=38, y=81, w=44, h=44, on_tap=self._pop)
        b.add("StaticText", "Reminders", x=196, y=80, w=103, h=25)
        b.add("Button", "More", element_id="TopOverflowBarButtonItem", x=299, y=81, w=36, h=36)
        b.add("Button", "Done", x=355, y=81, w=36, h=36, on_tap=self._pop)

        def _toggle() -> None:
            r.completed = not r.completed
            params["_kb"] = True  # stays in editing mode, as on a real phone

        b.add("Button", "Circle with a filled inset" if r.completed else "Circle", element_id="completion-circle",
              x=34, y=235, w=44, h=44, on_tap=_toggle)
        b.add("TextView", "Title", value=r.title, x=200, y=236, w=273, h=29,
              on_type=lambda t, clr, s: setattr(r, "title", t if clr else r.title + t))
        b.add("TextView", "Notes", element_id="Notes text view", value=r.notes or "Add Note", x=220, y=265, w=314,
              h=26, on_type=lambda t, clr, s: setattr(r, "notes", t if clr or not r.notes else r.notes + t))
        b.add("Button", "Edit Details", x=365, y=235, w=44, h=44)
        b.add("Button", "Date", x=84, y=308, w=43, h=43)
        b.add("Button", "Location", x=136, y=308, w=43, h=43)

    def _s_reminders_new(self, b: _Builder, params: dict[str, Any]) -> None:
        b.add("Button", "Cancel", x=38, y=97, w=36, h=36, on_tap=self._pop)
        b.add("StaticText", "New Reminder", x=196, y=98, w=116, h=21)

        def _save_rem() -> None:
            title = str(params.get("title", "")).strip()
            if not title:
                return
            self.state.reminders.append(Reminder(
                id=self._next_id("rem"), title=title, notes=str(params.get("notes", "")).strip(),
                due_date=str(params.get("due_date", "")).strip(), due_time=str(params.get("due_time", "")).strip(),
                urgent=bool(params.get("urgent", False)), flagged=bool(params.get("flagged", False))))
            self._pop()

        b.add("Button", self._lbl("Done", "Save"), x=355, y=97, w=36, h=36, on_tap=_save_rem)
        b.y = 150
        b.add("TextView", "Title", element_id="Quick Entry Title Field", value=params.get("title", ""),
              on_type=self._writer(params, "title"))
        b.add("TextField", "Notes", value=params.get("notes", ""), on_type=self._writer(params, "notes"))
        b.add("TextField", "Date", value=params.get("due_date", ""), on_type=self._writer(params, "due_date"))
        b.add("TextField", "Time", value=params.get("due_time", ""), on_type=self._writer(params, "due_time"))
        b.add("Switch", "Urgent", value="1" if params.get("urgent") else "0",
              on_tap=lambda: params.__setitem__("urgent", not bool(params.get("urgent"))))
        b.add("Switch", "Flagged", value="1" if params.get("flagged") else "0",
              on_tap=lambda: params.__setitem__("flagged", not bool(params.get("flagged"))))
        b.add("Button", "Location")
        b.add("Button", "When Messaging")
        b.add("Button", "List, Reminders")

    # ==================== SETTINGS ====================

    def _settings_back(self, b: _Builder, title: str) -> None:
        b.add("Button", "Settings" if len(self._stack) <= 2 else "Back", element_id="BackButton", x=38, y=81, w=44,
              h=44, on_tap=self._pop)
        b.add("StaticText", title, x=196, y=82, w=165, h=21)

    def _push_settings(self, page: str) -> None:
        if page == "settings_main":
            while len(self._stack) > 1:
                self._pop()
            self.current.params["query"] = ""
            return
        self._push(page)

    def _s_settings_main(self, b: _Builder, params: dict[str, Any]) -> None:
        s = self.state.settings
        q = str(params.get("query", ""))
        if q:
            ql = q.lower()
            hits = [(lbl, crumb, page) for lbl, crumb, page in _SETTINGS_SEARCH
                    if ql in lbl.lower() or (crumb and ql in crumb.lower())]
            b.y = 120
            for lbl, crumb, page in hits[:8]:
                b.add("Button", f"{lbl}, {crumb}" if crumb else lbl, h=60,
                      on_tap=lambda p=page: (params.__setitem__("query", ""), _unfocus(params),
                                             self._push_settings(p)))
            if not hits:
                b.add("StaticText", "No Results", y=280)
            b.add("SearchField", "Search", value=q, x=167, y=490, w=300, h=36, on_type=self._writer(params, "query"))
            b.add("Button", "Clear text", x=302, y=490, w=24, h=24, on_tap=lambda: params.__setitem__("query", ""))
            b.add("Button", "close", x=361, y=490, w=38, h=38,
                  on_tap=lambda: (params.__setitem__("query", ""), _unfocus(params)))
            params["_kb_search"] = True
            return
        b.add("StaticText", "Settings", x=80, y=138, w=129, h=40)
        rows: list[tuple[str, str, str, str, Callable[[], None]]] = []
        for key, eid, page in _SETTINGS_ROWS:
            if key == "account":
                rows.append(("Button", "Alex Rivera, Apple Account, iCloud+, and more", eid, "", lambda p=page: self._push(p)))
            elif key == "airplane":
                rows.append(("Switch", "Airplane Mode", eid, "1" if s.airplane_mode else "0",
                             lambda: setattr(s, "airplane_mode", not s.airplane_mode)))
            elif key == "wifi":
                rows.append(("Button", f"Wi-Fi, {s.wifi_network if s.wifi_enabled else 'Off'}", eid, "",
                             lambda: self._push("settings_wifi")))
            elif key == "bluetooth":
                rows.append(("Button", f"Bluetooth, {'On' if s.bluetooth_enabled else 'Off'}", eid, "",
                             lambda: self._push("settings_bluetooth")))
            else:
                rows.append(("Button", key, eid, "", lambda p=page: self._push(p)))
        page_rows, b.scroll_hint = self._paginate(rows, 11)
        b.y = 210
        for kind, label, eid, val, fn in page_rows:
            b.add(kind, label, element_id=eid, value=val, h=51, on_tap=fn)
        b.add("SearchField", "Search", value="Search", y=800, w=337, h=28, on_type=self._writer(params, "query"))
        b.add("Button", "Dictate", x=342, y=800, w=17, h=22)

    def _s_settings_page(self, b: _Builder, params: dict[str, Any]) -> None:
        screen = self.current.screen
        s = self.state.settings
        if screen == "scheduled_summary":
            self._settings_back(b, "Scheduled Summary")
            b.add("StaticText", "Get a summary of your notifications at the times you choose.", y=150, h=40)
            b.add("Switch", "Scheduled Summary", element_id="SCHEDULED_DELIVERY_ID",
                  value="1" if s.scheduled_summary else "0",
                  on_tap=lambda: setattr(s, "scheduled_summary", not s.scheduled_summary))
            b.add("Button", "1st Summary, 8:00 AM")
            b.add("Button", "2nd Summary, 6:00 PM")
            return
        if screen == "announce":
            self._settings_back(b, "Announce Notifications")
            b.add("Switch", "Announce Notifications", element_id="SPOKEN_NOTIFICATIONS_ID",
                  value="1" if s.announce_notifications else "0",
                  on_tap=lambda: setattr(s, "announce_notifications", not s.announce_notifications))
            b.add("Other", "Siri can announce notifications on headphones and CarPlay.", h=40)
            b.add("Switch", "Headphones", value="1")
            b.add("Switch", "CarPlay", value="0")
            return
        title, rows = _STATIC_PAGES[screen]
        self._settings_back(b, title)
        b.y = 150
        targets = {"Location Services, On": "location", "Bluetooth, 3": "bt_privacy"}
        for kind, label, val in rows:
            tgt = targets.get(label)
            b.add(kind, label, value=val, h=51, on_tap=(lambda t=tgt: self._push(t)) if tgt else None)

    def _s_settings_wifi(self, b: _Builder, params: dict[str, Any]) -> None:
        s = self.state.settings
        self._settings_back(b, "Wi-Fi")
        b.add("Button", "Edit", x=346, y=81, w=55, h=36)
        b.add("StaticText", "Connect to Wi-Fi, view available networks, and manage settings for joining networks.",
              y=150, h=60)
        b.add("Switch", "Wi-Fi", element_id="wifiSettings.powerToggle", value="1" if s.wifi_enabled else "0",
              on_tap=lambda: setattr(s, "wifi_enabled", not s.wifi_enabled))
        if s.wifi_enabled:
            b.add("Button", f"{s.wifi_network}, Secure Network, Signal Strength: 3 of 3 bars",
                  element_id="wifiSettings.currentNetworkConnected", value="1")
            b.add("StaticText", "Other Networks", element_id="wifiSettings.otherNetworksHeader", h=39)
            others = [n for n in s.available_wifi_networks if n != s.wifi_network]
            page, b.scroll_hint = self._paginate(others, 8)
            for i, net in enumerate(page):
                bars = 3 - (i % 2)
                b.add("Button", f"{net}, Secure Network, Signal Strength: {bars} of 3 bars",
                      element_id="wifiSettings.otherNetworkCell", on_tap=lambda nn=net: setattr(s, "wifi_network", nn))
        b.add("Button", "Ask to Join Networks, Notify")
        b.add("Button", "Auto-Join Hotspot, Ask to Join")

    def _s_settings_bluetooth(self, b: _Builder, params: dict[str, Any]) -> None:
        s = self.state.settings
        self._settings_back(b, "Bluetooth")
        b.add("StaticText", "Connect to accessories you can use for activities such as streaming music, making phone calls, and gaming. Learn more…", y=150, h=60)

        def _toggle() -> None:
            if s.bluetooth_enabled:
                self._push("settings_bt_alert")
            else:
                s.bluetooth_enabled = True

        b.add("Switch", "Bluetooth", element_id="BLUETOOTH", value="1" if s.bluetooth_enabled else "0", on_tap=_toggle)
        if s.bluetooth_enabled:
            b.add("Other", "This iPhone is discoverable as “Alex’s iPhone” while Bluetooth Settings is open.", h=40)
            b.add("Other", "My Devices", h=36)
            for i, dev in enumerate(s.bluetooth_devices):
                b.add("Button", dev, element_id="00:00:00:00:00:00", value="Connected" if i == 0 else "Not Connected", h=51)
        else:
            b.add("Other", "AirDrop, AirPlay, Find My, Location Services, and Thread use Bluetooth.", h=40)

    def _s_settings_bt_alert(self, b: _Builder, params: dict[str, Any]) -> None:
        s = self.state.settings

        def _off() -> None:
            s.bluetooth_enabled = False
            self._pop()

        b.add("StaticText", "Turn off Bluetooth?", y=385, w=270, h=22)
        b.add("StaticText", "AirDrop, AirPlay, Find My, Location Services, and Thread use Bluetooth.", y=421, w=270, h=40)
        b.add("Button", "Cancel", x=123, y=485, w=135, h=44, on_tap=self._pop)
        b.add("Button", "Turn Off", x=271, y=485, w=135, h=44, on_tap=_off)

    def _s_settings_notifications(self, b: _Builder, params: dict[str, Any]) -> None:
        s = self.state.settings
        self._settings_back(b, "Notifications")
        b.add("Other", "Display As", y=131, h=36)
        b.add("Button", "Count", x=76, y=230, w=120, h=120)
        b.add("Button", "Stack", x=196, y=230, w=120, h=120, value="1")
        b.add("Button", "List", x=317, y=230, w=120, h=120)
        b.add("Other", "Choose the default for how notifications appear.", y=325, h=26)
        b.y = 382
        b.add("Button", f"Scheduled Summary, {'On' if s.scheduled_summary else 'Off'}", element_id="SCHEDULED_DELIVERY_ID",
              h=52, on_tap=lambda: self._push("scheduled_summary"))
        b.add("Button", "Show Previews, When Unlocked", element_id="SHOW_PREVIEW_GROUP_ID", h=52,
              on_tap=lambda: self._push("show_previews"))
        b.add("Button", "Screen Sharing, Notifications Off", element_id="SCREENSHARING_ID", h=52)
        b.add("Button", f"Announce Notifications, {'On' if s.announce_notifications else 'Off'}",
              element_id="SPOKEN_NOTIFICATIONS_ID", h=52, on_tap=lambda: self._push("announce"))
        b.add("Other", "Notification Style", h=36)
        for app, style in (("Calendar", "Banners, Sounds, Badges"), ("Mail", "Badges"), ("Messages", "Banners, Sounds, Badges")):
            b.add("Button", app, value=style, h=59)

    def _s_settings_sounds(self, b: _Builder, params: dict[str, Any]) -> None:
        s = self.state.settings
        self._settings_back(b, "Sounds & Haptics")
        b.add("StaticText", "Silent Mode", y=141, h=20)
        b.add("Switch", "Silent Mode", element_id="SILENT_MODE", value="1" if s.silent_mode else "0", y=195,
              on_tap=lambda: setattr(s, "silent_mode", not s.silent_mode))
        b.add("Other", "iPhone will not play ringtones, alerts, and system sounds." if s.silent_mode
              else "iPhone will play ringtones, alerts, and system sounds.", y=236, h=40)
        b.add("Switch", "Show in Status Bar", value="1" if s.show_silent_in_status_bar else "0", y=296,
              on_tap=lambda: setattr(s, "show_silent_in_status_bar", not s.show_silent_in_status_bar))
        b.add("Button", "Input, iPhone Microphone", y=384)
        b.add("StaticText", "Ringtone", y=450, h=20)
        b.add("Slider", "Volume", value="60%", y=499)
        b.add("Button", "Ringtone, Reflection", y=551)
        b.add("Switch", "Change with Buttons", value="1" if s.change_with_buttons else "0", y=603,
              on_tap=lambda: setattr(s, "change_with_buttons", not s.change_with_buttons))
        b.add("Button", "Haptics, Always Play", y=657)
        b.add("Other", "The volume buttons will not affect the volume of the ringtone.", y=706, h=30)
        b.add("StaticText", "Alarms and Timers", y=752, h=20)
        b.add("Switch", "Match Ringtone Volume", value="1", y=801)

    def _s_settings_focus(self, b: _Builder, params: dict[str, Any]) -> None:
        s = self.state.settings
        self._settings_back(b, "Focus")
        b.add("Button", "Add", x=355, y=81, w=36, h=36)
        b.y = 157
        ids = {"Do Not Disturb": "com.apple.donotdisturb.mode.default", "Personal": "com.apple.focus.personal-time",
               "Sleep": "com.apple.sleep.sleep-mode", "Work": "com.apple.focus.work", "Off": "com.apple.focus.off"}
        for mode in ("Do Not Disturb", "Personal", "Sleep", "Work", "Off"):
            b.add("Button", mode, element_id=ids[mode], value="1" if s.focus_mode == mode else "0", h=52,
                  on_tap=lambda fm=mode: setattr(s, "focus_mode", fm))
        b.add("Other", "Focus lets you customize your devices and silence calls and notifications.", h=40)
        b.add("Switch", "Share Across Devices", value="1" if s.share_focus_across_devices else "0",
              on_tap=lambda: setattr(s, "share_focus_across_devices", not s.share_focus_across_devices))
        b.add("Other", "Focus is shared across your devices.", h=40)
        b.add("Button", "Focus Status, On", element_id="Focus Status", h=52)

    def _s_settings_display(self, b: _Builder, params: dict[str, Any]) -> None:
        s = self.state.settings
        self._settings_back(b, "Display & Brightness")
        b.add("Other", "Appearance", y=130, h=30)
        b.add("Button", "Light", value="1" if s.appearance == "light" else "0", x=120, y=200, w=100, h=120,
              on_tap=lambda: setattr(s, "appearance", "light"))
        b.add("Button", "Dark", value="1" if s.appearance == "dark" else "0", x=270, y=200, w=100, h=120,
              on_tap=lambda: setattr(s, "appearance", "dark"))
        b.y = 290
        b.add("Other", "Brightness", h=40)
        b.add("Slider", "Screen brightness", element_id="BRIGHTNESS", value="59%", h=50)
        b.add("Switch", "True Tone", element_id="WHITE_BALANCE", value="1" if s.true_tone else "0",
              on_tap=lambda: setattr(s, "true_tone", not s.true_tone))
        b.add("Other", "Automatically adapt iPhone display based on ambient lighting conditions.", h=40)
        b.add("Switch", "Night Shift", element_id="BLUE_LIGHT_REDUCTION", value="1" if s.night_shift else "0",
              on_tap=lambda: setattr(s, "night_shift", not s.night_shift))
        b.add("Button", f"Auto-Lock, {s.auto_lock}", element_id="AUTOLOCK")
        b.add("Switch", "Raise to Wake", element_id="RAISE_TO_WAKE", value="1" if s.raise_to_wake else "0",
              on_tap=lambda: setattr(s, "raise_to_wake", not s.raise_to_wake))
        b.add("Button", "Always On Display, Off", element_id="ALWAYS_ON")

    def _s_settings_battery(self, b: _Builder, params: dict[str, Any]) -> None:
        s = self.state.settings
        self._settings_back(b, "Battery")
        b.add("StaticText", f"Battery ({s.battery_percent}%)", y=150, h=30)
        b.add("StaticText", "Last Charged to 100%, 9:41 AM", h=20)
        b.add("Switch", "Low Power Mode", element_id="com.apple.settings.battery.lowPowerMode",
              value="1" if s.low_power_mode else "0", on_tap=lambda: setattr(s, "low_power_mode", not s.low_power_mode))
        b.add("Other", "Low Power Mode temporarily reduces background activity like downloads and mail fetch until you can fully charge your iPhone.", h=50)
        b.add("Button", "Battery Health & Charging", on_tap=lambda: self._push("battery_health"))
        b.add("Switch", "Battery Percentage", value="1")
        b.add("Other", "Activity, Last 24 Hours", h=60)

    def _s_settings_general(self, b: _Builder, params: dict[str, Any]) -> None:
        self._settings_back(b, "General")
        b.add("StaticText", "Manage your overall setup and preferences for iPhone, such as software updates, device language, CarPlay, AirDrop, and more.", y=200, h=82)
        b.y = 300
        rows = [("About", "com.apple.settings.general.about", "about"),
                ("Software Update", "com.apple.settings.general.softwareUpdate", "software_update"),
                ("iPhone Storage", "com.apple.settings.general.deviceStorage", "storage"),
                ("AppleCare & Warranty", "com.apple.settings.general.appleCareAndWarranty", ""),
                ("AirDrop", "com.apple.settings.general.airDrop", "settings_airdrop"),
                ("AirPlay & Continuity", "com.apple.settings.general.airPlayAndContinuity", ""),
                ("Picture in Picture", "com.apple.settings.general.pictureInPicture", ""),
                ("CarPlay", "com.apple.settings.general.carPlay", "")]
        for lbl, eid, page in rows:
            b.add("Button", lbl, element_id=eid, h=51, on_tap=(lambda p=page: self._push(p)) if page else None)

    def _s_settings_airdrop(self, b: _Builder, params: dict[str, Any]) -> None:
        s = self.state.settings
        self._settings_back(b, "AirDrop")
        b.y = 150
        for mode in ("Receiving Off", "Contacts Only", "Everyone for 10 Minutes"):
            b.add("Button", mode, value="1" if s.airdrop == mode else "0", h=52,
                  on_tap=lambda ad=mode: setattr(s, "airdrop", ad))
        b.add("Other", "AirDrop lets you share instantly with people nearby.", h=40)
        b.add("Switch", "Bringing Devices Together", value="1")
        b.add("Switch", "Use Cellular Data", value="0")

    # ==================== WEATHER ====================

    def _s_weather_list(self, b: _Builder, params: dict[str, Any]) -> None:
        b.add("StaticText", "Weather", x=91, y=81, w=150, h=46)
        b.add("PopUpButton", "More", x=354, y=81, w=33, h=36)
        b.y = 178
        for i, c in enumerate(self.state.weather):
            loc = "My Location, Home" if c.is_current_location else self.state.current_time
            b.add("Button", f"{c.name}, {loc}, {c.current}, {c.condition}, High: {c.high}°, Low: {c.low}°",
                  w=393, h=120, on_tap=lambda idx=i: self._push("weather_city", city=idx))
        b.add("StaticText", "Learn more about weather data and map data", h=40)
        b.add("SearchField", "Search for a city or airport", value="Search for a city or airport", y=800, w=337,
              h=33, on_type=lambda t, c, s: None)
        b.add("Button", "Dictate", x=339, y=800, w=22, h=26)

    def _s_weather_city(self, b: _Builder, params: dict[str, Any]) -> None:
        idx = int(params.get("city", 0))
        c = self.state.weather[idx]
        n = len(self.state.weather)
        b.add("Other", f"{'HOME, ' if c.is_current_location else ''}{c.name}, {c.current.rstrip('°')} degrees Fahrenheit, {c.condition}, High: {c.high} degrees, Low: {c.low} degrees",
              y=226, w=163, h=233)
        # Hourly first; one swipe up reveals the 10-day forecast.
        rows: list[tuple[str, str, str]] = [
            ("StaticText", "Hourly Forecast", ""),
            ("Button", "Now", f"{c.condition.lower()}, {c.current}"),
        ]
        base = int(self.state.current_time[:2])
        cur = int(c.current.rstrip("°"))
        for k in range(1, 5):
            hh = (base + k) % 24
            rows.append(("Button", f"{hh:02d}:00", f"{c.condition.lower()}, {cur - k // 2}°"))
        rows.append(("StaticText", "10-Day Forecast", ""))
        for day, cond, hi, lo in c.forecast:
            rows.append(("Other", f"{day}, {cond}, high of {hi}, low of {lo}", ""))
        rows.append(("Other", "Weather Map Snapshot", ""))
        page, b.scroll_hint = self._paginate(rows, 7)
        b.y = 300
        for kind, label, val in page:
            b.add(kind, label, value=val, w=353, h=60)
        b.add("Button", "Show Map", element_id="map", x=52, y=800, w=36, h=36)
        b.add("PageIndicator", "Location Chooser", value=f"{c.name}, city {idx + 1} of {n}", x=196, y=803, w=103, h=36)
        b.add("Button", "Location List", element_id="list.bullet", x=340, y=800, w=35, h=36, on_tap=self._pop)

    # ==================== MAPS ====================

    def _s_maps_main(self, b: _Builder, params: dict[str, Any]) -> None:
        q = str(params.get("query", ""))
        b.add("Button", "cloudy, 46 degrees, Air Quality, 22, Good", element_id="WeatherStackView", x=60, y=88, w=76, h=57)
        b.add("Button", "Tracking", element_id="UserLocationButton", value="Off", x=347, y=437, w=48, h=48)
        b.add("Button", "Map Modes", element_id="SettingsButton.Driving", x=347, y=389, w=48, h=48)
        b.add("SearchField", "Search Maps", value=q or "Search Maps", y=560, w=337, h=36,
              on_type=self._writer(params, "query"))
        if q:
            b.y = 610
            hits = [a for a in self._maps_addresses() if q.lower() in a.lower()]
            for a in hits[:4]:
                b.add("Button", a, h=50, on_tap=lambda aa=a: self._open_place(aa))
            if not hits:
                b.add("StaticText", "No Results", h=30)
        else:
            b.add("StaticText", "Recents", x=60, y=620, w=80, h=20)
            b.y = 660
            for r in self.state.maps_recents[-3:][::-1]:
                b.add("Button", r, h=50, on_tap=lambda rr=r: self._open_place(rr))

    def _maps_addresses(self) -> list[str]:
        found: list[str] = []
        import re as _re
        pat = _re.compile(r"\b\d{2,5} [A-Z][a-z]+ (?:St|Ave|Rd|Blvd|Lane|Way|Dr)\b(?:, [A-Z][a-z]+)?")
        blobs = [m.text for t in self.state.messages for m in t.messages] + [e.body for e in self.state.emails]
        blobs += [e.location for e in self.state.calendar_events]
        for blob in blobs:
            for a in pat.findall(blob):
                if a not in found:
                    found.append(a)
        return found + ["1 Infinite Loop, Cupertino", "500 Market St, San Francisco"]

    def _open_place(self, address: str) -> None:
        if address not in self.state.maps_recents:
            self.state.maps_recents.append(address)
        self._push("maps_place", address=address)

    def _s_maps_place(self, b: _Builder, params: dict[str, Any]) -> None:
        a = str(params.get("address", ""))
        b.add("Other", a.split(",")[0], element_id="VKPointFeature", x=199, y=292, w=30, h=30)
        b.add("Button", "Card controller", element_id="Card grabber", value="Half screen", x=197, y=484, w=96, h=23)
        b.add("Button", "Look Around", element_id="LookAroundPreview", x=86, y=413, w=128, h=96)
        b.add("Button", "Share", x=44, y=514, w=35, h=35)
        b.add("Button", "close", x=348, y=514, w=35, h=35, on_tap=self._pop)
        b.add("Other", a, element_id="PlaceHeaderView", x=196, y=502, w=377, h=51)
        b.add("Button", "8 min, driving", element_id="ActionRowItemTypeDirections", x=196, y=580, w=346, h=65)
        b.add("Other", "Details", element_id="PlaceDetailsSectionHeader", x=196, y=651, w=346, h=40)
        b.add("Button", "add", element_id="AddButton", x=136, y=794, w=43, h=36)
        b.add("Button", "favorite", element_id="FavoriteButton", x=196, y=794, w=49, h=36)
        b.add("Button", "More", element_id="MoreButton", x=256, y=794, w=43, h=36)

    # ==================== HELD-OUT APP: CLOCK ====================

    def _s_clock(self, b: _Builder, params: dict[str, Any]) -> None:
        screen = self.current.screen
        if screen == "clock_alarms":
            editing = bool(params.get("editing", False))
            b.add("StaticText", "Alarms", x=196, y=82, w=56, h=21)
            b.add("Button", "Done" if editing else "Edit", x=290, y=81, w=54, h=36,
                  on_tap=lambda: params.__setitem__("editing", not editing))
            b.add("Button", self._lbl("Add", "New Alarm"), x=355, y=81, w=36, h=36,
                  on_tap=lambda: self._push("clock_alarm_new", time="07:00", label="Alarm"))
            for alm in self.state.alarms:
                def _toggle_alm(aid: str = alm.id) -> None:
                    for a in self.state.alarms:
                        if a.id == aid:
                            a.enabled = not a.enabled
                            break

                b.add("Switch", f"{alm.time}, {alm.label}", element_id=f"alarm-{alm.id}",
                      value="1" if alm.enabled else "0", on_tap=_toggle_alm)
                if editing:
                    def _del_alm(aid: str = alm.id) -> None:
                        self.state.alarms = [a for a in self.state.alarms if a.id != aid]

                    b.add("Button", f"Delete {alm.time}", on_tap=_del_alm)
        elif screen == "clock_world":
            b.add("StaticText", "World Clock", x=109, y=82, w=186, h=40)
            for city in self.state.world_clocks:
                b.add("StaticText", city)
        elif screen == "clock_stopwatch":
            b.add("StaticText", "Stopwatch")
            b.add("StaticText", "Running" if self.state.stopwatch_running else "0 seconds", element_id="stopwatch-time")
            b.add("Button", "Stop" if self.state.stopwatch_running else "Start",
                  on_tap=lambda: setattr(self.state, "stopwatch_running", not self.state.stopwatch_running))
            b.add("Button", "Lap" if self.state.stopwatch_running else "Reset",
                  on_tap=lambda: (self.state.stopwatch_laps.append(f"Lap {len(self.state.stopwatch_laps) + 1}")
                                  if self.state.stopwatch_running else self.state.stopwatch_laps.clear()))
        elif screen == "clock_timer":
            t = self.state.timer
            b.add("StaticText", "Timers")
            b.add("StaticText", f"Status: {'Running' if t.running else 'Stopped'} ({t.hours}h {t.minutes}m {t.seconds}s)")

            def _set_int(attr: str) -> Callable[[str, bool, bool], None]:
                def _w(text: str, _clear: bool, _submit: bool) -> None:
                    digits = "".join(ch for ch in text if ch.isdigit())
                    if digits:
                        setattr(t, attr, int(digits))
                return _w

            b.add("TextField", "Hours", value=str(t.hours), on_type=_set_int("hours"))
            b.add("TextField", "Minutes", value=str(t.minutes), on_type=_set_int("minutes"))
            b.add("TextField", "Seconds", value=str(t.seconds), on_type=_set_int("seconds"))
            b.add("TextField", "Label", value=t.label,
                  on_type=lambda txt, clr, _s: setattr(t, "label", txt if clr or not t.label else t.label + txt))
            b.add("Button", "Pause" if t.running else "Start", on_tap=lambda: setattr(t, "running", not t.running))
            b.add("Button", "Cancel", on_tap=lambda: setattr(t, "running", False))
        tabs = [("World Clock", "clock_world", 75), ("Alarms", "clock_alarms", 156),
                ("Stopwatch", "clock_stopwatch", 237), ("Timers", "clock_timer", 318)]
        for lbl, target_scr, tx in tabs:
            b.add("Button", lbl, value="1" if screen == target_scr else "0", x=tx, y=800, w=100, h=54,
                  on_tap=lambda ts=target_scr: self._replace(ts))

    def _s_clock_alarm_new(self, b: _Builder, params: dict[str, Any]) -> None:
        b.add("Button", "Cancel", x=38, y=81, w=60, h=36, on_tap=self._pop)
        b.add("StaticText", "Add Alarm", x=196, y=82, w=120, h=24)

        def _save_alarm() -> None:
            tm = str(params.get("time", "")).strip()
            if not tm:
                return
            self.state.alarms.append(Alarm(id=self._next_id("alm"), time=tm,
                                           label=str(params.get("label", "Alarm")).strip() or "Alarm", enabled=True))
            self._pop()

        b.add("Button", self._lbl("Save", "Done"), x=355, y=81, w=50, h=36, on_tap=_save_alarm)
        b.add("TextField", "Time", value=params.get("time", ""), on_type=self._writer(params, "time"))
        b.add("TextField", "Label", value=params.get("label", ""), on_type=self._writer(params, "label"))
