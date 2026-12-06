"""IphoneControlBackend must only call tools and arguments that iphone-control actually has.

Runs the backend against a fake `iphone-control mcp` that knows the real tool names and argument names
(taken from iphone-control 0.3.4 `tools/list`) and rejects anything else, so a renamed or invented tool
fails here instead of on the phone.
"""

from __future__ import annotations

import json
from pathlib import Path
import stat
import sys
import tempfile
import unittest

from phoneref.backend import BackendError, IphoneControlBackend

# Tool name -> allowed argument names, from iphone-control 0.3.4 `tools/list` (subset the backend uses).
REAL_TOOLS = {
    "iphone_status": [],
    "iphone_list_elements": ["filter", "limit"],
    "iphone_tap": ["count", "then", "then_filter", "then_region", "then_settle", "x", "y"],
    "iphone_type_text": ["replace", "submit", "text", "then", "then_filter", "then_region", "then_settle"],
    "iphone_swipe": ["from_x", "from_y", "hold", "seconds", "then", "then_filter", "then_region", "then_settle", "to_x", "to_y"],
    "iphone_launch_app": ["app", "then", "then_filter", "then_region", "then_settle"],
    "iphone_press_button": ["button", "then", "then_filter", "then_region", "then_settle"],
}

FAST = {"settle": 0.0, "settle_interval": 0.0, "launch_settle": 0.0}  # no real waiting in tests
THEN_KEYS = ("then", "then_settle", "then_filter", "then_region")


def strip_then(args: dict) -> dict:
    return {k: v for k, v in args.items() if k not in THEN_KEYS}


SCREEN = 'TextField "Search" id="search" @(196,142) 353x36\nButton "Cancel" @(355,142) 60x36\n'

FAKE_SERVER = r'''
import json, sys
TOOLS = json.loads(sys.argv[2])
LOG = sys.argv[3]
SCREEN = json.loads(sys.argv[4])
for line in sys.stdin:
    msg = json.loads(line)
    if "id" not in msg:
        continue
    if msg["method"] == "initialize":
        out = {"protocolVersion": "2024-11-05", "capabilities": {}, "serverInfo": {"name": "fake", "version": "0"}}
    else:
        name, args = msg["params"]["name"], msg["params"].get("arguments", {})
        with open(LOG, "a") as fh:
            fh.write(json.dumps([name, args]) + "\n")
        if name not in TOOLS:
            print(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32602, "message": "unknown tool " + name}}), flush=True)
            continue
        bad = sorted(set(args) - set(TOOLS[name]))
        if bad:
            out = {"isError": True, "content": [{"type": "text", "text": "unknown arguments %s" % bad}]}
        elif name == "iphone_status":
            out = {"content": [{"type": "text", "text": "Foreground app: com.apple.Preferences"}]}
        elif name == "iphone_list_elements":
            out = {"content": [{"type": "text", "text": SCREEN}]}
        else:
            out = {"content": [{"type": "text", "text": "ok"}]}
    print(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": out}), flush=True)
'''


class TestBackendUsesRealTools(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.log = self.tmp / "calls.jsonl"
        server = self.tmp / "server.py"
        server.write_text(FAKE_SERVER)
        binary = self.tmp / "iphone-control"
        args = " ".join(json.dumps(a) for a in (json.dumps(REAL_TOOLS), str(self.log), json.dumps(SCREEN)))
        binary.write_text(f"#!/bin/sh\nexec {sys.executable} {server} \"$@\" {args}\n")
        binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
        self.backend = IphoneControlBackend(str(binary), **FAST)
        self.backend.start()

    def tearDown(self) -> None:
        self.backend.close()

    def calls(self) -> list[list]:
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def test_type_uses_iphone_type_text(self) -> None:
        snap = self.backend.snapshot()
        ref = next(r for r, el in snap.refs.items() if el.label == "Search")
        self.backend.type_text(ref, "Alex", clear=True, submit=True)
        typed = [strip_then(args) for name, args in self.calls() if name == "iphone_type_text"]
        self.assertEqual(typed, [{"text": "Alex", "replace": True, "submit": True}])
        names = [name for name, _ in self.calls()]
        self.assertNotIn("iphone_key", names)
        self.assertNotIn("iphone_type", names)

    def test_every_action_calls_only_real_tools(self) -> None:
        snap = self.backend.snapshot()
        ref = next(iter(snap.refs))
        self.backend.tap(ref)
        self.backend.type_text(ref, "hi")
        self.backend.swipe("up")
        self.backend.open_app("Settings")
        self.backend.home()
        for name, args in self.calls():
            self.assertIn(name, REAL_TOOLS)
            self.assertLessEqual(set(args), set(REAL_TOOLS[name]), f"{name} got {args}")

    def test_open_app_resolves_known_and_passes_through_third_party(self) -> None:
        self.backend.open_app("Settings")
        self.backend.open_app("Slack")
        self.backend.open_app("com.google.Gmail")
        self.backend.open_app("Home")
        launched = [args["app"] for name, args in self.calls() if name == "iphone_launch_app"]
        self.assertEqual(launched, ["com.apple.Preferences", "Slack", "com.google.Gmail"])
        buttons = [args["button"] for name, args in self.calls() if name == "iphone_press_button"]
        self.assertEqual(buttons, ["home"])
        for bad in ("   ", "..", ".", "Slack\n", 123):
            with self.assertRaises(ValueError):
                self.backend.open_app(bad)  # type: ignore[arg-type]

    def test_fake_rejects_unknown_tool(self) -> None:
        with self.assertRaises(BackendError):
            self.backend._call_tool("iphone_type", {"text": "x"})

    def _make_custom_backend(self, screen: str, *, fail_first_type: bool = False) -> tuple[IphoneControlBackend, Path]:
        tmp = Path(tempfile.mkdtemp())
        log = tmp / "calls.jsonl"
        flag = tmp / "failed_once"
        script = tmp / "server.py"
        script.write_text(
            "import json, pathlib, sys\n"
            "LOG, SCREEN, FAIL, FLAG = sys.argv[2], json.loads(sys.argv[3]), sys.argv[4] == '1', pathlib.Path(sys.argv[5])\n"
            "for line in sys.stdin:\n"
            "    msg = json.loads(line)\n"
            "    if 'id' not in msg: continue\n"
            "    if msg['method'] == 'initialize':\n"
            "        out = {'protocolVersion': '2024-11-05', 'capabilities': {}, 'serverInfo': {'name': 'fake', 'version': '0'}}\n"
            "    else:\n"
            "        name, args = msg['params']['name'], msg['params'].get('arguments', {})\n"
            "        open(LOG, 'a').write(json.dumps([name, args]) + '\\n')\n"
            "        if name == 'iphone_status':\n"
            "            out = {'content': [{'type': 'text', 'text': 'Foreground app: com.tinyspeck.chatlyio'}]}\n"
            "        elif name == 'iphone_list_elements':\n"
            "            out = {'content': [{'type': 'text', 'text': SCREEN}]}\n"
            "        elif name == 'iphone_type_text' and FAIL and not FLAG.exists():\n"
            "            FLAG.write_text('1')\n"
            "            out = {'isError': True, 'content': [{'type': 'text', 'text': 'no keyboard focused'}]}\n"
            "        else:\n"
            "            out = {'content': [{'type': 'text', 'text': 'ok'}]}\n"
            "    print(json.dumps({'jsonrpc': '2.0', 'id': msg['id'], 'result': out}), flush=True)\n"
        )
        binary = tmp / "iphone-control"
        args = " ".join(json.dumps(a) for a in (str(log), json.dumps(screen), "1" if fail_first_type else "0", str(flag)))
        binary.write_text(f"#!/bin/sh\nexec {sys.executable} {script} \"$@\" {args}\n")
        binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
        b = IphoneControlBackend(str(binary), **FAST)
        b.start()
        return b, log

    def test_append_skips_tap_when_keyboard_up_and_single_input(self) -> None:
        screen = (
            'TextView "Message #halo-hack" value="@Matthew Ma @Howard Chu " @(180,500) 300x40\n'
            'Button "Send" @(355,500) 40x40\n'
            'Key "q" @(24,602) 38x54\n'
        )
        b, log = self._make_custom_backend(screen)
        try:
            snap = b.snapshot()
            ref = next(r for r, el in snap.refs.items() if el.kind == "TextView")
            b.type_text(ref, "holy shit it works", clear=False, submit=False)
            calls = [json.loads(line) for line in log.read_text().splitlines()]
            taps = [a for n, a in calls if n == "iphone_tap"]
            self.assertEqual(taps, [], "must not center-tap an already-focused rich-text field")
            typed = [strip_then(a) for n, a in calls if n == "iphone_type_text"]
            self.assertEqual(typed, [{"text": "holy shit it works", "replace": False, "submit": False}])
        finally:
            b.close()

    def test_append_non_empty_taps_right_edge_when_keyboard_hidden_or_fallback(self) -> None:
        screen = (
            'TextView "Message #halo-hack" value="@Matthew Ma @Howard Chu " @(180,500) 300x40\n'
            'Key "q" @(24,602) 38x54\n'
        )
        b, log = self._make_custom_backend(screen, fail_first_type=True)
        try:
            snap = b.snapshot()
            ref = next(r for r, el in snap.refs.items() if el.kind == "TextView")
            b.type_text(ref, "hello", clear=False, submit=False)
            calls = [json.loads(line) for line in log.read_text().splitlines()]
            taps = [a for n, a in calls if n == "iphone_tap"]
            self.assertEqual(len(taps), 1)
            self.assertGreater(taps[0]["x"], 180, "fallback tap on non-empty field must land right of center")
            self.assertLess(taps[0]["x"], 180 + 150)
            typed = [a for n, a in calls if n == "iphone_type_text"]
            self.assertEqual(len(typed), 2)
        finally:
            b.close()

    def test_multi_input_screen_still_taps_when_switching_fields(self) -> None:
        screen = (
            'TextField "To" value="alice@x.com" @(200,150) 300x36\n'
            'TextField "Subject" @(200,200) 300x36\n'
            'Key "q" @(24,602) 38x54\n'
        )
        b, log = self._make_custom_backend(screen)
        try:
            snap = b.snapshot()
            subj = next(r for r, el in snap.refs.items() if el.label == "Subject")
            b.type_text(subj, "Hi", clear=False, submit=False)
            calls = [json.loads(line) for line in log.read_text().splitlines()]
            taps = [a for n, a in calls if n == "iphone_tap"]
            self.assertEqual(taps, [{"x": 200, "y": 200}])
        finally:
            b.close()


# --- `then: "elements"` fast path, settle polling, idempotent typing: stateful fake of iphone-control ----------

STATEFUL_SERVER = r'''
import json, sys
CFG = json.loads(sys.argv[2])
LOG = sys.argv[3]
THEN_MODE = CFG.get("then_mode", "elements")  # elements | reject | ignore
SCREENS = CFG["screens"]                      # name -> raw element text; "{VALUE}" is replaced by the field value
state = {"screen": CFG.get("start", "a"), "value": CFG.get("value", ""), "lists": 0, "type_calls": 0,
         "fg": CFG.get("fg", "com.apple.Preferences")}

def render():
    return SCREENS[state["screen"]].replace("{VALUE}", state["value"])

def reply(msg, **res):
    print(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": res}), flush=True)

def text(msg, t, error=False):
    out = {"content": [{"type": "text", "text": t}]}
    if error:
        out["isError"] = True
    reply(msg, **out)

for line in sys.stdin:
    msg = json.loads(line)
    if "id" not in msg:
        continue
    if msg["method"] == "initialize":
        reply(msg, protocolVersion="2024-11-05", capabilities={}, serverInfo={"name": "fake", "version": "0"})
        continue
    name, args = msg["params"]["name"], msg["params"].get("arguments", {})
    with open(LOG, "a") as fh:
        fh.write(json.dumps([name, args]) + "\n")
    if name == "iphone_status":
        text(msg, "Foreground app: " + state["fg"]); continue
    if name == "iphone_list_elements":
        if CFG.get("fail_list_after_type") and state["type_calls"] >= 1:
            text(msg, "device busy", error=True); continue
        state["lists"] += 1
        if state["lists"] > CFG.get("changes_after_lists", 0) and "on_list" in CFG:
            state["screen"] = CFG["on_list"]
        text(msg, render()); continue
    then = args.get("then")
    if then == "elements" and THEN_MODE == "reject":
        text(msg, "unknown argument 'then' value 'elements'", error=True); continue
    if name == "iphone_type_text":
        state["type_calls"] += 1
        if CFG.get("fail_type_after_typing") and state["type_calls"] == 1:
            state["value"] += args["text"]
            text(msg, "keyboard focus lost", error=True); continue
        if CFG.get("fail_type_before_typing") and state["type_calls"] == 1:
            text(msg, "keyboard focus lost", error=True); continue
        state["value"] = args["text"] if args.get("replace") else state["value"] + args["text"]
    elif name == "iphone_tap" and CFG.get("fail_tap"):
        text(msg, "device is locked", error=True); continue
    elif name in ("iphone_tap", "iphone_swipe", "iphone_press_button", "iphone_launch_app") and "on_action" in CFG:
        state["screen"] = CFG["on_action"]
        if name == "iphone_launch_app":
            state["fg"] = CFG.get("launch_fg", state["fg"])
    if then == "elements" and THEN_MODE == "elements":
        text(msg, "ok\n" + render())
    else:
        text(msg, "ok")
'''

SCREEN_A = 'Button "Next" id="next" @(196,300) 100x40\nStaticText "Page A" @(196,100) 80x20\n'
SCREEN_B = 'Button "Done" id="done" @(196,300) 100x40\nStaticText "Page B" @(196,100) 80x20\n'
SCREEN_FIELD = (
    'TextField "Search" id="search" value="{VALUE}" @(196,142) 353x36\n'
    'Button "Cancel" @(355,142) 60x36\n'
    'Key "q" @(24,602) 38x54\n'
)


class FakePhone:
    """A running stateful fake `iphone-control mcp` plus a backend connected to it."""

    def __init__(self, cfg: dict, **backend_kwargs) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.log = self.tmp / "calls.jsonl"
        self.log.write_text("")
        server = self.tmp / "server.py"
        server.write_text(STATEFUL_SERVER)
        binary = self.tmp / "iphone-control"
        args = " ".join(json.dumps(a) for a in (json.dumps(cfg), str(self.log)))
        binary.write_text(f"#!/bin/sh\nexec {sys.executable} {server} \"$@\" {args}\n")
        binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
        opts = {**FAST, **backend_kwargs}
        self.backend = IphoneControlBackend(str(binary), **opts)
        self.backend.start()

    def calls(self) -> list[list]:
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def names(self) -> list[str]:
        return [n for n, _ in self.calls()]

    def clear(self) -> None:
        self.log.write_text("")

    def close(self) -> None:
        self.backend.close()


class TestThenElementsFastPath(unittest.TestCase):
    def phone(self, cfg: dict, **kw) -> FakePhone:
        p = FakePhone(cfg, **kw)
        self.addCleanup(p.close)
        return p

    def test_each_action_is_a_single_call_with_then_elements(self) -> None:
        cfg = {"screens": {"a": SCREEN_A, "b": SCREEN_B}, "on_action": "b"}
        p = self.phone(cfg)
        snap = p.backend.snapshot()
        ref = next(r for r, el in snap.refs.items() if el.label == "Next")
        for label, action in (
            ("tap", lambda: p.backend.tap(ref)),
            ("swipe", lambda: p.backend.swipe("up")),
            ("back", lambda: p.backend.back()),
            ("home", lambda: p.backend.home()),
            ("open_app", lambda: p.backend.open_app("Settings")),
        ):
            p.clear()
            p.backend._last_snapshot = snap  # reset the 'before' screen so the action visibly changes it
            result = action()
            calls = p.calls()
            if label == "back":  # back may leave the app, so it refreshes the bundle with one status call
                self.assertEqual([n for n, _ in calls], ["iphone_swipe", "iphone_status"])
                calls = calls[:1]
            self.assertEqual(len(calls), 1, f"{label}: {calls}")
            name, args = calls[0]
            self.assertEqual(args["then"], "elements", label)
            self.assertIn("then_settle", args)
            self.assertIn("Done", [e.label for e in result.refs.values()], label)
            self.assertNotIn("iphone_list_elements", p.names())
            if label != "back":
                self.assertNotIn("iphone_status", p.names())

    def test_bundle_id_tracking_without_status_calls(self) -> None:
        cfg = {"screens": {"a": SCREEN_A, "b": SCREEN_B}, "on_action": "b"}
        p = self.phone(cfg, settle_polls=0)
        p.backend.snapshot()
        self.assertEqual(p.backend.home().bundle_id, "com.apple.springboard")
        self.assertEqual(p.backend.open_app("Settings").bundle_id, "com.apple.Preferences")
        self.assertNotIn("iphone_status", p.names()[2:])
        # a display name unknown to phoneref needs exactly one status call to learn the foreground app
        p.clear()
        snap = p.backend.open_app("Slack")
        self.assertEqual(p.names(), ["iphone_launch_app", "iphone_status"])
        self.assertEqual(snap.bundle_id, "com.apple.Preferences")  # fake reports its own fg

    def test_type_text_is_tap_then_one_call_with_elements(self) -> None:
        cfg = {"screens": {"f": SCREEN_FIELD}, "start": "f"}
        p = self.phone(cfg)
        snap = p.backend.snapshot()
        ref = next(r for r, el in snap.refs.items() if el.label == "Search")
        p.clear()
        result = p.backend.type_text(ref, "Alex", clear=True, submit=True)
        self.assertEqual(p.names(), ["iphone_tap", "iphone_type_text"])
        self.assertEqual(p.calls()[1][1]["then"], "elements")
        self.assertIn('val="Alex"', result.text)

    def test_server_rejecting_then_falls_back_and_stays_off(self) -> None:
        cfg = {"screens": {"a": SCREEN_A, "b": SCREEN_B}, "on_action": "b", "then_mode": "reject"}
        p = self.phone(cfg)
        snap = p.backend.snapshot()
        ref = next(iter(snap.refs))
        p.clear()
        result = p.backend.tap(ref)
        self.assertEqual(p.names(), ["iphone_tap", "iphone_tap", "iphone_status", "iphone_list_elements"])
        self.assertIn("then", p.calls()[0][1])
        self.assertNotIn("then", p.calls()[1][1])
        self.assertIn("Done", [e.label for e in result.refs.values()])
        self.assertFalse(p.backend.then_elements_active)
        p.clear()
        p.backend.tap(next(iter(result.refs)))
        self.assertNotIn("then", p.calls()[0][1])

    def test_unparseable_then_response_falls_back_then_disables(self) -> None:
        cfg = {"screens": {"a": SCREEN_A, "b": SCREEN_B}, "on_action": "b", "then_mode": "ignore"}
        p = self.phone(cfg)
        snap = p.backend.snapshot()
        ref = next(iter(snap.refs))
        p.clear()
        result = p.backend.tap(ref)
        self.assertEqual(p.names(), ["iphone_tap", "iphone_status", "iphone_list_elements"])
        self.assertIn("Done", [e.label for e in result.refs.values()])
        self.assertTrue(p.backend.then_elements_active)  # one miss is tolerated
        p.backend.tap(next(iter(result.refs)))
        self.assertFalse(p.backend.then_elements_active)

    def test_off_mode_never_sends_then(self) -> None:
        cfg = {"screens": {"a": SCREEN_A, "b": SCREEN_B}, "on_action": "b"}
        p = self.phone(cfg, then_elements="off")
        snap = p.backend.snapshot()
        p.backend.tap(next(iter(snap.refs)))
        p.backend.swipe("down")
        for name, args in p.calls():
            self.assertNotIn("then", args, name)

    def test_env_off_and_bad_mode(self) -> None:
        import os
        from unittest import mock
        with mock.patch.dict(os.environ, {"PHONEREF_THEN_ELEMENTS": "off"}):
            self.assertFalse(IphoneControlBackend("x").then_elements_active)
        with mock.patch.dict(os.environ, {"PHONEREF_THEN_ELEMENTS": "0"}):
            self.assertFalse(IphoneControlBackend("x").then_elements_active)
        with self.assertRaises(ValueError):
            IphoneControlBackend("x", then_elements="maybe")

    def test_only_argument_rejections_trigger_the_legacy_fallback(self) -> None:
        from phoneref.backend import _THEN_ERROR_RE
        for msg in ("unknown argument 'then' value 'elements'", "Unexpected parameter then_settle",
                    "then_elements is not supported", "invalid value for then"):
            self.assertTrue(_THEN_ERROR_RE.search(msg), msg)
        for msg in ("tap failed: no keyboard, then retry", "Action ok but then elements failed: timeout",
                    "device is locked"):
            self.assertFalse(_THEN_ERROR_RE.search(msg), msg)

    def test_taps_that_can_switch_app_refresh_the_bundle(self) -> None:
        home = 'Icon "Settings" @(60,100) 60x60\n'
        cfg = {"screens": {"h": home, "s": SCREEN_B}, "start": "h", "fg": "com.apple.springboard",
               "on_action": "s"}
        p = self.phone(cfg, settle_polls=0)
        snap = p.backend.snapshot()
        p.clear()
        p.backend.tap(next(iter(snap.refs)))
        self.assertEqual(p.names(), ["iphone_tap", "iphone_status"])
        # a plain button inside an app keeps the cheap path
        q = self.phone({"screens": {"a": SCREEN_A, "b": SCREEN_B}, "on_action": "b"}, settle_polls=0)
        snap = q.backend.snapshot()
        q.clear()
        q.backend.tap(next(iter(snap.refs)))
        self.assertEqual(q.names(), ["iphone_tap"])
        q.clear()
        q.backend.back()  # back may leave the app: always refresh
        self.assertEqual(q.names(), ["iphone_swipe", "iphone_status"])

    def test_display_name_with_a_dot_is_not_mistaken_for_a_bundle_id(self) -> None:
        p = self.phone({"screens": {"a": SCREEN_A}}, settle_polls=0)
        p.backend.snapshot()
        p.clear()
        p.backend.open_app("Mr. Coffee")
        self.assertEqual(p.names(), ["iphone_launch_app", "iphone_status"])
        p.clear()
        p.backend.open_app("com.google.Gmail")
        self.assertEqual(p.names(), ["iphone_launch_app"])

    def test_unrelated_action_error_is_raised_and_keeps_fast_path(self) -> None:
        cfg = {"screens": {"a": SCREEN_A}, "fail_tap": True}
        p = self.phone(cfg)
        snap = p.backend.snapshot()
        p.clear()
        with self.assertRaises(BackendError):
            p.backend.tap(next(iter(snap.refs)))
        self.assertEqual(p.names(), ["iphone_tap"])  # not retried
        self.assertTrue(p.backend.then_elements_active)

    def test_settle_polls_until_screen_changes_and_is_bounded(self) -> None:
        # The tap response still shows the old screen (animation not started); the 2nd re-list shows the new one.
        cfg = {"screens": {"a": SCREEN_A, "b": SCREEN_B}, "on_list": "b", "changes_after_lists": 2}
        p = self.phone(cfg, settle_polls=3)
        snap = p.backend.snapshot()  # list #1
        p.clear()
        result = p.backend.tap(next(iter(snap.refs)))
        self.assertEqual(p.names(), ["iphone_tap", "iphone_list_elements", "iphone_list_elements"])
        self.assertIn("Done", [e.label for e in result.refs.values()])

        never = self.phone({"screens": {"a": SCREEN_A}}, settle_polls=2)
        snap = never.backend.snapshot()
        never.clear()
        never.backend.tap(next(iter(snap.refs)))
        self.assertEqual(never.names(), ["iphone_tap", "iphone_list_elements", "iphone_list_elements"])  # bounded

        none = self.phone({"screens": {"a": SCREEN_A}}, settle_polls=0)
        snap = none.backend.snapshot()
        none.clear()
        none.backend.tap(next(iter(snap.refs)))
        self.assertEqual(none.names(), ["iphone_tap"])

    def test_element_limit_truncates_then_response(self) -> None:
        many = "".join(f'Button "B{i}" @(100,{20 + i}) 50x20\n' for i in range(10))
        p = self.phone({"screens": {"a": many}}, settle_polls=0)
        p.backend.element_limit = 4
        snap = p.backend.snapshot()
        self.assertLessEqual(len(snap.refs), 10)  # list_elements limit is the server's job
        result = p.backend.tap("@e1")
        self.assertEqual(len(result.refs), 4)

    def test_compact_ax_passthrough(self) -> None:
        screen = 'StaticText "Hi" @(10,10) 20x20\nStaticText "Hi" @(12,12) 20x20\nButton "Go" @(50,50) 40x20\n'
        off = self.phone({"screens": {"a": screen}}).backend.snapshot()
        on = self.phone({"screens": {"a": screen}}, compact_ax=True).backend.snapshot()
        self.assertEqual(off.text.count('text "Hi"'), 2)
        self.assertEqual(on.text.count('text "Hi"'), 1)
        self.assertEqual(list(off.refs), list(on.refs))


class TestTypeTextRetryIsIdempotent(unittest.TestCase):
    def test_retry_after_error_that_already_typed_does_not_duplicate(self) -> None:
        cfg = {"screens": {"f": SCREEN_FIELD}, "start": "f", "fail_type_after_typing": True}
        p = FakePhone(cfg)
        self.addCleanup(p.close)
        snap = p.backend.snapshot()
        ref = next(r for r, el in snap.refs.items() if el.label == "Search")
        result = p.backend.type_text(ref, "hello", clear=False, submit=False)
        typed = [a for n, a in p.calls() if n == "iphone_type_text"]
        self.assertEqual(len(typed), 1, "must not retype when the field already shows the text")
        self.assertIn('val="hello"', result.text)
        self.assertNotIn("hellohello", result.text)

    def test_retry_when_nothing_was_typed_types_once_more(self) -> None:
        cfg = {"screens": {"f": SCREEN_FIELD}, "start": "f", "fail_type_before_typing": True}
        p = FakePhone(cfg)
        self.addCleanup(p.close)
        snap = p.backend.snapshot()
        ref = next(r for r, el in snap.refs.items() if el.label == "Search")
        result = p.backend.type_text(ref, "hello", clear=False, submit=False)
        typed = [a for n, a in p.calls() if n == "iphone_type_text"]
        self.assertEqual(len(typed), 2)
        self.assertEqual(len([n for n in p.names() if n == "iphone_tap"]), 1)
        self.assertIn('val="hello"', result.text)

    def test_submit_is_still_attempted_when_text_already_typed(self) -> None:
        cfg = {"screens": {"f": SCREEN_FIELD}, "start": "f", "fail_type_after_typing": True}
        p = FakePhone(cfg)
        self.addCleanup(p.close)
        snap = p.backend.snapshot()
        ref = next(r for r, el in snap.refs.items() if el.label == "Search")
        p.backend.type_text(ref, "hello", clear=False, submit=True)
        typed = [a for n, a in p.calls() if n == "iphone_type_text"]
        self.assertEqual([a["text"] for a in typed], ["hello", ""])
        self.assertTrue(typed[1]["submit"])

    def test_unreadable_screen_after_failure_raises_instead_of_retyping(self) -> None:
        cfg = {"screens": {"f": SCREEN_FIELD}, "start": "f", "fail_type_after_typing": True,
               "fail_list_after_type": True}
        p = FakePhone(cfg)
        self.addCleanup(p.close)
        snap = p.backend.snapshot()
        ref = next(r for r, el in snap.refs.items() if el.label == "Search")
        with self.assertRaises(BackendError) as ctx:
            p.backend.type_text(ref, "hello", clear=False, submit=False)
        self.assertIn("keyboard focus lost", str(ctx.exception))
        self.assertEqual(len([a for n, a in p.calls() if n == "iphone_type_text"]), 1)

    def test_existing_suffix_in_field_is_not_mistaken_for_typed(self) -> None:
        # Field already ends with the text before we type (value unchanged) -> a retry must still type.
        screen = 'TextField "Search" id="search" value="hello" @(196,142) 353x36\nKey "q" @(24,602) 38x54\n'
        cfg = {"screens": {"f": screen}, "start": "f", "fail_type_before_typing": True}
        p = FakePhone(cfg)
        self.addCleanup(p.close)
        snap = p.backend.snapshot()
        ref = next(iter(snap.refs))
        p.backend.type_text(ref, "hello", clear=False, submit=False)
        self.assertEqual(len([a for n, a in p.calls() if n == "iphone_type_text"]), 2)


if __name__ == "__main__":
    unittest.main()
