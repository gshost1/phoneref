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
        self.backend = IphoneControlBackend(str(binary))
        self.backend.start()

    def tearDown(self) -> None:
        self.backend.close()

    def calls(self) -> list[list]:
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def test_type_uses_iphone_type_text(self) -> None:
        snap = self.backend.snapshot()
        ref = next(r for r, el in snap.refs.items() if el.label == "Search")
        self.backend.type_text(ref, "Alex", clear=True, submit=True)
        typed = [args for name, args in self.calls() if name == "iphone_type_text"]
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
        b = IphoneControlBackend(str(binary))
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
            typed = [a for n, a in calls if n == "iphone_type_text"]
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


if __name__ == "__main__":
    unittest.main()
