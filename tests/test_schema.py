"""Tests for the 9-tool @eN-ref schema and argument validation."""

from __future__ import annotations

import unittest

from phoneref.schema import (
    TOOL_NAMES,
    TOOL_SCHEMAS,
    SchemaValidationError,
    resolve_bundle_id,
    validate_tool_call,
)


class TestSchema(unittest.TestCase):
    def test_exact_nine_tools(self) -> None:
        self.assertEqual(
            TOOL_NAMES,
            ("snapshot", "tap", "type", "swipe", "open_app", "back", "home", "ask_user", "done"),
        )
        self.assertEqual(len(TOOL_SCHEMAS), 9)

    def test_valid_calls(self) -> None:
        self.assertEqual(validate_tool_call("snapshot", {}), {})
        self.assertEqual(validate_tool_call("snapshot", {"filter": "Wi-Fi"}), {"filter": "Wi-Fi"})
        self.assertEqual(validate_tool_call("tap", {"ref": "@e12"}), {"ref": "@e12"})
        self.assertEqual(
            validate_tool_call("type", {"ref": "@e3", "text": "hello"}),
            {"ref": "@e3", "text": "hello", "clear": False, "submit": False},
        )
        self.assertEqual(validate_tool_call("swipe", {"direction": "up"}), {"direction": "up"})
        self.assertEqual(validate_tool_call("open_app", {"app": "Messages"}), {"app": "Messages"})
        self.assertEqual(validate_tool_call("back", {}), {})
        self.assertEqual(validate_tool_call("home", {}), {})
        self.assertEqual(
            validate_tool_call("ask_user", {"question": "Confirm send?"}),
            {"question": "Confirm send?"},
        )
        self.assertEqual(validate_tool_call("done", {"summary": "Sent."}), {"summary": "Sent."})

    def test_invalid_calls(self) -> None:
        with self.assertRaises(SchemaValidationError):
            validate_tool_call("unknown_tool", {})
        with self.assertRaises(SchemaValidationError):
            validate_tool_call("tap", {"ref": "e1"})
        with self.assertRaises(SchemaValidationError):
            validate_tool_call("tap", {"ref": "@e0"})
        with self.assertRaises(SchemaValidationError):
            validate_tool_call("swipe", {"direction": "diagonal"})
        with self.assertRaises(SchemaValidationError):
            validate_tool_call("tap", {"ref": "@e1", "extra": True})
        with self.assertRaises(SchemaValidationError):
            validate_tool_call("ask_user", {"question": "   "})

    def test_resolve_bundle_id(self) -> None:
        self.assertEqual(resolve_bundle_id("Messages"), "com.apple.MobileSMS")
        self.assertEqual(resolve_bundle_id("settings"), "com.apple.Preferences")
        self.assertEqual(resolve_bundle_id("Clock"), "com.apple.mobiletimer")
        self.assertEqual(resolve_bundle_id("com.apple.reminders"), "com.apple.reminders")
        with self.assertRaises(ValueError):
            resolve_bundle_id("NonExistentApp")


if __name__ == "__main__":
    unittest.main()
