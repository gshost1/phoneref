"""Tests for parsing and @eN rendering of all 19 real iOS 27.2.1 snapshots."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from phoneref.tree import parse_raw_tree, render_snapshot

SNAPSHOTS_DIR = Path(__file__).resolve().parent.parent / "data" / "real_ios" / "snapshots"


class TestRealIOSSnapshots(unittest.TestCase):
    def test_all_19_real_ios_snapshots_parse_and_compress(self) -> None:
        manifest = json.loads((SNAPSHOTS_DIR / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(manifest), 19)

        raw_total = 0
        compact_total = 0
        for entry in manifest:
            raw = (SNAPSHOTS_DIR / entry["file"]).read_text(encoding="utf-8")
            parsed = parse_raw_tree(raw)
            self.assertEqual(
                len(parsed),
                entry["element_count"],
                f"Element count mismatch for {entry['file']}",
            )
            snap = render_snapshot(raw, bundle_id=entry["bundle_id"], screen=entry["screen"])
            self.assertGreater(len(snap.refs), 0, f"Expected interactive refs in {entry['file']}")
            raw_total += len(raw)
            compact_total += len(snap.text)
            # Round-trip raw line check
            for el in parsed:
                rt = parse_raw_tree(el.to_raw_line())
                self.assertEqual(len(rt), 1)
                self.assertEqual(rt[0].kind, el.kind)
                self.assertEqual(rt[0].label, el.label)
                self.assertEqual((rt[0].x, rt[0].y), (el.x, el.y))

        # Compact @eN tree should meaningfully shrink raw iphone_list_elements output
        self.assertLess(compact_total, raw_total * 0.65)

    def test_noise_filtering_and_filter_text(self) -> None:
        raw = (SNAPSHOTS_DIR / "reminders_new.txt").read_text(encoding="utf-8")
        snap = render_snapshot(raw, bundle_id="com.apple.reminders", screen="reminders_new")
        self.assertNotIn("Dictate with Hex", snap.text)
        self.assertNotIn("Next keyboard", snap.text)
        self.assertIn('TextView "Title"', snap.text)

        filtered = render_snapshot(raw, bundle_id="com.apple.reminders", filter_text="Urgent")
        self.assertIn("Urgent", filtered.text)
        self.assertNotIn("Cancel", filtered.text)


if __name__ == "__main__":
    unittest.main()
