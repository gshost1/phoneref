"""Tests for parsing and @eN rendering of every real iOS snapshot in the manifest."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from phoneref.tree import parse_raw_tree, render_snapshot

SNAPSHOTS_DIR = Path(__file__).resolve().parent.parent / "data" / "real_ios" / "snapshots"


class TestRealIOSSnapshots(unittest.TestCase):
    def test_all_real_ios_snapshots_parse_and_compress(self) -> None:
        manifest = json.loads((SNAPSHOTS_DIR / "manifest.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(manifest), 19)
        files = {e["file"] for e in manifest}
        self.assertEqual(len(files), len(manifest), "duplicate manifest entries")
        on_disk = {p.name for p in SNAPSHOTS_DIR.glob("*.txt")}
        self.assertEqual(files, on_disk, "manifest and snapshot files differ")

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
            if entry.get("source") != "mobilerun-cloud":  # cloud dumps have no sizes, so they barely shrink
                raw_total += len(raw)
                compact_total += len(snap.text)
            # Round-trip raw line check
            for el in parsed:
                rt = parse_raw_tree(el.to_raw_line())
                self.assertEqual(len(rt), 1)
                self.assertEqual(rt[0].kind, el.kind)
                self.assertEqual(rt[0].label, el.label)
                self.assertEqual((rt[0].x, rt[0].y), (el.x, el.y))
                self.assertEqual((rt[0].w, rt[0].h), (el.w, el.h))
                self.assertEqual((rt[0].selected, rt[0].disabled), (el.selected, el.disabled))

        # Compact @eN tree should meaningfully shrink raw iphone_list_elements output
        self.assertLess(compact_total, raw_total * 0.65)

    def test_center_only_lines_with_flags(self) -> None:
        raw = 'Button "Done" disabled @(355,97)\nCell "Dark" selected @(200,300)\nImage @(53,531)\n'
        els = parse_raw_tree(raw)
        self.assertEqual([e.kind for e in els], ["Button", "Cell", "Image"])
        self.assertTrue(els[0].disabled and not els[0].selected)
        self.assertTrue(els[1].selected)
        self.assertEqual((els[2].label, els[2].w, els[2].h), ("", 0, 0))
        self.assertEqual(els[0].to_raw_line(), 'Button "Done" disabled @(355,97)')

    def test_value_with_line_break_is_one_element(self) -> None:
        raw = ('Button "Send" @(355,97) 36x36\n'
               'TextField "Message Body" value="Sent from my iPhone\n'
               'On Dec 3, Taylor Chen " @(196,504) 393x793\n'
               'Button "Close" @(351,151) 26x24\n')
        els = parse_raw_tree(raw)
        self.assertEqual([e.label for e in els], ["Send", "Message Body", "Close"])
        self.assertEqual(els[1].value, "Sent from my iPhone On Dec 3, Taylor Chen ")
        self.assertEqual(len(parse_raw_tree(els[1].to_raw_line())), 1)

    def test_unterminated_line_does_not_swallow_the_rest(self) -> None:
        raw = 'StaticText "broken\n' + "".join(f'Button "B{i}" @(1,{i}) 2x2\n' for i in range(12))
        self.assertEqual(len(parse_raw_tree(raw)), 12)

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
