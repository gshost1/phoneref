"""`--compact-ax` pruning: drops noise text, never an actionable @eN ref, and is off unless asked."""

from __future__ import annotations

import json
import os
from pathlib import Path
import unittest
from unittest import mock

from phoneref.tree import COMPACT_AX_ENV, compact_ax_default, parse_raw_tree, prune_noise_elements, render_snapshot

SNAPSHOTS_DIR = Path(__file__).resolve().parent.parent / "data" / "real_ios" / "snapshots"

NOISY = (
    'Other "" @(196,10) 393x20\n'
    'StaticText "Wi-Fi" @(100,100) 60x20\n'
    'StaticText "Wi-Fi" @(102,104) 60x20\n'
    'Button "Wi-Fi" id="wifi" @(196,160) 361x51\n'
    'StaticText "Wi-Fi" @(100,160) 60x20\n'
    'StaticText "Offscreen" @(196,2000) 100x20\n'
    'StaticText "" value="" @(10,10) 5x5\n'
    'Switch "Airplane Mode" value="0" @(196,300) 361x51\n'
    'StaticText "Hello" @(100,400) 100x20\n'
)


def ref_table(snap):
    return {r: (e.kind, e.label, e.x, e.y, e.value) for r, e in snap.refs.items()}


class TestCompactAx(unittest.TestCase):
    def test_default_off_is_unchanged(self) -> None:
        base = render_snapshot(NOISY)
        explicit_off = render_snapshot(NOISY, compact=False)
        self.assertEqual(base.text, explicit_off.text)
        self.assertEqual(base.text.count("text "), 7)

    def test_prunes_noise_text(self) -> None:
        snap = render_snapshot(NOISY, compact=True)
        lines = snap.text.splitlines()
        text_lines = [ln for ln in lines if ln.startswith("text ")]
        # kept: first Wi-Fi text, Hello. Dropped: empty containers, duplicate Wi-Fi, Wi-Fi echoing the button,
        # the off-screen one.
        self.assertEqual(text_lines, ['text "Wi-Fi"', 'text "Hello"'])
        self.assertNotIn("Offscreen", snap.text)

    def test_every_actionable_ref_is_preserved_with_same_numbering(self) -> None:
        base = render_snapshot(NOISY)
        compact = render_snapshot(NOISY, compact=True)
        self.assertEqual(ref_table(base), ref_table(compact))
        self.assertEqual(
            [ln for ln in base.text.splitlines() if ln.startswith("@e")],
            [ln for ln in compact.text.splitlines() if ln.startswith("@e")],
        )
        self.assertLess(len(compact.text), len(base.text))

    def test_repeated_text_in_different_places_is_kept(self) -> None:
        raw = 'StaticText "OK" @(300,100) 40x20\nStaticText "OK" @(300,300) 40x20\nStaticText "$5.00" @(50,100) 40x20\nStaticText "$5.00" @(50,200) 40x20\n'
        text = render_snapshot(raw, compact=True).text
        self.assertEqual(text.count('text "OK"'), 2)
        self.assertEqual(text.count('text "$5.00"'), 2)

    def test_offscreen_interactive_elements_keep_their_refs(self) -> None:
        raw = 'Button "Far" @(196,5000) 100x40\nStaticText "Far note" @(196,5000) 100x20\n'
        snap = render_snapshot(raw, compact=True)
        self.assertIn("@e1", snap.refs)
        self.assertNotIn("Far note", snap.text)

    def test_screen_size_is_configurable(self) -> None:
        raw = 'StaticText "Wide" @(500,100) 40x20\n'
        self.assertNotIn("Wide", render_snapshot(raw, compact=True).text)  # 393 wide phone
        self.assertIn("Wide", render_snapshot(raw, compact=True, screen_w=1000).text)

    def test_filter_and_compact_compose(self) -> None:
        snap = render_snapshot(NOISY, compact=True, filter_text="wi-fi")
        self.assertEqual(list(snap.refs), ["@e1"])
        self.assertEqual(snap.refs["@e1"].label, "Wi-Fi")

    def test_env_default(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(COMPACT_AX_ENV, None)
            self.assertFalse(compact_ax_default())
            self.assertEqual(render_snapshot(NOISY).text.count("text "), 7)
        with mock.patch.dict(os.environ, {COMPACT_AX_ENV: "1"}):
            self.assertTrue(compact_ax_default())
            self.assertEqual(render_snapshot(NOISY).text.count("text "), 2)
            # an explicit argument beats the env
            self.assertEqual(render_snapshot(NOISY, compact=False).text.count("text "), 7)

    def test_prune_function_keeps_all_interactive_elements(self) -> None:
        parsed = parse_raw_tree(NOISY)
        pruned = prune_noise_elements(parsed)
        self.assertEqual([e for e in parsed if e.interactive], [e for e in pruned if e.interactive])

    def test_raw_text_keeps_the_full_tree(self) -> None:
        self.assertEqual(render_snapshot(NOISY, compact=True).raw_text, NOISY)

    def test_every_real_ios_snapshot_keeps_all_refs(self) -> None:
        manifest = json.loads((SNAPSHOTS_DIR / "manifest.json").read_text(encoding="utf-8"))
        base_total = compact_total = 0
        for entry in manifest:
            raw = (SNAPSHOTS_DIR / entry["file"]).read_text(encoding="utf-8")
            base = render_snapshot(raw, compact=False)
            compact = render_snapshot(raw, compact=True)
            self.assertEqual(ref_table(base), ref_table(compact), entry["file"])
            self.assertEqual(
                [ln for ln in base.text.splitlines() if ln.startswith("@e")],
                [ln for ln in compact.text.splitlines() if ln.startswith("@e")],
                entry["file"],
            )
            self.assertLessEqual(len(compact.text), len(base.text))
            base_total += len(base.text)
            compact_total += len(compact.text)
        self.assertLessEqual(compact_total, base_total)


if __name__ == "__main__":
    unittest.main()
