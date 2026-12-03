#!/usr/bin/env python3
"""Convert a Mobilerun `get_device_ui_state` dump into the snapshot text format.

Mobilerun cloud iPhones expose the accessibility tree as JSON nodes
(`xy`, `t` text, `d` description, `c` class, `f` flags, optional `id`/`v`).
This writes the same one-element-per-line format as `iphone_list_elements`
dumps (`Class "label" value="..." @(x,y)`), scrubs generic PII with the same
helper as `capture_ios_snapshots.py`, and records the entry in manifest.json
with `"source": "mobilerun-cloud"` so it is never mistaken for a dump from the
team's iPhone 14 Pro. Mobilerun gives element centers only, so sizes are omitted; keyboard
keys are dropped, as in iphone-control dumps.

Usage:
  python3 scripts/convert_mobilerun_snapshot.py RAW.json \
    data/real_ios/snapshots/messages_thread_list.txt \
    --screen messages_thread_list --bundle-id com.apple.MobileSMS
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from capture_ios_snapshots import count_elements, scrub_generic_pii, update_manifest  # noqa: E402

# Real strings on the cloud device (owner name, nearby Wi-Fi names) that must not land in the repo.
# They live in a gitignored JSON file, a list of [real, replacement] pairs, so the scrub list itself is never
# committed: scripts/.mobilerun_scrub.json (override with PHONEREF_SCRUB_FILE).
SCRUB_FILE = Path(os.environ.get("PHONEREF_SCRUB_FILE", Path(__file__).resolve().parent / ".mobilerun_scrub.json"))


def load_replacements(path: Path = SCRUB_FILE) -> list[tuple[str, str]]:
    if not path.exists():
        print(f"warning: {path} not found; only generic PII (emails, phones, MACs, IPs) is scrubbed", file=sys.stderr)
        return []
    return [(str(a), str(b)) for a, b in json.loads(path.read_text(encoding="utf-8"))]


MOBILERUN_IOS = "27"
# iphone-control dumps leave out on-screen keyboard keys; drop them to match.
KEYBOARD_KEYS = {"shift", "delete", "space", "return", "phone pad", "more", "numbers", "letters", "symbols", "search", "go", "send", "next", "Shift", "Delete"}


def is_keyboard_key(node: dict[str, Any]) -> bool:
    label = (node.get("d") or node.get("t") or "").strip()
    if node.get("c") != "Button" or node.get("xy", (0, 0))[1] < 560:
        return False
    return len(label) == 1 or label in KEYBOARD_KEYS


def _q(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


def node_line(node: dict[str, Any]) -> str | None:
    cls = node.get("c") or "Other"
    if cls == "Application" or is_keyboard_key(node):
        return None
    text = (node.get("t") or "").strip()
    desc = (node.get("d") or "").strip()
    label = desc or text
    parts = [cls]
    if label:
        parts.append(f'"{_q(label)}"')
    if node.get("id"):
        parts.append(f'id="{_q(str(node["id"]))}"')
    flags = set((node.get("f") or "").split(","))
    value = node.get("v")
    if value is None and text and desc and text != desc:
        value = text
    # iphone-control dumps give switches value="1"/"0"; Mobilerun gives checkable/checked flags.
    if value is None and cls == "Switch" and ({"checkable", "checked"} & flags):
        value = "1" if "checked" in flags else "0"
    if value not in (None, ""):
        parts.append(f'value="{_q(str(value))}"')
    if cls != "Switch" and ("selected" in flags or "checked" in flags):
        parts.append("selected")
    if "disabled" in flags:
        parts.append("disabled")
    x, y = node.get("xy") or (0, 0)
    parts.append(f"@({int(x)},{int(y)})")
    return " ".join(parts)


def convert(raw: dict[str, Any] | list[dict[str, Any]]) -> str:
    nodes = raw.get("nodes", []) if isinstance(raw, dict) else raw
    lines = [ln for ln in (node_line(n) for n in nodes) if ln]
    text = "\n".join(lines) + "\n"
    # Dummy test addresses on example.com are kept as-is; everything else is scrubbed.
    # Same for numbers in the fictional 555-01xx range.
    keep = sorted(set(re.findall(r"[A-Za-z0-9._%+-]+@example\.com|\(555\) 010-01\d\d", text)))
    for i, addr in enumerate(keep):
        text = text.replace(addr, f"\x00KEEP{i}\x00")
    text = scrub_generic_pii(text, load_replacements())
    for i, addr in enumerate(keep):
        text = text.replace(f"\x00KEEP{i}\x00", addr)
    return text


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("raw", type=Path, help="JSON from get_device_ui_state (full response or nodes list)")
    p.add_argument("output", type=Path)
    p.add_argument("--screen", required=True)
    p.add_argument("--bundle-id", required=True)
    args = p.parse_args(argv)

    text = convert(json.loads(args.raw.read_text(encoding="utf-8")))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    n = count_elements(text)
    manifest = args.output.parent / "manifest.json"
    update_manifest(
        manifest,
        filename=args.output.name,
        bundle_id=args.bundle_id,
        screen=args.screen,
        element_count=n,
        ios_version=MOBILERUN_IOS,
    )
    entries = json.loads(manifest.read_text(encoding="utf-8"))
    for e in entries:
        if e["file"] == args.output.name:
            e["source"] = "mobilerun-cloud"
    manifest.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    print(f"{args.output} ({n} elements)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
