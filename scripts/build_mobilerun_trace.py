#!/usr/bin/env python3
"""Build a real-phone trace (JSONL) from recorded Mobilerun UI states.

Each trace is recorded live on a Mobilerun cloud iPhone: the UI state is saved
before the first action and after every action (`get_device_ui_state` JSON),
then this script pairs them up into one JSONL line per step:

  {"trace_id", "task", "step", "before_elements", "action", "args",
   "after_elements", "source": "mobilerun-cloud", "held_out": true}

Elements are rendered and scrubbed exactly like the snapshots
(`convert_mobilerun_snapshot.convert`) and prefixed with `@eN` refs in screen
order, so `args.ref` points into `before_elements`. Actions follow the
simulator tool schema (`phoneref/schema.py`): tap, type, swipe, open_app,
back, home.

These traces are the held-out real-phone test set: never train on them.

Spec (JSON):
  {"id": "settings_silent_mode_on", "task": "Turn on Silent Mode",
   "states": ["/tmp/mr/t/a0.json", "/tmp/mr/t/a1.json", ...],
   "actions": [{"action": "open_app", "app": "Settings"},
               {"action": "tap", "label": "Sounds & Haptics"},
               {"action": "type", "label": "Search", "text": "Taylor"}]}
`label` picks the first element whose quoted label equals it (add
`"nth": 2` for the second match). `states` has one more entry than `actions`.

Usage:
  python3 scripts/build_mobilerun_trace.py SPEC.json [SPEC.json ...]
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert_mobilerun_snapshot import convert  # noqa: E402

TRACES_DIR = Path(__file__).resolve().parent.parent / "data" / "real_ios" / "traces"


def elements(raw_path: str) -> list[str]:
    raw = json.loads(Path(raw_path).read_text(encoding="utf-8"))
    lines = [ln for ln in convert(raw).splitlines() if ln.strip()]
    return [f"@e{i} {ln}" for i, ln in enumerate(lines, 1)]


def find_ref(els: list[str], label: str, nth: int = 1) -> str:
    # The scrubber may rewrite labels, so match on the rendered (scrubbed) label.
    label = convert([{"c": "X", "t": label, "xy": [0, 0]}]).split('"')[1]
    hits = [e.split(" ", 1)[0] for e in els if f' "{label}"' in e.split(" @(")[0]]
    if len(hits) < nth:
        raise SystemExit(f"label {label!r} (#{nth}) not in screen:\n" + "\n".join(els))
    return hits[nth - 1]


def build(spec: dict[str, Any]) -> list[dict[str, Any]]:
    states = [elements(p) for p in spec["states"]]
    actions = spec["actions"]
    if len(states) != len(actions) + 1:
        raise SystemExit(f"{spec['id']}: need len(states) == len(actions) + 1")
    rows = []
    for i, act in enumerate(actions):
        before, after = states[i], states[i + 1]
        name = act["action"]
        args: dict[str, Any] = {}
        if name in ("tap", "type"):
            args["ref"] = find_ref(before, act["label"], act.get("nth", 1))
        if name == "type":
            args["text"] = act["text"]
            for k in ("clear", "submit"):
                if act.get(k):
                    args[k] = True
        elif name == "swipe":
            args["direction"] = act["direction"]
        elif name == "open_app":
            args["app"] = act["app"]
        rows.append(
            {
                "trace_id": spec["id"],
                "task": spec["task"],
                "step": i + 1,
                "before_elements": before,
                "action": name,
                "args": args,
                "after_elements": after,
                "source": "mobilerun-cloud",
                "held_out": True,
            }
        )
    return rows


def main(argv: list[str]) -> int:
    TRACES_DIR.mkdir(parents=True, exist_ok=True)
    for spec_path in argv:
        spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
        rows = build(spec)
        out = TRACES_DIR / f"{spec['id']}.jsonl"
        out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(f"{out.relative_to(TRACES_DIR.parent.parent.parent)} ({len(rows)} steps)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
