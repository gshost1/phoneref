#!/usr/bin/env python3
"""Record a real-iPhone trace live through `iphone-control`, one schema action at a time.

Writes the same JSONL format as `scripts/build_mobilerun_trace.py` (one line per step):

  {"trace_id", "task", "step", "before_elements", "action", "args",
   "after_elements", "source": "real-iphone15pro", "held_out": true}

Elements are the sanitized `iphone_list_elements` lines used in `data/real_ios/snapshots/`,
prefixed with `@eN` refs in screen order, so `args.ref` points into `before_elements`.
Actions follow `phoneref/schema.py`: tap, type, swipe, open_app, back, home, ask_user, done.

These traces are the held-out real-phone test set: never train on them.

Workflow (state is kept in a work dir between calls):

  record_ios_trace.py start  ID "Task text"          # records the starting screen
  record_ios_trace.py tap    ID @e4
  record_ios_trace.py type   ID @e3 "Milk" [--clear] [--submit] [--no-tap]
  record_ios_trace.py swipe  ID up|down|left|right
  record_ios_trace.py open_app ID Messages
  record_ios_trace.py back   ID
  record_ios_trace.py home   ID
  record_ios_trace.py ask_user ID "Send this email?"   # no phone action
  record_ios_trace.py done   ID "The code is 482913"  # no phone action
  record_ios_trace.py undo   ID                       # drop the last step (phone is not reverted)
  record_ios_trace.py show   ID                       # print the current screen with refs
  record_ios_trace.py finish ID [--replace 'real=>fake' ...]

Privacy guard: a step whose resulting screen is the Messages conversation list is refused
and nothing from that screen is written, because that list shows every real conversation.
Set PHONEREF_TRACE_WORK to choose the work dir (default: system temp dir).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("IPHONE_CONTROL_LANG", "en")
from capture_ios_snapshots import IphoneControlMCP, scrub_generic_pii  # noqa: E402
from phoneref.schema import VALID_SWIPE_DIRECTIONS, resolve_bundle_id  # noqa: E402

TRACES_DIR = Path(__file__).resolve().parent.parent / "data" / "real_ios" / "traces"
WORK = Path(os.environ.get("PHONEREF_TRACE_WORK", Path(tempfile.gettempdir()) / "phoneref_traces"))
SOURCE = "real-iphone15pro"
SETTLE = 1.5
ELEMENT_START_RE = re.compile(r'^[A-Z][A-Za-z]* (?:"|id=|value=|@\()')
CENTER_RE = re.compile(r"@\((-?\d+(?:\.\d+)?),(-?\d+(?:\.\d+)?)\)")
# Apps the schema does not map yet; recorded under their plain name.
EXTRA_BUNDLES = {
    "maps": "com.apple.Maps",
    "weather": "com.apple.weather",
    "photos": "com.apple.mobileslideshow",
    "app store": "com.apple.AppStore",
}
SWIPES = {  # direction -> (from, to); "up" moves the finger up, scrolling content down
    "up": ((196, 600), (196, 200)),
    "down": ((196, 200), (196, 600)),
    "left": ((340, 420), (50, 420)),
    "right": ((50, 420), (340, 420)),
}


def work_file(trace_id: str) -> Path:
    return WORK / f"{trace_id}.json"


def load(trace_id: str) -> dict[str, Any]:
    p = work_file(trace_id)
    if not p.exists():
        raise SystemExit(f"no trace {trace_id!r} in progress; run start first")
    return json.loads(p.read_text(encoding="utf-8"))


def save(trace_id: str, data: dict[str, Any]) -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    work_file(trace_id).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def is_messages_list(fg: str, lines: list[str]) -> bool:
    return fg == "com.apple.MobileSMS" and not any('id="ConversationTitle"' in ln for ln in lines) and any(
        ln.startswith('StaticText "Messages"') for ln in lines
    )


def capture(m: IphoneControlMCP) -> list[str]:
    fg = m.status().get("foreground_app", "")
    for attempt in range(3):
        try:
            raw = scrub_generic_pii(m.list_elements(limit=150))
            break
        except Exception:  # the accessibility connection drops now and then; retry
            if attempt == 2:
                raise
            time.sleep(1.5)
    lines: list[str] = []
    for ln in raw.splitlines():
        if ln.startswith(("…", "#")):
            continue
        # A label can contain line breaks; only a line that starts with an element type is a new element.
        if ELEMENT_START_RE.match(ln) or not lines:
            if ln.strip():
                lines.append(ln)
        else:
            lines[-1] += "\n" + ln
    if is_messages_list(fg, lines):
        raise SystemExit("refused: the screen is the Messages conversation list (real conversations); nothing recorded")
    return [f"@e{i} {ln}" for i, ln in enumerate(lines, 1)]


def center(elements: list[str], ref: str) -> tuple[float, float]:
    for e in elements:
        if e.split(" ", 1)[0] == ref:
            found = CENTER_RE.findall(e)  # the last one is the element's own center, after its label
            if not found:
                raise SystemExit(f"{ref} has no coordinates: {e}")
            return float(found[-1][0]), float(found[-1][1])
    raise SystemExit(f"{ref} is not on the current screen")


def bundle_for(app: str) -> str:
    return EXTRA_BUNDLES.get(app.strip().lower()) or resolve_bundle_id(app)


def tap_xy(m: IphoneControlMCP, x: float, y: float) -> None:
    m.call_tool("iphone_tap", {"x": x, "y": y})


def do_back(m: IphoneControlMCP, elements: list[str]) -> None:
    for e in elements:
        body = e.split(" ", 1)[1]
        if 'id="BackButton"' in body or re.match(r'Button "(Back|Cancel|close)"', body):
            tap_xy(m, *center(elements, e.split(" ", 1)[0]))
            return
    m.call_tool("iphone_swipe", {"from_x": 2, "from_y": 420, "to_x": 300, "to_y": 420, "seconds": 0.3})


def print_screen(elements: list[str]) -> None:
    print("\n".join(elements))


def run_action(trace_id: str, action: str, args: dict[str, Any], no_tap: bool = False) -> None:
    data = load(trace_id)
    before = data["current"]
    phone_action = action not in ("ask_user", "done")
    with IphoneControlMCP() as m:
        if action == "tap":
            tap_xy(m, *center(before, args["ref"]))
        elif action == "type":
            if not no_tap:  # skip when the field already has focus: a tap moves the cursor
                tap_xy(m, *center(before, args["ref"]))
                time.sleep(0.6)
            payload: dict[str, Any] = {"text": args["text"]}
            if args.get("clear"):
                payload["replace"] = True
            if args.get("submit"):
                payload["submit"] = True
            try:
                m.call_tool("iphone_type_text", payload)
            except Exception as exc:  # the text usually lands even when read-back times out
                print(f"note: {str(exc)[:160]}", file=sys.stderr)
        elif action == "swipe":
            (fx, fy), (tx, ty) = SWIPES[args["direction"]]
            m.call_tool("iphone_swipe", {"from_x": fx, "from_y": fy, "to_x": tx, "to_y": ty, "seconds": 0.3})
        elif action == "open_app":
            m.launch_app(bundle_for(args["app"]))
        elif action == "back":
            do_back(m, before)
        elif action == "home":
            m.press_button("home")
        if phone_action:
            time.sleep(SETTLE)
            after = capture(m)
        else:
            after = before
    data["steps"].append({"before": before, "action": action, "args": args, "after": after})
    data["current"] = after
    save(trace_id, data)
    print(f"# step {len(data['steps'])}: {action} {json.dumps(args, ensure_ascii=False)}")
    print_screen(after)


def finish(trace_id: str, replacements: list[str]) -> Path:
    data = load(trace_id)
    pairs = [r.split("=>", 1) for r in replacements]

    def fix(elements: list[str]) -> list[str]:
        out = []
        for e in elements:
            for old, new in pairs:
                e = e.replace(old, new)
            out.append(e)
        return out

    rows = []
    for i, s in enumerate(data["steps"], 1):
        args = dict(s["args"])
        for k in ("text", "question", "summary"):
            if k in args:
                for old, new in pairs:
                    args[k] = args[k].replace(old, new)
        rows.append({
            "trace_id": trace_id,
            "task": data["task"],
            "step": i,
            "before_elements": fix(s["before"]),
            "action": s["action"],
            "args": args,
            "after_elements": fix(s["after"]),
            "source": SOURCE,
            "held_out": True,
        })
    TRACES_DIR.mkdir(parents=True, exist_ok=True)
    out = TRACES_DIR / f"{trace_id}.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    work_file(trace_id).unlink()
    print(f"{out} ({len(rows)} steps)")
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start"); s.add_argument("id"); s.add_argument("task")
    for name in ("show", "undo", "back", "home"):
        sub.add_parser(name).add_argument("id")
    s = sub.add_parser("tap"); s.add_argument("id"); s.add_argument("ref")
    s = sub.add_parser("type"); s.add_argument("id"); s.add_argument("ref"); s.add_argument("text")
    s.add_argument("--clear", action="store_true"); s.add_argument("--submit", action="store_true")
    s.add_argument("--no-tap", action="store_true", help="type at the current cursor (field already focused)")
    s = sub.add_parser("swipe"); s.add_argument("id"); s.add_argument("direction", choices=VALID_SWIPE_DIRECTIONS)
    s = sub.add_parser("open_app"); s.add_argument("id"); s.add_argument("app")
    s = sub.add_parser("ask_user"); s.add_argument("id"); s.add_argument("question")
    s = sub.add_parser("done"); s.add_argument("id"); s.add_argument("summary")
    s = sub.add_parser("finish"); s.add_argument("id"); s.add_argument("--replace", action="append", default=[])
    a = p.parse_args(argv)

    if a.cmd == "start":
        with IphoneControlMCP() as m:
            current = capture(m)
        save(a.id, {"task": a.task, "steps": [], "current": current})
        print_screen(current)
    elif a.cmd == "show":
        print_screen(load(a.id)["current"])
    elif a.cmd == "undo":
        data = load(a.id)
        if data["steps"]:
            data["current"] = data["steps"].pop()["before"]
            save(a.id, data)
        print(f"{len(data['steps'])} steps left")
    elif a.cmd == "finish":
        finish(a.id, a.replace)
    else:
        args: dict[str, Any] = {}
        if a.cmd in ("tap", "type"):
            args["ref"] = a.ref
        if a.cmd == "type":
            args["text"] = a.text
            if a.clear:
                args["clear"] = True
            if a.submit:
                args["submit"] = True
        if a.cmd == "swipe":
            args["direction"] = a.direction
        if a.cmd == "open_app":
            args["app"] = a.app
        if a.cmd == "ask_user":
            args["question"] = a.question
        if a.cmd == "done":
            args["summary"] = a.summary
        run_action(a.id, a.cmd, args, no_tap=getattr(a, "no_tap", False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
