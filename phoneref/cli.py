"""`phoneref` command-line interface."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from pathlib import Path
from typing import Any

from phoneref.schema import TOOL_SCHEMAS
from phoneref.runner import ScriptedPolicy, StepRecord, run_episode, write_trace_jsonl


def _make_backend(name: str):
    if name == "sim":
        from phoneref.sim.simulator import iPhoneSimulator

        return iPhoneSimulator()
    if name == "ios":
        from phoneref.backend import IphoneControlBackend

        return IphoneControlBackend()
    raise ValueError(f"unknown backend {name!r} (expected 'sim' or 'ios')")


# Aliases so tests / other branches can patch a stable name.
create_backend = _make_backend
_make_backend_alias = _make_backend
create_backend = _make_backend  # noqa: F811


def _close_backend(backend: Any) -> None:
    close = getattr(backend, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


def _load_script(path: str) -> list[dict[str, Any]]:
    p = Path(path)
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("[") or text.startswith("{"):
        data = json.loads(text)
        if isinstance(data, list):
            return list(data)
        if isinstance(data, dict):
            for key in ("actions", "steps", "script"):
                if key in data and isinstance(data[key], list):
                    steps = []
                    for item in data[key]:
                        if isinstance(item, dict) and "tool" in item:
                            steps.append(item)
                        elif isinstance(item, dict):
                            steps.append(item)
                    return steps
            if "tool" in data:
                return [data]
        return []
    # JSONL fallback.
    actions: list[dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if isinstance(obj, dict) and obj.get("type") == "metadata":
            continue
        if isinstance(obj, dict) and "tool" in obj:
            actions.append({"tool": obj["tool"], "arguments": obj.get("arguments") or {}})
    return actions


def _dry_policy(task: str, snapshot, history):
    if not history:
        return ("snapshot", {})
    text = (snapshot.text or "")[:200].replace("\n", " | ")
    return ("done", {"summary": f"Snapshot: {text}"})


def _cmd_schema(args: argparse.Namespace) -> int:
    if args.pretty:
        print(json.dumps(TOOL_SCHEMAS, indent=2))
    else:
        print(json.dumps(TOOL_SCHEMAS))
    return 0


def _cmd_snapshot(args: argparse.Namespace) -> int:
    backend = _make_backend(args.backend)
    try:
        snap = backend.snapshot(filter_text=args.filter or "")
        print(snap.raw_text if args.raw else snap.text)
    finally:
        _close_backend(backend)
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    backend = _make_backend(args.backend)
    try:
        if args.script:
            actions = _load_script(args.script)
            policy = ScriptedPolicy(actions)
        else:
            policy = _dry_policy
        record = Path(args.record) if args.record else None
        result = run_episode(
            backend,
            args.task,
            policy,
            max_steps=args.max_steps,
            record_path=record,
        )
        print(json.dumps(result.to_dict(), indent=2))
        return 0
    finally:
        _close_backend(backend)


def _parse_record_line(line: str) -> tuple[str, dict[str, Any]] | None:
    stripped = line.strip()
    if not stripped:
        return None
    parts = shlex.split(stripped)
    cmd = parts[0].lower()
    if cmd == "tap":
        return ("tap", {"ref": parts[1]})
    if cmd == "type":
        ref = parts[1]
        text = " ".join(parts[2:])
        return ("type", {"ref": ref, "text": text})
    if cmd == "swipe":
        return ("swipe", {"direction": parts[1]})
    if cmd == "open_app":
        return ("open_app", {"app": " ".join(parts[1:])})
    if cmd == "back":
        return ("back", {})
    if cmd == "home":
        return ("home", {})
    if cmd == "snapshot":
        return ("snapshot", {})
    if cmd == "done":
        summary = stripped[len(parts[0]):].strip() or "done"
        return ("done", {"summary": summary})
    if cmd in ("quit", "exit"):
        return None
    raise ValueError(f"unknown record command: {stripped!r}")


def _cmd_record(args: argparse.Namespace) -> int:
    backend = _make_backend(args.backend)
    steps: list[StepRecord] = []
    task = args.task or ""
    step_no = 0
    try:
        # Ensure a starting snapshot is available for refs.
        try:
            backend.snapshot()
        except Exception:
            pass
        while True:
            try:
                line = input("phoneref> ")
            except EOFError:
                break
            stripped = line.strip()
            if stripped.lower() in ("quit", "exit"):
                break
            if not stripped:
                continue
            try:
                parsed = _parse_record_line(stripped)
            except Exception as exc:
                print(f"error: {exc}", file=sys.stderr)
                continue
            if parsed is None:
                break
            tool, arguments = parsed
            step_no += 1
            try:
                outcome = backend.execute(tool, arguments)
                rec = StepRecord(
                    step=step_no,
                    tool=outcome.tool,
                    arguments=outcome.arguments,
                    observation=outcome.observation,
                    screen=outcome.snapshot.screen if outcome.snapshot else "",
                    asked_user=outcome.asked_user,
                    question=outcome.question,
                    error=outcome.error,
                )
            except Exception as exc:  # noqa: BLE001
                rec = StepRecord(step=step_no, tool=tool, arguments=arguments, observation="", error=str(exc))
                print(f"error: {exc}", file=sys.stderr)
            steps.append(rec)
            if rec.observation:
                print(rec.observation)
            if tool == "done":
                break
    finally:
        _close_backend(backend)
    out = Path(args.out)
    write_trace_jsonl(out, task, steps, completed=any(s.tool == "done" for s in steps))
    return 0


def _cmd_mcp(args: argparse.Namespace) -> int:
    from phoneref.mcp_server import PhonerefMCPServer

    token = os.environ.get(args.token_env) if args.token_env else None
    backend_name = args.backend

    def backend_factory():
        return _make_backend(backend_name)

    server = PhonerefMCPServer(
        host=args.host,
        port=args.port,
        token=token if token else None,
        backend_factory=backend_factory,
    )
    print(f"phoneref mcp listening on http://{server.host}:{server.port}/mcp", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="phoneref", description="Compact @eN-ref iPhone control")
    sub = parser.add_subparsers(dest="command", required=True)

    p_schema = sub.add_parser("schema", help="Print the 9-tool schema JSON")
    p_schema.add_argument("--pretty", action="store_true")
    p_schema.set_defaults(func=_cmd_schema)

    p_snap = sub.add_parser("snapshot", help="Print current @eN tree")
    p_snap.add_argument("--backend", choices=["sim", "ios"], default="sim")
    p_snap.add_argument("--raw", action="store_true")
    p_snap.add_argument("--filter", default="")
    p_snap.set_defaults(func=_cmd_snapshot)

    p_run = sub.add_parser("run", help="Execute a scripted or dry run")
    p_run.add_argument("--backend", choices=["sim", "ios"], default="sim")
    p_run.add_argument("--task", required=True)
    p_run.add_argument("--script", default=None)
    p_run.add_argument("--max-steps", type=int, default=25)
    p_run.add_argument("--record", default=None)
    p_run.set_defaults(func=_cmd_run)

    p_rec = sub.add_parser("record", help="Interactive REPL recording a JSONL trace")
    p_rec.add_argument("--backend", choices=["sim", "ios"], default="sim")
    p_rec.add_argument("--out", required=True)
    p_rec.add_argument("--task", default="")
    p_rec.set_defaults(func=_cmd_record)

    p_mcp = sub.add_parser("mcp", help="Start Streamable HTTP MCP server")
    p_mcp.add_argument("--backend", choices=["sim", "ios"], default="sim")
    p_mcp.add_argument("--host", default="127.0.0.1")
    p_mcp.add_argument("--port", type=int, default=8787)
    p_mcp.add_argument("--token-env", default="PHONEREF_MCP_TOKEN")
    p_mcp.set_defaults(func=_cmd_mcp)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
