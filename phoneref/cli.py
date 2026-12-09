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


BACKEND_CHOICES = ["sim", "ios", "mobilerun"]


def _make_backend(name: str, *, device_id: str | None = None, key_file: str | None = None):
    if name == "sim":
        from phoneref.sim.simulator import iPhoneSimulator

        return iPhoneSimulator()
    if name == "ios":
        from phoneref.backend import IphoneControlBackend

        return IphoneControlBackend()
    if name == "mobilerun":
        from phoneref.mobilerun_backend import MobilerunBackend

        # The API key never travels through argv: it comes from MOBILERUN_API_KEY or the key file.
        return MobilerunBackend(device_id, key_file=key_file)
    raise ValueError(f"unknown backend {name!r} (expected one of {', '.join(BACKEND_CHOICES)})")


def _backend_from_args(args: argparse.Namespace):
    if args.backend == "mobilerun":
        return _make_backend(
            args.backend,
            device_id=getattr(args, "device_id", None),
            key_file=getattr(args, "mobilerun_key_file", None),
        )
    return _make_backend(args.backend)


def _add_backend_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--backend", choices=BACKEND_CHOICES, default="sim")
    parser.add_argument("--device-id", default=os.environ.get("MOBILERUN_DEVICE_ID"),
                        help="mobilerun: cloud device id (default $MOBILERUN_DEVICE_ID)")
    parser.add_argument("--mobilerun-key-file", default=None,
                        help="mobilerun: file holding the API key (overrides $MOBILERUN_API_KEY; "
                             "else $MOBILERUN_API_KEY, $MOBILERUN_API_KEY_FILE, or ~/.config/phoneref/mobilerun.key)")


# Aliases so tests / other branches can patch a stable name.
create_backend = _make_backend
_make_backend_alias = _make_backend
create_backend = _make_backend  # noqa: F811


def _apply_fast_flags(args: argparse.Namespace) -> None:
    """Opt-in speed/robustness flags travel as env vars so every backend/runner/MCP path sees them."""
    if getattr(args, "compact_ax", False):
        os.environ["PHONEREF_COMPACT_AX"] = "1"
    if getattr(args, "loop_recovery", False):
        os.environ["PHONEREF_LOOP_RECOVERY"] = "1"
    then = getattr(args, "then_elements", None)
    if then:
        os.environ["PHONEREF_THEN_ELEMENTS"] = then


def _add_fast_flags(parser: argparse.ArgumentParser, *, loop: bool = True) -> None:
    parser.add_argument("--compact-ax", action="store_true", help="prune noise AX nodes (every @eN ref is kept)")
    parser.add_argument("--then-elements", choices=["auto", "off"], default=None,
                        help="iOS: fetch post-action elements in the action call (default auto, falls back)")
    if loop:
        parser.add_argument("--loop-recovery", action="store_true",
                            help="on a detected loop inject one recovery hint before ending the episode")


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
    _apply_fast_flags(args)
    backend = _backend_from_args(args)
    try:
        snap = backend.snapshot(filter_text=args.filter or "")
        print(snap.raw_text if args.raw else snap.text)
    finally:
        _close_backend(backend)
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    _apply_fast_flags(args)
    backend = _backend_from_args(args)
    try:
        if args.script and args.policy and args.policy != "script":
            print(f"error: --script cannot be combined with --policy {args.policy}", file=sys.stderr)
            return 2
        policy_name = args.policy or ("script" if args.script else "dry")
        if policy_name == "script":
            if not args.script:
                print("error: --policy script needs --script FILE", file=sys.stderr)
                return 2
            policy = ScriptedPolicy(_load_script(args.script))
        elif policy_name == "openai":
            from phoneref.chat import REASONING_EFFORT, OpenAICompatPolicy, parse_extra_body

            base_url = args.base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
            model = args.model or os.environ.get("OPENAI_MODEL", "")
            if not model:
                print("error: --policy openai needs --model (or $OPENAI_MODEL)", file=sys.stderr)
                return 2
            effort = os.environ.get("PHONEREF_REASONING_EFFORT", REASONING_EFFORT) or None
            policy = OpenAICompatPolicy(
                base_url,
                model,
                api_key_env=args.api_key_env,
                reasoning_effort=effort,
                extra_body=parse_extra_body(args.extra_body),
            )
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
    backend = _backend_from_args(args)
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
    _apply_fast_flags(args)
    from phoneref.mcp_server import MIN_TOKEN_LENGTH, PhonerefMCPServer

    token = (os.environ.get(args.token_env) or "") if args.token_env else ""
    no_auth = bool(getattr(args, "no_auth", False))
    if no_auth:
        if args.host not in ("127.0.0.1", "::1"):
            print(f"refusing to start: --no-auth is allowed only with --host 127.0.0.1 or ::1 (got {args.host})",
                  file=sys.stderr)
            return 2
        token = ""
        print("WARNING: --no-auth: the MCP server accepts requests WITHOUT a bearer token. Anything that can "
              "reach this port (including a tunnel pointed at it) controls the phone. Local testing only.",
              file=sys.stderr, flush=True)
    elif len(token) < MIN_TOKEN_LENGTH:
        print(f"refusing to start: {args.token_env or 'the token env var'} is "
              f"{'not set' if not token else f'{len(token)} chars'}; set a bearer token of at least "
              f"{MIN_TOKEN_LENGTH} chars (export {args.token_env or 'PHONEREF_MCP_TOKEN'}=$(openssl rand -hex 32)) "
              "or pass --no-auth for loopback-only testing", file=sys.stderr)
        return 2
    backend_name = args.backend
    device_id = getattr(args, "device_id", None)
    key_file = getattr(args, "mobilerun_key_file", None)

    def backend_factory():
        if backend_name == "mobilerun":
            return _make_backend(backend_name, device_id=device_id, key_file=key_file)
        return _make_backend(backend_name)

    kwargs: dict[str, Any] = {}
    policy_name = getattr(args, "policy", "dummy") or "dummy"
    if policy_name == "openai":
        from phoneref.chat import REASONING_EFFORT, OpenAICompatPolicy

        base_url = getattr(args, "base_url", None) or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        model = getattr(args, "model", None) or os.environ.get("OPENAI_MODEL", "")
        api_key_env = getattr(args, "api_key_env", None) or "OPENAI_API_KEY"
        effort = os.environ.get("PHONEREF_REASONING_EFFORT", REASONING_EFFORT) or None
        kwargs["policy_factory"] = lambda _task, _b=base_url, _m=model, _k=api_key_env, _e=effort: OpenAICompatPolicy(
            _b, _m, api_key_env=_k, reasoning_effort=_e
        )
    server = PhonerefMCPServer(
        host=args.host,
        port=args.port,
        token=token or None,
        allow_no_auth=no_auth,
        backend_factory=backend_factory,
        access_log=True,
        **kwargs,
    )
    print(f"phoneref mcp listening on http://{server.host}:{server.port}/mcp", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    from phoneref.generator import generate_and_save

    stats = generate_and_save(
        args.out,
        train_count=args.train_count,
        eval_count=args.eval_count,
        seed=args.seed,
        fresh_seed=args.fresh_seed,
        v3_categories=not args.no_v3_categories,
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    from phoneref.eval_runner import main as eval_main

    return eval_main(args.eval_args)


def _cmd_export_halo(args: argparse.Namespace) -> int:
    from pathlib import Path

    from phoneref.halo_export import export_halo

    manifest = export_halo(
        Path(args.train),
        Path(args.out),
        eval_path=Path(args.eval) if args.eval else None,
        seed=args.seed,
        max_per_instruction=args.max_per_instruction,
        max_category_frac=args.max_category_frac,
        limit=args.limit,
        extra_rows=Path(args.extra_rows) if args.extra_rows else None,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


def _cmd_enrich(args: argparse.Namespace) -> int:
    from phoneref.enrich import enrich_jsonl

    stats = enrich_jsonl(
        args.input_path,
        args.output_path,
        provider=args.provider,
        model=args.model,
        dry_run=args.dry_run,
        limit=args.limit,
        sft_out_path=getattr(args, "sft_out_path", None),
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="phoneref", description="Compact @eN-ref iPhone control")
    sub = parser.add_subparsers(dest="command", required=True)

    p_schema = sub.add_parser("schema", help="Print the 9-tool schema JSON")
    p_schema.add_argument("--pretty", action="store_true")
    p_schema.set_defaults(func=_cmd_schema)

    p_snap = sub.add_parser("snapshot", help="Print current @eN tree")
    _add_backend_flags(p_snap)
    p_snap.add_argument("--raw", action="store_true")
    p_snap.add_argument("--filter", default="")
    _add_fast_flags(p_snap, loop=False)
    p_snap.set_defaults(func=_cmd_snapshot)

    p_run = sub.add_parser("run", help="Execute a scripted or dry run")
    _add_backend_flags(p_run)
    p_run.add_argument("--task", required=True)
    p_run.add_argument("--script", default=None)
    p_run.add_argument("--policy", choices=["dry", "script", "openai"], default=None,
                       help="default: script when --script is given, else dry")
    p_run.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
                       help="openai policy: OpenAI-compatible endpoint (e.g. a local mlx_lm.server)")
    p_run.add_argument("--model", default=os.environ.get("OPENAI_MODEL", ""))
    p_run.add_argument("--api-key-env", default="OPENAI_API_KEY",
                       help="env var holding the model API key (unset = no Authorization header)")
    p_run.add_argument("--extra-body", default="", help="JSON object merged into every model request")
    p_run.add_argument("--max-steps", type=int, default=25)
    p_run.add_argument("--record", default=None)
    _add_fast_flags(p_run)
    p_run.set_defaults(func=_cmd_run)

    p_rec = sub.add_parser("record", help="Interactive REPL recording a JSONL trace")
    _add_backend_flags(p_rec)
    p_rec.add_argument("--out", required=True)
    p_rec.add_argument("--task", default="")
    p_rec.set_defaults(func=_cmd_record)

    p_mcp = sub.add_parser("mcp", help="Start Streamable HTTP MCP server")
    _add_backend_flags(p_mcp)
    p_mcp.add_argument("--host", default="127.0.0.1")
    p_mcp.add_argument("--port", type=int, default=8787)
    p_mcp.add_argument("--token-env", default="PHONEREF_MCP_TOKEN")
    p_mcp.add_argument("--no-auth", action="store_true",
                       help="run without a bearer token (loopback hosts only; prints a warning)")
    p_mcp.add_argument("--policy", choices=["dummy", "openai"], default="dummy")
    p_mcp.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    p_mcp.add_argument("--model", default=os.environ.get("OPENAI_MODEL", ""))
    p_mcp.add_argument("--api-key-env", default="OPENAI_API_KEY")
    _add_fast_flags(p_mcp)
    p_mcp.set_defaults(func=_cmd_mcp)

    p_gen = sub.add_parser("generate", help="Generate balanced train/eval tasks & verified SFT trajectories")
    p_gen.add_argument("--out", required=True, help="Output directory for JSONL dataset and stats.json")
    p_gen.add_argument("--train-count", type=int, default=4500)
    p_gen.add_argument("--eval-count", type=int, default=200)
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.add_argument("--fresh-seed", type=int, default=None)
    p_gen.add_argument("--no-v3-categories", action="store_true",
                       help="skip the 4 SFT v3 train categories (give-up, app discovery, reveal/edit, multipart)")
    p_gen.set_defaults(func=_cmd_generate)

    p_eval = sub.add_parser("eval", help="Run 1-command 3-seed eval runner (forwards flags to eval_runner)")
    p_eval.add_argument("eval_args", nargs=argparse.REMAINDER)
    p_eval.set_defaults(func=_cmd_eval)

    p_gl = sub.add_parser("glaive-slice", help="General tool-use slice from Glaive v2, decontaminated vs BFCL/IFEval")
    p_gl.add_argument("glaive_args", nargs=argparse.REMAINDER)
    p_gl.set_defaults(func=lambda a: __import__("phoneref.glaive", fromlist=["main"]).main(a.glaive_args))

    p_bench = sub.add_parser("bench", help="BFCL / IFEval regression benchmarks (forwards flags to phoneref.bench)")
    p_bench.add_argument("bench_args", nargs=argparse.REMAINDER)
    p_bench.set_defaults(func=lambda a: __import__("phoneref.bench", fromlist=["main"]).main(a.bench_args))

    p_enrich = sub.add_parser("enrich", help="Enrich task phrasing via Nebius/OpenRouter (or --dry-run)")
    p_enrich.add_argument("--in", dest="input_path", required=True)
    p_enrich.add_argument("--out", dest="output_path", required=True)
    p_enrich.add_argument("--provider", choices=["nebius", "openrouter"], default="nebius")
    p_enrich.add_argument("--model", default="Qwen/Qwen3-32B")
    p_enrich.add_argument("--dry-run", action="store_true")
    p_enrich.add_argument("--limit", type=int, default=None)
    p_enrich.add_argument("--sft-out", dest="sft_out_path", default=None)
    p_enrich.set_defaults(func=_cmd_enrich)

    p_halo = sub.add_parser("export-halo", help="Curate SFT rows into Halo JSONL (messages/tools/reasoning_effort)")
    p_halo.add_argument("--train", required=True, help="train_sft.jsonl from `phoneref generate`")
    p_halo.add_argument("--eval", default=None, help="optional eval_sft.jsonl (exported uncurated)")
    p_halo.add_argument("--out", required=True)
    p_halo.add_argument("--seed", type=int, default=42)
    p_halo.add_argument("--max-per-instruction", type=int, default=2)
    p_halo.add_argument("--max-category-frac", type=float, default=0.10)
    p_halo.add_argument("--limit", type=int, default=None, help="stratified subset size (e.g. 500)")
    p_halo.add_argument("--extra-rows", default=None, help="ready Halo rows to mix in (e.g. `phoneref glaive-slice` output)")
    p_halo.set_defaults(func=_cmd_export_halo)

    return parser


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "eval":
        from phoneref.eval_runner import main as eval_main

        return int(eval_main(raw_argv[1:]) or 0)
    if raw_argv and raw_argv[0] == "glaive-slice":
        from phoneref.glaive import main as glaive_main

        return int(glaive_main(raw_argv[1:]) or 0)
    if raw_argv and raw_argv[0] == "bench":
        from phoneref.bench import main as bench_main

        return int(bench_main(raw_argv[1:]) or 0)
    parser = build_parser()
    args = parser.parse_args(raw_argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
