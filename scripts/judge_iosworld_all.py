#!/usr/bin/env python3
"""Run iOSWorld's rubric judge (evaluate_trajectory) over every prepared task, regardless of status.

Prepared input: runs/iosworld-artifacts/.judge-run/<model>/<task>/{task.json,trajectory.json,shots/}
(built by runs/iosworld-artifacts/.tools/judge_build.py). judge_trajectories.py's _judge_one skips
status != ok; this wrapper calls llm_action_generator.evaluate_trajectory directly for all tasks,
so 420 s timeouts are judged too.

Real run (from the worktree root; reads OPENAI_API_KEY from env only, never logs it):
    OPENAI_API_KEY=... runs/iosworld-artifacts/.judge-run/.venv/bin/python -I scripts/judge_iosworld_all.py

Dry run (no key, no network: a local stub OpenAI server on 127.0.0.1 answers):
    runs/iosworld-artifacts/.judge-run/.venv/bin/python -I scripts/judge_iosworld_all.py --dry-run --per-model 2

Fixed settings: EVAL_PROVIDER=openai, EVAL_MODEL=gpt-5.4-mini, EVAL_MAX_SCREENSHOTS=10, 4 workers.
Resumable: a task with results/<model>/<task>.json is skipped. Failed calls go to
<task>.error.<ms>.json (one per attempt, cost kept in the tally) and are retried on the next run. Hard budget stop at --max-spend (default $15) using real usage from
each response plus a reservation for in-flight calls.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import http.server
import json
import os
import pathlib
import re
import sys
import threading
import time

W = pathlib.Path(__file__).resolve().parent.parent
A = W / "runs" / "iosworld-artifacts"
RUN = A / ".judge-run"
MODELS = ["qwen35-4b-sft-bf16", "qwen35-4b-base", "inkling-v2-nvfp4", "inkling-base"]
JUDGE_MODEL = "gpt-5.4-mini"
# USD per token, gpt-5.4-mini (same table as llm_action_generator._OPENAI_PRICING)
PRICE = {"input": 0.75e-6, "cached_input": 0.075e-6, "output": 4.50e-6}
RESERVE_PER_CALL = 0.06  # held against the budget while a call is in flight (high est. ~$0.025/call)

_tls = threading.local()
_lock = threading.Lock()
_state = {"spent": 0.0, "inflight": 0, "stop": None, "consec_err": 0, "done": 0, "errors": 0}
_SECRET_RE = re.compile(r"(sk-[A-Za-z0-9_\-\*]{4,}|Bearer\s+\S+)")


def scrub(s: str) -> str:
    key = os.environ.get("OPENAI_API_KEY") or ""
    if key and key in s:
        s = s.replace(key, "[redacted]")
    return _SECRET_RE.sub("[redacted]", s)


def cost_of(u: dict) -> float:
    pin = u.get("prompt_tokens") or u.get("input_tokens") or 0
    pout = u.get("completion_tokens") or u.get("output_tokens") or 0
    det = u.get("prompt_tokens_details") or u.get("input_tokens_details") or {}
    cached = (det or {}).get("cached_tokens") or 0
    return (pin - cached) * PRICE["input"] + cached * PRICE["cached_input"] + pout * PRICE["output"]


def count_parts(messages) -> tuple[int, int, str]:
    imgs, chars, text = 0, 0, []
    for m in messages or []:
        c = m.get("content")
        if isinstance(c, str):
            chars += len(c)
            if m.get("role") == "user":
                text.append(c)
        elif isinstance(c, list):
            for p in c:
                if p.get("type") == "image_url":
                    imgs += 1
                elif p.get("type") == "text":
                    chars += len(p.get("text", ""))
                    if m.get("role") == "user":
                        text.append(p.get("text", ""))
    return imgs, chars, "\n".join(text)


def install_openai_hook():
    """Wrap openai.OpenAI so every chat.completions.create is counted (images, usage, cost)."""
    import openai

    real_cls = openai.OpenAI
    if getattr(real_cls, "_judge_hooked", False):
        return

    def factory(*a, **kw):
        client = real_cls(*a, **kw)
        comp = client.chat.completions
        real_create = comp.create

        def create(*args, **kwargs):
            rec = getattr(_tls, "rec", None)
            imgs, chars, user_text = count_parts(kwargs.get("messages"))
            if rec is not None:
                rec["requests"].append({"image_parts": imgs, "text_chars": chars,
                                        "has_agent_answer_line": "The agent's final answer was:" in user_text,
                                        "has_rubric_block": "Evaluate each of the following rubric criteria" in user_text,
                                        "temperature": kwargs.get("temperature"), "seed": kwargs.get("seed")})
            try:
                resp = real_create(*args, **kwargs)
            except openai.BadRequestError as exc:
                msg = str(exc).lower()
                # gpt-5.x reasoning models may reject a non-default temperature; retry once without it.
                if "temperature" in msg and "temperature" in kwargs and rec is not None and not rec.get("temperature_dropped"):
                    rec["temperature_dropped"] = True
                    kwargs = {k: v for k, v in kwargs.items() if k != "temperature"}
                    resp = real_create(*args, **kwargs)
                else:
                    raise
            u = getattr(resp, "usage", None)
            ud = u.model_dump() if u is not None and hasattr(u, "model_dump") else None
            c = cost_of(ud) if ud else None
            if rec is not None:
                rec["usage"].append(ud)
                rec["cost"] += c if c is not None else rec["est_cost"]
            with _lock:
                _state["spent"] += c if c is not None else (rec["est_cost"] if rec else RESERVE_PER_CALL)
            return resp

        comp.create = create
        return client

    factory._judge_hooked = True
    openai.OpenAI = factory


def load_tasks(models, per_model=None, only=None):
    out = []
    for m in models:
        tids = sorted(p.name for p in (RUN / m).iterdir() if (p / "task.json").exists())
        if only:
            tids = [t for t in tids if t in only]
        if per_model:
            tids = tids[:per_model]
        out.append([(m, t) for t in tids])
    # round-robin across models so a budget stop leaves balanced partial results
    rr = []
    for i in range(max(len(x) for x in out)):
        for x in out:
            if i < len(x):
                rr.append(x[i])
    return rr


def judge_one(lag, res_dir, m, tid):
    tdir = RUN / m / tid
    task = json.loads((tdir / "task.json").read_text())
    traj = json.loads((tdir / "trajectory.json").read_text())
    src = task["_judge_src"]
    expected = sum(1 for f in src["sent_screens"] if os.path.exists(f))
    est_in = expected * 1600 + 25000 / 3
    rec = {"requests": [], "usage": [], "cost": 0.0, "est_cost": est_in * PRICE["input"] + 3000 * PRICE["output"]}
    _tls.rec = rec
    t0 = time.time()
    out = {"task": tid, "model": m, "category": task.get("category"), "orig_status": task.get("status"),
           "orig_error": task.get("error"), "agent_answer": task.get("agent_answer"), "n_steps": len(traj),
           "n_rubric": len(task.get("rubric") or []), "expected_images": expected,
           "judge_model": JUDGE_MODEL, "eval_max_screenshots": int(os.environ["EVAL_MAX_SCREENSHOTS"]),
           "shard_dir": src["shard_dir"]}
    try:
        ev = lag.evaluate_trajectory(task["goal"], traj, agent_answer=task.get("agent_answer"),
                                     rubric=task.get("rubric") or None, provider="openai", model=JUDGE_MODEL)
        ok = True
    except BaseException as exc:  # noqa: BLE001
        ev, ok = None, False
        out["error"] = scrub(f"{type(exc).__name__}: {exc}")[:2000]
    finally:
        _tls.rec = None
    out.update({"evaluation": ev, "requests": rec["requests"], "usage": rec["usage"], "cost_usd": round(rec["cost"], 6),
                "temperature_dropped": bool(rec.get("temperature_dropped")), "elapsed_s": round(time.time() - t0, 1)})
    last_imgs = rec["requests"][-1]["image_parts"] if rec["requests"] else None
    out["request_image_parts"] = last_imgs
    out["image_mismatch"] = last_imgs is not None and last_imgs != expected
    d = res_dir / m
    d.mkdir(parents=True, exist_ok=True)
    # errors keep one file per attempt (their cost stays in the tally); <task>.json marks done
    path = d / (f"{tid}.json" if ok else f"{tid}.error.{int(time.time() * 1000)}.json")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=1))
    os.replace(tmp, path)
    return out, ok


def write_tally(res_dir):
    tally = {"judge_model": JUDGE_MODEL, "models": {}, "total_cost_usd": 0.0, "usage_missing_calls": 0}
    for m in MODELS:
        t = {"tasks": 0, "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "reasoning_tokens": 0,
             "cost_usd": 0.0, "image_parts": 0}
        for f in sorted((res_dir / m).glob("*.json")) if (res_dir / m).exists() else []:
            r = json.loads(f.read_text())
            if ".error." in f.name:
                tally["total_cost_usd"] += r.get("cost_usd") or 0
                continue
            t["tasks"] += 1
            t["cost_usd"] += r.get("cost_usd") or 0
            t["image_parts"] += r.get("request_image_parts") or 0
            for u in r.get("usage") or []:
                if not u:
                    tally["usage_missing_calls"] += 1
                    continue
                t["prompt_tokens"] += u.get("prompt_tokens") or 0
                t["completion_tokens"] += u.get("completion_tokens") or 0
                t["cached_tokens"] += ((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
                t["reasoning_tokens"] += ((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
        t["cost_usd"] = round(t["cost_usd"], 4)
        tally["models"][m] = t
        tally["total_cost_usd"] += t["cost_usd"]
    tally["total_cost_usd"] = round(tally["total_cost_usd"], 4)
    (res_dir / "usage_tally.json").write_text(json.dumps(tally, indent=1))
    return tally


# ---------------------------------------------------------------- dry-run stub server
class _Stub(http.server.BaseHTTPRequestHandler):
    log_path = None

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        imgs, chars, user_text = count_parts(body.get("messages"))
        crit = re.findall(r"^\s+\d+\. (.*)$", user_text.split("Evaluate each of the following rubric criteria individually:")[-1], re.M) \
            if "Evaluate each of the following rubric criteria" in user_text else []
        goal = user_text.split("\n", 1)[0]
        with _lock:
            with open(self.log_path, "a") as f:
                f.write(json.dumps({"path": self.path, "goal": goal[:90], "image_parts": imgs, "text_chars": chars,
                                    "has_agent_answer_line": "The agent's final answer was:" in user_text,
                                    "rubric_criteria_in_prompt": len(crit), "model": body.get("model"),
                                    "temperature": body.get("temperature"), "seed": body.get("seed"),
                                    "auth_header_present": bool(self.headers.get("Authorization"))}) + "\n")
        content = json.dumps({"success": False, "reasoning": "DRY-RUN stub verdict",
                              "rubric_results": [{"criterion": c, "satisfied": i == 0, "reasoning": "stub"}
                                                 for i, c in enumerate(crit)]})
        pt = imgs * 1325 + chars // 4
        resp = {"id": "chatcmpl-dryrun", "object": "chat.completion", "created": int(time.time()), "model": body.get("model"),
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": pt, "completion_tokens": 400, "total_tokens": pt + 400,
                          "prompt_tokens_details": {"cached_tokens": 0}, "completion_tokens_details": {"reasoning_tokens": 0}}}
        b = json.dumps(resp).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="local stub server, fake key, results-dryrun/")
    ap.add_argument("--per-model", type=int, default=None, help="only the first N tasks per model")
    ap.add_argument("--task", action="append", default=[], help="only these task ids (repeatable)")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-spend", type=float, default=15.0)
    ap.add_argument("--max-consecutive-errors", type=int, default=6)
    args = ap.parse_args()

    os.environ["EVAL_PROVIDER"] = "openai"
    os.environ["EVAL_MODEL"] = JUDGE_MODEL
    os.environ["EVAL_MAX_SCREENSHOTS"] = "10"
    os.environ.pop("EVAL_TRAJ_CHAR_BUDGET", None)

    if args.dry_run:
        res_dir = RUN / "results-dryrun"
        res_dir.mkdir(parents=True, exist_ok=True)
        _Stub.log_path = res_dir / "stub_requests.jsonl"
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Stub)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        # never let a real key or a real endpoint near the dry run
        os.environ.pop("LLM_API_KEY", None)
        os.environ["OPENAI_API_KEY"] = "dry-run-not-a-key"
        os.environ.pop("LLM_BASE_URL", None)
        os.environ["OPENAI_BASE_URL"] = f"http://127.0.0.1:{srv.server_address[1]}/v1"
        os.environ["LLM_MAX_RETRIES"] = "0"
        print(f"[dry-run] stub at {os.environ['OPENAI_BASE_URL']}")
    else:
        res_dir = RUN / "results"
        if not os.environ.get("OPENAI_API_KEY"):
            print("ERROR: OPENAI_API_KEY is not set in the environment.", file=sys.stderr)
            return 2
        for v in ("LLM_API_KEY", "LLM_BASE_URL", "OPENAI_BASE_URL"):
            if os.environ.get(v):
                # LLM_API_KEY would win over OPENAI_API_KEY in openai_api_key(); a base URL would redirect the key.
                print(f"ERROR: {v} is set; unset it for the real run.", file=sys.stderr)
                return 2

    sys.path.insert(0, str(RUN / "iosworld-ref"))
    import llm_action_generator as lag  # pinned copy of /tmp/iosworld-ref/scripts @ c59287b
    install_openai_hook()

    models = [m for m in args.models.split(",") if m]
    todo_all = load_tasks(models, args.per_model, set(args.task) or None)
    todo = [(m, t) for m, t in todo_all if not (res_dir / m / f"{t}.json").exists()]
    res_dir.mkdir(parents=True, exist_ok=True)
    prior = write_tally(res_dir)
    _state["spent"] = prior["total_cost_usd"]
    print(f"[judge] model={JUDGE_MODEL} EVAL_MAX_SCREENSHOTS=10 workers={args.workers} "
          f"selected={len(todo_all)} already-done={len(todo_all) - len(todo)} to-run={len(todo)} "
          f"prior-spend=${_state['spent']:.4f} cap=${args.max_spend:.2f}", flush=True)

    def worker(item):
        m, t = item
        with _lock:
            if _state["stop"]:
                return None
            if _state["spent"] + (_state["inflight"] + 1) * RESERVE_PER_CALL > args.max_spend:
                _state["stop"] = f"budget: spent ${_state['spent']:.4f} + reservations would exceed ${args.max_spend:.2f}"
                return None
            _state["inflight"] += 1
        try:
            out, ok = judge_one(lag, res_dir, m, t)
        finally:
            with _lock:
                _state["inflight"] -= 1
        with _lock:
            _state["done"] += 1
            if ok:
                _state["consec_err"] = 0
            else:
                _state["errors"] += 1
                _state["consec_err"] += 1
                if _state["consec_err"] >= args.max_consecutive_errors:
                    _state["stop"] = f"{_state['consec_err']} consecutive judge errors (last: {out.get('error', '')[:200]})"
            if _state["spent"] > args.max_spend:
                _state["stop"] = f"budget exceeded: ${_state['spent']:.4f}"
            spent = _state["spent"]
            n = _state["done"]
        ev = out.get("evaluation") or {}
        rr = ev.get("rubric_results") or []
        tag = ("PASS" if (rr and len(rr) >= out["n_rubric"] and all(x.get("satisfied") for x in rr)) else "fail") if ok else "ERR "
        print(f"  [{n:3d}/{len(todo)}] [{tag}] {m:20s} {t:16s} score={ev.get('score', '-')!s:6s} "
              f"imgs={out['request_image_parts']}/{out['expected_images']} cost=${out['cost_usd']:.4f} cum=${spent:.4f}"
              + ("" if ok else f"  {out.get('error', '')[:160]}"), flush=True)
        if n % 10 == 0:
            write_tally(res_dir)
        return out

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        list(pool.map(worker, todo))

    tally = write_tally(res_dir)
    left = [(m, t) for m, t in todo_all if not (res_dir / m / f"{t}.json").exists()]
    print(f"\n[judge] finished: results={len(todo_all) - len(left)}/{len(todo_all)} errors-this-run={_state['errors']} "
          f"spend-total=${tally['total_cost_usd']:.4f} usage-missing-calls={tally['usage_missing_calls']}")
    print(f"[judge] tally: {res_dir / 'usage_tally.json'}")
    if _state["stop"]:
        print(f"[judge] STOPPED: {_state['stop']}")
        return 3
    return 0 if not left else 1


if __name__ == "__main__":
    raise SystemExit(main())
