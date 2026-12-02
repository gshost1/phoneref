#!/usr/bin/env python3
"""Minimal OpenAI-compatible /v1/chat/completions server for Inkling-2-Mini (+ optional Halo LoRA adapter).

Plain transformers + PEFT, greedy decoding, one request at a time. It exists because Halo has not validated
serving Inkling-2-Mini adapters on vLLM; it renders prompts with the release's own chat template, so the
served prompt is byte-identical to the SFT rows (checked by scripts/check_sft_render.py).

Models: "base" always; "sft" when PHONEREF_ADAPTER names a run under --adapter-root (its latest checkpoint).
Unknown model names, and "sft" with no adapter loaded, are refused (400) so a base answer is never labeled "sft".
Auth: every request needs `Authorization: Bearer $PHONEREF_SERVE_TOKEN` (the server refuses to start without it).
A missing `chat_template_kwargs.reasoning_effort` defaults to the SFT rows' level, not the template's 0.9.
`content` is the model's text with Inkling's special tokens removed (thinking dropped), so text benchmarks
(IFEval) see plain prose; every `<|content_invoke_tool_json|>` segment is returned in `tool_calls`.
"""

from __future__ import annotations

import argparse
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import time
import uuid

import sys

import torch
from transformers import AutoTokenizer

sys.path.insert(0, os.environ.get("PHONEREF_SRC", "/phoneref_src"))
from phoneref.chat import REASONING_EFFORT, inkling_tool_calls, visible_inkling_text  # noqa: E402  (fail loudly at startup)

EOS = "<|content_model_end_sampling|>"
def tool_names(tools) -> set[str]:
    names = set()
    for t in tools or []:
        fn = t.get("function") if isinstance(t, dict) else None
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
            raise BadRequest("every tool needs a string function.name")
        names.add(fn["name"])
    return names


def _load_model(model_id: str):
    import transformers

    errors = []
    for cls_name in ("AutoModelForImageTextToText", "AutoModelForCausalLM"):
        cls = getattr(transformers, cls_name, None)
        if cls is None:
            continue
        try:
            return cls.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="cuda")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{cls_name}: {exc}")
    raise RuntimeError("could not load model: " + " | ".join(errors))


def _latest_adapter(root: Path, run: str) -> Path:
    run_dir = root / run
    cands = sorted({p.parent for p in run_dir.rglob("adapter_model.safetensors")},
                   key=lambda p: (p.stat().st_mtime, str(p)))
    if not cands:
        raise FileNotFoundError(f"no adapter under {run_dir}")
    return cands[-1]


def _parse_args(messages):
    out = []
    for m in messages:
        m = {k: v for k, v in m.items() if v is not None}
        if m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                fn = dict(tc["function"])
                if isinstance(fn.get("arguments"), str):
                    fn["arguments"] = json.loads(fn["arguments"]) if fn["arguments"].strip() else {}
                calls.append({**tc, "function": fn})
            m["tool_calls"] = calls
        out.append(m)
    return out


class State:
    lock = threading.Lock()
    tok = None
    model = None
    has_adapter = False
    token = ""


class BadRequest(ValueError):
    pass


def generate(body: dict) -> dict:
    tok, model = State.tok, State.model
    tool_names(body.get("tools"))  # 400 on malformed tools
    want = body.get("model", "base")
    if want not in ("base", "sft"):
        raise BadRequest(f"unknown model {want!r}; use 'base' or 'sft'")
    if want == "sft" and not State.has_adapter:
        raise BadRequest("model 'sft' requested but no adapter is loaded (set PHONEREF_ADAPTER)")
    kwargs = dict(body.get("chat_template_kwargs") or {})
    kwargs.setdefault("reasoning_effort", REASONING_EFFORT)
    prompt = tok.apply_chat_template(_parse_args(body["messages"]), tools=body.get("tools"),
                                     tokenize=False, **kwargs)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
    max_new = int(body.get("max_tokens") or 1024)
    with State.lock, torch.inference_mode():
        if State.has_adapter:
            ctx = model.disable_adapter() if want != "sft" else _nullctx()
        else:
            ctx = _nullctx()
        with ctx:
            out = model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                                 eos_token_id=tok.convert_tokens_to_ids(EOS), pad_token_id=tok.pad_token_id)
    new = out[0, ids["input_ids"].shape[1]:]
    eos_id = tok.convert_tokens_to_ids(EOS)
    finish = "stop" if (new.shape[0] < max_new or int(new[-1]) == eos_id) else "length"
    raw = tok.decode(new, skip_special_tokens=False)
    # Every tool segment is returned, even a call to an unoffered tool or with malformed arguments: dropping
    # them would score a wrong call as "no call" (a pass on BFCL irrelevance) and hide extra parallel calls.
    calls = inkling_tool_calls(raw)
    msg = {"role": "assistant", "content": visible_inkling_text(raw)}
    if calls:
        msg["tool_calls"] = [{"id": f"call_{uuid.uuid4().hex[:8]}", "type": "function",
                              "function": {"name": n, "arguments": json.dumps(a) if isinstance(a, dict) else a}}
                             for n, a in calls]
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": want,
        "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
        "usage": {"prompt_tokens": int(ids["input_ids"].shape[1]), "completion_tokens": int(new.shape[0])},
    }


class _nullctx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, obj: dict) -> None:
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _authorized(self) -> bool:
        got = self.headers.get("Authorization", "")
        ok = hmac.compare_digest(got.encode(), f"Bearer {State.token}".encode())
        if not ok:
            self._send(401, {"error": {"message": "unauthorized"}})
        return ok

    def do_GET(self):  # noqa: N802
        if not self._authorized():
            return None
        if self.path.rstrip("/").endswith("/models"):
            ids = ["base"] + (["sft"] if State.has_adapter else [])
            return self._send(200, {"object": "list", "data": [{"id": i, "object": "model"} for i in ids]})
        return self._send(200, {"ok": True})

    def do_POST(self):  # noqa: N802
        if not self._authorized():
            return None
        if not self.path.rstrip("/").endswith("/chat/completions"):
            return self._send(404, {"error": "not found"})
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
            return self._send(200, generate(body))
        except BadRequest as exc:
            return self._send(400, {"error": {"message": str(exc)}})
        except Exception as exc:  # noqa: BLE001
            return self._send(500, {"error": {"message": f"{type(exc).__name__}: {exc}"}})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--adapter-root", default="/runs/ckpt")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    State.token = os.environ.get("PHONEREF_SERVE_TOKEN", "")
    if len(State.token) < 16:
        raise SystemExit("PHONEREF_SERVE_TOKEN (16+ chars) is required; the endpoint is public otherwise")
    State.tok = AutoTokenizer.from_pretrained(args.model)
    model = _load_model(args.model)
    run = os.environ.get("PHONEREF_ADAPTER", "")
    if run:
        from peft import PeftModel

        path = _latest_adapter(Path(args.adapter_root), run)
        print(f"loading adapter {path}", flush=True)
        model = PeftModel.from_pretrained(model, str(path))
        State.has_adapter = True
    model.eval()
    State.model = model
    print(f"serving on :{args.port} (adapter={'yes' if State.has_adapter else 'no'})", flush=True)
    ThreadingHTTPServer(("0.0.0.0", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
