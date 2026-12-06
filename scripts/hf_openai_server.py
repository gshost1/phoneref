#!/usr/bin/env python3
"""Minimal OpenAI-compatible /v1/chat/completions server for Inkling-2-Mini or Qwen3.5 (+ optional Halo LoRA adapter).

Plain transformers + PEFT, greedy decoding, one request at a time. It renders prompts with the release's own
chat template, so the served prompt is byte-identical to the SFT rows (checked by scripts/check_sft_render.py).

Models: "base" always; "sft" when --adapter or PHONEREF_ADAPTER names a run under --adapter-root (its latest checkpoint).
Unknown model names, and "sft" with no adapter loaded, are refused (400) so a base answer is never labeled "sft".
Auth: every request needs `Authorization: Bearer $PHONEREF_SERVE_TOKEN` (the server refuses to start without it),
unless `--trust-proxy-auth` is explicitly passed (for private HF Jobs `--expose 8000` where the edge proxy enforces auth).

Families (`--family auto|inkling|qwen3.5`):
- `inkling`: defaults `chat_template_kwargs.reasoning_effort` to `REASONING_EFFORT` ("none"), stops on
  `<|content_model_end_sampling|>`, parses `<|content_invoke_tool_json|>` into `tool_calls`.
- `qwen3.5`: loads `AutoModelForCausalLM` (matching Halo's `text_only_model: true` LoRA keys), renders with
  `add_generation_prompt=True` and `enable_thinking=False` by default, stops on `[<|im_end|>, <|endoftext|>]`,
  and parses Qwen3.5 XML `<tool_call>` blocks into schema-typed `tool_calls`.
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
from phoneref.chat import (  # noqa: E402  (fail loudly at startup)
    REASONING_EFFORT,
    inkling_tool_calls,
    qwen_tool_calls,
    visible_inkling_text,
    visible_qwen_text,
)

INKLING_EOS = "<|content_model_end_sampling|>"
QWEN_EOS_TOKENS = ("<|im_end|>", "<|endoftext|>")


def resolve_family(model_id: str, family: str = "auto") -> str:
    if family != "auto":
        return family
    return "qwen3.5" if "qwen" in model_id.lower() else "inkling"


def tool_names(tools) -> set[str]:
    names = set()
    for t in tools or []:
        fn = t.get("function") if isinstance(t, dict) else None
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
            raise BadRequest("every tool needs a string function.name")
        names.add(fn["name"])
    return names


def _load_model(model_id: str, family: str = "inkling"):
    import transformers

    # Qwen3.5 text-only Halo LoRA addresses `model.layers.*` on AutoModelForCausalLM, not the VLM wrapper.
    cls_order = (
        ("AutoModelForCausalLM", "AutoModelForImageTextToText")
        if family == "qwen3.5"
        else ("AutoModelForImageTextToText", "AutoModelForCausalLM")
    )
    errors = []
    for cls_name in cls_order:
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


def _resolve_adapter_path(adapter_arg: str, adapter_root: str, env_run: str) -> Path | None:
    if adapter_arg:
        p = Path(adapter_arg)
        if (p / "adapter_model.safetensors").exists():
            return p
        return _latest_adapter(p.parent, p.name)
    if env_run:
        return _latest_adapter(Path(adapter_root), env_run)
    return None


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
    family = "inkling"
    token = ""
    trust_proxy_auth = False


class BadRequest(ValueError):
    pass


def _render_prompt(tok, body: dict, family: str) -> str:
    kwargs = dict(body.get("chat_template_kwargs") or {})
    msgs = _parse_args(body["messages"])
    if family == "qwen3.5":
        # Clients like `phoneref mcp` send Inkling's `reasoning_effort`; Qwen3.5 uses `enable_thinking`.
        kwargs.pop("reasoning_effort", None)
        kwargs.setdefault("enable_thinking", False)
        return tok.apply_chat_template(
            msgs,
            tools=body.get("tools"),
            tokenize=False,
            add_generation_prompt=True,
            **kwargs,
        )
    kwargs.setdefault("reasoning_effort", REASONING_EFFORT)
    return tok.apply_chat_template(msgs, tools=body.get("tools"), tokenize=False, **kwargs)


def _eos_token_ids(tok, family: str) -> list[int]:
    tokens = QWEN_EOS_TOKENS if family == "qwen3.5" else (INKLING_EOS,)
    ids = []
    for t in tokens:
        tid = tok.convert_tokens_to_ids(t)
        if isinstance(tid, int) and tid >= 0 and tid not in ids:
            ids.append(tid)
    if not ids and tok.eos_token_id is not None:
        ids = [tok.eos_token_id] if isinstance(tok.eos_token_id, int) else list(tok.eos_token_id)
    return ids


def _decode_message(raw: str, family: str, tools) -> tuple[dict, list[tuple[str, object]]]:
    if family == "qwen3.5":
        calls = qwen_tool_calls(raw, tools)
        msg: dict = {"role": "assistant", "content": visible_qwen_text(raw)}
    else:
        calls = inkling_tool_calls(raw)
        msg = {"role": "assistant", "content": visible_inkling_text(raw)}
    if calls:
        msg["tool_calls"] = [
            {
                "id": f"call_{uuid.uuid4().hex[:8]}",
                "type": "function",
                "function": {"name": n, "arguments": json.dumps(a) if isinstance(a, dict) else a},
            }
            for n, a in calls
        ]
    return msg, calls


def generate(body: dict) -> dict:
    tok, model, family = State.tok, State.model, State.family
    tool_names(body.get("tools"))  # 400 on malformed tools
    want = body.get("model", "base")
    if want not in ("base", "sft"):
        raise BadRequest(f"unknown model {want!r}; use 'base' or 'sft'")
    if want == "sft" and not State.has_adapter:
        raise BadRequest("model 'sft' requested but no adapter is loaded (set --adapter or PHONEREF_ADAPTER)")
    prompt = _render_prompt(tok, body, family)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
    max_new = int(body.get("max_tokens") or 1024)
    eos_ids = _eos_token_ids(tok, family)
    eos_arg: int | list[int] = eos_ids[0] if len(eos_ids) == 1 else eos_ids
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (eos_ids[0] if eos_ids else None)
    t0 = time.monotonic()
    with State.lock, torch.inference_mode():
        if State.has_adapter:
            ctx = model.disable_adapter() if want != "sft" else _nullctx()
        else:
            ctx = _nullctx()
        with ctx:
            out = model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                                 eos_token_id=eos_arg, pad_token_id=pad_id)
    dt = time.monotonic() - t0
    new = out[0, ids["input_ids"].shape[1]:]
    ended_eos = new.shape[0] > 0 and int(new[-1]) in eos_ids
    finish = "stop" if (new.shape[0] < max_new or ended_eos) else "length"
    raw = tok.decode(new, skip_special_tokens=False)
    # Every tool segment is returned, even a call to an unoffered tool or with malformed arguments: dropping
    # them would score a wrong call as "no call" (a pass on BFCL irrelevance) and hide extra parallel calls.
    msg, calls = _decode_message(raw, family, body.get("tools"))
    prompt_tok = int(ids["input_ids"].shape[1])
    comp_tok = int(new.shape[0])
    print(
        f"[gen] family={family} model={want} prompt={prompt_tok} out={comp_tok} "
        f"dt={dt:.2f}s tools={[n for n, _ in calls]} finish={finish}",
        flush=True,
    )
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": want,
        "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
        "usage": {"prompt_tokens": prompt_tok, "completion_tokens": comp_tok},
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
        if State.trust_proxy_auth:
            return True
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
    ap.add_argument("--family", choices=("auto", "inkling", "qwen3.5"), default="auto")
    ap.add_argument("--adapter", default="", help="Direct path to a LoRA adapter dir (overrides PHONEREF_ADAPTER)")
    ap.add_argument("--adapter-root", default="/runs/ckpt")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument(
        "--trust-proxy-auth",
        action="store_true",
        help="Skip bearer check (ONLY when fronted by private HF Jobs --expose edge auth)",
    )
    args = ap.parse_args()
    State.trust_proxy_auth = bool(args.trust_proxy_auth)
    State.token = os.environ.get("PHONEREF_SERVE_TOKEN", "")
    if not State.trust_proxy_auth and len(State.token) < 16:
        raise SystemExit("PHONEREF_SERVE_TOKEN (16+ chars) is required; the endpoint is public otherwise")
    State.family = resolve_family(args.model, args.family)
    adapter_path = _resolve_adapter_path(args.adapter, args.adapter_root, os.environ.get("PHONEREF_ADAPTER", ""))
    tok_src = (
        str(adapter_path)
        if State.family == "qwen3.5" and adapter_path and (adapter_path / "tokenizer_config.json").exists()
        else args.model
    )
    print(f"loading tokenizer from {tok_src} (family={State.family})", flush=True)
    State.tok = AutoTokenizer.from_pretrained(tok_src)
    model = _load_model(args.model, State.family)
    print(f"loaded base model {type(model).__name__}", flush=True)
    if adapter_path is not None:
        from peft import PeftModel

        print(f"loading adapter {adapter_path}", flush=True)
        model = PeftModel.from_pretrained(model, str(adapter_path))
        State.has_adapter = True
    model.eval()
    State.model = model
    print(
        f"serving on :{args.port} (family={State.family}, adapter={'yes' if State.has_adapter else 'no'}, "
        f"proxy_auth={'yes' if State.trust_proxy_auth else 'no'})",
        flush=True,
    )
    ThreadingHTTPServer(("0.0.0.0", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
