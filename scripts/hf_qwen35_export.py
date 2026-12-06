#!/usr/bin/env python3
"""Qwen3.5-4B SFT LoRA -> private HF repos (LoRA, merged BF16, GGUF) in ONE self-contained HF Job.

    python scripts/hf_qwen35_export.py launch --dry-run     # print the resolved `hf jobs run` command, no spend
    python scripts/hf_qwen35_export.py launch               # stage scripts to the bucket + submit the job (detached)

The job runs `scripts/hf_qwen35_export.sh` (set -euo pipefail, EXIT trap uploads the job log to the bucket). The shell
script calls the stage subcommands below inside the container. Every repo is created `private=True` under cioran123/
and asserted private right after creation. No token is printed: the job reads HF_TOKEN from `hf jobs run -s HF_TOKEN`.

Why a plain CPU flavor: merging a 4B LoRA, a short greedy sanity generation, GGUF conversion and quantisation do not
need a GPU, and `cpu-upgrade` (8 vCPU / 32 GB) costs $0.03/h against $0.80/h for l4x1.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

OWNER = "cioran123"
BUCKET = f"{OWNER}/phoneref-qwen35-sft"
ADAPTER_PREFIX = "outputs/full-mix/final_adapter"
EXPORT_DATE = "2026-12-06"
OUT_PREFIX = f"outputs/export-{EXPORT_DATE}"
BASE_MODEL = "Qwen/Qwen3.5-4B"

REPO_LORA = f"{OWNER}/phoneref-qwen35-4b-sft-lora"
REPO_GGUF = f"{OWNER}/phoneref-qwen35-4b-sft-gguf"
REPO_BF16 = f"{OWNER}/phoneref-qwen35-4b-sft-bf16"
PRIVATE_REPOS = (REPO_LORA, REPO_GGUF, REPO_BF16)

IMAGE = "python:3.12"
FLAVOR = "cpu-upgrade"
FLAVOR_RATE_PER_HOUR = 0.03
TIMEOUT = "35m"
HF = ["uvx", "--from", "huggingface_hub", "hf"]
SCRIPTS = Path(__file__).resolve().parent
JOB_FILES = ("hf_qwen35_export.sh", "hf_qwen35_export.py")
BUCKET_INPUT_DIR = "inputs/export"

# Where the bucket is mounted inside the container (read+write: the job log goes to $MOUNT/outputs/export-DATE/).
MOUNT = "/bucket"
WORK = "/work"
MERGED_DIR = f"{WORK}/merged"
GGUF_DIR = f"{WORK}/gguf"

ADAPTER_FILES = (
    "adapter_config.json",
    "adapter_model.safetensors",
    "chat_template.jinja",
    "tokenizer.json",
    "tokenizer_config.json",
)

MODEL_CARD_FRONT = """---
base_model: {base}
library_name: {library}
license: apache-2.0
tags: [phoneref, qwen3.5, ios-agent, tool-calling{extra_tags}]
---
"""

MODEL_CARD_BODY = """
# {title}

{what}

- **Base model:** `{base}`
- **Training:** SFT LoRA (r=16, alpha=32, attention + MLP projections), stage 1 `full-mix` recipe, `checkpoint-172`.
  Source: `hf://buckets/{bucket}/{adapter_prefix}/`.
- **Task:** PhoneRef iOS control. The model reads a compact `@eN`-ref accessibility tree and replies with a Qwen3.5
  XML tool call (`<tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>`).
- **Prompting:** use the bundled chat template with thinking OFF (`enable_thinking=False`), so the generation prompt
  ends in an empty `<think></think>` block. This is how the adapter was trained and served.
- **Visibility:** private research artifact, no eval numbers claimed here.
{extra}"""

CARD_EXTRA = {
    "lora": "- **Files:** `adapter_model.safetensors` (PEFT LoRA), tokenizer, chat template. Load with `peft.PeftModel`.\n",
    "bf16": (
        "- **Files:** merged BF16 safetensors (LoRA folded into the base with PEFT `merge_and_unload`).\n"
        "- **Purpose:** source for Apple-Silicon MLX conversion (`mlx_lm.convert`) on the MacBook Air.\n"
    ),
    "gguf": (
        "- **Files:** `Q4_K_M` and `IQ4_XS` GGUFs of the merged model (text-only; the vision tower is not exported).\n"
        "- **Run:** `llama-server -m <file>.gguf --jinja` (llama.cpp with Qwen3.5 support).\n"
    ),
}

TITLES = {
    "lora": "PhoneRef Qwen3.5-4B SFT LoRA",
    "bf16": "PhoneRef Qwen3.5-4B SFT (merged, BF16)",
    "gguf": "PhoneRef Qwen3.5-4B SFT (GGUF)",
}
WHATS = {
    "lora": "LoRA adapter for `Qwen/Qwen3.5-4B` fine-tuned for PhoneRef phone-control tool calls.",
    "bf16": "`Qwen/Qwen3.5-4B` with the PhoneRef SFT LoRA merged in, BF16 safetensors.",
    "gguf": "GGUF quantisations of the PhoneRef SFT Qwen3.5-4B (merged).",
}


def model_card(kind: str, extra_note: str = "") -> str:
    """README.md text for repo `kind` in lora|bf16|gguf."""
    library = {"lora": "peft", "bf16": "transformers", "gguf": "llama.cpp"}[kind]
    extra_tags = ", gguf" if kind == "gguf" else (", lora" if kind == "lora" else "")
    front = MODEL_CARD_FRONT.format(base=BASE_MODEL, library=library, extra_tags=extra_tags)
    body = MODEL_CARD_BODY.format(
        title=TITLES[kind], what=WHATS[kind], base=BASE_MODEL, bucket=BUCKET, adapter_prefix=ADAPTER_PREFIX,
        extra=CARD_EXTRA[kind] + extra_note,
    )
    return front + body


# --------------------------------------------------------------------------------------------------------------------
# Launch (laptop side)
# --------------------------------------------------------------------------------------------------------------------


def job_command() -> list[str]:
    """The `hf jobs run` argv. The token is passed by NAME (`-s HF_TOKEN`), never by value."""
    return [
        *HF, "jobs", "run", "--flavor", FLAVOR, "--timeout", TIMEOUT, "--detach", "-s", "HF_TOKEN",
        "--name", "phoneref-qwen35-4b-export",
        "-e", f"BUCKET_MOUNT={MOUNT}", "-e", f"OUT_PREFIX={OUT_PREFIX}",
        "-v", f"hf://buckets/{BUCKET}:{MOUNT}",
        IMAGE, "bash", f"{MOUNT}/{BUCKET_INPUT_DIR}/hf_qwen35_export.sh",
    ]


def cmd_launch(args: argparse.Namespace) -> int:
    cmd = job_command()
    if args.dry_run:
        cmd.insert(cmd.index("--detach"), "--dry-run")
    for f in JOB_FILES:
        assert (SCRIPTS / f).exists(), f"missing {f}"
    if not args.dry_run:
        for f in JOB_FILES:
            subprocess.run([*HF, "buckets", "cp", str(SCRIPTS / f), f"hf://buckets/{BUCKET}/{BUCKET_INPUT_DIR}/{f}"], check=True)
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd).returncode


# --------------------------------------------------------------------------------------------------------------------
# In-job stages (heavy imports stay inside functions so the launcher and tests stay stdlib-only)
# --------------------------------------------------------------------------------------------------------------------


def assert_private(api: Any, repo_id: str) -> None:
    info = api.model_info(repo_id)
    assert info.private is True, f"{repo_id} is not private (private={info.private})"
    print(f"[repo] {repo_id} private={info.private}", flush=True)


def ensure_private_repo(repo_id: str) -> Any:
    assert repo_id in PRIVATE_REPOS, f"unexpected repo id {repo_id}"
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
    assert_private(api, repo_id)
    return api


def tree_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def fmt_size(n: int) -> str:
    return f"{n / 1e6:.1f} MB" if n < 1e9 else f"{n / 1e9:.2f} GB"


def cmd_upload_lora(args: argparse.Namespace) -> int:
    adapter = Path(args.adapter)
    api = ensure_private_repo(REPO_LORA)
    missing = [f for f in ADAPTER_FILES if not (adapter / f).exists()]
    assert not missing, f"adapter dir missing {missing}"
    card = Path(WORK) / "README-lora.md"
    card.parent.mkdir(parents=True, exist_ok=True)
    card.write_text(model_card("lora"), encoding="utf-8")
    for f in ADAPTER_FILES:
        api.upload_file(path_or_fileobj=str(adapter / f), path_in_repo=f, repo_id=REPO_LORA)
    api.upload_file(path_or_fileobj=str(card), path_in_repo="README.md", repo_id=REPO_LORA)
    assert_private(api, REPO_LORA)
    print(f"[upload-lora] {REPO_LORA}: {fmt_size(sum((adapter / f).stat().st_size for f in ADAPTER_FILES))}", flush=True)
    return 0


SANITY_CALL = re.compile(r"<tool_call>\s*<function=([\w.-]+)>.*?</function>\s*</tool_call>", re.S)


def shortest_row(data: Path, n: int) -> dict[str, Any]:
    """Shortest (by characters) of the first `n` rows that open with a tool-call assistant turn."""
    rows = []
    with data.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
            if len(rows) >= n:
                break
    rows = [r for r in rows if any(m["role"] == "assistant" and m.get("tool_calls") for m in r["messages"])]
    assert rows, "no tool-call rows in sanity data"
    return min(rows, key=lambda r: len(json.dumps(r["messages"])))


def first_tool_call_index(msgs: list[dict[str, Any]]) -> int:
    """Index of the first assistant turn that carries a tool call."""
    return next(i for i, m in enumerate(msgs) if m["role"] == "assistant" and m.get("tool_calls"))


def run_sanity(model: Any, tok: Any, data: Path, rows: int, max_new_tokens: int) -> None:
    import torch

    row = shortest_row(data, rows)
    msgs = row["messages"]
    k = first_tool_call_index(msgs)
    gold = msgs[k]["tool_calls"][0]["function"]["name"]
    prompt = tok.apply_chat_template(msgs[:k], tools=row.get("tools"), tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False)
    print(f"[sanity] prompt tokens: {ids['input_ids'].shape[1]} gold tool: {gold}", flush=True)
    stops = [tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")]
    with torch.no_grad():
        gen = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False, eos_token_id=stops)
    text = tok.decode(gen[0, ids["input_ids"].shape[1]:], skip_special_tokens=False)
    print("[sanity] reply:\n" + text, flush=True)
    m = SANITY_CALL.search(text)
    print(f"[sanity] valid_tool_call={bool(m)} name_match={bool(m) and m.group(1) == gold}", flush=True)


def cmd_merge(args: argparse.Namespace) -> int:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    adapter, out = Path(args.adapter), Path(args.out)
    tok = AutoTokenizer.from_pretrained(str(adapter))
    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16)
    print("[merge] base class:", type(model).__name__, flush=True)
    model = PeftModel.from_pretrained(model, str(adapter))
    model = model.merge_and_unload()
    model.eval()
    print("[merge] merged class:", type(model).__name__, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out), safe_serialization=True, max_shard_size="5GB")
    tok.save_pretrained(str(out))
    tpl = adapter / "chat_template.jinja"
    if tpl.exists():
        (out / "chat_template.jinja").write_text(tpl.read_text(encoding="utf-8"), encoding="utf-8")
    cfg = json.loads((out / "config.json").read_text())
    print("[merge] saved architectures:", cfg.get("architectures"), "model_type:", cfg.get("model_type"), flush=True)
    print(f"[merge] merged BF16 size: {fmt_size(tree_size(out))}", flush=True)

    if args.data and Path(args.data).exists():
        try:  # the merged model is already saved: a sanity failure must not cost the BF16 / GGUF stages
            run_sanity(model, tok, Path(args.data), args.rows, args.max_new_tokens)
        except Exception as e:  # noqa: BLE001
            print(f"[sanity] FAILED (non-fatal): {type(e).__name__}: {e}", flush=True)
    return 0


def parse_tool_arguments(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The Qwen3.5 template iterates `arguments.items()`, so JSON-string arguments (as stored in the rows) become dicts."""
    out = []
    for m in messages:
        calls = m.get("tool_calls")
        if calls:
            fixed = []
            for c in calls:
                fn = dict(c.get("function", {}))
                if isinstance(fn.get("arguments"), str):
                    fn["arguments"] = json.loads(fn["arguments"] or "{}")
                fixed.append({**c, "function": fn})
            m = {**m, "tool_calls": fixed}
        out.append(m)
    return out


def cmd_calib(args: argparse.Namespace) -> int:
    """Write an imatrix calibration text: rendered PhoneRef train rows (tool schema + UI tree + tool calls)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    parts: list[str] = []
    with open(args.data, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            # the tool schema is identical in every row: render it once, so the few imatrix chunks see varied UI trees + calls
            tools = row.get("tools") if not parts else None
            parts.append(tok.apply_chat_template(parse_tool_arguments(row["messages"]), tools=tools, tokenize=False, enable_thinking=False))
            if len(parts) >= args.rows:
                break
    Path(args.out).write_text("\n".join(parts), encoding="utf-8")
    print(f"[calib] {len(parts)} rows, {Path(args.out).stat().st_size} bytes -> {args.out}", flush=True)
    return 0


def architecture_supported(config_json: Path, llama_cpp: Path) -> tuple[str, bool]:
    """Architecture class name from config.json and whether llama.cpp's converter registers it."""
    cfg = json.loads(config_json.read_text())
    arch = (cfg.get("architectures") or [""])[0]
    needle = f'"{arch}"'
    sources = [llama_cpp / "convert_hf_to_gguf.py", *sorted((llama_cpp / "conversion").glob("*.py"))]
    for src in sources:
        if src.exists() and needle in src.read_text(encoding="utf-8", errors="ignore"):
            return arch, True
    return arch, False


def cmd_check_arch(args: argparse.Namespace) -> int:
    arch, ok = architecture_supported(Path(args.config), Path(args.llama_cpp))
    print(f"[check-arch] architecture={arch!r} registered_in_llama_cpp={ok}", flush=True)
    return 0 if ok else 1


def cmd_upload_bf16(args: argparse.Namespace) -> int:
    merged = Path(args.merged)
    api = ensure_private_repo(REPO_BF16)
    (merged / "README.md").write_text(model_card("bf16"), encoding="utf-8")
    api.upload_folder(folder_path=str(merged), repo_id=REPO_BF16, commit_message="merged BF16 safetensors")
    assert_private(api, REPO_BF16)
    print(f"[upload-bf16] {REPO_BF16}: {fmt_size(tree_size(merged))}", flush=True)
    return 0


def cmd_upload_gguf(args: argparse.Namespace) -> int:
    d = Path(args.gguf_dir)
    files = sorted(d.glob("*.gguf"))
    quant = [f for f in files if "bf16" not in f.name.lower() and "f16" not in f.name.lower()]
    assert quant, f"no quantised GGUFs in {d}"
    api = ensure_private_repo(REPO_GGUF)
    note = args.note or ""
    card = d / "README.md"
    card.write_text(model_card("gguf", note), encoding="utf-8")
    api.upload_file(path_or_fileobj=str(card), path_in_repo="README.md", repo_id=REPO_GGUF)
    for f in quant:
        api.upload_file(path_or_fileobj=str(f), path_in_repo=f.name, repo_id=REPO_GGUF)
        print(f"[upload-gguf] {f.name}: {fmt_size(f.stat().st_size)}", flush=True)
    assert_private(api, REPO_GGUF)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("launch"); p.add_argument("--dry-run", action="store_true"); p.set_defaults(fn=cmd_launch)
    p = sub.add_parser("upload-lora"); p.add_argument("--adapter", required=True); p.set_defaults(fn=cmd_upload_lora)
    p = sub.add_parser("merge")
    p.add_argument("--adapter", required=True); p.add_argument("--out", default=MERGED_DIR)
    p.add_argument("--base", default=BASE_MODEL); p.add_argument("--data", default=None)
    p.add_argument("--rows", type=int, default=40); p.add_argument("--max-new-tokens", type=int, default=96)
    p.set_defaults(fn=cmd_merge)
    p = sub.add_parser("calib")
    p.add_argument("--data", required=True); p.add_argument("--tokenizer", required=True)
    p.add_argument("--out", required=True); p.add_argument("--rows", type=int, default=30)
    p.set_defaults(fn=cmd_calib)
    p = sub.add_parser("check-arch")
    p.add_argument("--config", required=True); p.add_argument("--llama-cpp", required=True)
    p.set_defaults(fn=cmd_check_arch)
    p = sub.add_parser("upload-bf16"); p.add_argument("--merged", default=MERGED_DIR); p.set_defaults(fn=cmd_upload_bf16)
    p = sub.add_parser("upload-gguf")
    p.add_argument("--gguf-dir", default=GGUF_DIR); p.add_argument("--note", default="")
    p.set_defaults(fn=cmd_upload_gguf)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
