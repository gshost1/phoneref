#!/usr/bin/env python3
"""Halo SFT for Qwen3.5-4B on Hugging Face Jobs (1x h200): prep data, stage a private bucket, launch.

No Modal, no secrets on disk: the job gets the token through `hf jobs run -s HF_TOKEN`.

    # 1. normalise the v2 rows for Qwen3.5 (see `normalize_row`), written to --out
    python scripts/hf_halo_sft.py prep --src /tmp/phoneref_qwen35_stage/data --out /tmp/phoneref_qwen35_stage/data-qwen35
    # 2. render-parity gate (scripts/check_sft_render.py, run separately) then stage the private bucket
    python scripts/hf_halo_sft.py stage --data /tmp/phoneref_qwen35_stage/data-qwen35
    # 3. smoke (5 steps), then the full run
    python scripts/hf_halo_sft.py launch smoke
    python scripts/hf_halo_sft.py launch full-mix

SFT v3 (dataset from scripts/build_sft_v3.py) stages to its own inputs-v3/ prefix and trains as run v3-*, so it never
overwrites the v2 inputs or outputs:
    python scripts/hf_halo_sft.py prep --src data/sft-v3/halo --out data/sft-v3/halo-qwen35
    python scripts/hf_halo_sft.py stage --data data/sft-v3/halo-qwen35 --data-version v3
    python scripts/hf_halo_sft.py launch v3-smoke && python scripts/hf_halo_sft.py launch v3-full-mix

The bucket is HF_SFT_BUCKET (default Sberm/phoneref-qwen35-sft); the locked cioran123 namespace is refused.
Everything the job needs is under hf://buckets/<bucket>/inputs[-v3]/; everything it writes is under outputs/<run>/.
The Halo image `hopper-1.3.0` predates the Hopper gated-delta backward fix (b88c7fa6, Dec 2), so the job overlays the
pinned `competition` commit (HALO_SHA) onto /workspace before training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

LOCKED_NAMESPACES = {"cioran123"}  # account locked by HF: never stage or launch there


def resolve_bucket(env: dict[str, str]) -> str:
    bucket = env.get("HF_SFT_BUCKET", "Sberm/phoneref-qwen35-sft")
    ns, _, name = bucket.partition("/")
    if not ns or not name:
        raise SystemExit(f"HF_SFT_BUCKET must be <namespace>/<bucket>, got {bucket!r}")
    if ns in LOCKED_NAMESPACES:
        raise SystemExit(f"HF_SFT_BUCKET {bucket!r} is in the locked {ns} namespace; pick another bucket")
    return bucket


BUCKET = resolve_bucket(dict(os.environ))
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
FLAVOR = "h200"
HALO_SHA = "71fadc48426797d70e9f69a90944587dd86d839a"  # whitecircle/halo `competition`, 2026-12-05
HF = ["uvx", "--from", "huggingface_hub", "hf"]
REPO = Path(__file__).resolve().parent.parent

SMOKE_ARGS = ["--max_steps=5", "--save_steps=5", "--eval_steps=5"]
RUNS = {
    # name: (recipe file, extra sft.py args, job timeout, data version)
    "smoke": ("phoneref-qwen35-4b-sft-500.yaml", SMOKE_ARGS, "20m", "v2"),
    "full-mix": ("phoneref-qwen35-4b-sft-full-mix.yaml", [], "150m", "v2"),
    # v3 mix: +35% tokens over v2 (Inkling 15.14M vs 11.19M; Qwen 15.43M), so the timeout grows with it
    "v3-smoke": ("phoneref-qwen35-4b-sft-500.yaml", SMOKE_ARGS, "20m", "v3"),
    "v3-full-mix": ("phoneref-qwen35-4b-sft-v3-mix.yaml", [], "210m", "v3"),
}
DATA_FILES = ["train-mix.jsonl", "train-500.jsonl", "eval.jsonl"]
INPUTS = {"v2": "inputs", "v3": "inputs-v3"}  # bucket prefix per data version
V3_MARKER = "manifest-v3.json"  # written by scripts/build_sft_v3.py; carried through prep


# --------------------------------------------------------------------------------------------------------------------
# Data: make every row render with train == serve under the stock Qwen3.5 template
# --------------------------------------------------------------------------------------------------------------------


def _is_tool_response(content: Any) -> bool:
    text = content if isinstance(content, str) else ""
    text = text.strip()
    return text.startswith("<tool_response>") and text.endswith("</tool_response>")


def last_query_index(messages: list[dict[str, Any]]) -> int:
    """Index of the last real user query, as the Qwen3.5 template computes `ns.last_query_index`."""
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if m.get("role") == "user" and not _is_tool_response(m.get("content")):
            return i
    return len(messages) - 1


def _user_query_indices(messages: list[dict[str, Any]], start: int) -> list[int]:
    return [
        i
        for i in range(start, len(messages))
        if messages[i].get("role") == "user" and not _is_tool_response(messages[i].get("content"))
    ]


def normalize_row(row: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Keep the system message and one user-query segment so every assistant turn matches serve parity.

    The Qwen3.5 template renders `<think>\\n\\n</think>\\n\\n` only on assistant turns after the last user query, and
    the serve prompt (thinking off) always ends in that empty block. A multi-user-turn row (the Glaive chat slice) would
    train its earlier assistant turns without the block, a format never served. Keeping a single user-query segment
    makes every trained turn match the serve prompt; single-query rows (all phoneref rows) are untouched.

    When a multi-turn Glaive dialogue has a tool call in an earlier turn followed by a closing pleasantry turn
    ("Thanks!" -> "You're welcome!"), keep the last segment that contains a tool call rather than dropping the tool call.
    """
    msgs = row["messages"]
    head = [msgs[0]] if msgs and msgs[0].get("role") == "system" else []
    first = len(head)
    q_idxs = _user_query_indices(msgs, first)
    if len(q_idxs) <= 1:
        return row, False
    segments = [
        msgs[q_idxs[j] : (q_idxs[j + 1] if j + 1 < len(q_idxs) else len(msgs))]
        for j in range(len(q_idxs))
    ]
    chosen = segments[-1]
    for seg in reversed(segments):
        if any(m.get("tool_calls") for m in seg):
            chosen = seg
            break
    return {**row, "messages": head + chosen}, True


def cmd_prep(args: argparse.Namespace) -> int:
    src, out = Path(args.src), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {"normalization": "drop turns before the last user query (keep system)", "files": {}}
    for name in DATA_FILES:
        rows = [json.loads(line) for line in (src / name).read_text(encoding="utf-8").splitlines() if line.strip()]
        new, changed = [], 0
        for row in rows:
            r, c = normalize_row(row)
            new.append(r)
            changed += c
        body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in new)
        (out / name).write_text(body, encoding="utf-8")
        manifest["files"][name] = {
            "rows": len(new),
            "rows_changed": changed,
            "sha256": hashlib.sha256(body.encode()).hexdigest(),
            "source_sha256": hashlib.sha256((src / name).read_bytes()).hexdigest(),
        }
        print(f"{name}: {len(new)} rows, {changed} normalised")
    for extra in ("manifest-mix.json", V3_MARKER):
        if (src / extra).exists():
            shutil.copy(src / extra, out / extra)
    (out / "manifest-qwen35.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return 0


# --------------------------------------------------------------------------------------------------------------------
# In-job scripts (staged to inputs/)
# --------------------------------------------------------------------------------------------------------------------

RUN_SFT_SH = r"""#!/usr/bin/env bash
# Runs inside the Halo image on HF Jobs. The private bucket is mounted read+write at /bucket.
#   env: RUN (smoke|full-mix|v3-smoke|v3-full-mix), RECIPE, SFT_ARGS (extra sft.py args), HALO_SHA, IN (inputs dir)
set -uo pipefail
RUN="${RUN:?}"; RECIPE="${RECIPE:-}"; HALO_SHA="${HALO_SHA:-}"; SFT_ARGS="${SFT_ARGS:-}"
IN="${IN:-/bucket/inputs}"; OUT=/bucket/outputs/$RUN; W=/workspace
OUTDIR=$W/checkpoints/run-$RUN; LOG=/tmp/train-$RUN.log   # Halo refuses a non-empty output_dir, so the log lives outside it
mkdir -p "$OUT"
if [ -n "${SANITY_ADAPTER:-}" ]; then  # re-check an adapter already in the bucket, no training
  echo "== sanity only: $SANITY_ADAPTER"; python "$IN/sanity_generate.py" --adapter "$SANITY_ADAPTER" --data "$IN/data/eval.jsonl" --n 8 2>&1 | grep -v Warning | tee "$OUT/sanity_generate_stopfix.txt"; exit ${PIPESTATUS[0]}
fi
KEEP="adapter_model.safetensors adapter_config.json tokenizer.json tokenizer_config.json chat_template.jinja \
special_tokens_map.json vocab.json merges.txt added_tokens.json generation_config.json trainer_state.json"
copy_clean() {  # inference-only files: never optimizer.pt / scheduler.pt / rng_state*.pth / scaler.pt
  local src="$1" dst="$2"; mkdir -p "$dst"
  for f in $KEEP; do [ -f "$src/$f" ] && cp -f "$src/$f" "$dst/$f"; done
}
sync_out() {
  [ -n "${SYNC_PID:-}" ] && kill "$SYNC_PID" "${VRAM_PID:-}" 2>/dev/null
  cp -f "$LOG" "$OUT/train.log" 2>/dev/null
  [ -d "$OUTDIR/log" ] && cp -rf "$OUTDIR/log" "$OUT/halo_log" 2>/dev/null
  local latest; latest=$(ls -d "$OUTDIR"/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1)
  if [ -f "$OUTDIR/trainer_state.json" ]; then cp -f "$OUTDIR/trainer_state.json" "$OUT/trainer_state.json"
  elif [ -n "$latest" ] && [ -f "$latest/trainer_state.json" ]; then cp -f "$latest/trainer_state.json" "$OUT/trainer_state.json"; fi
  if [ -f "$OUTDIR/adapter_model.safetensors" ]; then copy_clean "$OUTDIR" "$OUT/final_adapter"
  elif [ "${RC:-x}" = 0 ] && [ -n "$latest" ]; then copy_clean "$latest" "$OUT/final_adapter"; echo "final_adapter = $(basename "$latest") (Trainer saves the last step as a checkpoint)"; fi
  if [ -n "$latest" ]; then copy_clean "$latest" "$OUT/latest_checkpoint_adapter/$(basename "$latest")"; fi
  [ -f /tmp/vram.csv ] && cp -f /tmp/vram.csv "$OUT/vram.csv"
  echo "[sync_out] done $(date -u +%FT%TZ)"; ls -R "$OUT" 2>/dev/null | head -60
}
trap sync_out EXIT
trap 'echo "[trap] SIGTERM"; exit 143' TERM INT
exec > >(tee -a "$LOG") 2>&1
echo "== $RUN start $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# 1. overlay the pinned Halo competition commit (image predates the Hopper gated-delta backward fix)
cd /tmp && curl -fsSL "https://codeload.github.com/whitecircle/halo/tar.gz/$HALO_SHA" -o halo.tgz || { echo "overlay download failed"; exit 2; }
mkdir -p halo-src && tar xzf halo.tgz -C halo-src --strip-components=1 || exit 2
for d in halo scripts jinja-templates examples launcher-configs; do cp -a "halo-src/$d/." "$W/$d/"; done
echo "halo overlay: whitecircle/halo@$HALO_SHA"
test -f "$W/halo/kernels/gated_delta_backward.py" && echo "hopper gated-delta backward fix present" || { echo "FIX MISSING"; exit 2; }
cd "$W"
python - <<'PY'
import importlib.metadata as md, sys
for p in ("torch", "transformers", "peft", "triton", "flash-linear-attention", "causal-conv1d", "flash-attn", "trl"):
    try: print(f"{p}=={md.version(p)}")
    except Exception as e: print(f"{p}: not found ({e.__class__.__name__})")
import halo, halo.kernels.gated_delta_backward as g; print("halo from", halo.__file__, "|", g.__file__)
PY

# 2. data + gate: rows render with train == serve parity, non-zero supervised labels, before any training step
mkdir -p data/phoneref && cp -f "$IN"/data/* data/phoneref/ && mkdir -p recipes && cp -f "$IN"/recipes/*.yaml recipes/
CHECK_ROWS=$(case "$RUN" in *smoke) echo 500;; *) echo 150;; esac)
head -n "$CHECK_ROWS" data/phoneref/$(grep -m1 '^dataset:' "$RECIPE" | sed 's#.*/##') > /tmp/check_rows.jsonl
python "$IN/check_sft_render.py" --data /tmp/check_rows.jsonl --tokenizer Qwen/Qwen3.5-4B \
  --chat-template jinja-templates/qwen3/qwen3.5-native.jinja --max-length 8192 --parity-rows -1 || { echo "RENDER GATE FAILED"; exit 3; }

# 3. periodic log sync (survives a hard kill that skips the trap) + GPU memory sampling for peak VRAM
( while sleep 120; do cp -f "$LOG" "$OUT/train.log" 2>/dev/null; cp -f /tmp/vram.csv "$OUT/vram.csv" 2>/dev/null; done ) & SYNC_PID=$!
( while sleep 5; do nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader >> /tmp/vram.csv; done ) & VRAM_PID=$!

# 4. train
export CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "== sft.py $RECIPE $SFT_ARGS"
python scripts/training/sft.py "$RECIPE" --output_dir="$OUTDIR" --report_to=none $SFT_ARGS
RC=$?
echo "== sft.py exit $RC $(date -u +%FT%TZ)"
find "$OUTDIR" -maxdepth 2 -name '*.safetensors' -o -maxdepth 2 -name 'trainer_state.json' | head
[ -s /tmp/vram.csv ] && echo "peak VRAM (nvidia-smi, 5s samples): $(awk -F, '{gsub(/[^0-9]/,"",$2); if ($2+0>m) m=$2+0} END {print m " MiB"}' /tmp/vram.csv)"
sync_out   # adapter is safe in the bucket before the sanity step runs

# 5. post-train sanity: eval prompts through base + adapter, thinking off, must emit valid tool calls
ADIR=$(ls -d "$OUTDIR"/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1)
[ -f "$OUTDIR/adapter_model.safetensors" ] && ADIR="$OUTDIR"
if [ $RC -eq 0 ] && [ -n "$ADIR" ]; then
  kill "$VRAM_PID" 2>/dev/null
  timeout 600 python "$IN/sanity_generate.py" --adapter "$ADIR" --data data/phoneref/eval.jsonl --n 8 2>&1 | grep -v Warning | tee "$OUT/sanity_generate.txt" || echo "sanity step failed (non-fatal)"
fi
exit $RC
"""

SANITY_PY = r'''"""Post-train sanity: load Qwen3.5-4B + the LoRA adapter, render eval prompts with the serve template
(add_generation_prompt, enable_thinking=False), greedy-generate, and check the reply is a valid tool call
naming the same tool as the gold turn."""
import argparse, json, re, sys
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--adapter", required=True); ap.add_argument("--data", required=True)
ap.add_argument("--base", default="Qwen/Qwen3.5-4B"); ap.add_argument("--n", type=int, default=8)
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.adapter)
model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16, device_map={"": 0})
print("base class:", type(model).__name__)
model = PeftModel.from_pretrained(model, a.adapter)
model.eval()
CALL = re.compile(r"^<tool_call>\n<function=([\w.-]+)>\n(?:<parameter=[\w.-]+>\n.*?\n</parameter>\n)*</function>\n</tool_call>$", re.S)
rows = [json.loads(l) for l in open(a.data) if l.strip()][: a.n]
IM_END = tok.convert_tokens_to_ids("<|im_end|>")
ok = 0
terms = {}
for i, r in enumerate(rows):
    msgs = [m for m in r["messages"]]
    first_asst = next(k for k, m in enumerate(msgs) if m["role"] == "assistant")
    gold = msgs[first_asst]["tool_calls"][0]["function"]["name"]
    prompt = tok.apply_chat_template(msgs[:first_asst], tools=r["tools"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to("cuda:0")
    with torch.no_grad():
        # the base generation_config does not list <|im_end|> as a stop token; serve stacks must (vLLM/SGLang read the template's eos)
        out = model.generate(**ids, max_new_tokens=160, do_sample=False, eos_token_id=[IM_END, tok.convert_tokens_to_ids("<|endoftext|>")])
    raw = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=False)
    term = next((t for t in ("<|im_end|>", "<|endoftext|>") if raw.rstrip().endswith(t)), "none/max_new_tokens")
    text = raw.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    terms[term] = terms.get(term, 0) + 1
    m = CALL.match(text)
    good = bool(m) and m.group(1) == gold and "<think>" not in text
    ok += good
    print(f"--- row {i} gold={gold} valid_call={bool(m)} name_match={bool(m) and m.group(1)==gold}\n{text}")
print(f"terminators: {terms}")
print(f"SANITY {ok}/{len(rows)} valid tool calls with the gold tool name, thinking off")
sys.exit(0 if ok else 1)
'''


# --------------------------------------------------------------------------------------------------------------------
# Bucket + launch
# --------------------------------------------------------------------------------------------------------------------


def hf(*args: str, check: bool = True, capture: bool = False) -> subprocess.CompletedProcess:
    print("+ hf", " ".join(args), flush=True)
    return subprocess.run([*HF, *args], check=check, text=True, capture_output=capture)


def check_data_version(data: Path, version: str) -> None:
    """v3 data only goes to inputs-v3 and v2 data only to inputs, decided by the build's manifest-v3.json."""
    is_v3 = (data / V3_MARKER).exists()
    if version == "v3" and not is_v3:
        raise SystemExit(f"{data} has no {V3_MARKER}: not a scripts/build_sft_v3.py build (run prep on its halo/ dir)")
    if version == "v2" and is_v3:
        raise SystemExit(f"{data} is a v3 build; stage it with --data-version v3")
    if is_v3:
        man = json.loads((data / V3_MARKER).read_text())
        if man.get("data_version") != "v3":
            raise SystemExit(f"{data / V3_MARKER}: data_version {man.get('data_version')!r}")
        src_sha = json.loads((data / "manifest-qwen35.json").read_text())["files"]
        for name in DATA_FILES:
            if src_sha[name]["source_sha256"] != man["files"][name]["sha256"]:
                raise SystemExit(f"{name} was prepped from a different file than the v3 build lists")


def cmd_stage(args: argparse.Namespace) -> int:
    data = Path(args.data)
    stage = Path(args.stage_dir or f"/tmp/phoneref_qwen35_stage/bucket-{INPUTS[args.data_version]}")
    check_data_version(data, args.data_version)
    if stage.exists():
        if any(stage.iterdir()) and not (stage / ".phoneref-stage").exists():
            raise SystemExit(f"refusing to delete non-empty {stage}: not a previous stage dir (no .phoneref-stage marker)")
        shutil.rmtree(stage)
    (stage / "data").mkdir(parents=True)
    (stage / ".phoneref-stage").write_text("")
    (stage / "recipes").mkdir()
    for name in [*DATA_FILES, "manifest-mix.json", V3_MARKER, "manifest-qwen35.json"]:
        if name in ("manifest-mix.json", V3_MARKER) and not (data / name).exists():
            continue  # prep copies them only when the source has them
        shutil.copy(data / name, stage / "data" / name)
    for r in RUNS.values():
        if r[3] == args.data_version:
            shutil.copy(REPO / "recipes" / r[0], stage / "recipes" / r[0])
    shutil.copy(REPO / "scripts/check_sft_render.py", stage / "check_sft_render.py")
    (stage / "run_sft.sh").write_text(RUN_SFT_SH)
    (stage / "sanity_generate.py").write_text(SANITY_PY)
    hf("buckets", "create", BUCKET, "--private", "--exist-ok")
    hf("buckets", "sync", str(stage), f"hf://buckets/{BUCKET}/{INPUTS[args.data_version]}")
    hf("buckets", "ls", BUCKET, "-R")
    return 0


def launch_cmd(run: str) -> list[str]:
    if run == "sanity":  # generation check of the saved full-mix adapter, no training (~3 min)
        return [
            *HF, "jobs", "run", "--flavor", FLAVOR, "--timeout", "15m", "--detach", "-s", "HF_TOKEN",
            "--name", "phoneref-qwen35-4b-sanity", "-e", "RUN=full-mix",
            "-e", "SANITY_ADAPTER=/bucket/outputs/full-mix/final_adapter",
            "-v", f"hf://buckets/{BUCKET}:/bucket", IMAGE, "bash", "/bucket/inputs/run_sft.sh",
        ]
    recipe, sft_args, timeout, version = RUNS[run]
    return [
        *HF, "jobs", "run", "--flavor", FLAVOR, "--timeout", timeout, "--detach", "-s", "HF_TOKEN",
        "--name", f"phoneref-qwen35-4b-{run}",
        "-e", f"RUN={run}", "-e", f"RECIPE=recipes/{recipe}", "-e", f"HALO_SHA={HALO_SHA}",
        "-e", f"IN=/bucket/{INPUTS[version]}",
        "-e", f"SFT_ARGS={' '.join(sft_args)}",
        "-v", f"hf://buckets/{BUCKET}:/bucket",
        IMAGE, "bash", f"/bucket/{INPUTS[version]}/run_sft.sh",
    ]


def cmd_launch(args: argparse.Namespace) -> int:
    cmd = launch_cmd(args.run)
    if args.dry_run:
        cmd.insert(cmd.index("--detach"), "--dry-run")
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd).returncode


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep"); p.add_argument("--src", required=True); p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_prep)
    p = sub.add_parser("stage"); p.add_argument("--data", required=True)
    p.add_argument("--data-version", choices=sorted(INPUTS), default="v2")
    p.add_argument("--stage-dir", default=None, help="default /tmp/phoneref_qwen35_stage/bucket-<inputs prefix>")
    p.set_defaults(fn=cmd_stage)
    p = sub.add_parser("launch"); p.add_argument("run", choices=[*sorted(RUNS), "sanity"]); p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_launch)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
