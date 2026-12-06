#!/usr/bin/env bash
# Job entrypoint for scripts/hf_qwen35_export.py (HF Jobs, python:3.12 image, bucket mounted read+write at $BUCKET_MOUNT).
#   env: BUCKET_MOUNT (default /bucket), OUT_PREFIX (bucket path for the job log); HF_TOKEN comes from `-s HF_TOKEN`.
# Stages: 1 LoRA -> private repo | 2 merge BF16 + sanity generation | 3 BF16 -> private repo (for MLX on the Mac)
#         4 llama.cpp GGUF Q4_K_M + IQ4_XS -> private repo. Stage 4 failing never costs stages 1-3.
# Never prints the token (no shell tracing).
set -euo pipefail

MOUNT="${BUCKET_MOUNT:-/bucket}"
OUT_PREFIX="${OUT_PREFIX:-outputs/export-2026-12-06}"
PY_SCRIPT="$MOUNT/inputs/export/hf_qwen35_export.py"
ADAPTER="$MOUNT/outputs/full-mix/final_adapter"
EVAL_DATA="$MOUNT/inputs/data/eval.jsonl"
TRAIN_DATA="$MOUNT/inputs/data/train-500.jsonl"
WORK=/work
MERGED="$WORK/merged"
GGUF="$WORK/gguf"
LLAMA="$WORK/llama.cpp"
LOG=/tmp/export.log
LLAMA_SHA=2ed8d0971bdc7b488dd58d21fd6ce1a0dc2b5737  # llama.cpp master the Qwen3.5 conversion was verified against, 2026-12-06
OUT="$MOUNT/$OUT_PREFIX"
NPROC="$(nproc)"
declare -A STATUS
mkdir -p "$WORK" "$GGUF" "$OUT"

upload_log() {
  cp -f "$LOG" "$OUT/job.log" 2>/dev/null || true
}
on_exit() {
  local rc=$?
  [ -n "${SYNC_PID:-}" ] && kill "$SYNC_PID" 2>/dev/null || true
  echo "[exit] rc=$rc $(date -u +%FT%TZ)"
  for k in "${!STATUS[@]}"; do echo "[status] $k=${STATUS[$k]}"; done
  sleep 1  # let the async `tee` flush the last lines before the log is copied
  upload_log
}
trap on_exit EXIT
trap 'echo "[trap] SIGTERM"; exit 143' TERM INT
exec > >(tee -a "$LOG") 2>&1
( while sleep 60; do upload_log; done ) & SYNC_PID=$!

echo "== export start $(date -u +%FT%TZ) nproc=$NPROC"
df -h "$WORK" | tail -1
test -f "$ADAPTER/adapter_model.safetensors" || { echo "adapter missing at $ADAPTER"; exit 2; }
test -f "$PY_SCRIPT" || { echo "python stages missing at $PY_SCRIPT"; exit 2; }

# Run a stage in a subshell with -e active; record its status; never abort the whole job.
run_stage() {
  local name="$1"; shift
  echo "== stage $name start $(date -u +%FT%TZ)"
  set +e
  ( set -euo pipefail; "$@" )
  local rc=$?
  set -e
  STATUS[$name]=$rc
  echo "== stage $name rc=$rc $(date -u +%FT%TZ)"
  upload_log
  return 0
}

# ---- 0. deps -------------------------------------------------------------------------------------------------------
export HF_HOME="$WORK/hf" OMP_NUM_THREADS="$NPROC" TOKENIZERS_PARALLELISM=false PIP_DISABLE_PIP_VERSION_CHECK=1
pip install -q torch --index-url https://download.pytorch.org/whl/cpu
pip install -q transformers peft accelerate safetensors huggingface_hub sentencepiece protobuf numpy cmake ninja
python - <<'PY'
import importlib.metadata as md
for p in ("torch", "transformers", "peft", "huggingface_hub", "numpy"):
    print(f"{p}=={md.version(p)}")
PY

# ---- llama.cpp: clone now, build in the background while the model downloads / merges ------------------------------
BUILD_RC=/tmp/llama_build.rc
rm -f "$BUILD_RC"
BUILD_PID=""
if mkdir -p "$LLAMA" && git -C "$LLAMA" init -q && git -C "$LLAMA" fetch -q --depth 1 https://github.com/ggml-org/llama.cpp "$LLAMA_SHA" \
   && git -C "$LLAMA" checkout -q FETCH_HEAD; then
  echo "llama.cpp commit: $(git -C "$LLAMA" rev-parse HEAD)"
  (
    cd "$LLAMA"
    rc=0
    { env -u HF_TOKEN cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF \
      && env -u HF_TOKEN cmake --build build --target llama-quantize llama-imatrix -j"$NPROC"; } > /tmp/llama_build.log 2>&1 || rc=$?
    echo "$rc" > "$BUILD_RC"
  ) & BUILD_PID=$!
else
  echo "llama.cpp clone failed"
fi

# ---- 1. LoRA -> private repo ---------------------------------------------------------------------------------------
run_stage 1_upload_lora python "$PY_SCRIPT" upload-lora --adapter "$ADAPTER"

# ---- 2. merge + sanity ---------------------------------------------------------------------------------------------
run_stage 2_merge_sanity python "$PY_SCRIPT" merge --adapter "$ADAPTER" --out "$MERGED" --data "$EVAL_DATA"

# ---- 3. merged BF16 -> private repo (MLX conversion happens later on Apple Silicon) ---------------------------------
if [ "${STATUS[2_merge_sanity]}" = 0 ]; then
  du -sh "$MERGED" | sed 's/^/merged BF16 size: /'
  run_stage 3_upload_bf16 python "$PY_SCRIPT" upload-bf16 --merged "$MERGED"
fi

# ---- 4. GGUF -------------------------------------------------------------------------------------------------------
gguf_stage() {
  test -d "$LLAMA" || { echo "BLOCKER: llama.cpp clone missing"; return 1; }
  python "$PY_SCRIPT" check-arch --config "$MERGED/config.json" --llama-cpp "$LLAMA" \
    || { echo "BLOCKER: llama.cpp (commit $(git -C "$LLAMA" rev-parse HEAD)) does not register this architecture"; return 1; }
  [ -n "$BUILD_PID" ] || { echo "BLOCKER: no llama.cpp build started"; return 1; }
  # the build is a child of the parent shell, so poll its status file (a subshell cannot `wait` on it)
  while [ ! -f "$BUILD_RC" ]; do
    kill -0 "$BUILD_PID" 2>/dev/null || { [ -f "$BUILD_RC" ] || { echo "BLOCKER: llama.cpp build process died without a status"; tail -20 /tmp/llama_build.log; return 1; }; }
    sleep 5
  done
  [ "$(cat "$BUILD_RC")" = 0 ] || { echo "BLOCKER: llama.cpp build failed (rc=$(cat "$BUILD_RC")):"; tail -40 /tmp/llama_build.log; return 1; }
  pip install -q "$LLAMA/gguf-py"
  local Q="$LLAMA/build/bin/llama-quantize" IM="$LLAMA/build/bin/llama-imatrix"
  local BF16="$WORK/model-bf16.gguf" NAME=phoneref-qwen35-4b-sft
  # config.json declares mtp_num_hidden_layers=1 but HF drops the mtp.* tensors on load, so skip the MTP block
  local MTP_FLAG=""
  grep -q -e '--no-mtp' "$LLAMA/convert_hf_to_gguf.py" && MTP_FLAG="--no-mtp"
  env -u HF_TOKEN python "$LLAMA/convert_hf_to_gguf.py" "$MERGED" --outfile "$BF16" --outtype bf16 $MTP_FLAG \
    || { echo "BLOCKER: convert_hf_to_gguf.py failed (llama.cpp commit $(git -C "$LLAMA" rev-parse HEAD))"; return 1; }
  ls -la "$BF16"
  "$Q" "$BF16" "$GGUF/$NAME-Q4_K_M.gguf" Q4_K_M "$NPROC"
  ls -la "$GGUF"
  # push Q4_K_M right away so a later imatrix / IQ4_XS failure or timeout cannot lose it
  python "$PY_SCRIPT" upload-gguf --gguf-dir "$GGUF" --note "$(printf '%b' '- IQ4_XS is still being produced; this card is rewritten when it lands.\n')"
  # IQ4_XS: imatrix from PhoneRef-rendered rows, computed on a Q8_0 copy (fast on CPU); fall back to plain IQ4_XS.
  local NOTE=""
  if python "$PY_SCRIPT" calib --data "$TRAIN_DATA" --tokenizer "$MERGED" --out "$WORK/calib.txt" --rows 40 \
     && "$Q" "$BF16" "$WORK/model-q8_0.tmp" Q8_0 "$NPROC" \
     && timeout 600 "$IM" -m "$WORK/model-q8_0.tmp" -f "$WORK/calib.txt" -o "$WORK/imatrix.gguf" -c 512 --chunks 16 -t "$NPROC"; then
    "$Q" --imatrix "$WORK/imatrix.gguf" "$BF16" "$GGUF/$NAME-IQ4_XS.gguf" IQ4_XS "$NPROC"
    NOTE="- IQ4_XS was quantised with an imatrix (16 chunks x 512 tokens of PhoneRef-rendered train rows).\n"
  else
    echo "imatrix step failed or timed out; falling back to plain IQ4_XS"
    "$Q" "$BF16" "$GGUF/$NAME-IQ4_XS.gguf" IQ4_XS "$NPROC"
    NOTE="- IQ4_XS is plain (no imatrix): the imatrix step failed or timed out in the job.\n"
  fi
  ls -la "$GGUF"
  python "$PY_SCRIPT" upload-gguf --gguf-dir "$GGUF" --note "$(printf '%b' "$NOTE")"
}
if [ "${STATUS[2_merge_sanity]}" = 0 ]; then
  run_stage 4_gguf gguf_stage
fi

[ -f "$BUILD_RC" ] || { [ -z "$BUILD_PID" ] || kill "$BUILD_PID" 2>/dev/null || true; }
echo "== export end $(date -u +%FT%TZ)"
fail=0
for k in "${!STATUS[@]}"; do [ "${STATUS[$k]}" = 0 ] || fail=1; done
exit $fail
