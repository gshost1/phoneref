#!/usr/bin/env bash
# Runs INSIDE the vllm/vllm-openai image on an HF Job (l4x1). Launched by `python scripts/hf_qwen35_eval.py launch`;
# do not run on a laptop except with FAKE_SERVER=1 (stdlib stand-in server, no GPU, no model download, no HF calls).
#
# env (set by the launcher):
#   VARIANT         base | sft            MODEL_REPO   HF repo to serve (Qwen/Qwen3.5-4B or the private merged BF16 repo)
#   RUN_TAG         output subfolder      EVAL_PARTS   subset of: replay bench seeds bfcl ifeval
#   EVAL_CONCURRENCY  parallel requests   SRC          staged repo copy (default /bucket/inputs/src-eval)
#   BUCKET_OUT_PREFIX  default outputs/eval-2026-12-06
# optional: BUCKET_ROOT (/bucket) EVAL_COUNT(50) BFCL_LIMIT(50) IFEVAL_LIMIT(150) MAX_MODEL_LEN(16384) GPU_UTIL(0.90)
#           MAX_NUM_SEQS(32) VLLM_EXTRA WORKDIR FAKE_SERVER(1) PY SERVE_WAIT_SECS(900)
# The private bucket is mounted read+write at $BUCKET_ROOT; HF_TOKEN comes from `hf jobs run -s HF_TOKEN`.
# Results reach the bucket from an EXIT trap (and a 2-minute background sync), so a timeout or crash keeps the logs.
set -uo pipefail

VARIANT="${VARIANT:-base}"
RUN_TAG="${RUN_TAG:-$VARIANT}"
EVAL_PARTS="${EVAL_PARTS:-replay,bench,seeds,bfcl,ifeval}"
EVAL_CONCURRENCY="${EVAL_CONCURRENCY:-16}"
EVAL_COUNT="${EVAL_COUNT:-50}"
BFCL_LIMIT="${BFCL_LIMIT:-50}"
IFEVAL_LIMIT="${IFEVAL_LIMIT:-150}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
GPU_UTIL="${GPU_UTIL:-0.90}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
SERVE_WAIT_SECS="${SERVE_WAIT_SECS:-900}"
BUCKET_ROOT="${BUCKET_ROOT:-/bucket}"
BUCKET_OUT_PREFIX="${BUCKET_OUT_PREFIX:-outputs/eval-2026-12-06}"
SRC="${SRC:-$BUCKET_ROOT/inputs/src-eval}"
MODEL_REPO="${MODEL_REPO:-Qwen/Qwen3.5-4B}"
FAKE_SERVER="${FAKE_SERVER:-0}"
VLLM_EXTRA="${VLLM_EXTRA:-}"
PY="${PY:-python3}"
SERVED=phoneref-4b   # never start this with "qwen3.5"
PORT=8000
EXTRA_BODY='{"chat_template_kwargs": {"enable_thinking": false}}'  # SFT rows were rendered with thinking off

W="${WORKDIR:-/tmp/work}"; OUT_LOCAL="${OUT_LOCAL:-/tmp/out}"; OUT_BUCKET="$BUCKET_ROOT/$BUCKET_OUT_PREFIX/$RUN_TAG"
MODEL_DIR=$W/model
HELPER="$PY $SRC/scripts/hf_qwen35_eval.py"
BASE_URL="http://127.0.0.1:$PORT/v1"
mkdir -p "$W" "$OUT_LOCAL" "$OUT_BUCKET"
export PYTHONPATH="$SRC:${PYTHONPATH:-}" HF_HUB_ENABLE_HF_TRANSFER=0

SERVER_PID=""; SYNC_LOOP=""; FAILED=()
log() { echo "[$(date -u +%H:%M:%S)] $*"; }

stop_server() { if [ -n "$SERVER_PID" ]; then kill "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null; fi; SERVER_PID=""; }
sync_out() {  # EXIT trap: scorecards and logs must reach the bucket even on failure or timeout
  stop_server 2>/dev/null
  [ -n "$SYNC_LOOP" ] && kill "$SYNC_LOOP" 2>/dev/null
  [ -f "$OUT_LOCAL/stages.tsv" ] && [ ! -f "$OUT_LOCAL/scorecard.json" ] && \
    $HELPER summarize --dir "$OUT_LOCAL" --variant "$VARIANT" --out "$OUT_LOCAL/scorecard.json" >/dev/null 2>&1
  [ -d "$OUT_LOCAL" ] && cp -rf "$OUT_LOCAL"/. "$OUT_BUCKET"/ 2>/dev/null
  [ -f "$OUT_BUCKET/job.log" ] || echo "[sync_out] WARNING: nothing reached $OUT_BUCKET (bucket mount problem?)" >&2
  echo "[sync_out] $(date -u +%FT%TZ) -> $OUT_BUCKET"; ls "$OUT_BUCKET" 2>/dev/null | head -40
}
trap sync_out EXIT
trap 'echo "[trap] SIGTERM"; exit 143' TERM INT
exec > >(tee -a "$OUT_LOCAL/job.log") 2>&1
( while true; do sleep 120; cp -rf "$OUT_LOCAL"/. "$OUT_BUCKET"/ 2>/dev/null; done ) >/dev/null 2>&1 &  # survives a kill that skips the trap
SYNC_LOOP=$!

want_part() { [[ ",$EVAL_PARTS," == *",$1,"* ]]; }

wait_http() {  # url pid seconds
  local url=$1 pid=$2 secs=$3 i
  for ((i = 0; i < secs; i += 5)); do
    curl -sf "$url" >/dev/null 2>&1 && return 0
    kill -0 "$pid" 2>/dev/null || { log "server process died"; return 1; }
    sleep 5
  done
  log "server not ready after ${secs}s"; return 1
}

start_vllm() {  # label extra-args...
  local label=$1; shift
  local args=(serve "$MODEL_DIR" --served-model-name "$SERVED" --port "$PORT" --dtype bfloat16
              --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization "$GPU_UTIL" --max-num-seqs "$MAX_NUM_SEQS"
              --enable-auto-tool-choice --tool-call-parser qwen3_coder "$@")
  # the base checkpoint is a VLM; skip the vision profiling (the merged SFT repo is text-only)
  grep -q '"vision_config"' "$MODEL_DIR/config.json" 2>/dev/null && args+=(--limit-mm-per-prompt '{"image":0,"video":0}')
  # shellcheck disable=SC2206
  [ -n "$VLLM_EXTRA" ] && args+=($VLLM_EXTRA)
  log "starting vllm [$label] ${args[*]}"
  vllm "${args[@]}" > "$OUT_LOCAL/vllm-$label.log" 2>&1 &
  SERVER_PID=$!
  wait_http "http://127.0.0.1:$PORT/v1/models" "$SERVER_PID" "$SERVE_WAIT_SECS" || { tail -40 "$OUT_LOCAL/vllm-$label.log"; stop_server; return 1; }
}

start_server() {
  if [ "$FAKE_SERVER" = 1 ]; then
    $HELPER fake-server --port "$PORT" > "$OUT_LOCAL/fake-server.log" 2>&1 &
    SERVER_PID=$!; wait_http "http://127.0.0.1:$PORT/v1/models" "$SERVER_PID" 30 || return 1
    echo "fake-server (stand-in, numbers are meaningless)" > "$OUT_LOCAL/server.txt"; return 0
  fi
  if start_vllm main --enable-prefix-caching; then echo "vllm prefix-caching on" > "$OUT_LOCAL/server.txt"; return 0; fi
  log "vllm with prefix caching failed; retrying without it"
  if start_vllm nocache --no-enable-prefix-caching; then echo "vllm prefix-caching OFF (first start failed)" > "$OUT_LOCAL/server.txt"; return 0; fi
  log "vllm cannot serve this model; falling back to scripts/hf_openai_server.py (Transformers)"
  $PY "$SRC/scripts/hf_openai_server.py" --model "$MODEL_DIR" --family qwen3.5 --trust-proxy-auth --port "$PORT" \
    > "$OUT_LOCAL/hf_server.log" 2>&1 &
  SERVER_PID=$!
  wait_http "http://127.0.0.1:$PORT/v1/models" "$SERVER_PID" "$SERVE_WAIT_SECS" || { tail -40 "$OUT_LOCAL/hf_server.log"; stop_server; return 1; }
  echo "FALLBACK hf_openai_server.py (Transformers, no vLLM, no prefix caching)" > "$OUT_LOCAL/server.txt"
}

stage_run() {  # name function
  local name=$1; shift; local t0=$SECONDS
  log "=== part $name start"
  "$@" & wait $!; local rc=$?  # background+wait so the SIGTERM trap fires while a stage runs
  log "=== part $name rc=$rc ($((SECONDS - t0))s)"
  printf '%s\t%s\t%s\n' "$name" "$rc" "$((SECONDS - t0))" >> "$OUT_LOCAL/stages.tsv"
  [ $rc -ne 0 ] && FAILED+=("$name")
  return 0
}

st_replay() {
  $PY "$SRC/scripts/replay_real_ios_traces.py" --traces "$SRC/data/real_ios/traces" --base-url "$BASE_URL" --model "$SERVED" \
    --concurrency "$EVAL_CONCURRENCY" --extra-body "$EXTRA_BODY" --out "$OUT_LOCAL/real_ios.json"
}
st_bench() {
  $HELPER bench --base-url "$BASE_URL" --model "$SERVED" --traces "$SRC/data/real_ios/traces" --label "$VARIANT" \
    --out "$OUT_LOCAL/bench.json"
}
st_seeds() {
  $PY -m phoneref.cli eval --fresh-seed 7 --eval-count "$EVAL_COUNT" --seeds 101,202,303 --policy openai \
    --base-url "$BASE_URL" --model "$SERVED" --reasoning-effort "" --extra-body "$EXTRA_BODY" \
    --concurrency "$EVAL_CONCURRENCY" --traces-dir "$OUT_LOCAL/traces" --out "$OUT_LOCAL/phoneref_seeds.json" \
    > "$OUT_LOCAL/phoneref_seeds.log" 2>&1
}
st_bfcl() {
  $PY -m phoneref.cli bench bfcl --base-url "$BASE_URL" --model "$SERVED" --extra-body "$EXTRA_BODY" \
    --limit "$BFCL_LIMIT" --workers "$EVAL_CONCURRENCY" --out "$OUT_LOCAL/bfcl.json" > "$OUT_LOCAL/bfcl.log" 2>&1
}
st_ifeval() {
  $PY -m phoneref.cli bench ifeval --base-url "$BASE_URL" --model "$SERVED" --extra-body "$EXTRA_BODY" \
    --limit "$IFEVAL_LIMIT" --workers "$EVAL_CONCURRENCY" --out "$OUT_LOCAL/ifeval.json" > "$OUT_LOCAL/ifeval.log" 2>&1
}

# ------------------------------------------------------------------ main
log "== $VARIANT ($MODEL_REPO) parts=$EVAL_PARTS conc=$EVAL_CONCURRENCY start"
if [ "$FAKE_SERVER" != 1 ]; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv 2>&1 | tee "$OUT_LOCAL/gpu.txt"
  vllm --version 2>&1 | tail -1 | tee "$OUT_LOCAL/vllm_version.txt"
fi
[ -d "$SRC/phoneref" ] || { log "missing $SRC/phoneref: run 'hf_qwen35_eval.py stage' first"; exit 2; }
if want_part ifeval; then
  command -v uv >/dev/null 2>&1 || $PY -m pip install -q uv >/dev/null 2>&1 || log "could not install uv (IFEval scoring needs it)"
fi
if [ "$FAKE_SERVER" != 1 ]; then
  $HELPER download-model --repo "$MODEL_REPO" --dir "$MODEL_DIR" >/dev/null || { log "model download failed"; exit 3; }
fi
start_server || { log "no server could be started"; exit 4; }
log "server ready: $(cat "$OUT_LOCAL/server.txt")"

want_part replay && stage_run replay st_replay
want_part bench  && stage_run bench st_bench
want_part seeds  && stage_run seeds st_seeds
want_part bfcl   && stage_run bfcl st_bfcl
want_part ifeval && stage_run ifeval st_ifeval

kill "$SYNC_LOOP" 2>/dev/null
$HELPER summarize --dir "$OUT_LOCAL" --variant "$VARIANT" --out "$OUT_LOCAL/scorecard.json" || log "summarize failed"
log "== done; failed parts: ${FAILED[*]:-none}"
cat "$OUT_LOCAL/stages.tsv" 2>/dev/null
[ ${#FAILED[@]} -eq 0 ]
