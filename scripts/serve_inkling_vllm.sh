#!/usr/bin/env bash
# Runs INSIDE the vllm/vllm-openai:inkling-2-mini container on an HF Job (rtx-pro-6000). Launched by
# `python scripts/hf_vllm_inkling.py launch ...`; do not run on a laptop (needs a GPU, ~60 GB of disk, HF_TOKEN).
#
# env (all set by the launcher):
#   STAGES        comma list of: lora-upload merge merged-upload parity-ref parity eval-v2 ablate bench eval-base gguf | all
#   RUN_TAG       output subfolder; logs/scorecards land in /bucket/$BUCKET_OUT_PREFIX/$RUN_TAG/ (EXIT trap)
#   EVAL_PARTS    subset of: seeds replay bfcl ifeval
#   EVAL_CONCURRENCY, BENCH_DSPARK(1|0), SRC (staged repo copy), BUCKET_OUT_PREFIX
#   optional: EVAL_PARTS_V2 / EVAL_PARTS_BASE (parts for eval-v2 / eval-base only), ABLATE_SEED, MAX_MODEL_LEN, GPU_UTIL, VLLM_EXTRA, DSPARK_CONFIG, BFCL_LIMIT, IFEVAL_LIMIT, EVAL_COUNT
# The private bucket is mounted read+write at /bucket. HF_TOKEN comes from `hf jobs run -s HF_TOKEN`.
# Every HF repo is created/uploaded through `hf_vllm_inkling.py upload-repo` (private only). Never `hf upload` here.
set -uo pipefail

# The vllm image ships only `python3` (3.14, PEP 668 system site): give the helpers a `python` and let pip install.
command -v python >/dev/null 2>&1 || ln -sf "$(command -v python3)" /usr/local/bin/python
export PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore

STAGES="${STAGES:-all}"
RUN_TAG="${RUN_TAG:-run-$(date -u +%Y%m%dT%H%M%S)}"
EVAL_PARTS="${EVAL_PARTS:-seeds,replay,bfcl,ifeval}"
EVAL_CONCURRENCY="${EVAL_CONCURRENCY:-16}"
EVAL_COUNT="${EVAL_COUNT:-50}"
BENCH_DSPARK="${BENCH_DSPARK:-1}"
SRC="${SRC:-/bucket/inputs/src-overnight}"
BUCKET_OUT_PREFIX="${BUCKET_OUT_PREFIX:-outputs/overnight-2026-12-06}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
GPU_UTIL="${GPU_UTIL:-0.90}"
BFCL_LIMIT="${BFCL_LIMIT:-50}"
IFEVAL_LIMIT="${IFEVAL_LIMIT:-100}"
if [ -z "${DSPARK_CONFIG:-}" ]; then
  DSPARK_CONFIG='{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'
fi
VLLM_EXTRA="${VLLM_EXTRA:-}"

BASE_MODEL="thinkingmachines/Inkling-2-Mini"
LORA_REPO="cioran123/phoneref-inkling-2-mini-v2-lora"
MERGED_REPO="cioran123/phoneref-inkling-2-mini-v2-nvfp4"
GGUF_REPO="cioran123/phoneref-inkling-2-mini-v2-gguf"
LLAMA_CPP_REF="${LLAMA_CPP_REF:-v1.1.1}"
ADAPTER_SRC="/bucket/inputs/adapter/v2/checkpoint-173"
PORT=8000
SERVED=phoneref

W="${WORKDIR:-/tmp/work}"; OUT_LOCAL=/tmp/out; OUT_BUCKET="/bucket/$BUCKET_OUT_PREFIX/$RUN_TAG"
BASE_DIR=$W/base; MERGED_DIR=$W/merged; ADAPTER_DIR=$W/adapter; PROMPTS=$OUT_LOCAL/parity_prompts.json
HELPER="python $SRC/scripts/hf_vllm_inkling.py"
mkdir -p "$W" "$OUT_LOCAL" "$OUT_BUCKET"
export PYTHONPATH="$SRC:${PYTHONPATH:-}" PHONEREF_SRC="$SRC" HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-0}"

SERVER_PID=""; SERVER_CFG=""; REF_PID=""; FAILED=()
log() { echo "[$(date -u +%H:%M:%S)] $*"; }

sync_out() {  # EXIT trap: logs and scorecards must reach the bucket even on failure/timeout
  stop_server 2>/dev/null; stop_ref 2>/dev/null
  [ -d "$OUT_LOCAL" ] && cp -rf "$OUT_LOCAL"/. "$OUT_BUCKET"/ 2>/dev/null
  echo "[sync_out] $(date -u +%FT%TZ) -> $OUT_BUCKET"; ls "$OUT_BUCKET" 2>/dev/null | head -40
}
trap sync_out EXIT
trap 'echo "[trap] SIGTERM"; exit 143' TERM INT
exec > >(tee -a "$OUT_LOCAL/job.log") 2>&1
( while true; do sleep 120; cp -rf "$OUT_LOCAL"/. "$OUT_BUCKET"/ 2>/dev/null; done ) &  # survives a hard kill that skips the trap
SYNC_LOOP=$!

want() { [[ ",$STAGES," == *",$1,"* || "$STAGES" == all ]]; }
want_part() { [[ ",${PARTS_NOW:-$EVAL_PARTS}," == *",$1,"* ]]; }

stop_server() { if [ -n "$SERVER_PID" ]; then kill "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null; fi; SERVER_PID=""; SERVER_CFG=""; }
stop_ref() { if [ -n "$REF_PID" ]; then kill "$REF_PID" 2>/dev/null; wait "$REF_PID" 2>/dev/null; fi; REF_PID=""; }

wait_http() {  # url pid seconds
  local url=$1 pid=$2 secs=$3 i
  for ((i = 0; i < secs; i += 5)); do
    curl -sf "$url" >/dev/null 2>&1 && return 0
    kill -0 "$pid" 2>/dev/null || { log "server process died"; return 1; }
    sleep 5
  done
  log "server not ready after ${secs}s"; return 1
}

model_dir() {  # variant -> local path, downloading from the (private) repo if the merge stage did not run in this job
  case "$1" in
    base) [ -d "$BASE_DIR" ] || $HELPER download-repo --repo "$BASE_MODEL" --dir "$BASE_DIR" >/dev/null || return 1; echo "$BASE_DIR" ;;
    v2) [ -f "$MERGED_DIR/model.safetensors.index.json" ] || $HELPER download-repo --repo "$MERGED_REPO" --dir "$MERGED_DIR" >/dev/null || return 1; echo "$MERGED_DIR" ;;
  esac
}

ensure_server() {  # variant dspark(on|off): reuse the running server when the config is unchanged
  local variant=$1 dspark=$2 cfg="$1/$2" path
  [ "$cfg" = "$SERVER_CFG" ] && kill -0 "$SERVER_PID" 2>/dev/null && return 0
  stop_server; stop_ref
  path=$(model_dir "$variant") || { log "no model for $variant"; return 1; }
  local args=(serve "$path" --served-model-name "$SERVED" --tensor-parallel-size 1 --port "$PORT"
              --reasoning-parser inkling --enable-auto-tool-choice --tool-call-parser inkling
              --enable-prefix-caching --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization "$GPU_UTIL")
  [ "$dspark" = on ] && args+=(--speculative-config "$DSPARK_CONFIG")
  # shellcheck disable=SC2206
  [ -n "$VLLM_EXTRA" ] && args+=($VLLM_EXTRA)
  log "starting vllm ${args[*]}"
  vllm "${args[@]}" > "$OUT_LOCAL/vllm-$variant-$dspark.log" 2>&1 &
  SERVER_PID=$!; SERVER_CFG=$cfg
  wait_http "http://127.0.0.1:$PORT/v1/models" "$SERVER_PID" 1200 || { tail -30 "$OUT_LOCAL/vllm-$variant-$dspark.log"; stop_server; return 1; }
  log "vllm ready ($cfg)"
}

BASE_URL="http://127.0.0.1:$PORT/v1"
stage_run() {  # name function...
  local name=$1; shift; local t0=$SECONDS
  log "=== stage $name start"
  "$@"; local rc=$?
  log "=== stage $name rc=$rc ($((SECONDS - t0))s)"
  printf '%s\t%s\t%s\n' "$name" "$rc" "$((SECONDS - t0))" >> "$OUT_LOCAL/stages.tsv"
  [ $rc -ne 0 ] && FAILED+=("$name")
  return 0
}

# ---------------------------------------------------------------- stages
st_lora_upload() {
  rm -rf "$ADAPTER_DIR"; mkdir -p "$ADAPTER_DIR"
  cp "$ADAPTER_SRC"/adapter_config.json "$ADAPTER_SRC"/adapter_model.safetensors "$ADAPTER_DIR"/ || return 1
  $HELPER upload-repo --repo "$LORA_REPO" --folder "$ADAPTER_DIR" --message "phoneref v2 SFT LoRA (checkpoint-173, r=16)"
}

st_merge() {
  [ -d "$ADAPTER_DIR" ] || { mkdir -p "$ADAPTER_DIR"; cp "$ADAPTER_SRC"/adapter_config.json "$ADAPTER_SRC"/adapter_model.safetensors "$ADAPTER_DIR"/ || return 1; }
  $HELPER download-repo --repo "$BASE_MODEL" --dir "$BASE_DIR" >/dev/null || return 1
  python "$SRC/scripts/merge_inkling_nvfp4.py" --base "$BASE_DIR" --adapter "$ADAPTER_DIR" --out "$MERGED_DIR" --dry-run \
    | tee "$OUT_LOCAL/merge_dry_run.txt" || return 1  # fails loudly on any unmapped key / bad shape
  python "$SRC/scripts/merge_inkling_nvfp4.py" --base "$BASE_DIR" --adapter "$ADAPTER_DIR" --out "$MERGED_DIR" \
    | tee "$OUT_LOCAL/merge.txt"; [ "${PIPESTATUS[0]}" = 0 ]
}

st_merged_upload() {
  [ -f "$MERGED_DIR/model.safetensors.index.json" ] || { log "no merged dir (run stage merge first)"; return 1; }
  $HELPER upload-repo --repo "$MERGED_REPO" --folder "$MERGED_DIR" --message "Inkling-2-Mini NVFP4 + phoneref v2 LoRA merged into BF16 attention"
}

ensure_prompts() { [ -s "$PROMPTS" ] || $HELPER prompts --n 5 --out "$PROMPTS"; }

st_parity_ref() {  # transformers + PEFT reference, before vLLM takes the GPU
  stop_server; ensure_prompts || return 1
  [ -d "$BASE_DIR" ] || $HELPER download-repo --repo "$BASE_MODEL" --dir "$BASE_DIR" >/dev/null || return 1
  [ -d "$ADAPTER_DIR" ] || { mkdir -p "$ADAPTER_DIR"; cp "$ADAPTER_SRC"/adapter_config.json "$ADAPTER_SRC"/adapter_model.safetensors "$ADAPTER_DIR"/ || return 1; }
  python -m venv --system-site-packages "$W/hfref" && "$W/hfref/bin/pip" install -q -U transformers peft accelerate || return 1
  "$W/hfref/bin/python" "$SRC/scripts/hf_openai_server.py" --model "$BASE_DIR" --family inkling --adapter "$ADAPTER_DIR" \
    --trust-proxy-auth --port 8001 > "$OUT_LOCAL/hf_ref_server.log" 2>&1 &
  REF_PID=$!
  wait_http "http://127.0.0.1:8001/v1/models" "$REF_PID" 900 || { tail -30 "$OUT_LOCAL/hf_ref_server.log"; stop_ref; return 1; }
  $HELPER query --base-url http://127.0.0.1:8001/v1 --model sft --prompts "$PROMPTS" --out "$OUT_LOCAL/parity_ref.json"; local rc=$?
  stop_ref; return $rc
}

st_parity() {
  ensure_prompts || return 1
  if [ ! -s "$OUT_LOCAL/parity_ref.json" ]; then  # reference may come from an earlier job (any RUN_TAG); newest wins
    local prev; prev=$(ls -t "/bucket/$BUCKET_OUT_PREFIX"/*/parity_ref.json 2>/dev/null | head -1)
    [ -n "$prev" ] && cp "$prev" "$OUT_LOCAL/parity_ref.json" && log "using parity reference $prev"
  fi
  [ -s "$OUT_LOCAL/parity_ref.json" ] || { log "no parity_ref.json (run stage parity-ref first, same RUN_TAG)"; return 1; }
  ensure_server v2 off || return 1
  $HELPER query --base-url "$BASE_URL" --model "$SERVED" --prompts "$PROMPTS" --out "$OUT_LOCAL/parity_vllm.json" || return 1
  $HELPER compare --ref "$OUT_LOCAL/parity_ref.json" --got "$OUT_LOCAL/parity_vllm.json" --out "$OUT_LOCAL/parity.json"
}

parity_gate() {  # numbers from a merged model that disagrees with the transformers+PEFT reference are not published
  [ "${REQUIRE_PARITY:-1}" = 1 ] || return 0
  local f="$OUT_LOCAL/parity.json"
  if [ ! -s "$f" ] && want parity; then  # this job ran parity but it produced nothing: never fall back to another run's result
    log "PARITY GATE: stage parity ran in this job without a parity.json; skipping v2 evals"
    echo "skipped: parity gate (parity stage produced no result)" > "$OUT_LOCAL/PARITY_GATE_SKIPPED.txt"; return 1
  fi
  if [ ! -s "$f" ]; then f=$(ls -t "/bucket/$BUCKET_OUT_PREFIX"/*/parity.json 2>/dev/null | head -1); fi
  [ "$f" != "$OUT_LOCAL/parity.json" ] && [ -n "$f" ] && log "parity gate uses earlier result $f"
  if [ -n "$f" ] && python -c "import json,sys; sys.exit(0 if json.load(open('$f')).get('pass') else 1)"; then return 0; fi
  log "PARITY GATE: no passing parity.json (${f:-none}); skipping v2 evals (set REQUIRE_PARITY=0 to override)"
  echo "skipped: parity gate" > "$OUT_LOCAL/PARITY_GATE_SKIPPED.txt"; return 1
}

run_evals() {  # variant label: needs a server already up on $PORT
  local label=$1 d="$OUT_LOCAL/eval-$1" rc=0 parts="${2:-$EVAL_PARTS}"
  mkdir -p "$d"; local PARTS_NOW="$parts"
  if want_part seeds; then
    python -m phoneref.cli eval --fresh-seed 7 --eval-count "$EVAL_COUNT" --seeds 101,202,303 --policy openai \
      --base-url "$BASE_URL" --model "$SERVED" --concurrency "$EVAL_CONCURRENCY" \
      --traces-dir "$d/traces" --out "$d/scorecard.json" > "$d/eval.log" 2>&1 || { log "eval seeds rc!=0 ($label)"; rc=1; }
  fi
  if want_part replay; then
    $HELPER replay --base-url "$BASE_URL" --model "$SERVED" --traces "$SRC/data/real_ios/traces" --workers "$EVAL_CONCURRENCY" \
      --out "$d/real_ios_replay.json" || rc=1
    if [ -f "$SRC/scripts/replay_real_ios_traces.py" ]; then  # the repo's own teacher-forced replay (role+label target match)
      python "$SRC/scripts/replay_real_ios_traces.py" --traces "$SRC/data/real_ios/traces" --base-url "$BASE_URL" --model "$SERVED" \
        --concurrency "$EVAL_CONCURRENCY" --reasoning-effort none --out "$d/real_ios_replay_official.json" \
        > "$d/real_ios_replay_official.log" 2>&1 || { log "official replay rc!=0 ($label)"; rc=1; }
    fi
  fi
  if want_part bfcl; then
    python -m phoneref.cli bench bfcl --base-url "$BASE_URL" --model "$SERVED" --limit "$BFCL_LIMIT" --reasoning-effort none \
      --workers "$EVAL_CONCURRENCY" --out "$d/bfcl.json" > "$d/bfcl.log" 2>&1 || { log "bfcl failed ($label)"; rc=1; }
  fi
  if want_part ifeval; then
    python -m pip install -q uv >/dev/null 2>&1
    python -m phoneref.cli bench ifeval --base-url "$BASE_URL" --model "$SERVED" --limit "$IFEVAL_LIMIT" --reasoning-effort none \
      --workers "$EVAL_CONCURRENCY" --out "$d/ifeval.json" > "$d/ifeval.log" 2>&1 || { log "ifeval failed ($label)"; rc=1; }
  fi
  return $rc
}

st_eval_v2() { parity_gate || return 1; ensure_server v2 off || return 1; run_evals v2 "${EVAL_PARTS_V2:-$EVAL_PARTS}"; }
st_ablate() {  # zero-data inference ablations on v2, one seed each; env vars are read by phoneref.tree / phoneref.runner
  parity_gate || return 1
  ensure_server v2 off || return 1
  local seed="${ABLATE_SEED:-101}" rc=0 name var
  for name in compact_ax loop_recovery; do
    case $name in compact_ax) var=PHONEREF_COMPACT_AX ;; loop_recovery) var=PHONEREF_LOOP_RECOVERY ;; esac
    mkdir -p "$OUT_LOCAL/ablate-$name"
    env "$var=1" python -m phoneref.cli eval --fresh-seed 7 --eval-count "$EVAL_COUNT" --seeds "$seed" --policy openai \
      --base-url "$BASE_URL" --model "$SERVED" --concurrency "$EVAL_CONCURRENCY" \
      --traces-dir "$OUT_LOCAL/ablate-$name/traces" --out "$OUT_LOCAL/ablate-$name/scorecard.json" \
      > "$OUT_LOCAL/ablate-$name/eval.log" 2>&1 || { log "ablate $name rc!=0"; rc=1; }
  done
  return $rc
}

st_eval_base() { ensure_server base off || return 1; run_evals base "${EVAL_PARTS_BASE:-$EVAL_PARTS}"; }

spec_metrics() {  # DSpark acceptance lines from the vLLM log, if any
  grep -i "SpecDecoding\|acceptance" "$OUT_LOCAL/vllm-v2-$1.log" 2>/dev/null | tail -5 || true
}

st_bench() {
  ensure_prompts || return 1
  if [ "${BENCH_DSPARK_ONLY:-0}" = 1 ] && [ "$BENCH_DSPARK" != 1 ]; then log "BENCH_DSPARK_ONLY=1 with BENCH_DSPARK=0: nothing to run"; return 1; fi
  if [ "${BENCH_DSPARK_ONLY:-0}" != 1 ]; then  # BENCH_DSPARK_ONLY=1: debug a DSpark start without paying for the off pass
    ensure_server v2 off || return 1
    $HELPER bench --base-url "$BASE_URL" --model "$SERVED" --prompts "$PROMPTS" --label v2-dspark-off --out "$OUT_LOCAL/bench_dspark_off.json" || return 1
  fi
  if [ "$BENCH_DSPARK" = 1 ]; then
    if ensure_server v2 on; then  # a DSpark failure must not lose the DSpark-off numbers
      $HELPER bench --base-url "$BASE_URL" --model "$SERVED" --prompts "$PROMPTS" --label v2-dspark-on --out "$OUT_LOCAL/bench_dspark_on.json"
      local brc=$?
      spec_metrics on > "$OUT_LOCAL/dspark_acceptance.txt" || true
      # accuracy check: DSpark must not change the tool call (same 5 prompts as the parity gate)
      $HELPER query --base-url "$BASE_URL" --model "$SERVED" --prompts "$PROMPTS" --out "$OUT_LOCAL/parity_vllm_dspark.json" \
        && [ -s "$OUT_LOCAL/parity_ref.json" -o -n "$(ls /bucket/$BUCKET_OUT_PREFIX/*/parity_ref.json 2>/dev/null | head -1)" ] \
        && { [ -s "$OUT_LOCAL/parity_ref.json" ] || cp "$(ls -t /bucket/$BUCKET_OUT_PREFIX/*/parity_ref.json | head -1)" "$OUT_LOCAL/parity_ref.json"; } \
        && $HELPER compare --ref "$OUT_LOCAL/parity_ref.json" --got "$OUT_LOCAL/parity_vllm_dspark.json" --out "$OUT_LOCAL/parity_dspark.json" || true
      [ $brc -eq 0 ] || return $brc
    else
      log "DSpark-on server failed to start; keeping DSpark-off numbers"; echo "dspark-on failed to start" > "$OUT_LOCAL/dspark_acceptance.txt"
    fi
  fi
}

st_gguf() {  # llama.cpp release tarball (the image has no git/cmake): convert, build llama-completion on CPU, smoke, private upload
  local L="$W/llamacpp" G="$W/gguf" M out
  mkdir -p "$L" "$G"
  curl -fsSL "https://github.com/ggml-org/llama.cpp/archive/refs/tags/$LLAMA_CPP_REF.tar.gz" | tar xz -C "$L" --strip-components=1 || return 1
  python -m pip install -q "$L/gguf-py" cmake sentencepiece || return 1
  M=$(model_dir v2) || return 1
  out="$G/phoneref-inkling-2-mini-v2-nvfp4.gguf"
  python "$L/convert_hf_to_gguf.py" "$M" --outfile "$out" --outtype auto 2>&1 | tee "$OUT_LOCAL/gguf_convert.log"
  [ "${PIPESTATUS[0]}" = 0 ] && [ -s "$out" ] || { log "convert_hf_to_gguf failed (see gguf_convert.log)"; return 1; }
  ls -l "$G" | tee "$OUT_LOCAL/gguf_files.txt"
  (cd "$L" && cmake -B build -G Ninja -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release \
     && cmake --build build -j"$(nproc)" --target llama-completion) > "$OUT_LOCAL/gguf_build.log" 2>&1 || { log "llama.cpp build failed"; tail -20 "$OUT_LOCAL/gguf_build.log"; return 2; }
  timeout 900 "$L/build/bin/llama-completion" -m "$out" -p "The capital of France is" -n 12 --temp 0 -no-cnv -t "$(nproc)" > "$OUT_LOCAL/gguf_smoke.txt" 2>&1
  grep -qi paris "$OUT_LOCAL/gguf_smoke.txt" || { log "GGUF smoke generation did not say Paris; not uploading"; tail -20 "$OUT_LOCAL/gguf_smoke.txt"; return 3; }
  $HELPER upload-repo --repo "$GGUF_REPO" --folder "$G" --message "phoneref v2 merged, llama.cpp $LLAMA_CPP_REF convert (NVFP4 pass-through)"
}

# ------------------------------------------------------------------ main
log "== $RUN_TAG stages=$STAGES parts=$EVAL_PARTS start"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv 2>&1 | tee "$OUT_LOCAL/gpu.txt"
vllm --version 2>&1 | tail -1 | tee "$OUT_LOCAL/vllm_version.txt"
python -m pip install -q peft numpy huggingface_hub >/dev/null 2>&1 || log "pip install of helpers failed (continuing)"
[ -d "$SRC/phoneref" ] || { log "missing $SRC/phoneref: run 'hf_vllm_inkling.py stage' first"; exit 2; }

want lora-upload    && stage_run lora-upload st_lora_upload
want merge          && stage_run merge st_merge
want merged-upload  && stage_run merged-upload st_merged_upload
want parity-ref     && stage_run parity-ref st_parity_ref
want parity         && stage_run parity st_parity
want eval-v2        && stage_run eval-v2 st_eval_v2
want ablate         && stage_run ablate st_ablate
want bench          && stage_run bench st_bench
want eval-base      && stage_run eval-base st_eval_base
want gguf           && stage_run gguf st_gguf

kill "$SYNC_LOOP" 2>/dev/null
log "== done; failed stages: ${FAILED[*]:-none}"
cat "$OUT_LOCAL/stages.tsv" 2>/dev/null
[ ${#FAILED[@]} -eq 0 ]
