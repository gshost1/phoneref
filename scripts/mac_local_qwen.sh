#!/usr/bin/env bash
# Zero-cloud launcher: serve the PhoneRef Qwen3.5-4B SFT on this Mac (Apple Silicon, 8 GB is enough).
# Default runtime is MLX 4-bit (2.2 GB; fastest decode and the smallest memory footprint in our 8 GB M2 tests);
# `--runtime llama` serves the GGUF with llama.cpp (Metal) instead.
#
#   scripts/mac_local_qwen.sh start  [--runtime mlx|llama] [--quant IQ4_XS|Q4_K_M] [--port 8089] [--dry-run]
#   scripts/mac_local_qwen.sh stop   [--port 8089] [--dry-run]
#   scripts/mac_local_qwen.sh status [--port 8089]
#   scripts/mac_local_qwen.sh env    [--port 8089]       # print the client env only
#
# `start` downloads the model from the private HF repo if it is missing (needs `hf auth login` once; the token
# is never read or printed here), starts the server on 127.0.0.1 only, waits until it answers, then prints
# the env to point `phoneref mcp` / `phoneref eval` at it. Nothing leaves the machine except the one-time
# model download (and, for MLX, a one-time `pip install mlx-lm` into a private venv). `stop` kills only the
# server this script started (pidfile + command-line check).
#
# MLX notes: mlx_lm.server only answers to the model name `default_model` (the script prints it), and a larger
# prompt cache hit a Metal out-of-memory error on an 8 GB M2, so the cache is capped at 600 MB.
#
# Env (all optional):
#   PHONEREF_RUNTIME      mlx (default) or llama
#   PHONEREF_MODELS_DIR   default ~/phoneref-models/gguf (llama)
#   PHONEREF_GGUF_REPO    default cioran123/phoneref-qwen35-4b-sft-gguf
#   PHONEREF_MLX_DIR      default ~/phoneref-models/mlx-4bit (mlx)
#   PHONEREF_MLX_REPO     default cioran123/phoneref-qwen35-4b-sft-mlx
#   PHONEREF_MLX_VENV     default ~/phoneref-models/mlxenv (created with uv if missing)
#   PHONEREF_STATE_DIR    default ~/.cache/phoneref/mac-local-qwen (pidfile + server log)
#   PHONEREF_CTX          default 12288 (tokens)
#   PHONEREF_SERVED_NAME  llama only, default phoneref-4b
#   PHONEREF_LOCAL_QUANT  default IQ4_XS
#   PHONEREF_LOCAL_PORT   default 8089
#   LLAMA_SERVER          default llama-server (from `brew install llama.cpp`)
set -u
set -o pipefail

RUNTIME="${PHONEREF_RUNTIME:-}"
MODELS_DIR="${PHONEREF_MODELS_DIR:-$HOME/phoneref-models/gguf}"
REPO="${PHONEREF_GGUF_REPO:-cioran123/phoneref-qwen35-4b-sft-gguf}"
MLX_DIR="${PHONEREF_MLX_DIR:-$HOME/phoneref-models/mlx-4bit}"
MLX_REPO="${PHONEREF_MLX_REPO:-cioran123/phoneref-qwen35-4b-sft-mlx}"
MLX_VENV="${PHONEREF_MLX_VENV:-$HOME/phoneref-models/mlxenv}"
STATE_DIR="${PHONEREF_STATE_DIR:-$HOME/.cache/phoneref/mac-local-qwen}"
CTX="${PHONEREF_CTX:-12288}"
NAME="${PHONEREF_SERVED_NAME:-phoneref-4b}"
QUANT="${PHONEREF_LOCAL_QUANT:-IQ4_XS}"
PORT="${PHONEREF_LOCAL_PORT:-8089}"
LLAMA_SERVER="${LLAMA_SERVER:-llama-server}"
HOST=127.0.0.1
DRY_RUN=0
CMD=""

usage() { sed -n '2,/^set -u/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }

while [ $# -gt 0 ]; do
  case "$1" in
    start|stop|status|env) CMD="$1" ;;
    --dry-run) DRY_RUN=1 ;;
    --runtime) shift; RUNTIME="${1:-}"; [ -n "$RUNTIME" ] || RUNTIME=bad ;;
    --quant) shift; QUANT="${1:-}" ;;
    --port) shift; PORT="${1:-}" ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1 (try --help)" >&2; exit 2 ;;
  esac
  shift
done
[ -n "$CMD" ] || { usage >&2; exit 2; }
# env/status/stop follow whatever `start` launched on this port unless --runtime/PHONEREF_RUNTIME says otherwise.
if [ -z "$RUNTIME" ]; then
  RUNTIME="$(cat "$STATE_DIR/server-$PORT.runtime" 2>/dev/null || true)"
  [ -n "$RUNTIME" ] || RUNTIME=mlx
fi
case "$RUNTIME" in mlx|llama) ;; *) echo "unsupported --runtime '$RUNTIME' (mlx or llama)" >&2; exit 2 ;; esac
case "$QUANT" in IQ4_XS|Q4_K_M) ;; *) echo "unsupported --quant '$QUANT' (IQ4_XS or Q4_K_M)" >&2; exit 2 ;; esac
case "$PORT" in ''|*[!0-9]*) echo "invalid --port '$PORT'" >&2; exit 2 ;; esac
{ [ "$PORT" -ge 1 ] && [ "$PORT" -le 65535 ]; } || { echo "invalid --port '$PORT' (1-65535)" >&2; exit 2; }

FILE="phoneref-qwen35-4b-sft-${QUANT}.gguf"
MODEL="$MODELS_DIR/$FILE"
[ "$RUNTIME" = mlx ] && SERVED="default_model" || SERVED="$NAME"
PIDFILE="$STATE_DIR/server-$PORT.pid"
RUNFILE="$STATE_DIR/server-$PORT.runtime"
LOGFILE="$STATE_DIR/server-$PORT.log"

# Print every command in dry-run mode, run it otherwise.
run() {
  if [ "$DRY_RUN" = 1 ]; then printf '+'; printf ' %q' "$@"; printf '\n'; else "$@"; fi
}

print_env() {
  cat <<EOF
# point phoneref at the local server (no key needed; the server only listens on $HOST)
export OPENAI_BASE_URL=http://$HOST:$PORT/v1
export OPENAI_MODEL=$SERVED
export OPENAI_API_KEY=local
# examples:
#   phoneref mcp --base-url \$OPENAI_BASE_URL --model \$OPENAI_MODEL --api-key-env OPENAI_API_KEY
#   phoneref eval --policy openai --base-url \$OPENAI_BASE_URL --model \$OPENAI_MODEL --concurrency 1
EOF
}

pid_alive() { [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; }

# True only if the pid really is a llama-server listening for our port (never kill a recycled pid).
pid_is_ours() {
  local pid; pid="$(cat "$PIDFILE" 2>/dev/null)" || return 1
  ps -p "$pid" -o command= 2>/dev/null | grep -Eq -- "(llama-server|mlx_lm).*--port $PORT( |$)"
}

download_model() {
  if [ "$RUNTIME" = mlx ]; then
    [ -f "$MLX_DIR/model.safetensors" ] && return 0
    echo "model missing: $MLX_DIR -> downloading $MLX_REPO"
    run mkdir -p "$MLX_DIR"
    hf_cmd download "$MLX_REPO" --local-dir "$MLX_DIR"
  else
    [ -f "$MODEL" ] && return 0
    echo "model missing: $MODEL -> downloading $REPO/$FILE"
    run mkdir -p "$MODELS_DIR"
    hf_cmd download "$REPO" "$FILE" --local-dir "$MODELS_DIR"
  fi
}

hf_cmd() {
  if command -v hf >/dev/null 2>&1; then run hf "$@"; else run uvx --from huggingface_hub hf "$@"; fi
}

ensure_mlx_venv() {
  [ -x "$MLX_VENV/bin/mlx_lm.server" ] && return 0
  # --clear: a half-finished venv from an interrupted install must not block the retry.
  run uv venv --clear "$MLX_VENV" --python 3.12
  run uv pip install --python "$MLX_VENV/bin/python" mlx-lm
}

case "$CMD" in
  env) print_env ;;

  status)
    if pid_alive && pid_is_ours; then
      echo "running pid $(cat "$PIDFILE") on http://$HOST:$PORT (log $LOGFILE)"
    else
      echo "not running (port $PORT)"; exit 1
    fi ;;

  stop)
    if [ "$DRY_RUN" = 1 ]; then
      echo "+ kill \$(cat $PIDFILE)   # only if its command line is llama-server or mlx_lm ... --port $PORT"
      echo "+ rm -f $PIDFILE"
      exit 0
    fi
    if ! pid_alive; then rm -f "$PIDFILE" "$RUNFILE"; echo "not running (port $PORT)"; exit 0; fi
    if ! pid_is_ours; then
      rm -f "$PIDFILE" "$RUNFILE"; echo "pidfile pointed at a different process; left it alone"; exit 0
    fi
    pid="$(cat "$PIDFILE")"
    kill "$pid" 2>/dev/null
    for _ in $(seq 1 20); do kill -0 "$pid" 2>/dev/null || break; sleep 0.5; done
    kill -0 "$pid" 2>/dev/null && kill -9 "$pid" 2>/dev/null
    rm -f "$PIDFILE" "$RUNFILE"; echo "stopped server pid $pid" ;;

  start)
    if [ "$RUNTIME" = llama ] && [ "$DRY_RUN" != 1 ] && ! command -v "$LLAMA_SERVER" >/dev/null 2>&1; then
      echo "llama-server not found. Install it: brew install llama.cpp" >&2; exit 3
    fi
    if [ "$DRY_RUN" != 1 ] && pid_alive && pid_is_ours; then
      echo "already running (pid $(cat "$PIDFILE"))"; print_env; exit 0
    fi
    download_model || { echo "download failed (hf auth login?)" >&2; exit 4; }
    if [ "$RUNTIME" = mlx ]; then
      ensure_mlx_venv || { echo "could not set up the mlx-lm venv (needs uv)" >&2; exit 3; }
      # Thinking OFF (the adapter was trained that way). Small prompt cache: a bigger one ran out of Metal memory on 8 GB.
      SERVER=("$MLX_VENV/bin/mlx_lm.server" --model "$MLX_DIR" --host "$HOST" --port "$PORT"
              --chat-template-args '{"enable_thinking": false}' --prompt-cache-bytes 600000000 --prefill-step-size 512)
      HEALTH="/v1/models"
    else
      # Thinking OFF, q8 KV cache, one slot, loopback only.
      SERVER=("$LLAMA_SERVER" -m "$MODEL" --alias "$NAME" -ngl 99 -ctk q8_0 -ctv q8_0 -fa on -c "$CTX" -np 1
              --jinja --reasoning off --cache-reuse 256 --host "$HOST" --port "$PORT")
      HEALTH="/health"
    fi
    run mkdir -p "$STATE_DIR"
    if [ "$DRY_RUN" = 1 ]; then
      printf '+'; printf ' %q' "${SERVER[@]}"; printf ' > %s 2>&1 &\n' "$LOGFILE"
      echo "+ wait for http://$HOST:$PORT$HEALTH"
      print_env
      exit 0
    fi
    if curl -s -o /dev/null "http://$HOST:$PORT/" 2>/dev/null; then
      echo "port $PORT is already in use by something else; pick another --port" >&2; exit 7
    fi
    nohup "${SERVER[@]}" > "$LOGFILE" 2>&1 &
    pid=$!
    echo "$pid" > "$PIDFILE"
    echo "$RUNTIME" > "$RUNFILE"
    for _ in $(seq 1 240); do
      kill -0 "$pid" 2>/dev/null || { echo "server exited early; see $LOGFILE" >&2; rm -f "$PIDFILE" "$RUNFILE"; exit 5; }
      if curl -sf "http://$HOST:$PORT$HEALTH" >/dev/null 2>&1; then
        echo "$RUNTIME server up: pid $pid, http://$HOST:$PORT (log $LOGFILE)"
        print_env; exit 0
      fi
      sleep 0.5
    done
    echo "timed out waiting for the server; see $LOGFILE" >&2
    kill "$pid" 2>/dev/null; rm -f "$PIDFILE" "$RUNFILE"; exit 6 ;;
esac
