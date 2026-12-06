#!/usr/bin/env bash
# Zero-cloud launcher: serve the PhoneRef Qwen3.5-4B SFT GGUF on this Mac with llama.cpp (Metal).
#
#   scripts/mac_local_qwen.sh start  [--quant IQ4_XS|Q4_K_M] [--port 8089] [--dry-run]
#   scripts/mac_local_qwen.sh stop   [--port 8089] [--dry-run]
#   scripts/mac_local_qwen.sh status [--port 8089]
#   scripts/mac_local_qwen.sh env    [--port 8089]       # print the client env only
#
# `start` downloads the GGUF from the private HF repo if it is missing (needs `hf auth login` once; the token
# is never read or printed here), starts llama-server on 127.0.0.1 only, waits until it answers, then prints
# the env to point `phoneref mcp` / `phoneref eval` at it. Nothing leaves the machine except the one-time
# model download. `stop` kills only the server this script started (pidfile + command-line check).
#
# Env (all optional):
#   PHONEREF_MODELS_DIR   default ~/phoneref-models/gguf
#   PHONEREF_GGUF_REPO    default cioran123/phoneref-qwen35-4b-sft-gguf
#   PHONEREF_STATE_DIR    default ~/.cache/phoneref/mac-local-qwen (pidfile + server log)
#   PHONEREF_CTX          default 12288 (tokens)
#   PHONEREF_SERVED_NAME  default phoneref-4b
#   PHONEREF_LOCAL_QUANT  default IQ4_XS
#   PHONEREF_LOCAL_PORT   default 8089
#   LLAMA_SERVER          default llama-server (from `brew install llama.cpp`)
set -u
set -o pipefail

MODELS_DIR="${PHONEREF_MODELS_DIR:-$HOME/phoneref-models/gguf}"
REPO="${PHONEREF_GGUF_REPO:-cioran123/phoneref-qwen35-4b-sft-gguf}"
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
    --quant) shift; QUANT="${1:-}" ;;
    --port) shift; PORT="${1:-}" ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1 (try --help)" >&2; exit 2 ;;
  esac
  shift
done
[ -n "$CMD" ] || { usage >&2; exit 2; }
case "$QUANT" in IQ4_XS|Q4_K_M) ;; *) echo "unsupported --quant '$QUANT' (IQ4_XS or Q4_K_M)" >&2; exit 2 ;; esac
case "$PORT" in ''|*[!0-9]*) echo "invalid --port '$PORT'" >&2; exit 2 ;; esac

FILE="phoneref-qwen35-4b-sft-${QUANT}.gguf"
MODEL="$MODELS_DIR/$FILE"
PIDFILE="$STATE_DIR/server-$PORT.pid"
LOGFILE="$STATE_DIR/server-$PORT.log"

# Print every command in dry-run mode, run it otherwise.
run() {
  if [ "$DRY_RUN" = 1 ]; then printf '+ %s\n' "$*"; else "$@"; fi
}

print_env() {
  cat <<EOF
# point phoneref at the local server (no key needed; the server only listens on $HOST)
export OPENAI_BASE_URL=http://$HOST:$PORT/v1
export OPENAI_MODEL=$NAME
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
  ps -p "$pid" -o command= 2>/dev/null | grep -q -- "llama-server.*--port $PORT"
}

download_model() {
  [ -f "$MODEL" ] && return 0
  echo "model missing: $MODEL -> downloading $REPO/$FILE"
  run mkdir -p "$MODELS_DIR"
  if command -v hf >/dev/null 2>&1; then
    run hf download "$REPO" "$FILE" --local-dir "$MODELS_DIR"
  else
    run uvx --from huggingface_hub hf download "$REPO" "$FILE" --local-dir "$MODELS_DIR"
  fi
}

case "$CMD" in
  env) print_env ;;

  status)
    if pid_alive && pid_is_ours; then
      echo "running pid $(cat "$PIDFILE") on http://$HOST:$PORT ($QUANT, log $LOGFILE)"
    else
      echo "not running (port $PORT)"; exit 1
    fi ;;

  stop)
    if [ "$DRY_RUN" = 1 ]; then
      echo "+ kill \$(cat $PIDFILE)   # only if its command line is llama-server ... --port $PORT"
      echo "+ rm -f $PIDFILE"
      exit 0
    fi
    if ! pid_alive; then rm -f "$PIDFILE"; echo "not running (port $PORT)"; exit 0; fi
    if ! pid_is_ours; then
      rm -f "$PIDFILE"; echo "pidfile pointed at a different process; left it alone"; exit 0
    fi
    pid="$(cat "$PIDFILE")"
    kill "$pid" 2>/dev/null
    for _ in $(seq 1 20); do kill -0 "$pid" 2>/dev/null || break; sleep 0.5; done
    kill -0 "$pid" 2>/dev/null && kill -9 "$pid" 2>/dev/null
    rm -f "$PIDFILE"; echo "stopped llama-server pid $pid" ;;

  start)
    if [ "$DRY_RUN" != 1 ] && ! command -v "$LLAMA_SERVER" >/dev/null 2>&1; then
      echo "llama-server not found. Install it: brew install llama.cpp" >&2; exit 3
    fi
    if [ "$DRY_RUN" != 1 ] && pid_alive && pid_is_ours; then
      echo "already running (pid $(cat "$PIDFILE"))"; print_env; exit 0
    fi
    download_model || { echo "download failed (hf auth login?)" >&2; exit 4; }
    run mkdir -p "$STATE_DIR"
    # Thinking OFF (the adapter was trained that way), q8 KV cache, one slot, loopback only.
    SERVER=("$LLAMA_SERVER" -m "$MODEL" --alias "$NAME" -ngl 99 -ctk q8_0 -ctv q8_0 -fa on -c "$CTX" -np 1
            --jinja --reasoning off --cache-reuse 256 --host "$HOST" --port "$PORT")
    if [ "$DRY_RUN" = 1 ]; then
      printf '+ %s > %s 2>&1 &\n' "${SERVER[*]}" "$LOGFILE"
      echo "+ wait for http://$HOST:$PORT/health"
      print_env
      exit 0
    fi
    "${SERVER[@]}" > "$LOGFILE" 2>&1 &
    pid=$!
    echo "$pid" > "$PIDFILE"
    for _ in $(seq 1 240); do
      if curl -sf "http://$HOST:$PORT/health" >/dev/null 2>&1; then
        echo "llama-server up: pid $pid, $QUANT, http://$HOST:$PORT (log $LOGFILE)"
        print_env; exit 0
      fi
      kill -0 "$pid" 2>/dev/null || { echo "llama-server exited early; see $LOGFILE" >&2; rm -f "$PIDFILE"; exit 5; }
      sleep 0.5
    done
    echo "timed out waiting for the server; see $LOGFILE" >&2
    kill "$pid" 2>/dev/null; rm -f "$PIDFILE"; exit 6 ;;
esac
