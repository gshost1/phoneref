#!/usr/bin/env bash
# Expose `phoneref mcp` to a remote MCP client (Grok Bot, custom connectors) through Cloudflare.
#
# Usage (Mac, repo root):
#   export PHONEREF_MCP_TOKEN=$(openssl rand -hex 32)      # bearer token the client must send
#   export CLOUDFLARE_TUNNEL_TOKEN=...                      # named tunnel `phoneref` (dashboard token)
#   scripts/mcp_tunnel.sh [--quick] [--port 8787] [-- <extra `phoneref mcp` args, e.g. --backend ios --policy openai ...>]
#
# Default: named tunnel; the public hostname (phoneref.etiage.dev -> http://localhost:8787) is configured on
# the tunnel in the Cloudflare dashboard, this script only runs the connector. Public URL:
# https://${PHONEREF_PUBLIC_HOSTNAME:-phoneref.etiage.dev}/mcp
# --quick: no Cloudflare account needed; a throwaway https://<random>.trycloudflare.com URL (fallback/testing).
#
# The server binds 127.0.0.1 only. Neither token is printed or put on a command line (both go through env).
# Ctrl-C stops the server and the tunnel. Logs: runs/mcp/tunnel-server.log, runs/mcp/tunnel-cloudflared.log.
set -euo pipefail

quick=0
port=8787
extra=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --quick) quick=1; shift ;;
    --port) port="$2"; shift 2 ;;
    --) shift; extra=("$@"); break ;;
    -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1 (see --help)" >&2; exit 2 ;;
  esac
done

if [[ -z "${PHONEREF_MCP_TOKEN:-}" ]]; then
  echo "refusing to start: PHONEREF_MCP_TOKEN is not set (export PHONEREF_MCP_TOKEN=\$(openssl rand -hex 32))" >&2
  exit 1
fi
if [[ ${#PHONEREF_MCP_TOKEN} -lt 32 ]]; then
  echo "refusing to start: PHONEREF_MCP_TOKEN is ${#PHONEREF_MCP_TOKEN} chars; use at least 32" >&2
  exit 1
fi
if [[ $quick -eq 0 && -z "${CLOUDFLARE_TUNNEL_TOKEN:-}" ]]; then
  echo "refusing to start: CLOUDFLARE_TUNNEL_TOKEN is not set (named tunnel). Use --quick for a trycloudflare URL." >&2
  exit 1
fi

CLOUDFLARED="${CLOUDFLARED:-$(command -v cloudflared || echo /opt/homebrew/bin/cloudflared)}"
PYTHON="${PYTHON:-python3}"
root="$(cd "$(dirname "$0")/.." && pwd)"
logdir="$root/runs/mcp"
mkdir -p "$logdir"
server_log="$logdir/tunnel-server.log"
cf_log="$logdir/tunnel-cloudflared.log"
: > "$cf_log"

if curl -fsS -o /dev/null "http://127.0.0.1:$port/health" 2>/dev/null; then
  echo "port $port is already serving; stop that server first" >&2
  exit 1
fi

pids=()
cleanup() {
  for p in "${pids[@]:-}"; do [[ -n "$p" ]] && kill "$p" 2>/dev/null || true; done
  wait 2>/dev/null || true
  echo "stopped server and tunnel"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

echo "token length: ${#PHONEREF_MCP_TOKEN}"
(cd "$root" && PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}" exec "$PYTHON" -m phoneref.cli mcp \
  --host 127.0.0.1 --port "$port" --token-env PHONEREF_MCP_TOKEN ${extra[@]+"${extra[@]}"}) >"$server_log" 2>&1 &
pids+=($!)

for _ in $(seq 1 50); do
  curl -fsS -o /dev/null "http://127.0.0.1:$port/health" 2>/dev/null && break
  sleep 0.2
done
curl -fsS -o /dev/null "http://127.0.0.1:$port/health" || { echo "server did not start; see $server_log" >&2; exit 1; }
echo "server up on http://127.0.0.1:$port/mcp"

if [[ $quick -eq 1 ]]; then
  "$CLOUDFLARED" tunnel --no-autoupdate --url "http://127.0.0.1:$port" >"$cf_log" 2>&1 &
  pids+=($!)
  url=""
  for _ in $(seq 1 150); do
    url="$(grep -Eo 'https://[a-z0-9-]+\.trycloudflare\.com' "$cf_log" | head -1 || true)"
    [[ -n "$url" ]] && grep -q "Registered tunnel connection" "$cf_log" && break
    sleep 0.2
  done
  [[ -n "$url" ]] || { echo "no trycloudflare URL; see $cf_log" >&2; exit 1; }
  public="$url/mcp"
else
  TUNNEL_TOKEN="$CLOUDFLARE_TUNNEL_TOKEN" "$CLOUDFLARED" tunnel --no-autoupdate run >"$cf_log" 2>&1 &
  pids+=($!)
  for _ in $(seq 1 150); do
    grep -q "Registered tunnel connection" "$cf_log" && break
    sleep 0.2
  done
  grep -q "Registered tunnel connection" "$cf_log" || { echo "tunnel did not connect; see $cf_log" >&2; exit 1; }
  public="https://${PHONEREF_PUBLIC_HOSTNAME:-phoneref.etiage.dev}/mcp"
fi

echo "PUBLIC_URL=$public"
echo "client config: URL $public, header Authorization: Bearer <PHONEREF_MCP_TOKEN>"
# Run until Ctrl-C or until either process dies (bash 3.2 on macOS has no `wait -n`).
while kill -0 "${pids[0]}" 2>/dev/null && kill -0 "${pids[1]}" 2>/dev/null; do sleep 1; done
echo "server or tunnel exited; see $server_log and $cf_log" >&2
exit 1
