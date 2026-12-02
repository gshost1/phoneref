#!/usr/bin/env bash
# Create (or rotate) the bearer token for the Modal eval endpoint. The token is written to
# ~/.config/phoneref/serve_token (mode 600) and to the Modal secret `phoneref-serve`; it is never printed.
set -euo pipefail
dir="$HOME/.config/phoneref"
mkdir -p "$dir" && chmod 700 "$dir"
umask 077
openssl rand -hex 24 > "$dir/serve_token"
modal secret create --force phoneref-serve PHONEREF_SERVE_TOKEN="$(cat "$dir/serve_token")" >/dev/null
echo "phoneref-serve secret set; token in $dir/serve_token"
