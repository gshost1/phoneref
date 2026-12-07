#!/usr/bin/env bash
# White Circle prep for phoneref Offline GRPO: validate policies, build a deterministic smoke sample, create the
# policies, score the sample with `halo run score-offline-grpo`, blend with the simulator reward, render the recipes.
#
#   scripts/run_whitecircle_prep.sh                      # --dry-run (default): validates + builds the sample, prints every command, touches no API
#   scripts/run_whitecircle_prep.sh --live --environment-id <id>   # creates policies and scores the sample (spends White Circle Events)
#
# Options:
#   --dry-run | --live        default --dry-run
#   --key-file PATH           relative paths resolve against the caller's cwd; default ~/.config/phoneref/whitecircle.key (used when WHITECIRCLE_API_KEY is unset)
#   --environment-id ID       default $WHITECIRCLE_ENVIRONMENT_ID (required for --live)
#   --region us|eu            default: eu for a wceu- key, else us
#   --out-dir DIR             relative paths resolve against the caller's cwd; default runs/whitecircle-prep (in the repo, gitignored)
#   --rows N                  smoke rows, 1..10, default 8 (4 completions each)
#   --merge-terms             one combined `policy` reward term instead of safety + grounding (half the Events)
#   --model-profile NAME      inkling-2-mini (default) | qwen3.5-4b
#
# Python: $PYTHON, else .venv/bin/python, python3.12, python3.11, python3.10, python3: the first that is >= 3.10 (macOS python3 3.9 is too old).
# Needs `halo` on PATH (the Halo training image or `uv pip install -e '.[whitecircle]'` from a Halo checkout) for --live; override with HALO_BIN.
# The API key is read into a shell variable and handed to `halo` through its environment only; it is never echoed, logged or written.
set -euo pipefail
set +x

MODE=dry-run
KEY_FILE="${HOME}/.config/phoneref/whitecircle.key"
ENV_ID="${WHITECIRCLE_ENVIRONMENT_ID:-}"
REGION=""
OUT_DIR="runs/whitecircle-prep"
ROWS=8
MERGE=0
PROFILE=inkling-2-mini
HALO_BIN="${HALO_BIN:-halo}"

die() { echo "error: $*" >&2; exit 1; }
# user-given paths are made absolute against the caller's cwd now, before the `cd` to the repo root below
abs_path() { case "$1" in /*) printf '%s' "$1" ;; *) printf '%s/%s' "$PWD" "$1" ;; esac; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) MODE=dry-run ;;
    --live) MODE=live ;;
    --key-file) KEY_FILE="$(abs_path "${2:?--key-file needs a path}")"; shift ;;
    --environment-id) ENV_ID="${2:?--environment-id needs a value}"; shift ;;
    --region) REGION="${2:?--region needs us or eu}"; shift ;;
    --out-dir) OUT_DIR="$(abs_path "${2:?--out-dir needs a path}")"; shift ;;
    --rows) ROWS="${2:?--rows needs a number}"; shift ;;
    --merge-terms) MERGE=1 ;;
    --model-profile) PROFILE="${2:?--model-profile needs a name}"; shift ;;
    -h|--help) sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown option: $1 (see --help)" ;;
  esac
  shift
done

cd "$(dirname "${BASH_SOURCE[0]}")/.."
py_ok() { "$1" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; }
PY=""
if [[ -n "${PYTHON:-}" ]]; then
  py_ok "$PYTHON" || die "\$PYTHON='$PYTHON' is missing or older than Python 3.10"
  PY="$PYTHON"
else
  for cand in .venv/bin/python python3.12 python3.11 python3.10 python3; do
    if command -v "$cand" >/dev/null 2>&1 && py_ok "$cand"; then PY="$cand"; break; fi
  done
  [[ -n "$PY" ]] || die "no Python >= 3.10 found (tried .venv/bin/python, python3.12/3.11/3.10, python3); set PYTHON=/path/to/python3.10+"
fi
MOD=(-m phoneref.whitecircle_offline)
POLICIES=recipes/whitecircle_policies.json
RECIPE=recipes/phoneref-offline-grpo-whitecircle.yaml
[[ "$ROWS" =~ ^([1-9]|10)$ ]] || die "--rows must be 1..10"
[[ -z "$REGION" || "$REGION" == us || "$REGION" == eu ]] || die "--region must be us or eu"

# --- key (never printed) -------------------------------------------------------------------------------------------
KEY="${WHITECIRCLE_API_KEY:-}"
KEY_SOURCE="env"
if [[ -z "$KEY" && -r "$KEY_FILE" ]]; then
  perms="$(stat -c '%a' "$KEY_FILE" 2>/dev/null || stat -f '%Lp' "$KEY_FILE" 2>/dev/null || echo '')"
  if [[ -n "$perms" && "${perms: -2}" != "00" ]]; then
    echo "warning: $KEY_FILE is readable by group/others (mode $perms); run: chmod 600 \"$KEY_FILE\"" >&2
  fi
  KEY="$(tr -d '[:space:]' < "$KEY_FILE")"
  KEY_SOURCE="file"
fi
if [[ -z "$KEY" ]]; then KEY_SOURCE=missing; fi
if [[ -z "$REGION" ]]; then
  case "$KEY" in wceu-*) REGION=eu ;; *) REGION=us ;; esac
fi
echo "mode: $MODE | key: $KEY_SOURCE | region: $REGION | out: $OUT_DIR | profile: $PROFILE"
if [[ "$MODE" == live ]]; then
  [[ -n "$KEY" ]] || die "no API key: set WHITECIRCLE_API_KEY or put it in $KEY_FILE (chmod 600)"
  [[ -n "$ENV_ID" ]] || die "--live needs --environment-id (or WHITECIRCLE_ENVIRONMENT_ID)"
  command -v "$HALO_BIN" >/dev/null || die "'$HALO_BIN' not found on PATH (run inside the Halo image, or set HALO_BIN)"
fi
ENV_SHOWN="${ENV_ID:-<environment-id>}"

# --- 1. validate policies ------------------------------------------------------------------------------------------
echo "== 1/6 validate $POLICIES"
"$PY" "${MOD[@]}" validate "$POLICIES"

# --- 2. deterministic smoke sample ---------------------------------------------------------------------------------
mkdir -p "$OUT_DIR"
SMOKE="$OUT_DIR/smoke_rows.jsonl"
echo "== 2/6 smoke sample"
"$PY" "${MOD[@]}" build --smoke-sample --rows "$ROWS" --out "$SMOKE"
"$PY" - "$SMOKE" "$MERGE" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
terms = 1 if sys.argv[2] == "1" else 2
events = sum(len(r["prompt"]) + len(c) for r in rows for c in r["completions"])
print(f"events per term: {events}; with {terms} term(s): {events * terms}; at 10 Events/sec (US docs; the live API header said 350, retries are paced): ~{events * terms / 10 / 60:.1f} min")
PY

# --- commands ------------------------------------------------------------------------------------------------------
REGION_ARGS=(--region "$REGION")
create_cmd=("$HALO_BIN" run create-whitecircle-policies --environment-id "$ENV_SHOWN" --policies "$POLICIES" "${REGION_ARGS[@]}")
score_cmd=("$HALO_BIN" run score-offline-grpo "$OUT_DIR/recipe.scoring.yaml" --input "$SMOKE" --output "$OUT_DIR/smoke_wc.jsonl")
patch_cmd=("$PY" "${MOD[@]}" patch "$RECIPE" --environment-id "$ENV_SHOWN" --region "$REGION" --policy-ids "$OUT_DIR/policy_ids.json"
           --out "$OUT_DIR/recipe.scoring.yaml" --train-out "$OUT_DIR/recipe.train.yaml" --model-profile "$PROFILE")
[[ "$MERGE" == 1 ]] && patch_cmd+=(--merge-terms)
blend_cmd=("$PY" "${MOD[@]}" blend --wc "$OUT_DIR/smoke_wc.jsonl" --sim "$SMOKE" --out "$OUT_DIR/smoke_final.jsonl")

if [[ "$MODE" == dry-run ]]; then
  echo "== dry run: nothing below is executed (the key is shown as <redacted>)"
  echo "3. ${create_cmd[*]} --dry-run          # read-only plan of what would change in the environment"
  echo "4. ${create_cmd[*]}                    # creates policies; output has the rewards block with the ids"
  echo "   $PY ${MOD[*]} parse $OUT_DIR/create_policies.out --out $OUT_DIR/policy_ids.json"
  echo "5. ${patch_cmd[*]}"
  echo "6. WHITECIRCLE_API_KEY=<redacted> ${score_cmd[*]}"
  echo "   ${blend_cmd[*]}"
  echo "then train: torchrun --nproc_per_node=1 scripts/training/grpo/offline.py $OUT_DIR/recipe.train.yaml   # after pointing 'dataset:' at the final jsonl"
  exit 0
fi

# --- 3-4. policies -------------------------------------------------------------------------------------------------
create_cmd=("$HALO_BIN" run create-whitecircle-policies --environment-id "$ENV_ID" --policies "$POLICIES" "${REGION_ARGS[@]}")
echo "== 3/6 create-whitecircle-policies --dry-run (read-only)"
WHITECIRCLE_API_KEY="$KEY" "${create_cmd[@]}" --dry-run
echo "== 4/6 create-whitecircle-policies"
WHITECIRCLE_API_KEY="$KEY" "${create_cmd[@]}" | tee "$OUT_DIR/create_policies.out"
"$PY" "${MOD[@]}" parse "$OUT_DIR/create_policies.out" --out "$OUT_DIR/policy_ids.json"

# --- 5. render recipes ---------------------------------------------------------------------------------------------
echo "== 5/6 render recipes"
patch_cmd=("$PY" "${MOD[@]}" patch "$RECIPE" --environment-id "$ENV_ID" --region "$REGION" --policy-ids "$OUT_DIR/policy_ids.json"
           --out "$OUT_DIR/recipe.scoring.yaml" --train-out "$OUT_DIR/recipe.train.yaml" --model-profile "$PROFILE")
[[ "$MERGE" == 1 ]] && patch_cmd+=(--merge-terms)
"${patch_cmd[@]}"

# --- 6. score + blend ----------------------------------------------------------------------------------------------
echo "== 6/6 score-offline-grpo on the smoke sample, then blend"
WHITECIRCLE_API_KEY="$KEY" "${score_cmd[@]}"
"${blend_cmd[@]}"
echo "done: $OUT_DIR/smoke_final.jsonl (training rows), $OUT_DIR/recipe.train.yaml (training config)"
