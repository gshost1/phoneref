#!/usr/bin/env bash
# One-command Linux clean-room eval for phoneref against any OpenAI-compatible endpoint.
#
#   BASE_URL=http://127.0.0.1:8000/v1 MODEL=phoneref-v2 OPENAI_API_KEY=dummy scripts/eval_all.sh
#   scripts/eval_all.sh --dry-run          # print the commands only, run nothing
#
# Steps (each writes a JSON scorecard into $OUT_DIR; one failing step does not stop the others,
# the exit code is non-zero if any step failed):
#   1. bfcl            phoneref bench bfcl    -> bfcl.json          (regression check)
#   2. ifeval          phoneref bench ifeval  -> ifeval.json        (regression check; needs `uv` for lm-eval)
#   3. phoneref_seeds  phoneref eval, 3 seeds (101/202/303) on generated fresh-seed tasks
#   4. phoneref_unseen phoneref eval on a second, different fresh seed (items never used by step 3)
#   5. regrade         scripts/replay_eval_traces.py re-grades the traces of step 3 offline (determinism check)
#   6. real_ios        the 30 real-iPhone traces in data/real_ios/traces/. Needs scripts/replay_real_ios_traces.py;
#                      until that exists this step is a marked STUB that only prints how to run it.
#   (AndroidControl is optional: set ANDROID_CONTROL=/path/test.jsonl to add it to step 3.)
#
# Env (all optional except BASE_URL/MODEL for a real run):
#   BASE_URL MODEL API_KEY_ENV(OPENAI_API_KEY)  endpoint; the key itself is read from $API_KEY_ENV by the runners
#   OUT_DIR            default eval/clean-room-<UTC timestamp>
#   SEEDS              default 101,202,303
#   FRESH_SEED         default 7 (task seed = FRESH_SEED + seed, as in the published scorecards)
#   UNSEEN_FRESH_SEED  default 20261213
#   EVAL_COUNT         default 50 (fresh tasks per seed)
#   MAX_STEPS          default 25
#   CONCURRENCY        passed as --concurrency only if phoneref.eval_runner supports it (checked via --help)
#   BENCH_WORKERS      default 1 (bfcl/ifeval parallel requests; single-GPU servers want 1)
#   BENCH_LIMIT        optional --limit for bfcl/ifeval (smoke runs)
#   REASONING_EFFORT   if set (even empty), passed as --reasoning-effort (hosted APIs: set to the empty string)
#   EXTRA_BODY         JSON merged into every request (e.g. OpenRouter reasoning off)
#   ANDROID_CONTROL    optional AndroidControl test JSONL
#   PY                 python interpreter, default python3
#   SKIP               comma list of step names to skip (e.g. SKIP=bfcl,ifeval)
set -u
set -o pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Resolve caller-relative paths before we cd into the repo root.
abspath() { case "$1" in /*) printf '%s' "$1" ;; *) printf '%s/%s' "$PWD" "$1" ;; esac; }
[ -n "${OUT_DIR:-}" ] && OUT_DIR="$(abspath "$OUT_DIR")"
[ -n "${ANDROID_CONTROL:-}" ] && ANDROID_CONTROL="$(abspath "$ANDROID_CONTROL")"
cd "$ROOT" || exit 2
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

DRY_RUN=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    -h|--help) sed -n '2,/^set -u/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown argument: $arg (try --help)" >&2; exit 2 ;;
  esac
done

PY="${PY:-python3}"
BASE_URL="${BASE_URL:-}"
MODEL="${MODEL:-}"
API_KEY_ENV="${API_KEY_ENV:-OPENAI_API_KEY}"
SEEDS="${SEEDS:-101,202,303}"
FRESH_SEED="${FRESH_SEED:-7}"
UNSEEN_FRESH_SEED="${UNSEEN_FRESH_SEED:-20261213}"
EVAL_COUNT="${EVAL_COUNT:-50}"
MAX_STEPS="${MAX_STEPS:-25}"
BENCH_WORKERS="${BENCH_WORKERS:-1}"
SKIP="${SKIP:-}"
OUT_DIR="${OUT_DIR:-eval/clean-room-$(date -u +%Y%m%dT%H%M%SZ)}"

if [ "$DRY_RUN" = 1 ]; then
  BASE_URL="${BASE_URL:-http://127.0.0.1:8000/v1}"
  MODEL="${MODEL:-MODEL_NAME}"
elif [ -z "$BASE_URL" ] || [ -z "$MODEL" ]; then
  echo "BASE_URL and MODEL are required (OpenAI-compatible endpoint). Use --dry-run to preview." >&2
  exit 2
fi

# Optional --concurrency: only when the runner advertises it (PR #42 adds it).
CONC_ARGS=()
if [ -n "${CONCURRENCY:-}" ]; then
  RUNNER_HELP="$("$PY" -m phoneref.eval_runner --help 2>/dev/null || true)"
  if [ "$DRY_RUN" = 1 ] || [[ "$RUNNER_HELP" == *"--concurrency"* ]]; then
    CONC_ARGS=(--concurrency "$CONCURRENCY")
  else
    echo "note: phoneref.eval_runner has no --concurrency yet; ignoring CONCURRENCY=$CONCURRENCY" >&2
  fi
fi

COMMON=(--policy openai --base-url "$BASE_URL" --model "$MODEL" --api-key-env "$API_KEY_ENV" --max-steps "$MAX_STEPS")
BENCH_COMMON=(--base-url "$BASE_URL" --model "$MODEL" --api-key-env "$API_KEY_ENV" --workers "$BENCH_WORKERS")
if [ "${REASONING_EFFORT+set}" = set ]; then
  COMMON+=(--reasoning-effort "$REASONING_EFFORT")
  BENCH_COMMON+=(--reasoning-effort "$REASONING_EFFORT")
fi
if [ -n "${EXTRA_BODY:-}" ]; then
  COMMON+=(--extra-body "$EXTRA_BODY")
  BENCH_COMMON+=(--extra-body "$EXTRA_BODY")
fi
[ -n "${BENCH_LIMIT:-}" ] && BENCH_COMMON+=(--limit "$BENCH_LIMIT")

FAILED=()
STEPS_RUN=()

show() {
  printf '+'
  local a
  for a in "$@"; do
    if [[ "$a" =~ ^[A-Za-z0-9_@%+=:,./-]+$ ]]; then printf ' %s' "$a"; else printf ' %q' "$a"; fi
  done
  printf '\n'
}

# step NAME CMD...  — print the command, run it unless --dry-run, record failures.
step() {
  local name="$1"; shift
  case ",$SKIP," in *",$name,"*) echo "== $name: skipped (SKIP)"; return 0 ;; esac
  echo "== $name"
  STEPS_RUN+=("$name")
  show "$@"
  [ "$DRY_RUN" = 1 ] && return 0
  if ! "$@"; then
    echo "!! step $name failed" >&2
    FAILED+=("$name")
  fi
  return 0
}

if [ "$DRY_RUN" != 1 ]; then
  mkdir -p "$OUT_DIR"
  # A reused OUT_DIR must not feed an old bench result into this run's scorecard.
  rm -f "$OUT_DIR/bfcl.json" "$OUT_DIR/ifeval.json"
fi
echo "# out dir: $OUT_DIR  endpoint: $BASE_URL  model: $MODEL  seeds: $SEEDS"

step bfcl   "$PY" -m phoneref.bench bfcl   "${BENCH_COMMON[@]}" --out "$OUT_DIR/bfcl.json"
step ifeval "$PY" -m phoneref.bench ifeval "${BENCH_COMMON[@]}" --out "$OUT_DIR/ifeval.json"

REG_ARGS=()
skipped() { case ",$SKIP," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }
if { [ "$DRY_RUN" = 1 ] && ! skipped bfcl; } || [ -f "$OUT_DIR/bfcl.json" ]; then REG_ARGS+=(--bfcl "$OUT_DIR/bfcl.json"); fi
if { [ "$DRY_RUN" = 1 ] && ! skipped ifeval; } || [ -f "$OUT_DIR/ifeval.json" ]; then REG_ARGS+=(--ifeval "$OUT_DIR/ifeval.json"); fi
AC_ARGS=()
[ -n "${ANDROID_CONTROL:-}" ] && AC_ARGS=(--android-control "$ANDROID_CONTROL")

step phoneref_seeds "$PY" -m phoneref.eval_runner "${COMMON[@]}" ${CONC_ARGS[@]+"${CONC_ARGS[@]}"} \
  --seeds "$SEEDS" --fresh-seed "$FRESH_SEED" --eval-count "$EVAL_COUNT" \
  --traces-dir "$OUT_DIR/traces" ${REG_ARGS[@]+"${REG_ARGS[@]}"} ${AC_ARGS[@]+"${AC_ARGS[@]}"} --out "$OUT_DIR/phoneref_seeds.json"

step phoneref_unseen "$PY" -m phoneref.eval_runner "${COMMON[@]}" ${CONC_ARGS[@]+"${CONC_ARGS[@]}"} \
  --seeds 101 --fresh-seed "$UNSEEN_FRESH_SEED" --eval-count "$EVAL_COUNT" \
  --traces-dir "$OUT_DIR/traces_unseen" --out "$OUT_DIR/phoneref_unseen.json"

step regrade "$PY" scripts/replay_eval_traces.py --traces-dir "$OUT_DIR/traces" --seeds "$SEEDS" \
  --fresh-seed "$FRESH_SEED" --eval-count "$EVAL_COUNT" --max-steps "$MAX_STEPS" --out "$OUT_DIR/regrade.json"

# The re-grade must agree with the live run: same episodes, same pass counts, nothing missing or diverged.
regrade_check() {
  "$PY" - "$OUT_DIR/phoneref_seeds.json" "$OUT_DIR/regrade.json" <<'PYEOF'
import json, sys
live = json.load(open(sys.argv[1]))["per_seed"]
re_ = json.load(open(sys.argv[2]))["per_seed"]
bad = []
for seed, r in re_.items():
    l = live.get(seed)
    if l is None:
        bad.append(f"seed {seed}: missing from live scorecard"); continue
    if r.get("tasks_missing"):
        bad.append(f"seed {seed}: {len(r['tasks_missing'])} tasks have no trace")
    if (r["passed"], r["count"]) != (l["passed"], l["count"]):
        bad.append(f"seed {seed}: regrade {r['passed']}/{r['count']} != live {l['passed']}/{l['count']}")
print("regrade_check:", "; ".join(bad) if bad else "re-grade matches the live run")
sys.exit(1 if bad else 0)
PYEOF
}
if ! skipped regrade && ! skipped phoneref_seeds; then step regrade_check regrade_check; fi

# Real-iPhone traces (held-out test set, never trained on). STUB until a replay script for them exists:
# scripts/replay_eval_traces.py only re-grades simulator eval traces, it cannot read data/real_ios/traces/.
REAL_N="$(ls data/real_ios/traces/*.jsonl 2>/dev/null | wc -l | tr -d ' ')"
if [ -f scripts/replay_real_ios_traces.py ]; then
  step real_ios "$PY" scripts/replay_real_ios_traces.py --traces-dir data/real_ios/traces --out "$OUT_DIR/real_ios.json"
else
  case ",$SKIP," in *",real_ios,"*) echo "== real_ios: skipped (SKIP)" ;; *)
    echo "== real_ios"
    echo "STUB: scripts/replay_real_ios_traces.py does not exist yet, so the ${REAL_N} real-iPhone traces in"
    echo "      data/real_ios/traces/ were NOT replayed. When it lands, this step runs:"
    show "$PY" scripts/replay_real_ios_traces.py --traces-dir data/real_ios/traces --out "$OUT_DIR/real_ios.json"
    STEPS_RUN+=("real_ios(stub)") ;;
  esac
fi

echo
echo "# steps: ${STEPS_RUN[*]}"
if [ "$DRY_RUN" = 1 ]; then
  echo "# dry run: nothing executed"
  exit 0
fi
"$PY" - "$OUT_DIR" "${STEPS_RUN[*]}" "${FAILED[*]:-}" <<'PYEOF'
import json, sys, pathlib
out = pathlib.Path(sys.argv[1])
summary = {"steps": sys.argv[2].split(), "failed": sys.argv[3].split(),
           "files": sorted(p.name for p in out.glob("*.json"))}
(out / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary))
PYEOF
if [ "${#FAILED[@]}" -gt 0 ]; then
  echo "FAILED steps: ${FAILED[*]}" >&2
  exit 1
fi
echo "OK: scorecards in $OUT_DIR"
