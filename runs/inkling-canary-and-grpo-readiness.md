# Inkling-2-Mini canary (Gate 2) + Offline GRPO readiness

Branch `feat/inkling-canary-grpo-prep` (from `origin/feat/sft-v3-data-fix`). $0 local work only.

## Checkpoint log
- [x] Branch created; verified `scripts/hf_iosworld_serve.py`, `scripts/judge_iosworld_all.py`, `phoneref/whitecircle_offline.py`, recipe, prep script, test all present.
- [x] `runs/iosworld-meta/inkling-canary-12.txt` (12 ids), `scripts/score_inkling_canary.py`, `tests/test_inkling_canary.py` written. v3-nvfp4 vs inkling-base: **FAIL** (3/12 vs 6/12; mean 0.530 vs 0.774; guards 1/5; swipe 12.3% vs 24.6%). Tests green.
- [x] Step 4 launcher check done (see "Canary launch" below). `hf_iosworld_serve.py launch inkling-base --dry-run` and `dispatch inkling-base --dry-run` both run at $0. Nothing was launched.

---

# Part 1 — Canary launch (Gate 2)

## What the launcher/workflow accept (verified, $0)
- Workflow `iosworld-eval.yml` in `gshost1/phoneref-iosworld-eval` has a `task_ids` input (comma-separated), `shards` 1–5, `task_limit` (**default is `1`, so always pass `task_limit=0`**) and `evaluate` (we keep `false`; judging is offline).
- Selection (`scripts/shard_tasks.py`): `task_ids` filter (tasks.json order) → round-robin `index % shards` → `task_limit`. An unknown id aborts the shard (all 12 ids exist: they come from judged results).
- `hf_iosworld_serve.py dispatch` hardcodes `shards=5`, `task_limit=0` and **does not pass `task_ids`**, so use the `gh workflow run` line below (same inputs as `dispatch --dry-run`, plus `task_ids`). I did not edit the launcher (not in my file ownership).
- `launch`/`dispatch` only know the labels in `PRESETS`. A new checkpoint needs one `Preset(...)` line first (copy `inkling-v2-nvfp4`, change repo + label). Not done here because it depends on the checkpoint.
- **Use `shards=5`, not 1.** 12 ids split 3/3/2/2/2 (shard0: caltrack-001 clouddrive-001 teamchat-003; shard1: cinephile-001 dinespot-001 trailblaze-004; shard2: cityride-001 mail-002; shard3: clock-001 megamart-001; shard4: clouddocs-004 splitpay-001). One shard would run all 12 serially (up to 12 × 420 s = 84 min).

## Copy-paste sequence (laptop, in a worktree with the judge venv, e.g. the 6model one)
```bash
M=inkling-NEWCKPT                       # a PRESETS label (add the Preset first)
IDS=$(paste -sd, runs/iosworld-meta/inkling-canary-12.txt)
S="python scripts/hf_iosworld_serve.py --state-dir ~/.cache/phoneref-iosworld-canary"

$S launch $M --timeout 2h --max-usd 4          # SPENDS: rtx-pro-6000 $2.75/h, worst case $5.50
$S url $M && $S check $M --direct              # gate: 200 / 401 / 3-of-3 tool_calls PASS
$S relay $M &                                  # + public tunnel to :8780, then:
$S secrets $M --base-url https://<tunnel>/v1   # sets IOSWORLD_BASE_URL / _API_KEY
gh workflow run iosworld-eval.yml -R gshost1/phoneref-iosworld-eval --ref main \
  -f model_label=$M-canary -f base_url=secret -f model_name=phoneref-inkling -f shards=5 \
  -f task_limit=0 -f task_ids="$IDS" -f max_steps=35 -f keep_screenshots=true -f evaluate=false \
  -f reasoning_effort=none
# when the 5 shards finish: kill the GPU first, then judge + score
$S cancel $M && $S clear-secrets
gh run download <run-id> -R gshost1/phoneref-iosworld-eval -D runs/iosworld-artifacts/$M   # TMPDIR off /tmp (quota)
# judge only the 12 (needs judge_build.py plan/extract for $M, then):
OPENAI_API_KEY=$(cat ~/.config/phoneref/openai_api_key) runs/iosworld-artifacts/.judge-run/.venv/bin/python -I \
  scripts/judge_iosworld_all.py --models $M --max-spend 1 $(for t in ${IDS//,/ }; do printf -- '--task %s ' $t; done)
python3 scripts/score_inkling_canary.py $M \
  --artifacts runs/iosworld-artifacts/$M --baseline-artifacts <base artifacts dir>
```
Exit code 0 = Gate 2 PASS, 1 = FAIL. Stop there on FAIL; only a PASS earns the 133-task sweep.

## Cost / time (estimate)
- GPU: rtx-pro-6000 at $2.75/h. From the backfill log: ~7 min to SERVER_READY, shards bootstrap ~13 min, then ~9.5 min per task; 3 tasks on the busiest shard → ~50 min job ≈ **$2.3** (worst case with `--timeout 2h` = $5.50).
- OpenAI judge: 12 × ~$0.0135 (gpt-5.4-mini, measured in the v3 judge log) ≈ **$0.16**. GitHub macOS minutes on the public repo are free.
- **Total ≈ $2.5 and ~50 min wall, not $1.50 / 25 min.** $1.50 is only reachable if the job is cancelled within ~33 min, which the 3-task shard can't do. Honest numbers: ~$2.5 vs ~$12 / 4 h for a full sweep.
- Judge tooling caveat: `.tools/judge_build.py` has `MODELS` hardcoded to `inkling-v3-nvfp4`; edit it (or pass the new label) before `plan`/`extract`. These tools live in gitignored `runs/iosworld-artifacts/.tools` of the v3/6model worktrees.

## Scorer results (saved runs, $0)
`python3 scripts/score_inkling_canary.py inkling-v3-nvfp4` → **FAIL**: 3/12 pass vs base 6/12, mean rubric 0.5296 vs 0.7742, guards retained 1/5 (clouddrive-001, caltrack-001, trailblaze-004, megamart-001 regressed), near-misses 0/5 (cinephile-001 regressed), recovery 2/2 (mail-002, teamchat-003 flipped); swipe share 12.3% vs 24.6% (ratio 0.4995 < 0.5). Loop definition in the scorer: no `done()` call, or ≥3 identical consecutive actions.
- Note: cinephile-001 is a base **pass** (1.0, backfill row) even though it was listed as a near-miss; it stays in the near-miss group as specified and counts in the 12-task totals.
