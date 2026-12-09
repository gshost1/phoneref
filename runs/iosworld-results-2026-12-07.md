# iOSWorld 4-model results (2026-12-07 sweeps)

**Status: nothing is graded yet.** The runs used `evaluate=false`, so every number below comes from triage of the trajectories (`runs/iosworld-artifacts/.tools/triage.py`). `done` only means the model returned an answer. Pass rates need the rubric judge (cost estimate at the end).

## Setup
- iOSWorld `tasks.json` @ `c59287b`: 133 tasks (27 single_app, 46 memory, 60 multi_app). 35-step cap, 420 s per-task budget, 5 macOS GitHub Actions shards per run, iPhone screenshots 1206×2622.
- Model servers: HF Jobs on `Sberm`, one GPU at a time, vLLM behind an X-Api-Key bridge. Every run was gated first (200 / 401 wrong token / 3/3 tool_call PASS).

| model | GPU | GPU time | GPU cost | CI run(s) |
|---|---|---|---|---|
| qwen35-4b-base | l4x1 | 3.64 h | $2.91 | 48137213136 |
| inkling-v2-nvfp4 | rtx-pro-6000 | 3.58 + 1.14 = 4.72 h | $12.97 | 48179393506 (shard 3 never scheduled: GitHub macOS capacity) + 48211991134 (26-task shard-3 fill) |
| qwen35-4b-sft-bf16 | l4x1 | 3.55 h | $2.84 | 48220876668 |
| inkling-base | Modal + rtx-pro-6000 | Modal run (106 tasks) + 1.46 h HF backfill | HF $4.03 | 48003915937 (Modal) + 48249606868 (35-task backfill) |

- Tracked Sberm GPU total: **$22.75**. Inkling-base had 8 duplicate task rows (the original without a trajectory plus the backfill row with one); the backfill row is used.
- Coverage: 133/133 tasks with trajectories for all 4 models.

## Results (unjudged triage, same 133 task ids; copied from `runs/iosworld-artifacts/.triage-4model.txt`)

| metric | sft | qwen-base | nvfp4 | ink-base |
|---|---|---|---|---|
| tasks (n) | 133 | 133 | 133 | 133 |
| trajectories saved | 133/133 | 133/133 | 133/133 | 133/133 |
| total steps (mean) | 3275 (24.6) | 3557 (26.7) | 3295 (24.8) | 3587 (27.0) |
| done (answer non-null) | 35 (26.3%) | 7 (5.3%) | 15 (11.3%) | 16 (12.0%) |
|   real completions | 26 (19.5%) | 6 (4.5%) | 11 (8.3%) | 15 (11.3%) |
|   honest give-ups | 9 (6.8%) | 1 (0.8%) | 4 (3.0%) | 1 (0.8%) |
| step cap (35) | 50 (37.6%) | 48 (36.1%) | 49 (36.8%) | 62 (46.6%) |
| timeout 420s | 48 (36.1%) | 78 (58.6%) | 69 (51.9%) | 55 (41.4%) |
| other failure | 0 | 0 | 0 | 0 |
| done rate single_app | 19/27 (70.4%) | 5/27 (18.5%) | 11/27 (40.7%) | 11/27 (40.7%) |
| done rate memory | 6/46 (13.0%) | 1/46 (2.2%) | 2/46 (4.3%) | 2/46 (4.3%) |
| done rate multi_app | 10/60 (16.7%) | 1/60 (1.7%) | 2/60 (3.3%) | 3/60 (5.0%) |
| tool calls (per task) | 3198 (24.0) | 3549 (26.7) | 3274 (24.6) | 3535 (26.6) |
| ask_user tasks / calls | 45 (33.8%) / 64 | 97 (72.9%) / 630 | 4 (3.0%) / 4 | 4 (3.0%) / 4 |
| loop tasks (same action >=3x) / runs | 32 (24.1%) / 46 | 99 (74.4%) / 184 | 41 (30.8%) / 70 | 60 (45.1%) / 85 |
| tool errors (% of calls) | 139 (4.3%) | 198 (5.6%) | 199 (6.1%) | 63 (1.8%) |
| type calls | 272 | 438 | 425 | 193 |
| type clear=True | 272 (100.0%) | 146 (33.3%) | 405 (95.3%) | 111 (57.5%) |
| type submit=True | 0 (0.0%) | 277 (63.2%) | 15 (3.5%) | 45 (23.3%) |
| type errors | 114 | 178 | 142 | 13 |
| type 'no keyboard is visible' | 100 | 125 | 119 | 11 |

sft = qwen35-4b-sft-bf16, qwen-base = qwen35-4b-base, nvfp4 = inkling-v2-nvfp4, ink-base = inkling-base.

## Key findings
1. **`type(clear=True, submit=False)` regression from our SFT data.** Type errors: ink-base 13, nvfp4 142, sft 114. clear=True rises to 95% (nvfp4) and 100% (sft), and submit=True falls to 3.5% and 0%. In sft, 79/114 type errors come right after tapping the field, so the clear step drops focus ("no keyboard is visible"). ink-base uses the same NVFP4 weights, so quantization is not the cause; the SFT data is.
2. **Inkling v2 is below its base on completions:** 11 vs 15 real completions (unjudged), 199 vs 63 tool errors.
3. **Qwen SFT is well above its base:** 26 vs 6 real completions. ask_user calls drop from 630 to 64, loop tasks from 74% to 24%, and 420 s timeouts from 59% to 36%.
4. **Qwen SFT gives up falsely:** 9 of its 35 `done` answers admit failure, and at least 3 say an installed app is missing (megamart-001 "MegaMart is not available", multi-080 "CalTrack is not installed", mem-023 "No apps named MegaMart or MyBank"; both apps are in `installed_apps.txt`). See `runs/iosworld-artifacts/.triage-sft-bf16.md`.

## Caveat
- No task has been judged. "Real completion" means a non-null answer that the give-up regex didn't flag. It is not a pass.
- `judge_trajectories.py` skips every task whose status is not `ok` (`skipped_failed_task`, no API call), and `_aggregate` **leaves those tasks out of the pass-rate denominator**. 420 s timeouts are status `failed`, so the script's own pass rate is over 85 / 55 / 64 / 78 tasks, not 133. Report passes / 133, counting timeouts as fails.
- `trajectory.json` holds absolute runner paths (`/Users/runner/work/...`). They must be rewritten to the extracted tarball paths before judging. Otherwise `encode_image` returns None, the judge runs text-only ("No screenshots are available") and the grades are invalid.

## Judge cost estimate (gpt-5.4-mini default; not run)

### What the code does (iOSWorld `/tmp/iosworld-ref`)
- **Calls:** one `chat.completions.create` per judged task. No multi-pass. `retry_with_backoff` retries only on 429/5xx/timeouts (up to 7 retries), and those failed calls aren't billed as completions.
- **Which tasks get a call:** `_judge_one` skips `status not in ("ok", None)`. In these runs that means the 420 s timeouts. Step-cap (35) tasks have status `ok` and are judged. Judged per model: sft 85, qwen-base 55, nvfp4 64, ink-base 78 = **282 calls**, not 532.
- **Screenshots:** `EVAL_MAX_SCREENSHOTS` defaults to **0 = all** in `evaluate_trajectory` (the "default: 10" in the `judge_trajectories.py` docstring is stale; the script sets no env). So every step's pre-action screenshot plus the final post-action screenshot is sent, up to 36 per task.
- **Image encoding:** `resize_image_for_llm` caps the longest edge at 1536 (`LLM_MAX_IMAGE_DIM`), so 1206×2622 PNG becomes 706×1535 JPEG q85. **No `detail` field** is set in the single-shot path, so the API default `auto` applies, which sizes like `high` for gpt-5.4/mini (2,500-patch cap, 2048 px).
- **Image tokens:** patch-based, 32 px patches × 1.2 multiplier for gpt-5.4 / gpt-5.4-mini (OpenAI images-vision guide). ceil(706/32)=23 × ceil(1535/32)=48 = 1,104 patches × 1.2 = **1,325 tokens per screenshot**.
- **Text:** `build_system_prompt()` (the agent's system prompt, 3,861 chars) plus the goal, one line per step with the full action JSON (`EVAL_TRAJ_CHAR_BUDGET` defaults to 0, so nothing is truncated), the agent answer and the numbered rubric criteria (8.4 on average). Measured per task from the real `trajectory.json` and `task.json`, max 16.6K chars. Tokens are estimated as chars/4.
- **Output:** no `max_tokens` is sent (`LLM_MAX_TOKENS` is set but `call_openai` ignores it). `temperature=0`, `seed=42`, and no reasoning parameter. That temperature is only accepted when reasoning is `none`, so I assume no reasoning tokens (not confirmed). Output is a JSON object with a reasoning line per criterion: about 120 + 70 × criteria ≈ 700 tokens per task.
- **Caching:** about 0. The shared prefix is the system prompt (~965 tokens), which is under the 1,024-token cache minimum, and the goal follows it.
- **Context:** the largest task is ~52K input tokens, far below the gpt-5.4 272K long-context surcharge.
- **Pricing** (developers.openai.com/api/docs/pricing, read 2026-12-09), per 1M tokens: gpt-5.4-mini $0.75 in / $0.075 cached / $4.50 out; gpt-5.4 $2.50 / $0.25 / $15.00. Batch is half price, but the script doesn't use it.
- **Inputs measured:** all 532 `task.json` + `trajectory.json` were extracted to `runs/iosworld-artifacts/.judge-est/meta/`. Screenshot dims were checked in qwen-base shard0 and inkling-base backfill shard0. Spot check: qwen-base shard0 has 811 of the 821 needed screenshots in its tarball (~1% missing, which lowers cost slightly).

### Cost (low / expected / high)
Low uses chars/4.5 and shorter output. High uses chars/3, about 1.7× the output, plus 1,500 reasoning tokens per call. Image tokens (~94% of input) are fixed by the formula.

**A. Default run (`judge_trajectories.py` as is: status-ok tasks, all screenshots), 282 calls, ~12.2M in / 0.20M out**

| model | calls | gpt-5.4-mini | gpt-5.4 |
|---|---|---|---|
| qwen35-4b-sft-bf16 | 85 | $2.67 / $2.78 / $3.60 | $8.89 / $9.26 / $11.99 |
| qwen35-4b-base | 55 | $1.99 / $2.06 / $2.59 | $6.63 / $6.87 / $8.62 |
| inkling-v2-nvfp4 | 64 | $2.23 / $2.31 / $2.93 | $7.43 / $7.71 / $9.78 |
| inkling-base | 78 | $2.77 / $2.87 / $3.62 | $9.22 / $9.57 / $12.08 |
| **total** | 282 | **$9.65 / $10.03 / $12.74** | **$32.17 / $33.42 / $42.46** |

**Other options (totals over 4 models, low / expected / high)**

| option | calls | gpt-5.4-mini | gpt-5.4 |
|---|---|---|---|
| B. all 532 (status filter patched out, all screenshots) | 532 | $15.88 / $16.59 / $21.71 | $52.93 / $55.29 / $72.36 |
| C. default + `EVAL_MAX_SCREENSHOTS=10` | 282 | $4.07 / $4.45 / $7.16 | $13.57 / $14.82 / $23.86 |
| D. all 532 + `EVAL_MAX_SCREENSHOTS=10` | 532 | $7.51 / $8.22 / $13.34 | $25.04 / $27.41 / $44.47 |
| E. `done` tasks only (answer non-null: 35/7/15/16) | 73 | $1.35 / $1.43 / $2.10 | $4.49 / $4.77 / $7.01 |

- Per-model expected cost for E on gpt-5.4-mini: sft $0.71, qwen-base $0.10, nvfp4 $0.29, ink-base $0.33.
- **Recommendation:** run A (default, ~$10 expected, $13 worst case) and count timeouts as fails over 133. Step-cap tasks without an answer can still meet some criteria, which affects the rubric score but rarely the pass rate. If the budget is tight, E (~$1.50) grades every task that could pass; a step-cap task without an answer can only pass if the judge accepts an action-only task.
- Not confirmed: the default reasoning effort of gpt-5.4-mini in Chat Completions (if it is not `none`, `temperature=0` would be rejected, and the high column covers 1,500 reasoning tokens per call), and the exact text-token count (chars/4 approximation).

## Judged results (gpt-5.4-mini, all 532, last 10 screenshots, 2026-12-09)

Run cost **$7.30** (532/532 judged, 0 errors). Pass = every rubric criterion met; timeouts count as fails, denominator 133.

| metric | qwen35-4b-sft-bf16 | qwen35-4b-base | inkling-v2-nvfp4 | inkling-base |
|---|---|---|---|---|
| tasks | 133 | 133 | 133 | 133 |
| judged (result file) | 133/133 | 133/133 | 133/133 | 133/133 |
| **pass** | **5/133 (3.8%)** | **5/133 (3.8%)** | **9/133 (6.8%)** | **14/133 (10.5%)** |
| pass single_app | 3/27 (11.1%) | 4/27 (14.8%) | 7/27 (25.9%) | 9/27 (33.3%) |
| pass memory | 1/46 (2.2%) | 0/46 (0.0%) | 2/46 (4.3%) | 2/46 (4.3%) |
| pass multi_app | 1/60 (1.7%) | 1/60 (1.7%) | 0/60 (0.0%) | 3/60 (5.0%) |
| mean rubric score (all tasks) | 0.238 | 0.103 | 0.242 | 0.307 |
| rubric score single_app | 0.525 | 0.269 | 0.543 | 0.659 |
| rubric score memory | 0.146 | 0.054 | 0.157 | 0.221 |
| rubric score multi_app | 0.180 | 0.065 | 0.172 | 0.213 |
| pass among 420s timeouts | 0/48 | 0/78 | 1/69 | 1/55 |
| pass among non-timeouts | 5/85 | 5/55 | 8/64 | 13/78 |
| judge success=true (bool) | 6/133 | 5/133 | 9/133 | 15/133 |
| rubric-length mismatches | 0 | 0 | 0 | 0 |
| image-count mismatches | 0 | 0 | 0 | 0 |
| judge cost (USD) | $1.84 | $1.82 | $1.80 | $1.84 |
