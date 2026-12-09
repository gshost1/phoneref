# iOSWorld sweeps 2–6 + inkling-base backfill — checkpoint log

Laptop (keysrs-server), branch `feat/iosworld-6model-eval`. HF Jobs on `Sberm` (`--repo-owner Sberm --expose-public`, container-side X-Api-Key auth bridge, zero tunnels). One GPU at a time. Artifacts in `runs/iosworld-artifacts/<model>/` (gitignored; traces kept as `traces-shard*.tar.gz`).

## 2026-12-08 19:10 UTC — takeover
- Sweep 2/6 `qwen35-4b-base`: HF job `6b18532a6c85904311522b3e` (l4x1, $0.80/h, started 18:57:46 UTC), CI run `48137213136` (5 shards in progress). Pre-dispatch gate already passed (200 `phoneref-4b`, 401 wrong token, 3/3 tool_calls).
- Disk: `/` 54 GB free; `/tmp` tmpfs 1.6 GB free (not used for artifacts).

## 2026-12-08 19:16 UTC — scope change (George)
- **Both GGUF sweeps skipped** (`inkling-v2-iq4-xs-gguf`, `qwen35-4b-sft-iq4-xs-gguf`): no HF jobs, no CI runs.
- Remaining sequence: `qwen35-4b-base` (running) → `inkling-v2-nvfp4` → `qwen35-4b-sft-bf16` → `inkling-base` 35-task backfill.
- Backfill IDs (computed from `runs/iosworld-artifacts/inkling-base/*/shard/shard_summary.json` vs iOSWorld `tasks.json` @ `c59287b`, 27 shard-1 + 8 `trajectory=false`), saved in `runs/iosworld-meta/inkling-base-backfill-ids.txt` (347 chars; workflow has no `task_ids` length/regex check; `shard_tasks.select` filters then round-robins across 5 shards):
  `cinephile-001,cloudsheets-003,lockedin-004,quickbite-001,stayfinder-001,weather-004,multi-003,multi-009,multi-010,multi-014,multi-019,multi-032,multi-035,multi-039,multi-053,multi-071,multi-074,multi-077,multi-083,multi-088,multi-092,multi-093,mem-002,mem-005,mem-013,mem-015,mem-020,mem-025,mem-030,mem-035,mem-041,mem-046,mem-047,mem-049,mem-051`
- qwen35-4b-base CI: shards 0/1 started tasks 19:10–19:11 UTC; shards 2/3/4 still bootstrapping/WDA at 19:15.
- 19:30 UTC spot-check (20 min after first task): all 5 shards in "Run this shard's tasks"; `hf jobs stats` L4 utilization sampling 100/0/0/0/100 % (VRAM 20.0/22.6 GB) → authenticated requests reaching vLLM. (Request-level logs go to files inside the container, not `hf jobs logs`; no SSH on this job, so GPU utilization is the proxy.)

## Sweep 2/4 `qwen35-4b-base` — DONE (CI green)
- CI run `48137213136`: all 5 shards `success`; shards 19:02 → 22:08 / 22:20 / 22:35 / 22:29 / 22:35 UTC (≈3h06–3h33 per shard incl. ~10 min bootstrap).
- HF job `6b18532a6c85904311522b3e` (Sberm, l4x1): cancelled 22:36 UTC after **3.64 h ≈ $2.91**; `hf jobs ps` → "No running jobs".
- Download note: `gh run download` stages each zip in `$TMPDIR` (default `/tmp`, 1.6 GB quota left) → "disk quota exceeded" on a 1.98 GB artifact; re-downloaded per-artifact with `TMPDIR=runs/iosworld-artifacts/.ghtmp`. Artifacts 1.80–2.54 GB each (10.9 GB total).

## Sweep 3/4 `inkling-v2-nvfp4` — launched
- HF job `6b188671126924c4c851b25f` (Sberm/phoneref-inkling-2-mini-v2-nvfp4, rtx-pro-6000 $2.75/h, 4h timeout, worst case $11.00), launched 22:36 UTC (0 jobs running before launch); SERVER_READY by 22:42.
- Gate 22:43 UTC: `/v1/models` 200 `['phoneref-inkling']`; wrong-token chat → 401; chat 3/3 PASS `open_app {"app": "Clock"}` (13.2 s / 2.9 s / 0.6 s).
- Secrets set (URL + ephemeral key), dispatched CI run `48179393506` at 22:43 UTC.
- **Verified (qwen35-4b-base):** 133/133 tasks, **133 trajectories**, 3,557 steps (mean 26.7), **12,817 PNGs** (`tar -tzf`, tarballs kept compressed, 10.9 GB), 0 harness wall-timeouts (vs 8 for inkling-base), 0 shards aborted. Per-shard task_run 2h53–3h15. Median task 429 s.
  - Exit codes: 0 → 55 (48 hit the 35-step cap), 1 → 78 = iOSWorld's own 420 s per-task budget ("exceeded 420s timeout"); partial trajectories saved (PR #12).
  - `source_latency.json` (WDA page source, 5 shards): ok 807/658/725/669/698, failed 4/6/6/10/6, client timeouts 0/3/2/0/0, p50 2.5–3.3 s, p90 7.1–11.3 s, total source time 48–59 min per shard, 27–31 Appium sessions per shard.
- 23:18 UTC spot-check (tasks started 22:56): **shard 3 never ran**: `completed/cancelled` at 22:58 with annotation "The job was not acquired by Runner of type hosted even after multiple attempts" + "Due to capacity constraints, jobs targeting macOS arm64 runners may experience longer queue times" (GitHub macOS capacity, not our code). Shards 0/1/2/4 running tasks.
  - GPU utilization sampled 0% in 25/26 samples (1% once). Direct probe at 23:20: `check --repeat 3` → 200, 401, 3/3 PASS at 0.6 s each, so the server is healthy; short NVFP4 Inkling calls on RTX PRO 6000 likely fall between samples. Re-checking at ~23:42 that shards haven't burned through tasks (a request-failure loop would finish shards early).
  - Shard-3 IDs (26, `index % 5 == 3`) saved to `runs/iosworld-meta/inkling-v2-nvfp4-shard3-ids.txt` for a follow-up dispatch. The current GPU job's 4 h timeout (02:36 UTC) can't cover a serial 26-task run after the main run, so plan: after this run → cancel GPU → fresh nvfp4 job → gate → 26-task `task_ids` run on 5 shards (~1 h, ~$3).
- 23:41 UTC: 45 min into tasks, shards 0/1/2/4 all still running (no early finish → no request-failure loop); GPU 0% in 15/15 samples again (fast NVFP4 calls; same bridge carried qwen traffic at 100%).
- Main run `48179393506` finished 02:10 UTC as `failure` only because shard 3 was never scheduled; shards 0/1/2/4 `success` (completed 01:57 / 02:10 / 01:55 / 01:58).
- HF job `6b188671126924c4c851b25f` cancelled 02:11 UTC after **3.58 h ≈ $9.84**; `hf jobs ps` → "No running jobs".
- **`/tmp` user quota exhausted** at ~02:00 UTC by other sessions' files (`/tmp/claude-1000` 3.1 GB across 5 sessions, `/tmp/iosworld-ref` 1 GB, 5× `tabref-profile-*` 170 MB each); Claude Code can't capture command output. Not deleting other sessions' files; routing all output to `runs/iosworld-artifacts/.*.txt` and helper scripts copied to `runs/iosworld-artifacts/.tools/`.

### inkling-v2-nvfp4 shard-3 fill
- New HF job `6b18b8e4126924c4c851f869` (rtx-pro-6000, 2h timeout, worst case $5.50), launched 02:11 UTC with 0 jobs running.
- Gate 02:17 UTC: 200 `['phoneref-inkling']`, wrong token → 401, 3/3 PASS `open_app {"app": "Clock"}` (13.0 / 3.0 / 0.6 s).
- Secrets re-pointed to the new job; dispatched run `48211991134` (`model_label=inkling-v2-nvfp4-s3fill`, `shards=5`, `task_ids` = 26 shard-3 IDs) at 02:18 UTC.
- Fill run `48211991134`: all 5 shards `success` (tasks 02:28 → 03:13–03:19 UTC). Spot-check 15 min in: all 5 shards running tasks, GPU 0/0/0/0/100 %.
- HF job `6b18b8e4126924c4c851f869` cancelled 03:20 UTC after **1.14 h ≈ $3.13**; `hf jobs ps` → "No running jobs".

## Sweep 3/4 `inkling-v2-nvfp4` — DONE
- **Verified (main 4 shards + 5 fill shards):** 133/133 tasks, **133 trajectories**, 3,295 steps (mean 24.8), **12,891 PNGs**, 7.6 GB compressed; 0 harness wall-timeouts; 64 `ok`, 69 hit iOSWorld's 420 s task budget (partial trajectories kept). Median task 428 s.
- `source_latency.json` main shards: ok 745/685/656/625, failed 15/14/10/10, client timeouts 10/9/4/3, p50 2.6–3.4 s, p90 9.9–13.7 s, 32–38 Appium sessions per shard. Fill shards: p50 2.8–6.1 s, p90 9.2–26.7 s.
- **GPU total: 3.58 h + 1.14 h = 4.72 h ≈ $12.97** (rtx-pro-6000).

## Sweep 4/4 `qwen35-4b-sft-bf16` — launched
- HF job `6b18c8fd126924c4c8520f27` (Sberm/phoneref-qwen35-4b-sft-bf16, l4x1 $0.80/h, 4h, worst case $3.20), launched 03:20 UTC with 0 jobs running.
- Gate 03:26 UTC: 200 `['phoneref-4b']`, wrong token → 401, 3/3 PASS `open_app {"app": "Clock"}` (1.5 / 1.3 / 1.2 s). Secrets set; dispatched run `48220876668` at 03:26 UTC.
- 03:58 UTC spot-check (tasks started 03:38): all 5 shards in "Run this shard's tasks", L4 utilization 100/96/0/40/100 %.
- Run `48220876668`: all 5 shards `success` (completed 06:13 / 06:25 / 06:33 / 06:23 UTC for shards 4/1/2/3; shard 0 last at 06:55 UTC).
- HF job `6b18c8fd126924c4c8520f27` cancelled 06:56 UTC after **3.55 h running ≈ $2.84**; `hf jobs ps` → "No running jobs".
- Sberm balance 06:47 UTC (`hf billing credits info`): **$43.72 prepaid** (granted coupon, expires 2027-12-08); not sure whether this job's spend was already deducted. Tracked Sberm GPU total: $2.91 + $12.97 + $2.84 = **$18.72**.
- `cioran123` re-checked 06:50 UTC: still 403 "locked out" via its stored token.

## Sweep 4/4 `qwen35-4b-sft-bf16` — DONE
- **Verified:** 133/133 tasks, **133 trajectories**, 3,275 steps, **12,483 PNGs**, 7.5 GB compressed; 48 hit the 420 s task budget (36.1%); median task 367 s.
- Triage (`.tools/triage.py`, report `runs/iosworld-artifacts/.triage-sft-bf16.md`), 133 tasks, sft / qwen-base / nvfp4: `done` 35 / 7 / 15 (real completions 26 / 6 / 11); 420 s timeouts 36.1% / 58.6% / 51.9%; ask_user calls 64 / 630 / 4; loop tasks 24% / 74% / 31%. vs inkling-base on its 106: 19 vs 13 real completions.
- **Same `type(clear=True, submit=False)` regression as nvfp4, stronger:** 272 type calls, 100% clear=True, 0% submit=True, 114 type errors (100 "no keyboard is visible"); 79/114 right after tapping the field → the clear step drops focus. qwen-base: 33% clear / 63% submit.
- 9/35 sft `done` answers are give-ups; ≥3 falsely claim MegaMart/CalTrack aren't installed.

## `inkling-base` 35-task backfill — DONE
- HF job `6b18fd18126924c4c8525b2f` (rtx-pro-6000), launched 07:02:48, gate 07:09 (200 / 401 / 3/3 PASS), CI run `48249606868` (5 shards, all `success`, tasks 07:22 → 08:29 UTC), cancelled 08:30:40 UTC after **1.46 h ≈ $4.03**; `hf jobs ps` empty; IOSWORLD_* secrets cleared (`gh secret list` empty). Launcher state in `~/.cache/phoneref-iosworld-backfill` (default state file held a stale Dec 7 job).
- **Verified union:** 133/133 unique tasks with trajectories, 0 missing; 8 duplicate rows (original no-trajectory + backfill trajectory: mem-002, mem-015, mem-047, mem-049, multi-010, multi-035, multi-074, multi-092) → use the backfill row. 12,929 PNGs.
- **4-model triage** (`runs/iosworld-artifacts/.triage-4model.txt`), sft / qwen-base / ink-base / nvfp4: real completions 26 / 6 / 15 / 11; 420 s timeouts 36% / 59% / 41% / 52%; type clear=True 100% / 33% / 57% / 95%, submit=True 0% / 63% / 23% / 3.5%; type errors 114 / 178 / 13 / 142. ink-base runs the same NVFP4 weights → the type regression comes from our SFT data, not quantization; unmerged-LoRA sweep not needed.
- Tracked Sberm GPU total: $2.91 + $12.97 + $2.84 + $4.03 = **$22.75**.
