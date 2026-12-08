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
