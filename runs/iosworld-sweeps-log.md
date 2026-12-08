# iOSWorld sweeps 2–6 + inkling-base backfill — checkpoint log

Laptop (keysrs-server), branch `feat/iosworld-6model-eval`. HF Jobs on `Sberm` (`--repo-owner Sberm --expose-public`, container-side X-Api-Key auth bridge, zero tunnels). One GPU at a time. Artifacts in `runs/iosworld-artifacts/<model>/` (gitignored; traces kept as `traces-shard*.tar.gz`).

## 2026-12-08 19:10 UTC — takeover
- Sweep 2/6 `qwen35-4b-base`: HF job `6b18532a6c85904311522b3e` (l4x1, $0.80/h, started 18:57:46 UTC), CI run `48137213136` (5 shards in progress). Pre-dispatch gate already passed (200 `phoneref-4b`, 401 wrong token, 3/3 tool_calls).
- Disk: `/` 54 GB free; `/tmp` tmpfs 1.6 GB free (not used for artifacts).
