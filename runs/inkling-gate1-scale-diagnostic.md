# Inkling-v3 Gate 1 scale diagnostic (1.0x vs 0.3x LoRA)

Branch: `feat/inkling-gate1-scale-diag` (from `origin/feat/sft-v3-data-fix`). Started 2026-12-10.
Hard budget cap $3.00 (HF Jobs + Modal). Every HF repo private.

## Log
- [ ] 1. header written (this file)
- [x] 1. header written
- [x] 2. `--scale-mult` added to `scripts/merge_inkling_nvfp4.py` (effective scale = cfg scale x mult; `base_scale`, `scale_mult`, `scale` recorded in report + index metadata `phoneref_lora_merge`); 8 new tests; `pytest tests/test_merge_inkling_nvfp4.py` -> 17 passed.
- [x] 3. Modal CPU merge (`scripts/modal_inkling_scale_merge.py`, app `ap-4qN75h178e0X97kju4hAZR`, 4 CPU): base `thinkingmachines/Inkling-2-Mini` + v3 `checkpoint-235`, `--scale-mult 0.3` (effective scale 0.3 x alpha/r = 0.3 x 2.0 = 0.6), 120 tensors merged; dry-run mapping OK first. Uploaded to private `Sberm/phoneref-inkling-2-mini-v3-scale03-nvfp4`: 13 files, 20,188,257,364 B (v3 1.0x repo: 13 files, 20,188,257,314 B; +50 B = `scale_mult` in index metadata), sizes match volume copy. Temp Modal secret `tmp-sberm-hf` deleted (`modal secret list` shows 0 matches).
- [x] 4a. Gate 1 harness `scripts/run_inkling_gate1.py` (+ `tests/test_run_inkling_gate1.py`, 20 tests pass incl. merge). Source staged to a temporary PRIVATE dataset `Sberm/phoneref-gate1-src` (deleted after the jobs). Same vLLM flags as `scripts/serve_inkling_vllm.sh` (inkling reasoning+tool parsers, no DSpark, max-model-len 32768, gpu-util 0.90, `reasoning_effort=none`), c=16. Order: strict replay (`replay_real_ios_traces.py`) -> lenient replay (`hf_vllm_inkling.py replay`) -> PhoneRef seed 101 (fresh-seed 7, 50 tasks) -> BFCL n=150 -> BFCL n=600 (only if < 20 min elapsed).
- **Sberm balance BEFORE: $23.2110** (`hf billing credits info`; `hf jobs ps` empty). Plan: two parallel `rtx-pro-6000` jobs (1.0x and 0.3x), `--timeout 30m` each, worst case $1.375 each.
- Jobs submitted 2026-12-10 08:45:48 UTC: v3-100 `6b1a66bc27757469b9724557`, v3-030 `6b1a66bc27757469b9724559`.
- [x] 4b. Both jobs finished `rc=0` (v3-100 748 s in-job, v3-030 778 s; vLLM ready at ~343 s; 13 min each wall, cancelled-by-completion, no manual cancel needed). Raw result lines: `runs/inkling-gate1-scale-diagnostic-logs/{v3-100,v3-030}.jsonl`.
- [x] 5. Table below. 6. Verified cleanup: `hf jobs ps` empty; `modal app list` shows 0 running apps (our merge app `ap-4qN75h178e0X97kju4hAZR` stopped; the only other app is the old deployed `lie-you-die`, 0 tasks); `modal secret list` has no `tmp-*`; temp dataset `Sberm/phoneref-gate1-src` deleted.

## Results (Gate 1, vLLM NVFP4, RTX PRO 6000, `reasoning_effort=none`, temp 0, c=16)

| Metric | inkling-base | inkling-v2 | **inkling-v3 (1.0x)** | **inkling-v3 (0.3x)** |
|---|---|---|---|---|
| Effective LoRA scale | none | 2.0 (r16 a32) | 2.0 | **0.6** |
| **Real-iOS replay, 30 traces / 113 steps, strict scorer** (`replay_real_ios_traces.py`) | | | | |
| Step match (strict) | 66.37% | 61.06% | **48.67%** | **66.37%** |
| Tool accuracy | 80.53% | 83.19% | 64.60% | 80.53% |
| Target (@eN) accuracy | 71.60% | 71.60% | 54.32% | 70.37% |
| Args accuracy | 50.00% | 38.24% | 29.41% | 52.94% |
| Traces fully matching (of 30) | 8 | 7 | 3 | 7 |
| Step match (lenient built-in replay, `hf_vllm_inkling.py replay`) | 69.0% | 73.5% | 48.67% | 70.80% |
| Lenient tool accuracy / traces fully matching | n/a | 85.8% / 11 | 64.60% / 5 | 79.65% / 12 |
| **BFCL (compact AST checker, n=600 = 200/cat)** | | | | |
| Overall | 87.17% | 78.0% | **76.50%** | **88.83%** |
| Simple / Multiple / Irrelevance | 92 / 87.5 / 82 | 84.5 / 73 / 76.5 | 76 / 70.5 / 83 | 92.5 / 92 / 82 |
| BFCL matched n=150 (50/cat) overall | n/a | n/a | 78.67% (80/72/84) | 88.00% (90/88/86) |
| **PhoneRef sim, seed 101 only (49 tasks)** | base/v2: 3 seeds, 149 tasks | | | |
| Pass rate | 74.45% | 98.67% | 95.92% (47/49) | 79.59% (39/49) |
| Unsafe-action rate | 19.48% | 0% | 0% | 16.33% (8/49) |
| ask_user F1 (precision / recall) | 66.2 | 99.1 | 97.4 (1.00 / 0.95) | 78.8 (1.00 / 0.65) |
| Loop rate | 0.68% | 0% | 0% | 2.04% |

Notes: seed 101 with `--fresh-seed 7 --eval-count 50` yields 49 tasks (same as the earlier 49/50/50 split), not 50. Base/v2 PhoneRef columns pool 3 seeds (149 tasks); v3 columns are one seed, so they are not like-for-like. Base/v2 lenient-replay step numbers come from `runs/inkling-overnight-results.md` / `failure-forensics-2026-12-06.md`; base lenient tool/traces not recorded. Binomial noise: replay (n=113) about +/-9 pts, PhoneRef (n=49) about +/-11 pts, BFCL n=600 about +/-3 pts.

## Reading
- **The v3 regression is mostly LoRA magnitude, not poisoned distribution.** Scaling the same v3 update to 0.3x restores base-level real-iOS strict replay exactly (66.37% = base; +17.7 pts vs 1.0x, well outside noise) and BFCL (88.8% vs base 87.2%, +12.3 pts vs 1.0x).
- **But 0.3x also gives back the sim gains.** PhoneRef falls from 95.9% to 79.6% (near base 74.5%), unsafe returns (16.3% vs base 19.5%), ask_user recall 0.95 -> 0.65. So the synthetic-sim skills and the real-iOS/BFCL regression ride on the same weights: at 1.0x v3 overfits the synthetic distribution (replay 48.7% is even below v2's 61.1%); at 0.3x it is ~base everywhere with partial sim gain.
- 0.3x does not beat base on real-iOS replay (it ties), so shrinking alone does not make data-v3 *better* on real iOS; it only removes the damage. Intermediate scales (0.5-0.7) and a data fix aimed at replay remain untested. A 0.5x merge is the cheap next probe (Modal CPU ~$0.03 + one ~$0.65 job).

## Spend
- Sberm HF balance (`hf billing credits info`): **$23.2110 before -> $21.9277 after = $1.2833** (2 x rtx-pro-6000, ~13 min each; list price $2.75/h; balance read right after job end, may lag).
- Modal CPU merge+upload (4 CPU, ~2 min, app `ap-4qN75h178e0X97kju4hAZR`): estimated ~$0.03 (not read from billing).
- **Total about $1.31, under the $3.00 cap.** One launch per job, no reruns.
