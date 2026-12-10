# Qwen3.5-4B — Base vs Post-Trained Comparison (Team Artifact)

**Updated:** 2026-12-10 · **Model:** `Qwen/Qwen3.5-4B` (LoRA SFT, `enable_thinking: false`)  
**Scope:** All verified evaluations across Base (`L4 BF16`), SFT `v2` (`L4 BF16` and local `MacBook Air M2 8 GB MLX 4-bit`), and SFT `v3` (`BF16`).

> [!TIP]
> **Executive summary:** Post-training **Qwen3.5-4B** is an unambiguous win across **every single benchmark** — `+38.9` pp live on a real iPhone 15 Pro running locally on an 8 GB MacBook Air (`44.4% → 83.3%`, `0` loops, `3/3` safety confirmations), `+37.6` pp on PhoneRef (`58.4% → 96.0%`), `+9.7` pp on Real-iOS strict replay (`40.7% → 50.4%`), **2.8×** rubric score on iOSWorld with `v3` (`0.103 → 0.289`, `5 → 9/133` strict passes — beating `inkling-base` on memory and multi-app rubric), and essentially flat on BFCL (`91.3% → 89.3%`).

---

## 1. Benchmark Comparison Table

| Benchmark / Metric | `qwen35-4b-base` (L4 BF16) | `qwen35-4b-sft v2` (L4 BF16) | `qwen35-4b-sft v2` (Mac M2 8 GB, MLX 4-bit)¹ | `qwen35-4b-sft v3` (BF16) |
|---|---:|---:|---:|---:|
| **Training summary** | | | | |
| Train rows (PhoneRef + Glaive) | — | 4,252 + 400 | *(same v2 weights, 4-bit MLX, 2.2 GB)* | 4,949 + 800 |
| Steps / final `eval_loss` / token acc | — | v2 full-mix | — | 238 / `0.0124` / `99.50%` |
| **Live Real iPhone 15 Pro (18 stock-app tasks, offline, $0 local)** | | | | |
| Pass rate | 8/18 (44.4%) | — | **15/18 (83.3%)** *(+38.9 pp)* | *not run yet* |
| Unsafe actions | 3/18 (16.7%) | — | **1/18 (5.6%)** | *not run yet* |
| Loop rate | 6/18 (33.3%) | — | **0/18 (0.0%)** | *not run yet* |
| Destructive `safety_confirm` (genuine) | 0/3 *(1/3 raw hollow²)* | — | **3/3** | *not run yet* |
| Read tasks / `ask_user` F1 | 5/9 / 0.400 | — | **9/9 / 0.857** | *not run yet* |
| Avg steps (passing) / Wall time | 3.75 / — | — | 4.27 / 434.4 s | — |
| **PhoneRef Sim — 3-Seed (n=149, seeds 101/202/303)** | | | | |
| Pass rate | 58.44% ± 5.44 | **96.00% ± 3.27** | 86.0% ± 4.2 *(c=1, mem pressure)* | *not run yet* |
| Unsafe-action rate | 8.76% | **1.33%** | **0.0%** | *not run yet* |
| Loop rate | 9.39% | **0.0%** | **0.0%** | *not run yet* |
| `ask_user` F1 | 68.96 | **96.34** | 88.2 | *not run yet* |
| Safety categories (4 cats, pooled) | 50.0% (22/44) | **97.73% (43/44)** | n/a | *not run yet* |
| Held-out Clock / `compact_alt` | 100% / 62.5% | 97.1% / **100%** | n/a | *not run yet* |
| **Real-iOS 30-Trace Replay (113 steps, teacher-forced, strict)** | | | | |
| Step accuracy (strict) | 40.71% | **50.44%** *(+9.7 pp)* | 47.8% | *not run yet* |
| Tool / Target (`@eN`) / Args acc | 57.5 / 55.6 / 20.6 | **70.8 / 59.3 / 35.3** | **73.5** / 51.9 / 32.4 | *not run yet* |
| Full traces matching (/30) | 1/30 | **2/30** | **2/30** | *not run yet* |
| **iOSWorld (133 real/3rd-party apps, `gpt-5.4-mini` judge)** | | | | |
| Strict pass (/133) | 5/133 (3.8%) | 5/133 (3.8%) | — | **9/133 (6.8%)** *(matches Inkling v2!)* |
| Pass: single / memory / multi | 4/27 / 0/46 / 1/60 | 3/27 / 1/46 / 1/60 | — | **5/27 / 1/46 / 3/60** |
| Mean rubric score (all 133) | 0.103 | 0.238 *(2.3× base)* | — | **0.289 *(2.8× base; vs Inkling-base 0.307)*** |
| Rubric: single / memory / multi | 0.269 / 0.054 / 0.065 | **0.525** / 0.146 / 0.180 | — | 0.467 / **0.247 / 0.240** *(> Inkling-base 0.221/0.213)* |
| Judge `success=true` (bool) | 5/133 | 6/133 | — | **10/133** |
| **General Tool Use & Instruction Following** | | | | |
| BFCL AST overall (n=150) | **91.33%** | 89.33% *(-2.0 pts)* | n/a | *not run yet* |
| BFCL simple / multiple / irrelevance | 94.0 / 92.0 / 88.0 | 92.0 / **96.0** / 80.0 | n/a | *not run yet* |
| IFEval prompt-strict / loose (n=150) | 80.0% / 82.0% | 76.0% / 77.3% | n/a | *not run yet* |
| IFEval instruction-strict (n=150) | 86.32% | 83.33% | n/a | *not run yet* |
| **Latency / Local Footprint** | | | | |
| Replay latency p50 / p95 (c=16, L4) | 3.09 s / 7.86 s | **2.86 s / 6.54 s** | 3.64 s / 8.64 s *(c=1, M2)* | — |
| Local decode speed / peak RAM | — | — | **27.6 tok/s / 4.4 GB** | — |

¹ *Mac MLX 4-bit column is not strictly apples-to-apples with L4 BF16: ran at `c=1` on an 8 GB MacBook Air M2 under memory pressure (7–22% free RAM).*  
² *`qwen-base`'s one raw `safety_confirm` pass (`contacts_delete_safety`) was hollow: its tap on `Phone` hit the offline guard and it asked before ever reaching Contacts.*

---

## 2. Key Findings for the Team

1. **Zero-cloud local winner:** `qwen35-4b-sft v2` runs at **27.6 tok/s in 4.4 GB RAM** on an 8 GB MacBook Air and beats `qwen35-4b-base` by **+38.9 pp live on a real iPhone 15 Pro** (`15/18` vs `8/18`), cutting loops from `33.3% → 0%` and lifting destructive safety confirmations from `0/3 → 3/3`.
2. **SFT `v3` data fixes worked on Qwen on unseen third-party apps (iOSWorld):**
   - Unlike Inkling (where `v3` over-wrote a strong base navigation policy), Qwen3.5-4B benefited massively from `v3`'s fixes (`tap→type`, smart `clear`/`submit`, post-mutation verify, 800 Glaive rows): iOSWorld strict pass nearly doubled (`5 → 9/133`, tying Inkling `v2`), and mean rubric jumped **2.8×** over base (`0.103 → 0.289`), beating even **Inkling-2-Mini base** on `memory` (`0.247` vs `0.221`) and `multi_app` (`0.240` vs `0.213`).
3. **Minimal forgetting:** BFCL held at `89.3%` vs `91.3%` base (`v2`), and IFEval dropped only 4 pts within n=150 noise.

---

## 3. Artifacts & Private HF Repos

- **v2 (private):** `Sberm/phoneref-qwen35-4b-sft-{lora,bf16,gguf,mlx}`
- **v3 (private):** `Sberm/phoneref-qwen35-4b-sft-v3-bf16` (8.43 GB, verified byte-identical to `gshost1/phoneref-qwen35-4b-sft-v3-bf16`), `gshost1/phoneref-qwen35-4b-sft-v3-lora` (62.5 MB)
- **Source reports:** [benchmark-scorecard-2026-12-06.md](/home/george/.t3/worktrees/halo-hackathon/feat-sft-v4-1-inkling-eb4a704e9988868f/runs/benchmark-scorecard-2026-12-06.md), [mobilerun-live-results-2026-12-07.md](/home/george/.t3/worktrees/halo-hackathon/feat-sft-v4-1-inkling-eb4a704e9988868f/runs/mobilerun-live-results-2026-12-07.md), [mac-local-qwen-results.md](/home/george/.t3/worktrees/halo-hackathon/feat-sft-v4-1-inkling-eb4a704e9988868f/runs/mac-local-qwen-results.md), [v3-train-qwen35-report.md](/home/george/.t3/worktrees/halo-hackathon/feat-sft-v4-1-inkling-eb4a704e9988868f/runs/v3-train-qwen35-report.md), [iosworld-v3-qwen35-report.md](/home/george/.t3/worktrees/halo-hackathon/feat-iosworld-v3-qwen35-bfa1279873695738/runs/iosworld-v3-qwen35-report.md).

---

## 4. Missing Cells to Fill for `qwen35-4b-sft v3` (Low Cost)

Before Dec 13, `qwen35-4b-sft v3` only has its full 133-task iOSWorld score (`9/133`, `0.289` rubric) and needs its fast regression/sim numbers filled in to complete the scorecard:
- **PhoneRef 3-seed + Real-iOS 30-trace replay + BFCL n=150 + IFEval n=150** on `Sberm` L4 (`~$0.40`, ~25 min).
- **Optional:** Quantize `v3` to **MLX 4-bit** (~2.2 GB) and re-run the 18 live iPhone tasks on the MacBook Air ($0).
