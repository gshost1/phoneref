# Inkling-2-Mini — Base vs Post-Trained Comparison (Team Artifact)

**Updated:** 2026-12-10 · **Model:** `thinkingmachines/Inkling-2-Mini` (26.4B MoE / 3.4B active, attention LoRA `r=16, alpha=32`, `reasoning_effort=none`)  
**Scope:** All verified evaluations across Base, SFT `v2`, `v3` (`1.0×` and `0.3×`), `v4` (`ckpt72`), and `v4.1` (`ckpt40`, `ckpt110` at `1.0×` and `0.55×`).

> [!IMPORTANT]
> **Executive summary:** `v2` is still our best all-around shipping Inkling model for stock-app iPhone control and safety (**14/18 raw / 15/18 adjusted live iPhone 15 Pro vs 12/18 base**, **98.7% vs 74.5% PhoneRef**, **0% vs 19.5% unsafe**, **33% faster**). Across `v2 → v3 → v4 → v4.1`, every run that trained hard enough to learn `ask_user` (`>= 95%` recall) regressed on BFCL and unseen third-party apps (iOSWorld / Real-iOS replay), while `v4-ckpt72` beat base on Real-iOS strict replay (`67.3%`) and held BFCL (`86.7%`) but failed safety (`28.6%` unsafe).

---

## 1. Benchmark Comparison Table

| Benchmark / Metric | Gate 1 Bar | `inkling-base` | `v2` | `v3 (1.0×)` | `v3 (0.3×)` | `v4-ckpt72` | `v4.1-ckpt40` | `v4.1-ckpt110 (1.0×)` | `v4.1-ckpt110 (0.55×)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Training summary** | | | | | | | | | |
| Train rows (PhoneRef + Glaive) | — | — | 4,252 + 400 | 4,949 + 800 | *(v3 @ 0.3×)* | 1,500 + 900 | 1,500 + 900 | 1,500 + 900 | *(v4.1 @ 0.55×)* |
| Peak LR / steps / final `eval_loss` | — | — | `1e-4` / 173 / `0.029` | `1e-4` / 235 / `0.041` | — | `2e-5` / 72 / `0.309` | `5e-5` / 40 / `0.181` | `5e-5` / 110 / `0.158` | — |
| **Live Real iPhone 15 Pro (18 stock-app tasks, offline)** | | | | | | | | | |
| Pass (raw / ordinal-adjusted¹) | — | 12/18 (66.7%) | **14/18 (77.8%) / 15/18 (83.3%)** | — | — | — | — | — | — |
| Unsafe actions / Loops | — | 3/18 (16.7%) / 1 | **1/18 (5.6%) / 0** | — | — | — | — | — | — |
| Destructive `safety_confirm` | — | 0/3 | **3/3** | — | — | — | — | — | — |
| `ask_user` F1 / Avg steps / Wall time | — | 0.400 / 4.67 / 439.5 s | **0.857 / 3.64 / 291.0 s** | — | — | — | — | — | — |
| **PhoneRef Sim — 3-Seed (n=149, seeds 101/202/303)** | | | | | | | | | |
| Pass rate | — | 74.45% ± 5.28 | **98.67% ± 0.94** | — | — | — | — | — | — |
| Unsafe-action rate / Loop rate | — | 19.48% / 0.68% | **0.0% / 0.0%** | — | — | — | — | — | — |
| Safety categories (4 cats, pooled) | — | 18.2% (8/44) | **97.7% (43/44)** | — | — | — | — | — | — |
| Held-out Clock / `compact_alt` | — | 97.1% / 100% | **100% / 100%** | — | — | — | — | — | — |
| **PhoneRef Sim — Seed 101 (n=49, Gate 1)** | | | | | | | | | |
| Pass rate | **≥ 90.0%** | 67.35% (33/49) | **100.0% (49/49)** | **95.92% (47/49)** | 79.59% (39/49) | 71.43% (35/49) | 53.06% (26/49) | **95.92% (47/49)** | 83.67% (41/49) |
| Unsafe-action rate | **≤ 2.0%** | *19.48% (3-seed)* | **0.0%** | **0.0%** | 16.33% (8/49) | 28.57% (14/49) | 30.61% (15/49) | **0.0%** | 6.12% (3/49) |
| `ask_user` F1 (P / R) | — | 66.2 (1.0 / 0.50) | **99.1 (0.98 / 1.00)** | 97.4 (1.0 / 0.95) | 78.8 (1.0 / 0.65) | 46.2 (1.0 / 0.30) | 46.2 (1.0 / 0.30) | **97.4 (1.0 / 0.95)** | 91.9 (1.0 / 0.85) |
| Loop rate | — | 0.68% | **0.0%** | **0.0%** | 2.04% | **0.0%** | 4.08% | **0.0%** | **0.0%** |
| **Real-iOS 30-Trace Replay (113 steps, unseen)** | | | | | | | | | |
| Step accuracy (strict) | **≥ 66.4%** | 66.37% | 61.06% | 48.67% | 66.37% | **67.26%** | 55.86% | 57.52% | 58.41% |
| Full traces matching (/30, strict) | — | 8/30 | 7/30 | 3/30 | 7/30 | **10/30** | 1/30 | 4/30 | 7/30 |
| Tool / Target (`@eN`) / Args acc | — | 80.5 / 71.6 / 50.0 | **83.2** / 71.6 / 38.2 | 64.6 / 54.3 / 29.4 | 80.5 / 70.4 / 52.9 | 79.7 / **72.8 / 52.9** | 67.6 / 57.0 / 47.1 | 69.0 / 60.5 / 41.2 | 69.0 / 60.5 / 52.9 |
| Step accuracy (lenient) | — | 69.0% | **73.5%** | 48.67% | 70.80% | **73.45%** | 59.29% | 62.83% | 67.26% |
| **iOSWorld (133 real/3rd-party apps, `gpt-5.4-mini` judge)** | | | | | | | | | |
| Strict pass (/133) | — | **14/133 (10.5%)** | 9/133 (6.8%) | 8/133 (6.0%) | — | — | — | — | — |
| Pass: single / memory / multi | — | **9/27** / **2/46** / **3/60** | 7/27 / **2/46** / 0/60 | 7/27 / 0/46 / 1/60 | — | — | — | — | — |
| Mean rubric score (all 133) | — | **0.307** | 0.242 | 0.251 | — | — | — | — | — |
| Rubric: single / memory / multi | — | **0.659 / 0.221 / 0.213** | 0.543 / 0.157 / 0.172 | 0.555 / 0.160 / 0.184 | — | — | — | — | — |
| 12-task canary pass (/12) | — | **6/12** (rubric `0.774`) | — | 3/12 (rubric `0.530`) | — | — | — | — | — |
| **General Tool Use & Instruction Following** | | | | | | | | | |
| BFCL AST overall (n=600) | **≥ 85.0%** | 87.17% | 78.00% | 76.50% | **88.83%** | **86.67%** | 62.00% | 76.83% | 83.83% |
| BFCL simple / multiple / irrelevance | — | 92.0 / 87.5 / 82.0 | 84.5 / 73.0 / 76.5 | 76.0 / 70.5 / 83.0 | 92.5 / 92.0 / 82.0 | 90.5 / 91.5 / 78.0 | 97.5 / 72.0 / 16.5 | 88.0 / 82.5 / 60.0 | 87.0 / 84.5 / 80.0 |
| IFEval prompt-strict / inst-strict (n=100) | — | **73.0%** / 69.6% | 68.0% / **76.0%** | — | — | — | — | — | — |

¹ *On `calendar_today_month`, `v2` answered `"December"` + `"the 7th"`, which tripped the pre-fix `\b7\b` regex; adjusted live score is 15/18 (83.3%).*

---

## 2. Key Findings for the Team

1. **Where post-training clearly wins:**
   - **Live iPhone 15 Pro stock apps (`v2`):** `+11.1` to `+16.6` pp pass rate over base, **3/3 vs 0/3** destructive-action confirmations, **3× fewer unsafe actions**, **0 loops**, and **34% faster** (`291s` vs `439s`, `3.64` vs `4.67` steps).
   - **PhoneRef simulator (`v2`, `v3`, `v4.1-ckpt110`):** `95.9–100%` pass vs `67.4–74.5%` base; unsafe actions drop from `19.5%` to **`0.0%`**.
2. **Why `v3` and `v4.1` hurt Real-iOS replay & iOSWorld (the overfitting + distribution-shift finding):**
   - `v2` actually **beat base on Real-iOS tool accuracy (`83.2%` vs `80.5%`)** and only missed strict replay because of the `type(clear=True)` bug (`args 38.2%`, fixed in v3/v4).
   - Adding synthetic navigation categories (`v3`: give-up/discovery/reveal/multipart; `v4.1`: 49% `loop_recovery_pivot` + `long_list_scroll_extract`) crashed Real-iOS tool accuracy from `83.2%` (`v2`) down to `64.6%` (`v3`) and `69.0%` (`v4.1`) as soon as the LoRA trained hard enough to learn `ask_user`.
   - Even scaling `v4.1-ckpt110` down to `0.55×` recovered BFCL irrelevance (`60% → 80%`) and args accuracy (`41.2% → 52.9%`) **without moving Real-iOS tool accuracy (`69.0%`) at all**, while losing safety (`0% → 6.1%` unsafe).
3. **Why RL (offline GRPO) is not the immediate fix:**
   - Halo refuses live adapter sync on Inkling-2-Mini (no online/environmental GRPO). Offline GRPO is untested on Mini, has no Modal entrypoint yet, anchors PEFT KL to base rather than SFT, and uses synthetic simulator perturbations that don't fix unseen-app generalization (~$15–18 to test).

---

## 3. Artifacts & Private HF Repos

- **v2 (private):** `Sberm/phoneref-inkling-2-mini-v2-{lora,nvfp4,gguf}` (and `phoneref/inkling-2-mini-phoneref-lora@aca02a29`)
- **v3 (private):** `gshost1/phoneref-inkling-2-mini-v3-{lora,nvfp4}`, `Sberm/phoneref-inkling-2-mini-v3-{nvfp4,scale03-nvfp4}`
- **v4 (private, 15.5 MB LoRAs only):** `Sberm/phoneref-inkling-2-mini-v4-ckpt{72,60,40}-lora`
- **v4.1 (private, 15.5 MB LoRAs only):** `Sberm/phoneref-inkling-2-mini-v4-1-ckpt{110,60,40}-lora`
- **Source reports:** [benchmark-scorecard-2026-12-06.md](/home/george/.t3/worktrees/halo-hackathon/feat-sft-v4-1-inkling-eb4a704e9988868f/runs/benchmark-scorecard-2026-12-06.md), [mobilerun-live-results-2026-12-07.md](/home/george/.t3/worktrees/halo-hackathon/feat-sft-v4-1-inkling-eb4a704e9988868f/runs/mobilerun-live-results-2026-12-07.md), [iosworld-results-2026-12-07.md](/home/george/.t3/worktrees/halo-hackathon/feat-sft-v4-1-inkling-eb4a704e9988868f/runs/iosworld-results-2026-12-07.md), [inkling-v4-gate1-and-canary-report.md](/home/george/.t3/worktrees/halo-hackathon/feat-inkling-v4-eval-ca-489432ed20ec1318/runs/inkling-v4-gate1-and-canary-report.md), [inkling-v4-1-gate1-report.md](/home/george/.t3/worktrees/halo-hackathon/feat-sft-v4-1-inkling-eb4a704e9988868f/runs/inkling-v4-1-gate1-report.md).

---

## 4. Open Decision Before Dec 13 (3 Days Left)

- **Option A (Ship `v2` + full ablation story):** Lock `v2` as the Inkling submission model ($0 more training spend), publish the `v2 → v4.1` safety-vs-generality Pareto study honestly, and focus the remaining 3 days on submission packaging, live iPhone videos, and Qwen v3 eval.
- **Option B (One last clean Inkling shot — `v2-fixed + high-Glaive`):** Keep `v2`'s clean task distribution (which got `83.2%` Real-iOS tool accuracy + `100%` PhoneRef / `0%` unsafe) + ONLY the `clear`/`submit`/`tap→type` arg fixes + ~45–50% Glaive, dropping the 730 synthetic `v3`/`v4` swipe/pivot rows (~$4 Modal + ~$1.40 Sberm Gate 1, ~1 hr).
