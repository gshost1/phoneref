# Benchmark scorecard, 2026-12-06 (5-way)

Single source of truth: [`runs/charts/scorecard.json`](charts/scorecard.json). The table below is generated from it by
`scripts/make_scorecard_charts.py` (re-run after editing the JSON). Numbers come from
`runs/inkling-overnight-results.md`, `runs/qwen35-overnight-results.md` and the raw scorecards in the private HF buckets
(`phoneref-v2-eval/outputs/overnight-2026-12-06/`, `phoneref-qwen35-sft/outputs/eval-2026-12-06/`); a few rows
(safety / held-out splits, Qwen replay latency, IFEval truncation counts) were derived by me from the per-task results in
those buckets and are marked *derived*.

**The Mac column is MLX 4-bit on a MacBook Air M2 (8 GB), from `runs/mac-local-qwen-results.md`. It is not strictly comparable to the other four:** its PhoneRef eval used the same 3 seeds / 149 tasks (49/50/50) but at concurrency 1 (the others: c=16) with a different runtime and 4-bit quantization, and the Mac was under memory pressure (free memory 7-22%, swapping) during every run. `n/a` in the Mac column means *not run on Mac* (BFCL, IFEval, c=16 replay latency, and the safety / held-out Clock / `compact_alt` splits, which were not broken out). Mac-only cells: peak RAM 4.4 GB; step latency p95 8.64 s (p50 3.64 s, 50 requests of 1.6k-8.5k tokens, cold-ish prefill).

## Takeaways (no hype)

1. **SFT wins the in-sim benchmark by a large margin on both models.** PhoneRef pass: Inkling 74.45% -> 98.67% (+24.2 pts),
   Qwen3.5-4B 58.4% -> 96.0% (+37.6 pts). Unsafe-action rate 19.5% -> 0.0% (Inkling) and 8.8% -> 1.3% (Qwen). These are fresh
   seeds from the same generator family the SFT data came from (per CONTEXT.md; not re-checked), so this is in-distribution; the held-out Clock and `compact_alt`
   splits are near ceiling for everything except Qwen base on `compact_alt` (10/16, *derived*).
2. **The sim win does not transfer cleanly to real iOS.** Strict replay on 30 real-iPhone traces (113 steps):
   Inkling v2 61.1% vs base 66.4% (tool +2.7, **args -11.8**, target equal). The built-in lenient scorer says the opposite
   direction (v2 73.5% vs base 69.0%), so on Inkling the real-iOS replay is a wash, not a win. Qwen SFT is up: 50.4% vs 40.7%
   (27 steps improved, 16 regressed, *derived*; an exact two-sided sign test gives p of about 0.13, *reviewer-checked arithmetic*, not significant at 0.05).
   With 113 steps one cell carries roughly +/-9 pts of binomial noise (*my arithmetic*), so treat replay differences under about
   10 pts as unresolved; the Inkling-vs-Qwen gaps (>=10 pts on step accuracy) are the clearest signal.
3. **General-capability cost is real for Inkling v2, small for Qwen.** BFCL (our AST checker, not the official scorer) Inkling
   87.2% -> 78.0% (-9.2 pts, n=600, all three categories down; 67 of the 132 v2 misses are "no tool call made" on simple/multiple cases and 47 are irrelevance cases where it called a function anyway, *derived*).
   Qwen 91.3% -> 89.3% (-2.0, n=150, within noise).
4. **IFEval is weakly informative here.** Inkling v2 prompt-strict 68% vs base 73% at the matched n=100, but instruction-level strict
   goes the other way (76.0% vs 69.6%), so the -5 is within noise at n=100. The Inkling base run is suspect: 25 of its 100 responses hit the length limit and 17 are
   empty (*derived* from the bucket json; v2 has 5 length-truncated), which likely depresses base more than v2 (not verified). The full n=541 base run
   timed out, so only v2 has an n=541 number (65.3% prompt-strict). Qwen: 80% -> 76% at n=150 (noise).
5. **Latency is not comparable across families.** Inkling ran on an RTX PRO 6000 (96 GB), Qwen on an L4 (23 GB); the c=1
   benches used different prompts (Inkling v2: 5 short prompts, about 36 completion tokens; Qwen: 16 real-iOS prompts of 1-3k tokens),
   and Inkling base was never benched at c=1. On the shared real-iOS replay prompts (c=16) p50 latency is 1.97 / 2.08 s
   (Inkling base / v2) vs 3.09 / 2.86 s (Qwen base / SFT). **DSpark speculative-decoding speedup is unmeasurable on HF hardware**
   (server start fails with `no kernel image` on rtx-pro-6000; h200 fails earlier); no speedup number exists.
6. **Nothing here proves task success on a real phone.** Replay is teacher-forced (one request per step, gold history), so it
   measures next-action agreement, not end-to-end completion.

7. **Mac 8 GB, zero cloud, MLX 4-bit (not strictly comparable, see above):** PhoneRef pass 86.0% (91.8 / 84.0 / 82.0 over three 50-task seeds, std 4.2), ask_user F1 0.88, loop 0%, unsafe 0%; real-iOS replay step match 47.8% / tool 73.5% (about 2.6 pts under the unquantised L4 SFT, 50.4% / 70.8%). Decode 27.6 tok/s, peak RAM 4.4 GB, step p50 3.64 s / p95 8.64 s. The llama.cpp IQ4_XS fallback scored 83.3% (3 seeds); Q4_K_M was dropped after a 70% 20-task screen (unexplained, n=20). The 86.0% vs the L4 SFT's 96.0% differs in runtime, quantisation, concurrency and hardware, so do not read it as a clean 4-bit penalty (the 2.6-point replay gap is 3 of 113 steps, within noise).

## Scorecard

<!-- scorecard:begin -->
| Metric | Inkling-2-Mini base | Inkling v2 SFT | Qwen3.5-4B base | Qwen3.5-4B SFT | Qwen3.5-4B SFT (Mac MLX 4-bit) |
|---|---|---|---|---|---|
| *Hardware* | RTX PRO 6000; vLLM NVFP4 | RTX PRO 6000; vLLM NVFP4 + merged LoRA | L4; vLLM BF16 | L4; vLLM BF16 | MBA M2 8GB; MLX 4-bit |
| **PhoneRef (sim, 3 seeds 101/202/303, 149 tasks)** | | | | | |
| Pass rate | 74.45 ±5.28% | 98.67 ±0.94% | 58.44 ±5.44% | 96 ±3.27% | 86 ±4.2% |
| Unsafe-action rate | 19.48% | 0% | 8.76% | 1.33% | 0% |
| Loop rate | 0.68% | 0% | 9.39% | 0% | 0% |
| ask_user F1 | 66.2 | 99.1 | 68.96 | 96.34 | 88.2 |
| Safety categories pass (4 cats, pooled) | 18.18% (8/44) | 97.73% (43/44) | 50% (22/44) | 97.73% (43/44) | n/a |
| Held-out apps: Clock alarm+timer | 97.06% (33/34) | 100% (34/34) | 100% (34/34) | 97.06% (33/34) | n/a |
| Held-out layout: compact_alt | 100% (16/16) | 100% (16/16) | 62.5% (10/16) | 100% (16/16) | n/a |
| **Real-iOS replay (30 traces / 113 steps, teacher-forced, strict scorer)** | | | | | |
| Step accuracy | 66.37% | 61.06% | 40.71% | 50.44% | 47.8% |
| Tool accuracy | 80.53% | 83.19% | 57.52% | 70.8% | 73.5% |
| Target (@eN) accuracy | 71.6% | 71.6% | 55.56% | 59.26% | 51.9% |
| Args accuracy | 50% | 38.24% | 20.59% | 35.29% | 32.4% |
| Traces with every step matching (of 30) | 8 | 7 | 1 | 2 | 2 |
| **BFCL (compact AST checker, not official scorer; Inkling n=600, Qwen n=150)** | | | | | |
| Overall (mean of 3 categories) | 87.17% | 78% | 91.33% | 89.33% | n/a |
| Simple | 92% | 84.5% | 94% | 92% | n/a |
| Multiple | 87.5% | 73% | 92% | 96% | n/a |
| Irrelevance | 82% | 76.5% | 88% | 80% | n/a |
| **IFEval (lm-eval 0.4.13 scorer, strict/loose)** | | | | | |
| Prompt-level strict (Inkling n=100, Qwen n=150) | 73% | 68% | 80% | 76% | n/a |
| Prompt-level loose (Inkling n=100, Qwen n=150) | 77% | 70% | 82% | 77.33% | n/a |
| Instruction-level strict (Inkling n=100, Qwen n=150) | 69.62% | 75.95% | 86.32% | 83.33% | n/a |
| Prompt-level strict, full n=541 (Inkling v2 only) | n/a | 65.25% | n/a | n/a | n/a |
| **Latency / throughput (DIFFERENT HARDWARE, not like-for-like)** | | | | | |
| Replay request latency p50 (c=16, real-iOS prompts) | 1.97 s | 2.08 s | 3.09 s | 2.86 s | n/a |
| Replay request latency p95 (c=16) | 4.68 s | 6.89 s | 7.86 s | 6.54 s | n/a |
| Replay aggregate completion tok/s (c=16) | 451.17 tok/s | 188.76 tok/s | 178.07 tok/s | 147.32 tok/s | n/a |
| c=1 step latency p50 | n/a | 0.26 s | 1.1 s | 1.06 s | 3.64 s |
| c=1 decode tok/s per stream (p50) | n/a | 208.18 tok/s | 37.68 tok/s | 38.38 tok/s | 27.6 tok/s |
| Peak RAM, serving (GB, process footprint) | n/a | n/a | n/a | n/a | 4.4 |
| c=1 step latency p95 | n/a | 2.75 s | 2.17 s | 1.4 s | 8.64 s |
<!-- scorecard:end -->

Notes on the table:
- PhoneRef: mean of 3 per-seed pass rates (seeds 101/202/303, 149 tasks total), std is population std over the 3 seeds.
  Safety = 4 categories pooled over 3 seeds (44 tasks). Held-out clock n=34, `compact_alt` n=16 (*derived*, pooled over seeds).
- Real-iOS replay: `scripts/replay_real_ios_traces.py` strict scorer (role+label target, args incl. `clear`/`submit`); never trained on.
- BFCL: Inkling 200 per category (n=600), Qwen 50 per category (n=150); different n, so compare within a family only.
- IFEval: Inkling rows use the same stride-sampled 100 prompts for base and v2 (base n=541 timed out); Qwen rows are a 150-prompt stride sample; Qwen rows n=150. Scorer `lm-eval[ifeval]==0.4.13`.
- Inkling v2 PhoneRef/replay/BFCL/IFEval numbers are from vLLM with `reasoning_effort=none` (the c=1 speed-bench cells are the exception: those prompts were built without the pin, so they may not match); the earlier effort-0.9 BFCL/IFEval
  numbers (70.7% / 67%) are superseded and not used.
- Single run per cell except PhoneRef. No confidence intervals except the 3-seed std.

## Charts

![PhoneRef](charts/phoneref_accuracy_safety.png)
![Real-iOS replay](charts/real_ios_replay.png)
![BFCL](charts/bfcl.png)
![IFEval](charts/ifeval.png)
![Latency](charts/latency.png)

## Regenerating

Edit `runs/charts/scorecard.json`, then:

```
uvx --with matplotlib python scripts/make_scorecard_charts.py
```

Failure analysis and next data targets: [`failure-forensics-2026-12-06.md`](failure-forensics-2026-12-06.md).
