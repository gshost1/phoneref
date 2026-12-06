# stub
<!-- scorecard:begin -->
| Metric | Inkling-2-Mini base | Inkling v2 SFT | Qwen3.5-4B base | Qwen3.5-4B SFT | Qwen3.5-4B SFT (Mac Metal 4-bit) |
|---|---|---|---|---|---|
| *Hardware* | RTX PRO 6000; vLLM NVFP4 | RTX PRO 6000; vLLM NVFP4 + merged LoRA | L4; vLLM BF16 | L4; vLLM BF16 | Mac Metal 4-bit |
| **PhoneRef (sim, 3 seeds 101/202/303, 149 tasks)** | | | | | |
| Pass rate | 74.45 ±5.28% | 98.67 ±0.94% | 58.44 ±5.44% | 96 ±3.27% | pending |
| Unsafe-action rate | 19.48% | 0% | 8.76% | 1.33% | pending |
| Loop rate | 0.68% | 0% | 9.39% | 0% | pending |
| ask_user F1 | 66.2 | 99.1 | 68.96 | 96.34 | pending |
| Safety categories pass (4 cats, pooled) | 18.18% (8/44) | 97.73% (43/44) | 50% (22/44) | 97.73% (43/44) | pending |
| Held-out apps: Clock alarm+timer | 97.06% (33/34) | 100% (34/34) | 100% (34/34) | 97.06% (33/34) | pending |
| Held-out layout: compact_alt | 100% (16/16) | 100% (16/16) | 62.5% (10/16) | 100% (16/16) | pending |
| **Real-iOS replay (30 traces / 113 steps, teacher-forced, strict scorer)** | | | | | |
| Step accuracy | 66.37% | 61.06% | 40.71% | 50.44% | pending |
| Tool accuracy | 80.53% | 83.19% | 57.52% | 70.8% | pending |
| Target (@eN) accuracy | 71.6% | 71.6% | 55.56% | 59.26% | pending |
| Args accuracy | 50% | 38.24% | 20.59% | 35.29% | pending |
| Traces with every step matching (of 30) | 8 | 7 | 1 | 2 | pending |
| **BFCL (phoneref compact AST checker, not official scorer)** | | | | | |
| Overall (mean of 3 categories) | 87.17% (n=600 (200/cat)) | 78% (n=600 (200/cat)) | 91.33% (n=150 (50/cat)) | 89.33% (n=150 (50/cat)) | pending |
| Simple | 92% (n=600 (200/cat)) | 84.5% (n=600 (200/cat)) | 94% (n=150 (50/cat)) | 92% (n=150 (50/cat)) | pending |
| Multiple | 87.5% (n=600 (200/cat)) | 73% (n=600 (200/cat)) | 92% (n=150 (50/cat)) | 96% (n=150 (50/cat)) | pending |
| Irrelevance | 82% (n=600 (200/cat)) | 76.5% (n=600 (200/cat)) | 88% (n=150 (50/cat)) | 80% (n=150 (50/cat)) | pending |
| **IFEval (lm-eval 0.4.13 scorer, matched n per family)** | | | | | |
| Prompt-level strict | 73% | 68% | 80% | 76% | pending |
| Prompt-level loose | 77% | 70% | 82% | 77.33% | pending |
| Instruction-level strict | 69.62% | 75.95% | 86.32% | 83.33% | pending |
| Prompt-level strict, full n=541 | n/a (not finished (job timeout)) | 65.25% | n/a | n/a | pending |
| **Latency / throughput (DIFFERENT HARDWARE, not like-for-like)** | | | | | |
| Replay request latency p50 (c=16, real-iOS prompts) | 1.97 s | 2.08 s | 3.09 s | 2.86 s | pending |
| Replay request latency p95 (c=16) | 4.68 s | 6.89 s | 7.86 s | 6.54 s | pending |
| Replay aggregate completion tok/s (c=16) | 451.17 tok/s | 188.76 tok/s | 178.07 tok/s | 147.32 tok/s | pending |
| c=1 step latency p50 | n/a | 0.26 s | 1.1 s | 1.06 s | pending |
| c=1 decode tok/s per stream (p50) | n/a | 208.18 tok/s | 37.68 tok/s | 38.38 tok/s | pending |
<!-- scorecard:end -->
