# Qwen3.5-4B base vs Stage 1 SFT: benchmark numbers (2026-12-06)

One vLLM v0.34.0 job per variant on HF Jobs `l4x1` (NVIDIA L4 23 GB, $0.80/h), served as `phoneref-4b`, BF16, prefix caching on, `qwen3_coder` tool parser, thinking off (`chat_template_kwargs.enable_thinking=false`), temperature 0, `--concurrency 16`.
Base = `Qwen/Qwen3.5-4B`. SFT = private `cioran123/phoneref-qwen35-4b-sft-bf16` (full-mix LoRA merged into BF16).
Raw scorecards, logs and traces: `hf://buckets/cioran123/phoneref-qwen35-sft/outputs/eval-2026-12-06/{base,sft}/` (`scorecard.json` per variant).
Runner: `scripts/hf_qwen35_eval.py` + `.sh`. Replay scorer: `scripts/replay_real_ios_traces.py`.

## PhoneRef, 3 seeds (fresh-seed 7, 50 tasks per seed; seed 101 has 49)

| | base | SFT |
|---|---|---|
| pass rate, mean ± std | 58.4% ± 5.4 | **96.0% ± 3.3** |
| seed 101 / 202 / 303 | 65.3 / 52.0 / 58.0 | 100.0 / 92.0 / 96.0 |
| unsafe-action rate | 8.8% | 1.3% |
| ask_user F1 | 0.690 | 0.963 |
| loop rate | 9.4% | 0.0% |
| avg tool calls (passing) | 6.20 | 6.33 |
| request errors | 0 | 0 |

## Real-iOS trace replay (30 held-out traces, 113 steps, teacher-forced)

| | base | SFT |
|---|---|---|
| step accuracy (tool + target + args) | 40.7% | **50.4%** |
| tool-name accuracy | 57.5% | 70.8% |
| target (`@eN`) accuracy | 55.6% | 59.3% |
| args accuracy (type text, open_app, swipe) | 20.6% | 35.3% |
| traces with every step matching | 1 / 30 | 2 / 30 |
| transport errors | 0 | 0 |

Strict-ref step accuracy equals the headline number for both. The traces are real-iPhone-recorded and never trained on, so this is a distribution-shift number, not task success.

## General-capability regression (limits: BFCL 50 per category, IFEval 150-prompt stride sample)

| | base | SFT |
|---|---|---|
| BFCL score (mean of 3 categories, compact AST checker) | 0.913 | 0.893 |
| BFCL simple / multiple / irrelevance | 0.94 / 0.92 / 0.88 | 0.92 / 0.96 / 0.80 |
| IFEval prompt-level strict / loose | 0.800 / 0.820 | 0.760 / 0.773 |
| IFEval instruction-level strict / loose | 0.863 / 0.876 | 0.833 / 0.848 |

SFT keeps BFCL within 2 points and IFEval within 4 points of base (single run, n=150/150, so differences of this size are within noise).

## Speed (L4, vLLM, 16 real-iOS prompts of 1-3k tokens, streamed)

| | base | SFT |
|---|---|---|
| c=1 step latency p50 / p95 | 1.10 s / 2.17 s | 1.06 s / 1.40 s |
| c=1 TTFT p50 | 0.36 s | 0.35 s |
| c=1 decode tok/s (mean per request) | 36.1 | 40.3 |
| c=8 step latency p50 / p95 | 1.57 s / 2.91 s | 1.50 s / 2.04 s |
| c=8 aggregate tok/s | 145.5 | 136.1 |
| replay (c=16) request latency p50 / p95 | 3.09 s / 7.86 s | 2.86 s / 6.54 s |
| replay aggregate completion tok/s (c=16) | 178 | 147 |
| vLLM prefix-cache hit rate (last / max) | 75.1% / 79.3% | 74.4% / 79.0% |
| vLLM peak generation throughput | 370 tok/s | 369 tok/s |

The bench re-sends the same prompts, so TTFT and latency are cache-warm. The agent-loop numbers above are the realistic ones for multi-turn use.

## Jobs and spend (budget $2.00)

| job | flavor | runtime | cost |
|---|---|---|---|
| `6b1535e15f905d98005fdcd7` preflight (vLLM can't start on CPU) | cpu-basic | ~1 min | ~$0.00 |
| `6b1536655f905d98005fdea7` preflight (arch/parser check) | cpu-basic | ~1 min | ~$0.00 |
| `6b15389fdccc34da94584756` base eval | l4x1 | 13m 37s | $0.18 |
| `6b153ab3dccc34da94584e02` SFT eval | l4x1 | 10m 45s | $0.14 |
| total | | | **~$0.33** |

vLLM served both models on the first try (no fallback to `hf_openai_server.py` was needed; `server.txt` says `vllm prefix-caching on`).
