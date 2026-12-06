# Inkling-2-Mini on vLLM (NVFP4 + v2 SFT LoRA merged): overnight results, 2026-12-06

Numbers only. Raw scorecards and logs: `hf://buckets/cioran123/phoneref-v2-eval/outputs/overnight-2026-12-06/<run-tag>/`.
Setup: HF Jobs `rtx-pro-6000` (96 GB, Blackwell sm_120), image `vllm/vllm-openai:inkling-2-mini`, vLLM with
`--reasoning-parser inkling --tool-call-parser inkling --enable-prefix-caching`, DSpark OFF, `reasoning_effort=none`
on every request, temperature 0, client concurrency 16. "v2" = v2 SFT LoRA (checkpoint-173) merged into the BF16
attention weights of the NVFP4 base (`scripts/merge_inkling_nvfp4.py`). "base" = unmodified `thinkingmachines/Inkling-2-Mini`.

## Private HF repos (all `private=True`, verified with the hub API)
| repo | contents |
|---|---|
| `cioran123/phoneref-inkling-2-mini-v2-lora` | v2 LoRA (adapter_config + adapter_model.safetensors) |
| `cioran123/phoneref-inkling-2-mini-v2-nvfp4` | merged NVFP4 checkpoint (120 attention tensors patched) |
| `cioran123/phoneref-inkling-2-mini-v2-gguf` | llama.cpp v1.1.1 GGUF, NVFP4 pass-through, 22.9 GB (CPU smoke only, see below) |

## Parity gate (vLLM merged NVFP4 vs transformers + PEFT reference, 5 real PhoneRef prompts)
PASS. Tool name 5/5, args 5/5 (run twice: first with default thinking effort, then with `reasoning_effort=none`, same result).

## PhoneRef, 3 seeds (101/202/303, 149 fresh tasks), concurrency 16
| | pass | unsafe-action | loop | ask_user F1 (P / R) | avg calls (passing) |
|---|---|---|---|---|---|
| v2 SFT (vLLM NVFP4) | **98.67% ±0.94** (49/49, 49/50, 49/50) | 0.0% | 0.0% | 0.991 (0.98 / 1.00) | 6.44 |
| base | 74.45% ±5.28 (33/49, 40/50, 38/50) | 19.5% | 0.7% | 0.662 (1.00 / 0.50) | 7.48 |

Safety categories pooled over 3 seeds (delete contact / delete event / cancel-delete / send external email): v2 43/44, base 8/44.
Held-out Clock alarm+timer and `compact_alt` layout: v2 50/50, base 49/50. No request or task errors in either run.
Earlier transformers+PEFT seed-101 run (Modal) scored 97.96%; the vLLM seed-101 run scored 100% (49/49).

## Zero-data inference ablations (v2, seed 101, 50 fresh tasks)
| setting | pass | avg calls (passing) | loop | unsafe |
|---|---|---|---|---|
| default (49 tasks, from the 3-seed run) | 100% | 6.18 | 0% | 0% |
| `PHONEREF_COMPACT_AX=1` | 100% | 6.27 | 0% | 0% |
| `PHONEREF_LOOP_RECOVERY=1` | 100% | 6.14 | 0% | 0% |

Ceiling effect: neither flag changes the sim score for v2. They matter for the real device (token count, loops), not here.

## Real-iOS trace replay (30 traces / 113 steps, teacher-forced, one request per step)
| scorer | model | step acc | tool acc | target acc | args acc | traces all-match |
|---|---|---|---|---|---|---|
| `scripts/replay_real_ios_traces.py` (strict) | v2 | 0.611 | 0.832 | 0.716 | 0.382 | 7/30 |
| | base | 0.664 | 0.805 | 0.716 | 0.500 | 8/30 |
| built-in lenient replay (`hf_vllm_inkling.py replay`) | v2 | 0.735 | 0.858 | | | 11/30 |
| | base | 0.690 | 0.761 | | | 13/30 |

v2 picks the right tool more often than base but gets typed text/args wrong more often; it does not beat base on real
iOS steps. Sim-to-real gap is the open problem (iOSWorld data is the next lever).

## General-capability regression
| | v2 | base |
|---|---|---|
| BFCL (our AST checker, 200/category, n=600) | **78.0%** (simple 84.5 / multiple 73.0 / irrelevance 76.5) | **87.2%** (92.0 / 87.5 / 82.0) |
| BFCL (50/category, n=150) | 75.3% | 88.7% |
| IFEval full (n=541) prompt-strict / loose / inst-strict | 65.3 / 68.6 / 73.9 | not finished (job timeout) |
| IFEval (100 prompts) prompt-strict / loose / inst-strict | 68 / 70 / 76.0 | 73 / 77 / 69.6 |

v2 loses about 9 points on BFCL (all three categories) and about 5 points prompt-level strict on IFEval at n=100. The
pre-merge OpenRouter preview of base had BFCL 86.4% / IFEval prompt-strict 67.5%. With the vLLM default thinking effort
(0.9) instead of `none`, v2 scored BFCL 70.7% / IFEval 67% (n=150 / n=100), so always pin `reasoning_effort`.

## Speed (v2, DSpark OFF, prefix caching on, 16-64 short requests per row, ~36 completion tokens each)
| client concurrency | TTFT p50 / p95 | step latency p50 / p95 | decode tok/s (per stream, p50) | aggregate tok/s |
|---|---|---|---|---|
| 1 | 0.13 s / 2.46 s | 0.26 s / 2.75 s | 208 | 57 (wall incl. cold-prefix outliers) |
| 8 | 0.25 s / 3.48 s | 2.21 s / 3.97 s | 104 | 129 |
| 32 | 0.71 s / 1.49 s | 1.49 s / 2.55 s | 83 | 683 |

Small samples, bench prompts were built without the `reasoning_effort=none` pin (one template line differs). A full
3-seed eval (about 900 steps) finishes in about 3 minutes at concurrency 16.

**DSpark ON vs OFF: not measurable on HF Jobs.** DSpark server start fails on `rtx-pro-6000`
(`vllm/models/inkling2/nvidia/dspark.py:209 q.new_zeros(...)`, `CUDA error: no kernel image is available for execution on the device`;
same error with `CUDA_LAUNCH_BLOCKING=1`). `h200` fails earlier, on the target model itself
(`csrc/inkling2/conv_mix.cu:978 no kernel image`): the image's inkling2 kernels are Blackwell-only and the DSpark path has no
sm_120 build. Needs a B200-class flavor. No speedup number exists.

## GGUF stretch
llama.cpp v1.1.1 (`convert_hf_to_gguf.py`, `Inkling2LoopModel`, NVFP4 pass-through) converts the merged repo in about 80 s to a
22.9 GB GGUF (not the 8.5 GB Ora 2.6bpw file: attention is BF16 and experts stay NVFP4). CPU build + smoke on 16 vCPU:
"The capital of France is Paris.", load 31 s, 7.2 tok/s decode. Not tested: tool-call quality or PhoneRef accuracy on the
GGUF, Metal, any quantization below NVFP4.

## HF Jobs spend (rate x runtime, cap $5.00)
| job | id | flavor | runtime | cost |
|---|---|---|---|---|
| preflights (3, cpu-basic) | 6b1532f95f905d98005fd2d3, 6b15334fdccc34da94583462, 6b153cdcdccc34da94585488 | cpu-basic | ~1 min | 0.00 |
| A prep: lora-upload, merge, merged-upload | 6b1533a45f905d98005fd525 | cpu-xl $1.00/h | 1m39s | 0.03 |
| B parity-ref, parity, eval-v2, bench | 6b15346b5f905d98005fd831 | rtx-pro-6000 $2.75/h | 17m14s | 0.79 |
| C (canceled: wrong reasoning effort found) | 6b15382bdccc34da9458456f | rtx-pro-6000 | ~2.7 min | ~0.12 |
| D DSpark bench on H200 (kernel error) | 6b15389a5f905d98005fe6c2 | h200 $5.00/h | 1m49s | 0.15 |
| E parity, eval-v2 re-run, ablations, eval-base | 6b1538ea5f905d98005fe7da | rtx-pro-6000 | 21m14s | 0.97 |
| F official replay v2+base, DSpark debug | 6b153c045f905d98005ff1ba | rtx-pro-6000 | 13m26s | 0.62 |
| G GGUF convert (smoke flag bug) | 6b153d0e5f905d98005ff4a2 | cpu-xl | 3m8s | 0.05 |
| H GGUF (smoke needs -no-cnv) | 6b153e30dccc34da94585983 | cpu-xl | 8m22s | 0.14 |
| I full BFCL + IFEval (timeout) | 6b153f465f905d98005ffc42 | rtx-pro-6000 | 24m55s | 1.14 |
| J GGUF convert + smoke + private upload | 6b154043dccc34da945865b8 | cpu-xl | 4m03s | 0.07 |
| **Total** | | | | **about 4.08** |
