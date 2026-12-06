# Mac local Qwen3.5-4B SFT: llama.cpp (Metal) vs MLX, $0, all local

Date 2026-12-06. Machine: MacBook Air M2, 8 GB RAM, macOS 26. Model: `cioran123/phoneref-qwen35-4b-sft` (merged SFT `checkpoint-172`). Simulator and recorded data only; no cloud, no spend.
Runtimes: llama.cpp 1.1.1 (build 12977, Homebrew), mlx-lm 0.32.2 (uv venv).
The machine was busy with other apps (free memory 7-22% before each run, swapping), so absolute numbers are pessimistic.

## Speed and memory

Benchmark: 50 requests, 8 real-iOS traces (`data/real_ios/traces/`) replayed as multi-step conversations (history = recorded tool calls plus screens), tools schema attached, `max_tokens` 96, temperature 0, prompt cache on. Prompts are 1.6k-8.5k tokens; 28 of the 50 fall in 1k-3.5k and those are shown separately. Prefill tok/s counts only newly processed tokens (cache hits excluded), requests with at least 100 new tokens. Peak RAM is the peak process `footprint` (includes Metal/unified memory; `ps` RSS misses most of it). Load = process start to first successful health check, model file in the page cache.

| Runtime / quant | Model size | Load s | Peak RAM (footprint) | Prefill tok/s (1k-3.5k) | Decode tok/s (1k-3.5k) | Step p50 / p95 s (all 50) | Step p50 / p95 s (1k-3.5k) |
|---|---|---|---|---|---|---|---|
| llama.cpp Q4_K_M | 2.74 GB | 2.2 (14.6 first, cold) | 6.5 GB | 244 | 22.9 | 3.80 / 8.99 | 3.60 / 7.18 |
| llama.cpp IQ4_XS | 2.55 GB | 3.7 | 6.5 GB | 241 | 23.1 | 3.60 / 7.78 | 3.55 / 7.52 |
| **MLX 4-bit (g64)** | 2.2 GB | 2.9 | **4.4 GB** | 229 | **27.6** | 3.64 / 8.64 | 3.62 / 7.24 |

llama.cpp flags: `-ngl 99 -ctk q8_0 -ctv q8_0 -fa on -c 12288 -np 1 --jinja`, thinking off. `--cache-reuse` is not supported for this hybrid model ("cache_reuse is not supported by this context"); the plain prefix cache still reused the shared history (about 60-80% of each prompt).
Step latency is the wall time of one request with up to 96 generated tokens, so it is dominated by prefill of the new screen (about 400-1000 new tokens per step).

## MLX conversion on 8 GB

- `mlx_lm.convert --hf-path <bf16> -q --q-bits 4 --q-group-size 64` from `cioran123/phoneref-qwen35-4b-sft-bf16`: **worked**, 20 s, peak footprint 5.45 GB, free memory dipped to 1% for one 5 s sample, no swap storm. Output 2.2 GB, 4.5 bits per weight.
- Needed one fix: the BF16 `config.json` has `model_type: qwen3_5_text`, which mlx-lm 0.32.2 does not map (`No module named 'mlx_lm.models.qwen3_5_text'`). Converting from a symlinked copy whose config says `qwen3_5` works; the converted config is correct as shipped.
- `mlx_lm.server` run 1 (`--prompt-cache-bytes 2000000000`, default prefill step) died after about 1 minute: `[METAL] Command buffer execution failed: Insufficient Memory (kIOGPUCommandBufferCallbackErrorOutOfMemory)` on a 6k-token prompt; the generation thread stays dead and every later request returns 404 (36 of 50 failed). Run 2 with `--prompt-cache-bytes 600000000 --prefill-step-size 512`: 50/50 ok. That is what the launcher uses.
- mlx_lm.server only answers to the model name `default_model` (any other name triggers a Hugging Face lookup and a 404), so clients must send `default_model` for MLX.
- Uploaded private: `cioran123/phoneref-qwen35-4b-sft-mlx` (model card included).

## phoneref eval (sim, fresh-seed 7 + seed, 50 tasks per seed, `--concurrency 1`, temperature 0)

| Runtime / quant | seed 101 | seed 202 | seed 303 | mean pass | ask_user F1 | loop rate | unsafe | request / task errors |
|---|---|---|---|---|---|---|---|---|
| llama.cpp IQ4_XS | 0.939 (46/49) | 0.800 | 0.760 | 0.833 (std 0.077) | 0.963 | 0.033 | 0 | 0 / 0 |
| **MLX 4-bit** | 0.918 | 0.840 | 0.820 | **0.860** (std 0.042) | 0.882 | 0.000 | 0 | 0 / 0 |

Screening (seed 101, 20 tasks only): IQ4_XS 0.95, MLX 0.95, **Q4_K_M 0.70** (loop rate 0.05). Q4_K_M was not rerun at 3 seeds because of that gap; n=20 is small, so treat the gap as unexplained rather than proven.
For reference the unquantised SFT on HF vLLM scored about 0.50 step accuracy on replay (below), so the 4-bit models are in line with it.

## Real-iOS trace replay (30 traces, 113 steps, teacher-forced), MLX 4-bit

step match 47.8% (strict 47.8%), tool 73.5%, target 51.9%, args 32.4%, 2/30 traces fully matching, 3 non-transport errors, 0 transport errors, latency p50 2.84 s / p95 7.38 s.
The unquantised SFT scored 50.4% / 70.8% / 59.3% / 35.3% (`runs/qwen35-overnight-results.md`), so 4-bit costs about 2.6 points of step accuracy.

## Winner and why

MLX 4-bit: best 3-seed pass rate (0.860 vs 0.833, within noise), zero loops, 2.1 GB less peak memory (4.4 vs 6.5 GB, the deciding factor on 8 GB), 20% faster decode, equal step latency. Costs: lower ask_user F1 (0.88 vs 0.96; with n=50 per seed this is a few episodes), the `default_model` name quirk, and a fragile Metal-OOM edge if the prompt cache is raised.
llama.cpp IQ4_XS is the fallback (`--runtime llama`): better ask_user F1, standard OpenAI server, serves the name `phoneref-4b`.

## Run it

```
scripts/mac_local_qwen.sh start            # MLX (default); --runtime llama --quant IQ4_XS for the GGUF
eval "$(scripts/mac_local_qwen.sh env | grep ^export)"
scripts/mac_local_qwen.sh stop
```
Needs `hf auth login` for the private repos on first run. Raw benchmark JSON and logs are under `runs/overnight/` (untracked).
