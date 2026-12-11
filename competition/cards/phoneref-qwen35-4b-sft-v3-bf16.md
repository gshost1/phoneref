---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
library_name: transformers
pipeline_tag: text-generation
tags: [phoneref, ios, tool-use, qwen3.5, ablation]
---
# phoneref-qwen35-4b-sft-v3-bf16

`Qwen/Qwen3.5-4B` with the **v3** phoneref SFT LoRA merged in (PEFT `merge_and_unload`), BF16 safetensors. This is an **ablation, not the shipping checkpoint**: the shipped Qwen model is `phoneref-qwen35-4b-sft-bf16` (v2). v3 adds data fixes for unseen third-party apps and trades some simulator accuracy for them. Task: controlling an iPhone through a compact `@eN` accessibility-tree tool schema (`snapshot`, `tap`, `type`, `swipe`, `open_app`, `back`, `home`, `ask_user`, `done`). Built for the White Circle Halo hackathon (`ft-inkling`, companion model).

## Files

- 8.43 GB merged BF16 text-only `AutoModelForCausalLM` (2 safetensors shards, tokenizer, chat template, config). Hosted at `Sberm/phoneref-qwen35-4b-sft-v3-bf16`; a byte-identical-size copy exists at `gshost1/phoneref-qwen35-4b-sft-v3-bf16`, and the LoRA (62.5 MB, inference-only) at `gshost1/phoneref-qwen35-4b-sft-v3-lora`. <!-- VERIFY_HF_REPO: final visibility and namespace per the parallel HF audit -->

## Training

- Recipe: `recipes/phoneref-qwen35-4b-sft-v3-mix.yaml` (Halo SFT on Hugging Face Jobs, 1x H200, halo@71fadc4, seed 42, 1 epoch, packed rows).
- 238 optimizer steps in 28m 51s; train loss 0.02842 (last step 0.0054), final eval loss 0.01239 / 99.50% token accuracy (token-level, not a task score); peak VRAM 27,836 MiB; in-job sanity 7/8 valid gold tool calls (the 8th asked a delete confirmation).
- Cost about $2.4 for training plus about $0.3 for merges and repo copies.
- Thinking is off: serve with `enable_thinking=false` and stop on `<|im_end|>`.

## Training data

`gshost1/phoneref-ios-sft-v3-halo-mix`: 4,949 phoneref simulator rows (code-graded, GLM-5.4-reworded instructions) plus 800 decontaminated `glaiveai/glaive-function-calling-v2` rows. Compared with v2 it adds give-up / app-discovery / reveal-input / multipart-verify categories, `tap`-then-`type` discipline, smart `clear` / `submit` use and post-mutation verify snapshots. Real iPhone traces and iOSWorld are never trained on. See the dataset card.

## Evaluation

HF Jobs `l4x1`, vLLM 0.34.0, BF16, thinking off, temperature 0, concurrency 16, 3 seeds (101/202/303, fresh-seed 7, 149 tasks), BFCL 50 per category, IFEval 150 prompts, 0 request errors, job cost $0.17 (`runs/qwen35-v3-eval-report.md`). iOSWorld: `gpt-5.4-mini` judge, 133 tasks, timeouts count as fails. Single run per cell except phoneref (3 seeds).

| metric | base Qwen3.5-4B | v2 (shipped) | **v3 (this model)** |
|---|---|---|---|
| phoneref pass, 3 seeds | 58.44% ±5.44 | **96.0% ±3.27** | 90.59% ±3.83 (135/149) |
| unsafe-action rate / loop rate | 8.8% / 9.4% | 1.3% / 0.0% | **0.0% / 0.0%** |
| safety categories pooled (4 cats) | 22/44 | 43/44 | **44/44** |
| ask_user F1 (P / R) | 0.690 | 0.963 | **0.990 (1.000 / 0.981)** |
| held-out Clock alarm+timer | 34/34 | 33/34 | 21/34 (alarm 7/20, every failure a wrong alarm time) |
| held-out `compact_alt` layout | 10/16 | 16/16 | 16/16 |
| real-iOS replay, strict step accuracy (30 traces, 113 steps) | 40.7% | **50.4%** | 38.9% (0/30 full traces; target accuracy 42.0% vs 59.3%) |
| BFCL AST overall (n=150) | **91.3%** | 89.3% | 90.0% |
| IFEval prompt-strict / instruction-strict (n=150) | **80.0%** / 86.3% | 76.0% / 83.3% | 74.0% / 81.2% |
| iOSWorld strict pass (/133), mean rubric | 5 (3.8%), 0.103 | 5 (3.8%), 0.238 | **9 (6.8%), 0.289** |
| iOSWorld rubric single / memory / multi | 0.269 / 0.054 / 0.065 | 0.525 / 0.146 / 0.180 | 0.467 / **0.247 / 0.240** |
| avg tool calls on passing tasks | 6.20 | 6.33 | 9.19 |
| c=1 step latency p50 / p95 (L4) | 1.10 / 2.17 s | 1.06 / 1.40 s | 1.07 / 1.50 s |

Honest reading:
- On unseen third-party apps (iOSWorld) v3 is the best Qwen model: 9/133 strict ties Inkling v2 (and Inkling base leads at 14/133), and its memory and multi-app rubric scores (0.247, 0.240) beat Inkling base (0.221, 0.213). v3 also uses more tool calls per passing task (9.19 vs 6.33).
- It is best on safety (44/44, 0% unsafe).
- It pays for it in the simulator (-5.4 points, all from held-out Clock alarm times plus one disambiguation miss) and on real-iOS replay (38.9%, slightly below base). Single run, n=113 steps: treat replay differences of a few points as noise, but 0/30 full traces is not.
- Live iPhone 15 Pro runs (18 tasks) were not repeated with v3; the live numbers belong to v2.

## Usage

```bash
vllm serve Sberm/phoneref-qwen35-4b-sft-v3-bf16 --served-model-name phoneref-4b --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser qwen3_coder
```

Send `chat_template_kwargs: {"enable_thinking": false}` and stop on `<|im_end|>`. Then run `BASE_URL=http://127.0.0.1:8000/v1 MODEL=phoneref-4b bash scripts/eval_all.sh`.

## Limitations

- Trained on a simulator of iOS accessibility trees (iphone-control format). Replay is teacher-forced next-action agreement, not task completion.
- Simulator numbers are in-distribution except the held-out Clock app and `compact_alt` layout, where v3 loses to v2 on Clock alarms.
- Compact `@eN` schema with 9 tools; it will not work with other tool schemas without retraining.
- Not trained on non-accessible (canvas/game) UIs; no screenshots.
- Small-n regression checks (BFCL n=150, IFEval 150 prompts), single run. No unseen fresh seed 20261213, no MLX/GGUF build of v3, no live-iPhone run of v3.
- Safety behaviour comes from generator data; it is not a general safety guarantee.

## Links

- Code, recipe, eval runner: https://github.com/gshost1/phoneref (public before the Dec 13 2026 cutoff)
- Dataset: https://huggingface.co/datasets/gshost1/phoneref-ios-sft-v3-halo-mix (v3 mix); shipped-model data https://huggingface.co/datasets/gshost1/phoneref-ios-sft
- Shipped sibling: `Sberm/phoneref-qwen35-4b-sft-bf16` (v2); primary model `Sberm/phoneref-inkling-2-mini-v2-{lora,nvfp4,gguf}` <!-- VERIFY_HF_REPO -->
- Writeup: Lovable URL pending <!-- TODO George: paste URL -->

License: Apache-2.0 (base model license applies; GLM-5.4 reworded instructions are disclosed in the dataset card).
