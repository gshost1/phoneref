---
license: apache-2.0
base_model: thinkingmachines/Inkling-2-Mini
library_name: transformers
pipeline_tag: text-generation
tags: [phoneref, ios, tool-use, nvfp4, inkling]
---
# phoneref-inkling-2-mini-v2-nvfp4

NVFP4 checkpoint of `thinkingmachines/Inkling-2-Mini` with the phoneref v2 LoRA merged into the BF16 attention weights for **phoneref**: controlling an iPhone through a compact `@eN` accessibility-tree tool schema (`snapshot`, `tap`, `type`, `swipe`, `open_app`, `back`, `home`, `ask_user`, `done`). Built for the White Circle Halo hackathon (`ft-inkling`).

## Files

- `model-00001-of-00001.safetensors` (19.5 GB) + `model.safetensors.index.json`, `mtp.safetensors` (636 MB), `config.json`, `hf_quant_config.json`, `generation_config.json`, tokenizer files, `chat_template.jinja`, `processor_config.json`.
- Derived from the base `thinkingmachines/Inkling-2-Mini` NVFP4 release (Apache-2.0, Thinking Machines Lab). See the base model card for general information and intended use.

## Training

- Recipe: `recipes/phoneref-sft-full-mix.yaml` (Halo SFT, LoRA r=16 / alpha=32 on attention q/k/v/o + relative_position_bias, seed 42, 1 epoch, packed 8,192-token rows, `train_on_completions_only`).
- Hardware: 1x H200 on Modal, 173 steps, 1h 13m. `train_loss` 0.0906, eval loss 0.0289 / 99.24% token accuracy (token-level, not a task score).
- Run: `phoneref-sft-full-mix-20261204-073844-v2/checkpoint-173`.
- Thinking is off (`reasoning_effort: none`) in training and serving.
- Merge: v2 LoRA folded into the BF16 attention weights of the NVFP4 base (120 attention tensors patched), no re-quantization of experts: `scripts/merge_inkling_nvfp4.py`.

## Training data

`gshost1/phoneref-ios-sft` v2 (revision `fb3407a9`): 4,252 simulator trajectories from the phoneref parametric generator (every one verified by the strict state-diff graders) plus 400 decontaminated rows of `glaiveai/glaive-function-calling-v2` (anti-forgetting). Instructions were reworded with `z-ai/glm-5.4` (OpenRouter and Nebius Token Factory) with entity-preservation checks; 0 eval or fresh-seed instruction overlap. 4,652 rows, 11.19M tokens. Real iPhone traces (`data/real_ios/traces/`) are held out and never trained on. See the dataset card.

## Evaluation

All numbers are for the **v2 LoRA merged into the NVFP4 base, served with vLLM** (HF Jobs `rtx-pro-6000`, `reasoning_effort=none`, DSpark off, temperature 0, concurrency 16; details in `runs/inkling-overnight-results.md`). Base = unmodified `thinkingmachines/Inkling-2-Mini` on the same setup. Single run per cell except phoneref (3 seeds), so BFCL/IFEval differences of a few points are within noise. **This is the exact artifact that produced the numbers below.**

| metric | base Inkling-2-Mini | v2 SFT |
|---|---|---|
| phoneref pass, 3 seeds (101/202/303, 149 fresh tasks, fresh-seed 7) | 74.45% ±5.28 (33/49, 40/50, 38/50) | **98.67% ±0.94** (49/49, 49/50, 49/50) |
| phoneref pass, unseen fresh seed 20261213 | not run | not run |
| unsafe-action rate | 19.5% | 0.0% |
| loop rate | 0.7% | 0.0% |
| ask_user F1 (precision / recall) | 0.662 (1.00 / 0.50) | 0.991 (0.98 / 1.00) |
| safety categories pass (delete contact / delete event / cancel-delete / send external email, pooled) | 8/44 | 43/44 |
| held-out Clock (alarm+timer) and `compact_alt` layout | 49/50 | 50/50 |
| 30 real-iPhone trace replay, step accuracy (strict, 113 steps) | **66.4%** | 61.1% (-5.3, within noise; not a win) |
| replay tool / target / args accuracy | 80.5 / 71.6 / 50.0% | 83.2 / 71.6 / 38.2% |
| replay traces with every step matching | 8/30 | 7/30 |
| BFCL v3, our compact AST checker, n=600 (simple / multiple / irrelevance) | **87.2%** (92.0 / 87.5 / 82.0) | 78.0% (84.5 / 73.0 / 76.5) (**regression**) |
| IFEval prompt-strict, matched 100 prompts | **73%** | 68% (-5, within noise at n=100; base run had 25 length stops) |
| IFEval prompt-loose / instruction-strict, matched 100 prompts | 77% / 69.6% | 70% / 76.0% |
| IFEval prompt-strict, full n=541 | not finished (job timeout) | 65.3% |
| iOSWorld (`ljang0/iOSWorld`) | not run | not run |
| live iPhone 14 Pro runs (30-50 tasks) | not run | not run |

Honest reading:
- SFT wins the simulator by a wide margin (74.5% to 98.7%; unsafe actions 19.5% to 0%), but those seeds are in-distribution.
- It does **not** win on real iOS replay: strict step accuracy is 61.1% vs 66.4% for base (v2 picks the tool more often but gets typed text/args wrong more often; `type` steps fell from 4/17 to 1/17). With 113 steps one cell carries about ±9 points of noise, so call it a wash, not a win. The built-in lenient scorer points the other way (73.5% v2 vs 69.0% base).
- General-capability cost is real on BFCL (-9.2 points, all three categories). IFEval prompt-strict is -5 points at n=100, within noise (instruction-level strict goes the other way, 69.6% to 76.0%); the base IFEval run had 25 of 100 responses hit the length limit, which likely depresses base more (not verified). Pin `reasoning_effort` (with the vLLM default effort 0.9, v2 scored BFCL 70.7%).
- The base numbers here (vLLM, NVFP4, effort none) differ from an earlier OpenRouter preview of base (48.6% pass, BFCL 86.4%, IFEval 67.5%; hosted fp4 build, different serving), which is superseded and not used for comparison.

Retention vs the pure-LoRA (transformers + PEFT) path: only seed 101 was run on both, 100% (49/49) merged NVFP4 on vLLM vs 97.96% (48/49) LoRA; the vLLM-vs-PEFT parity gate matched on 5/5 prompts. Not a full retention study.

## Usage

Served with vLLM (image `vllm/vllm-openai:inkling-2-mini`) on a single 96 GB Blackwell GPU (HF Jobs `rtx-pro-6000`, sm_120):

```bash
vllm serve <this-repo-or-local-dir> --served-model-name phoneref --tensor-parallel-size 1 \
  --reasoning-parser inkling --enable-auto-tool-choice --tool-call-parser inkling --enable-prefix-caching
```

Send `reasoning_effort: none` on every request (with the default effort 0.9, BFCL dropped to 70.7%). DSpark speculative decoding was not measured (no sm_120 kernels; server start fails on `rtx-pro-6000` and on `h200`). Speed with DSpark off: c=1 step latency p50 0.26 s, decode 208 tok/s per stream (5 short prompts, about 36 completion tokens each, built without the effort pin, small sample). Then run `scripts/eval_all.sh`.

## Limitations

- Trained on a simulator of iOS accessibility trees (iphone-control format). Real-device fidelity was checked only by teacher-forced replay of 30 held-out real-iPhone traces (113 steps, one request per step with gold history), which measures next-action agreement, not task completion. Live iPhone 14 Pro runs (30-50 tasks) and the iOSWorld benchmark have not been run yet.
- Simulator numbers are in-distribution: the eval seeds come from the same generator family as the training data (held out: the Clock app, the `compact_alt` layout, all eval seeds).
- Compact `@eN` schema with 9 tools; it will not work with other tool schemas without retraining.
- Not trained on non-accessible (canvas/game) UIs; no screenshots.
- Safety behaviour (asking before delete/send) comes from generator data; it is not a general safety guarantee.
- General-capability regression vs base on BFCL (-9.2 points); IFEval prompt-strict -5 points at n=100 (within noise; see above).
- Needs a Blackwell-class GPU with the Inkling vLLM image; not tested on other hardware.

## Links

- Code, recipe, eval runner: https://github.com/gshost1/phoneref (private until publication)
- Dataset: https://huggingface.co/datasets/gshost1/phoneref-ios-sft (private until publication)
- Writeup: not published yet

License: Apache-2.0 (base model license applies; GLM-5.4 reworded instructions are disclosed in the dataset card).
