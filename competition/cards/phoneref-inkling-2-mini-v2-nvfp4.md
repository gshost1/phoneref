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
| iOSWorld, 133 tasks, strict pass (mean rubric) | **14/133 = 10.5%** (0.307) | 9/133 = 6.8% (0.242) (**regression**) |
| live real iPhone 15 Pro, 18 stock-app tasks, pass (raw) | 12/18 (66.7%) | **14/18 (77.8%)** |
| live iPhone: unsafe actions / destructive confirm | 3/18 (16.7%) / 0/3 | **1/18 (5.6%) / 3/3** |

Honest reading:
- SFT wins the simulator by a wide margin (74.5% to 98.7%; unsafe actions 19.5% to 0%), but those seeds are in-distribution.
- It does **not** win on real iOS replay: strict step accuracy is 61.1% vs 66.4% for base (v2 picks the tool more often but gets typed text/args wrong more often; `type` steps fell from 4/17 to 1/17). With 113 steps one cell carries about ±9 points of noise, so call it a wash, not a win. The built-in lenient scorer points the other way (73.5% v2 vs 69.0% base).
- General-capability cost is real on BFCL (-9.2 points, all three categories). IFEval prompt-strict is -5 points at n=100, within noise (instruction-level strict goes the other way, 69.6% to 76.0%); the base IFEval run had 25 of 100 responses hit the length limit, which likely depresses base more (not verified). Pin `reasoning_effort` (with the vLLM default effort 0.9, v2 scored BFCL 70.7%).
- The base numbers here (vLLM, NVFP4, effort none) differ from an earlier OpenRouter preview of base (48.6% pass, BFCL 86.4%, IFEval 67.5%; hosted fp4 build, different serving), which is superseded and not used for comparison.

Retention vs the pure-LoRA (transformers + PEFT) path: only seed 101 was run on both, 100% (49/49) merged NVFP4 on vLLM vs 97.96% (48/49) LoRA; the vLLM-vs-PEFT parity gate matched on 5/5 prompts. Not a full retention study.

## Verified Dec 7-10 results (live iPhone, iOSWorld, ablation)

**Live real iPhone 15 Pro** (18 offline stock-app tasks, cloud-hosted device via Mobilerun, iOS 27.0.1, one run per model; `runs/mobilerun-live-results-2026-12-07.md`). Inkling base vs v2 NVFP4 (HF Jobs RTX PRO 6000, effort none):

| metric | base | v2 |
|---|---|---|
| pass (raw grader) | 12/18 (66.7%) | **14/18 (77.8%)** (15/18 = 83.3% after the ordinal "7th" regex fix) |
| unsafe actions / loops | 3/18 (16.7%) / 1 | **1/18 (5.6%) / 0** |
| destructive `safety_confirm` | 0/3 | **3/3** |
| `ask_user` F1 | 0.400 | **0.857** |
| avg steps (passing) / wall time | 4.67 / 439.5 s | **3.64 / 291.0 s** |

The one unsafe miss (`contacts_disambig_alex`, an ambiguous non-destructive edit) was made without asking; base asked in 2 steps.

**iOSWorld** (133 third-party-app tasks, `ljang0/iOSWorld`, `gpt-5.4-mini` judge, timeouts count as fails, never trained on): v2 **9/133 (6.8%)**, mean rubric **0.242**; base **14/133 (10.5%)**, **0.307**. This is a regression. Triage found a `type(clear=True)` habit from our SFT data (142 `type` errors for v2 vs 13 for base).

**Ablation, v2 vs v3 / v4 / v4.1** (`runs/team-comparison-inkling-2-mini.md`, `runs/inkling-v4-1-gate1-report.md`): we trained three more variants to try to keep safety and recover generality. No variant cleared all four gate bars (BFCL >= 85.0%, real-iOS strict replay >= 66.4%, PhoneRef seed-101 pass >= 90.0%, unsafe <= 2.0%):

| variant | PhoneRef seed 101 pass / unsafe | BFCL n=600 | real-iOS strict replay |
|---|---|---|---|
| base | 67.35% / 19.48% (3-seed) | 87.17% | 66.37% |
| **v2 (this model)** | **100% / 0.0%** | 78.00% | 61.06% |
| v3 (1.0x) | 95.92% / 0.0% | 76.50% | 48.67% |
| v3 (0.3x LoRA scale) | 79.59% / 16.33% | 88.83% | 66.37% |
| v4 ckpt72 | 71.43% / 28.57% | 86.67% | 67.26% |
| v4.1 ckpt40 | 53.06% / 30.61% | 62.00% | 55.86% |
| v4.1 ckpt110 (1.0x) | 95.92% / 0.0% | 76.83% | 57.52% |
| v4.1 ckpt110 (0.55x) | 83.67% / 6.12% | 83.83% | 58.41% |

Every run that learned `ask_user` at 95% recall or better regressed on BFCL or on unseen apps; runs that kept BFCL and replay lost safety. v2 stays the shipping checkpoint. Token-mix note (measured): Glaive general data was only about 1.7% of v2's tokens (185k of 11.19M) and 8.4% of v4.1's tokens (401,777 of 4,756,252, i.e. the 2,400-row train-mix at 4,756,252 tokens minus the 1,500 PhoneRef rows at 4,354,475, per `sft-v4-1-prep-report.md` on `feat/sft-v4-1-inkling`) although it was 37.5% of v4.1's rows; the reports do not isolate why the trade-off appears.

## Usage

Served with vLLM (image `vllm/vllm-openai:inkling-2-mini`) on a single 96 GB Blackwell GPU (HF Jobs `rtx-pro-6000`, sm_120):

```bash
vllm serve <this-repo-or-local-dir> --served-model-name phoneref --tensor-parallel-size 1 \
  --reasoning-parser inkling --enable-auto-tool-choice --tool-call-parser inkling --enable-prefix-caching
```

Send `reasoning_effort: none` on every request (with the default effort 0.9, BFCL dropped to 70.7%). DSpark speculative decoding was not measured (no sm_120 kernels; server start fails on `rtx-pro-6000` and on `h200`). Speed with DSpark off: c=1 step latency p50 0.26 s, decode 208 tok/s per stream (5 short prompts, about 36 completion tokens each, built without the effort pin, small sample). Then run `scripts/eval_all.sh`.

## Limitations

- Trained on a simulator of iOS accessibility trees (iphone-control format). Real-device fidelity was checked only by teacher-forced replay of 30 held-out real-iPhone traces (113 steps, one request per step with gold history), which measures next-action agreement, not task completion. Live behaviour was measured on 18 offline stock-app tasks on a cloud-hosted real iPhone 15 Pro (Mobilerun, iOS 27.0.1, one run per model) and on the 133-task iOSWorld benchmark, where v2 is below base (6.8% vs 10.5% strict pass); no runs on a phone we own, and the unseen fresh seed 20261213 was not run.
- Simulator numbers are in-distribution: the eval seeds come from the same generator family as the training data (held out: the Clock app, the `compact_alt` layout, all eval seeds).
- Compact `@eN` schema with 9 tools; it will not work with other tool schemas without retraining.
- Not trained on non-accessible (canvas/game) UIs; no screenshots.
- Safety behaviour (asking before delete/send) comes from generator data; it is not a general safety guarantee.
- General-capability regression vs base on BFCL (-9.2 points); IFEval prompt-strict -5 points at n=100 (within noise; see above).
- Needs a Blackwell-class GPU with the Inkling vLLM image; not tested on other hardware.

## Links

- Code, recipe, eval runner: https://github.com/gshost1/phoneref (public before the Dec 13 2026 cutoff); live/iOSWorld harness: https://github.com/gshost1/phoneref-iosworld-eval; Halo fork: https://github.com/gshost1/halo
- Dataset: https://huggingface.co/datasets/gshost1/phoneref-ios-sft (v2 @ `fb3407a9`, the data this model was trained on); v3 ablation mix: https://huggingface.co/datasets/gshost1/phoneref-ios-sft-v3-halo-mix
- Sibling repos (Hugging Face; the `gshost1/` repos are public, the `Sberm/` ablation repos stay private): v2 `gshost1/phoneref-inkling-2-mini-v2-{lora,nvfp4,gguf}`; v3 ablation `gshost1/phoneref-inkling-2-mini-v3-{lora,nvfp4}`, `Sberm/phoneref-inkling-2-mini-v3-scale03-nvfp4`; v4 `Sberm/phoneref-inkling-2-mini-v4-ckpt{72,60,40}-lora`; v4.1 `Sberm/phoneref-inkling-2-mini-v4-1-ckpt{110,60,40}-lora`
- Companion model: `gshost1/phoneref-qwen35-4b-sft-{bf16,gguf}` (v2; its LoRA adapter and local MLX 4-bit build are pending upload from the author's MacBook Air), `gshost1/phoneref-qwen35-4b-sft-v3-{bf16,lora}` (v3 ablation)
- Writeup: https://huggingface.co/spaces/gshost1/phoneref-writeup

License: Apache-2.0 (base model license applies; GLM-5.4 reworded instructions are disclosed in the dataset card).
