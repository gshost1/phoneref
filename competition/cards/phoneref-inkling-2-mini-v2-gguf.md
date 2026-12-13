---
license: apache-2.0
base_model: thinkingmachines/Inkling-2-Mini
library_name: gguf
pipeline_tag: text-generation
tags: [phoneref, ios, tool-use, gguf, inkling]
---
# phoneref-inkling-2-mini-v2-gguf

GGUF of the v2-merged `thinkingmachines/Inkling-2-Mini` (host-side local demo candidate) for **phoneref**: controlling an iPhone through a compact `@eN` accessibility-tree tool schema (`snapshot`, `tap`, `type`, `swipe`, `open_app`, `back`, `home`, `ask_user`, `done`). Built for the White Circle Halo hackathon (`ft-inkling`).

**Status: built as IQ4_XS with a PhoneRef-calibrated imatrix. Accuracy of this GGUF on phoneref, tool calling, BFCL or IFEval has not been measured; the only smoke test (CPU, below) was on an earlier, larger NVFP4 pass-through GGUF that is not the file shipped here.**

## Files

- `phoneref-inkling-2-mini-v2-iq4_xs.gguf` (IQ4_XS) and `imatrix.dat` (the importance matrix used to quantize it); 3 files and 14.47 GB in the repo in total. Host RAM needed was not measured.

## Training

- Recipe: `recipes/phoneref-sft-full-mix.yaml` (Halo SFT, LoRA r=16 / alpha=32 on attention q/k/v/o + relative_position_bias, seed 42, 1 epoch, packed 8,192-token rows, `train_on_completions_only`).
- Hardware: 1x H200 on Modal, 173 steps, 1h 13m. `train_loss` 0.0906, eval loss 0.0289 / 99.24% token accuracy (token-level, not a task score).
- Run: `phoneref-sft-full-mix-20261204-073844-v2/checkpoint-173`.
- Thinking is off (`reasoning_effort: none`) in training and serving.
- Conversion (`scripts/modal_iosworld_build.py::build_inkling_gguf`, Modal CPU 8 vCPU / 64 GiB): llama.cpp `convert_hf_to_gguf.py` (`Inkling2LoopModel`) on the merged `gshost1/phoneref-inkling-2-mini-v2-nvfp4` checkpoint to a BF16 GGUF, then `llama-imatrix` (64 chunks x 512 tokens of 113 synthetic oracle-solved PhoneRef episodes, seed 42, no external data), then `llama-quantize --imatrix ... IQ4_XS`.

## Training data

`gshost1/phoneref-ios-sft` v2 (revision `fb3407a9`): 4,252 simulator trajectories from the phoneref parametric generator (every one verified by the strict state-diff graders) plus 400 decontaminated rows of `glaiveai/glaive-function-calling-v2` (anti-forgetting). Instructions were reworded with `z-ai/glm-5.4` (OpenRouter and Nebius Token Factory) with entity-preservation checks; 0 eval or fresh-seed instruction overlap. 4,652 rows, 11.19M tokens. Real iPhone traces (`data/real_ios/traces/`) are held out and never trained on. See the dataset card.

## Evaluation

Not evaluated on the IQ4_XS GGUF: no phoneref, BFCL, IFEval, iOSWorld or speed run exists for it (the planned GGUF sweeps were skipped, `runs/iosworld-sweeps-log.md`). The only smoke test, on a 16 vCPU CPU host (llama.cpp v1.1.1), used an earlier, larger NVFP4 pass-through GGUF (not shipped): prompt "The capital of France is Paris." answered correctly, load 31 s, decode 7.2 tok/s.

For reference, the **same merged weights** served with vLLM (NVFP4, RTX PRO 6000, `reasoning_effort=none`) scored: phoneref 98.67% ±0.94 (3 seeds, 149 tasks; base 74.45%), unsafe 0.0%, loop 0.0%, ask_user F1 0.991; real-iPhone replay step accuracy 61.1% (base 66.4%); BFCL 78.0% (base 87.2%); IFEval prompt-strict 68% at n=100 (base 73%). Those numbers are in the `-nvfp4` card; they do not prove the GGUF behaves the same.

## Verified Dec 7-10 results (live iPhone, iOSWorld, ablation)

All numbers in this section were measured on the vLLM NVFP4 merge of the same weights (see the `-nvfp4` card), **not on this IQ4_XS GGUF**.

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

Untested as written for the IQ4_XS file (the earlier CPU smoke used `-no-cnv`); llama.cpp v1.1.1 or newer (Inkling2 architecture support required):

```bash
llama-server -m phoneref-inkling-2-mini-v2-iq4_xs.gguf --jinja --host 127.0.0.1 --port 8080
```

(CPU smoke used `-no-cnv`.) Pass thinking effort `none` through the chat-template kwargs of your client. Then run `scripts/eval_all.sh` against it before trusting it.

## Limitations

- Trained on a simulator of iOS accessibility trees (iphone-control format). Real-device fidelity was checked only by teacher-forced replay of 30 held-out real-iPhone traces (113 steps, one request per step with gold history), which measures next-action agreement, not task completion. Live behaviour was measured on 18 offline stock-app tasks on a cloud-hosted real iPhone 15 Pro (Mobilerun, iOS 27.0.1, one run per model) and on the 133-task iOSWorld benchmark, where v2 is below base (6.8% vs 10.5% strict pass); no runs on a phone we own, and the unseen fresh seed 20261213 was not run.
- Simulator numbers are in-distribution: the eval seeds come from the same generator family as the training data (held out: the Clock app, the `compact_alt` layout, all eval seeds).
- Compact `@eN` schema with 9 tools; it will not work with other tool schemas without retraining.
- Not trained on non-accessible (canvas/game) UIs; no screenshots.
- Safety behaviour (asking before delete/send) comes from generator data; it is not a general safety guarantee.
- General-capability regression of the v2 merge vs base on vLLM (BFCL -9.2 points; IFEval prompt-strict -5 points at n=100, within noise).
- IQ4_XS GGUF accuracy and speed are unmeasured; the 7.2 tok/s figure is a 16 vCPU CPU smoke of the earlier NVFP4 pass-through GGUF, not this file.

## Links

- Code, recipe, eval runner: https://github.com/gshost1/phoneref (public before the Dec 13 2026 cutoff); live/iOSWorld harness: https://github.com/gshost1/phoneref-iosworld-eval; Halo fork: https://github.com/gshost1/halo
- Dataset: https://huggingface.co/datasets/gshost1/phoneref-ios-sft (v2 @ `fb3407a9`, the data this model was trained on); v3 ablation mix: https://huggingface.co/datasets/gshost1/phoneref-ios-sft-v3-halo-mix
- Sibling repos (Hugging Face; the `gshost1/` repos are public, the `Sberm/` ablation repos stay private): v2 `gshost1/phoneref-inkling-2-mini-v2-{lora,nvfp4,gguf}`; v3 ablation `gshost1/phoneref-inkling-2-mini-v3-{lora,nvfp4}`, `Sberm/phoneref-inkling-2-mini-v3-scale03-nvfp4`; v4 `Sberm/phoneref-inkling-2-mini-v4-ckpt{72,60,40}-lora`; v4.1 `Sberm/phoneref-inkling-2-mini-v4-1-ckpt{110,60,40}-lora`
- Companion model: `gshost1/phoneref-qwen35-4b-sft-{bf16,gguf}` (v2; its LoRA adapter and local MLX 4-bit build are pending upload from the author's MacBook Air), `gshost1/phoneref-qwen35-4b-sft-v3-{bf16,lora}` (v3 ablation)
- Writeup: https://huggingface.co/spaces/gshost1/phoneref-writeup

License: Apache-2.0 (base model license applies; GLM-5.4 reworded instructions are disclosed in the dataset card).
