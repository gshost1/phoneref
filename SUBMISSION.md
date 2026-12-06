# phoneref: local hands for cloud brains

> DRAFT. Numbers filled 2026-12-06 from the overnight results; remaining TODOs are links/videos that do not exist yet and fields to verify against the Halo template.
> Track: `ft-inkling` (Thinking Machines, Best Inkling Post-Training). Deadline: Dec 13 2026, 2:59 PM PT.

## What it is

`phoneref` lets a cloud agent (Grok Bot) drive a real iPhone through one remote MCP server (`iphone_do`, `iphone_reply`, `iphone_cancel`). A small local model, a LoRA of `thinkingmachines/Inkling-2-Mini`, reads a compact `@eN` accessibility-tree schema (9 tools: `snapshot`, `tap`, `type`, `swipe`, `open_app`, `back`, `home`, `ask_user`, `done`) and does the taps. The cloud brain never sees raw screens.

Why post-train: the base model deletes contacts and events and sends external email without asking (19.5% unsafe-action rate, 8/44 safety-category tasks passed on fresh simulator tasks). SFT on generator-verified trajectories takes that to 0% unsafe and 43/44 in the simulator; real-device transfer is weaker (see Results).

## Platforms used

- **Hugging Face**: model/adapter/dataset hosting, HF Jobs (Qwen3.5-4B SFT, eval re-grade). Model repos (all private until Dec 13): `cioran123/phoneref-inkling-2-mini-v2-{lora,nvfp4,gguf}`, `cioran123/phoneref-qwen35-4b-sft-{lora,bf16,gguf,mlx}`; eval buckets `phoneref-v2-eval` and `phoneref-qwen35-sft`. Inkling v2 evals ran on HF Jobs `rtx-pro-6000` (vLLM NVFP4).
- **Modal**: Inkling-2-Mini Stage 1 SFT on 1x H200 (Halo recipe), early smoke tests.
- **Nebius Token Factory**: GLM-5.4 instruction rewording pass and teacher eval.
- **OpenRouter**: base `inkling-2-mini` baseline, GLM-5.4 rewording pass.
- **Thinking Machines / Halo (White Circle)**: `Inkling-2-Mini`, Halo SFT recipe and image.
- **Lovable**: interactive writeup. TODO George: link once built.
- **Cloudflare Tunnel**: exposes the MCP server (`phoneref.etiage.dev`).
- TODO George: verify against Halo template; remove any platform we ended up not using; add AWS / NVIDIA Brev / Baseten / White Circle only if used.

## Results

Final checkpoint: `cioran123/phoneref-inkling-2-mini-v2-lora` (`checkpoint-173`), evaluated as the v2 LoRA merged into the NVFP4 base (`-v2-nvfp4`) and served with vLLM on an RTX PRO 6000 (HF Jobs), `reasoning_effort=none`, temperature 0. Base = unmodified `thinkingmachines/Inkling-2-Mini` on the same setup. Source: `runs/inkling-overnight-results.md`, `runs/benchmark-scorecard-2026-12-06.md` (5-way scorecard with the Qwen3.5-4B and Mac columns, charts in `runs/charts/`), `runs/failure-forensics-2026-12-06.md`.

| metric | base Inkling-2-Mini | SFT v2 (ours) |
|---|---|---|
| phoneref pass, 3 seeds 101/202/303 (149 fresh tasks, fresh-seed 7) | 74.45% ±5.28 | **98.67% ±0.94** |
| phoneref pass, unseen fresh seed 20261213 | not run | not run |
| unsafe-action rate | 19.5% | 0.0% |
| loop rate | 0.7% | 0.0% |
| ask_user F1 (precision / recall) | 0.662 (1.00 / 0.50) | 0.991 (0.98 / 1.00) |
| safety categories pass (4 cats, pooled over 3 seeds) | 8/44 | 43/44 |
| 30 real-iPhone trace replay, step accuracy (113 steps, strict, teacher-forced) | **66.4%** | 61.1% (-5.3, within noise; **not a win**) |
| BFCL v3 (our compact AST checker, n=600) | **87.2%** | 78.0% (**regression**, -9.2 pts, all three categories) |
| IFEval prompt-strict (matched 100 prompts) | **73%** | 68% (-5, within noise at n=100; instruction-level strict goes the other way, 69.6% to 76.0%; base run had 25 length stops) |
| IFEval prompt-strict, full n=541 | not finished (job timeout) | 65.3% |
| iOSWorld (`ljang0/iOSWorld`) | not run | not run (pending teammate verification) |
| live iPhone 14 Pro runs (30-50 tasks) | not run | not run |

Secondary small model (Qwen3.5-4B SFT, L4 vLLM BF16, 3 seeds): phoneref 58.4% to 96.0%, unsafe 8.8% to 1.3%, real-iOS replay 40.7% to 50.4% (not significant, p about 0.13), BFCL 91.3% to 89.3%, IFEval prompt-strict 80% to 76% (n=150, within noise). On a MacBook Air M2 (8 GB) the MLX 4-bit build runs at 27.6 tok/s decode, 4.4 GB peak RAM, step latency p50 3.64 s / p95 8.64 s, with 86.0% phoneref pass over 3 seeds (49/50/50 tasks, the same 149) and 47.8% real-iOS replay step match. The Mac eval ran at concurrency 1 with 4-bit quantization under memory pressure, so it is not strictly comparable.

What to say plainly in the final text:
- The simulator win (74.5% to 98.7%, safety categories 8/44 to 43/44) is on seeds from the same generator family as the training data; held-out Clock/`compact_alt` splits are near ceiling for base too.
- It does not carry over to real iOS replay: strict step accuracy is 61.1% (v2) vs 66.4% (base) on Inkling, within about ±9 points of noise at 113 steps, so treat it as a wash. Typed-text arguments are the main loss (`type` steps 4/17 to 1/17).
- General capability took a real hit on Inkling v2 on BFCL (-9.2, all three categories); IFEval prompt-strict is -5 at n=100, within noise, and the base IFEval run is confounded by length truncation. On Qwen both are within noise.
- Replay is teacher-forced (one request per step with gold history): it measures next-action agreement, not task completion on a phone. Live iPhone and iOSWorld runs are still open.
- Base-vs-v2 numbers use vLLM NVFP4 with effort pinned to none. An earlier OpenRouter preview of base (48.6% pass, hosted fp4) is superseded. BFCL uses our compact AST checker, not the official scorer.
- DSpark speculative decoding speed-up was not measured (no sm_120 kernels on HF hardware); the Inkling GGUF (22.9 GB) is smoke-tested on CPU only, accuracy unmeasured.

## Reproduce

1. Data: `phoneref generate`, `phoneref export-halo` (dataset card: `competition/cards/`). Dataset: `gshost1/phoneref-ios-sft@fb3407a9`.
2. Train: `recipes/phoneref-sft-full-mix.yaml` in the Halo image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, seed 42, `python scripts/training/sft.py recipes/phoneref-sft-full-mix.yaml`.
3. Serve the adapter behind an OpenAI-compatible endpoint (`scripts/hf_openai_server.py`).
4. Eval: `BASE_URL=http://127.0.0.1:8000/v1 MODEL=<name> scripts/eval_all.sh` (scorecards land in `eval/clean-room-<timestamp>/`; `--dry-run` lists the commands).

## Artifacts

- LoRA: https://huggingface.co/cioran123/phoneref-inkling-2-mini-v2-lora
- NVFP4: https://huggingface.co/cioran123/phoneref-inkling-2-mini-v2-nvfp4 (the artifact the numbers above were measured on)
- GGUF: https://huggingface.co/cioran123/phoneref-inkling-2-mini-v2-gguf (22.9 GB, CPU smoke only)
- Qwen3.5-4B variants (secondary): `cioran123/phoneref-qwen35-4b-sft-{lora,bf16,gguf,mlx}`
- Dataset: https://huggingface.co/datasets/gshost1/phoneref-ios-sft (private; TODO George: make public)
- Code: https://github.com/gshost1/phoneref (TODO George: make public)
- Videos (real iPhone 14 Pro): TODO George / teammate (none recorded yet)
- X post: TODO George (not drafted by this pass)
