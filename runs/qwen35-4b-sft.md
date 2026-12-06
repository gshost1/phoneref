# Qwen3.5-4B Stage 1 SFT (HF Jobs, 1x h200)

Branch `feat/qwen35-4b-sft` (from `origin/main` b3ecf50). Started 2026-12-05.

## Plan
1. Halo docs check (`whitecircle/halo` `competition`): pin commit, pick template/masking semantics.
2. Stage v2 data (`modal volume get` only, $0), extend `scripts/check_sft_render.py` for Qwen3.5, 100% local render parity.
3. Private HF bucket `cioran123/phoneref-qwen35-sft`, `scripts/hf_halo_sft.py` stage/launch.
4. Gate 1: 5-step smoke on h200 (20m). Gate 2: full 1-epoch SFT (150m) only if projected total <= $12.
Budget cap $12 (h200 $5.00/h). Zero Modal GPU.

## Milestone 1: Halo docs check
- `whitecircle/halo` `competition` HEAD at check time: `71fadc48426797d70e9f69a90944587dd86d839a` (2026-12-05).
- `v1.3.0` = `14a6ce31` (2026-12-01). The Hopper `chunk_bwd_dqkwg` torch-backward fix is `b88c7fa6` (+ `67a433bb`), 2026-12-02: **not in v1.3.0**, so the `hopper-1.3.0` image lacks it (fla would raise at the first backward on Hopper/Triton 3.6). The job must overlay the pinned `competition` commit.
- Halo SFT has no `chat_template_kwargs` / `enable_thinking` knob. Thinking-off has to come from the template.
- Completion mask (Halo `halo/data/completion_spans.py`, packed policy): span runs from `assistant_message_template` marker (included) to the first `eos_token` (`<|im_end|>`, included).
- Config semantics for Qwen3.5-4B (no shipped single-GPU Qwen3.5-4B LoRA recipe exists; nearest are Halo's `distill-qwen3.5-9b-*` LoRA example and the 35B ultrachat SFT): `text_only_model: true` (dense `Qwen3_5ForCausalLM`, LoRA addresses `model.layers.*`, export has tokenizer + template, no vision files), `attn_implementation: flash_attention_2` (packed rows), `chat_template: jinja-templates/qwen3/qwen3.5-native.jinja` + `force_chat_template: true`, `assistant_message_template: "<|im_start|>assistant\n"`, `eos_token: <|im_end|>`, LoRA `[q,k,v,o,gate,up,down]_proj` r16/a32, no `reasoning_effort_field` (the native template ignores it; the Inkling-only `reasoning_effort: none` column is unused).
- `qwen3.5-native.jinja` == `Qwen/Qwen3.5-4B` hub `chat_template.jinja` (only a leading comment differs; renders byte-identical on all checked rows). Hub default is thinking ON; **serve must pass `enable_thinking=false`** (gen prompt ends `<think>\n\n</think>\n\n`), which equals what training renders before every assistant reply after the last user query.

## Milestone 2: v2 data staged + render parity (local, $0)
- `modal volume get phoneref-runs data/1fc98469f89d8b79/halo/...` (static download only): train-mix 4,652 rows, train-500 500, eval 200, manifest-mix.json. No Modal app launched.
- First parity run on the raw v2 rows: **245/4,652 train-mix rows failed** serve-prefix parity. Cause: Glaive chat rows with >1 user turn. The Qwen3.5 template renders the empty think block only on assistant turns after the last user query, so earlier turns train without it, a format never served (serve always ends the prompt with `<think>\n\n</think>\n\n`). All 4,252 phoneref rows and train-500/eval were clean.
- Fix (decision flagged for coordinator): `scripts/hf_halo_sft.py prep` drops turns before the last user query (system kept) for those 245 rows. Row count stays 4,652; tokens 11.40M -> 11.33M. Alternative would have been dropping the rows (-245 of the 400 Glaive slice).
- Gate result on normalised data (`scripts/check_sft_render.py --tokenizer Qwen/Qwen3.5-4B --chat-template qwen3.5-native.jinja --parity-rows -1`): train-mix 4,652/4,652 rendered, **0 failures**; train-500 500/500, 0; eval 200/200, 0. 0 zero-trained rows, 0 over 8,192 (max 5,949 tokens), median assistant-token fraction 0.118. Checks per row: one completion span per assistant turn, every think block empty, no reasoning_content, every `<tool_call>` inside a trained span and count == source tool calls, serve prefix (`add_generation_prompt=True, enable_thinking=False`) is an exact prefix of the training render and the next trained span starts at it, Halo native template == hub template.
- Caveat: the mask is a faithful replica of Halo's packed span policy (`halo/data/completion_spans.py`, marker..first `<|im_end|>` inclusive), not Halo's own code; the smoke job also runs the gate in-container and logs decoded samples.
- Bucket `cioran123/phoneref-qwen35-sft` created PRIVATE; inputs staged under `inputs/` (data, recipes, `run_sft.sh`, `sanity_generate.py`, `check_sft_render.py`).
- `PYTHONPATH=. uvx --with pytest --with pyyaml pytest -q tests/test_qwen35_sft_render.py`: 19 passed.

## Milestone 3: Gate 1, 5-step smoke on HF Jobs (1x h200, `$5.00/h`, `hopper-1.3.0` + overlay of `71fadc48`)
Attempts (all on `cioran123`, private bucket mounted rw at `/bucket`):
1. `6b14ee215f905d98005ed632`: ERROR in 43 s (~$0.06). My bug, not Halo: the job wrote `train.log` into the output dir and Halo refuses a non-empty `output_dir` (`ValueError: Output directory '/workspace/checkpoints/run-smoke' already exists and is not empty. Found 1 items: ['train.log']`). Overlay, fix check and in-container render gate had already passed. Log moved outside the output dir.
2. `6b14ee645f905d98005ed703`: COMPLETED, 168 s run (~$0.23). Trained fine, but the adapter only exists as `checkpoint-5` (no root adapter), so the `final_adapter/` copy and the sanity step never ran. Fixed in `run_sft.sh` (final adapter = last checkpoint when exit 0; peak-VRAM sampler).
3. `6b14ef3edccc34da94572fd7` https://huggingface.co/jobs/cioran123/6b14ef3edccc34da94572fd7: COMPLETED, 230 s run / 234 s total (~$0.32).
   Different failures, none repeated twice.
- Stack in the job: torch 2.11.0+cu130, transformers 5.24.1, peft 0.22.0, triton 3.6.0 (nv26.3), flash-linear-attention 0.6.0, causal-conv1d 1.6.2.post1, flash-attn 2.8.3, trl 1.14.2, GPU NVIDIA H200 143,771 MiB. Halo `/workspace` = image + overlay of `whitecircle/halo@71fadc48426797d70e9f69a90944587dd86d839a`.
- Triton fix verified active: Halo logs "Triton 3.6.0 miscompiles fla's gated chunk backward (chunk_bwd_kernel_dqkwg) on SM90 ... the linear-attention layers' backward runs that kernel in torch". No NaN, no OOM, no Triton error.
- In-container render gate (before training): 500/500 rows, 0 failures, 0 zero-trained, parity on all rows.
- Halo's own pipeline: `num_unmasked_output_tokens_seen` 3,966 of 31,450 attended tokens at step 1 (12.6% supervised, matches the local 11.4% assistant-token fraction), so labels are non-zero. Packed rows of 8,192 tokens. Decoded samples in `outputs/smoke/halo_log/train_sample.txt`.
- Loss steps 1-5: 0.1682, 0.1979, 0.2067, 0.1514, 0.1002 (up through warmup, then down; grad_norm 4.41, 5.34, 4.66, 0.75, 0.42). Eval at step 5: eval_loss 0.08468, mean_token_accuracy 0.9804. train_loss 0.1649.
- Speed: step 1 took 74.7 s (fla/Triton autotune + compile), steps 2-5 about 3.3 s each at grad-accum 4 (~31.5k attended tokens/step). Full run is grad-accum 8, so ~6.6 s/step.
- Peak VRAM (nvidia-smi 5 s samples): **27,450 MiB** (the 141 GB H200 is far from the limit; 4B LoRA at 8k packed).
- Clean adapter saved: `hf://buckets/cioran123/phoneref-qwen35-sft/outputs/smoke/final_adapter/` (adapter_model.safetensors, adapter_config.json, tokenizer + chat_template.jinja, trainer_state.json; no optimizer/scheduler/rng files).
- Post-train generation sanity ran (base + 5-step adapter, thinking off, 8 eval prompts): every reply was a clean `<tool_call>\n<function=NAME>\n<parameter=..>...` with no `<think>` text, but my sanity validator counted 0/8 because the replies ended in `<|endoftext|>` and it only stripped `<|im_end|>` (validator bug, fixed; it now also records which terminator the model emitted). Whether the model terminates with `<|im_end|>` after real training is to be read from the full run.
- Projection for the full run: 11.33M tokens / ~65.5k per step = ~173 steps x 6.6 s = ~19 min + 75 s warm-up + 7 evals + 3 saves + load + sanity: ~30 min, **~$2.5**; smoke total so far ~$0.6. Projected total ~$3.1 vs $12 cap. Gate passed.

## Milestone 4: Gate 2, full Stage 1 SFT (`train-mix.jsonl`, 4,652 rows, seed 42, 1 epoch)
- Job `6b14f04cdccc34da945732a1` https://huggingface.co/jobs/cioran123/6b14f04cdccc34da945732a1: COMPLETED, 1,406 s running (1,414 s total, ~$1.96), 2026-12-06 05:19Z to 05:42Z. Same image + overlay (`71fadc48`), 1x h200, `-s HF_TOKEN`, bucket mounted rw.
- 172 optimizer steps (grad-accum 8, packed 8,192-token rows), `train_runtime` 1,201 s (~6.1 s/step after a ~75 s autotune first step), `train_loss` (mean) 0.02771. Peak VRAM 27,836 MiB (nvidia-smi). No NaN/OOM/Triton error (torch fallback for the gated chunk backward, as in the smoke).
- Train loss: step 1 0.2781 -> step 10 0.0884 -> step 25 0.0357 -> step 50 0.0148 -> step 100 0.0042 -> step 150 0.0066 -> final step 0.00896 (min 0.0025). Train token accuracy 0.927 -> 0.998.
- Eval (2% split, ~93 rows): loss 0.03161 (step 25) -> 0.01004 (50) -> 0.00743 (75) -> 0.00575 (100) -> 0.00514 (125) -> 0.00484 (150) -> **0.004776 at step 172, mean token accuracy 99.786%**. (Inkling-2-Mini run: eval loss 0.02894 / 99.24%; different tokenizer and a token-level metric, not a task score.)
- Clean adapter (inference-only files, no optimizer/scheduler/rng/scaler): `hf://buckets/cioran123/phoneref-qwen35-sft/outputs/full-mix/final_adapter/` (adapter_model.safetensors 42.5 MB, adapter_config.json, tokenizer.json, tokenizer_config.json, chat_template.jinja, trainer_state.json). Same files in `latest_checkpoint_adapter/checkpoint-172/`. Also `train.log`, `trainer_state.json`, `vram.csv`, `halo_log/`, `sanity_generate.txt`.
- Post-train sanity, first attempt (inside the training job): 0/8, **harness bug, not the model**: HF `generate` used the base generation_config, which does not list `<|im_end|>` as a stop token, so the model's (correct) `<|im_end|>` was printed through my `.replace("<|im_end|>", "")` and generation ran on into a fabricated next turn. The first call in each reply was a valid tool call.
- Sanity re-check with `<|im_end|>` as stop, no training (job `6b14f604dccc34da945746d4`, 80 s, ~$0.11; `outputs/full-mix/sanity_generate_stopfix.txt`): **8/8 valid Qwen3.5 XML tool calls, 7/8 name the gold tool** (row 6 gold `tap`, model chose `back`, still valid), **8/8 terminate with `<|im_end|>`**, thinking off, no `<think>` text. **Serving note: stop on `<|im_end|>`** (vLLM/SGLang read it from the template; plain HF `generate` needs `eos_token_id=[<|im_end|>, <|endoftext|>]`), and pass `enable_thinking=false`.
- Total GPU spend: smoke 441 s + full 1,406 s + sanity 80 s = 1,927 s ~ **$2.68** (cap $12).
- Not done here (outside scope/owned files): the HF eval endpoint `scripts/hf_openai_server.py` still renders the Inkling template; it needs a Qwen3.5 path (native template, `enable_thinking=False`, Qwen XML tool-call parser) before phoneref eval against this adapter.
