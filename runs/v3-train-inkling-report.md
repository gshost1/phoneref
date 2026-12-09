# Inkling-2-Mini SFT v3 — train / NVFP4 merge / private upload report

Branch `feat/sft-v3-data-fix` @ 4ca953f. Modal profile gshost1, volume phoneref-runs.

## Log
- 2026-12-09 20:46 UTC — started; read scripts/modal_halo.py, modal_iosworld_build.py::merge_inkling_v2, merge_inkling_nvfp4.py.
- 2026-12-09 ~20:50 UTC — **Step 1 prep done** (136 s wall). Cmd: `PHONEREF_DATA_VERSION=v3 PHONEREF_DATA_DIR=data/sft-v3/halo modal run scripts/modal_halo.py::prep` (app ap-pL22pCP1CYCoNp3WfXnQrV)
  - cache path `/runs/data/v3-8ce9fed13427e4bc/halo`; generator commit 04e9a7e30b1c5f780ed8a8d3f812b70e33dfb644, glaive 800, train-mix e3a9f26d9cd2
  - render check, 0 failures: train 4949 rows/14,778,646 tok (max 7201); train-mix 5749 rows/15,140,857 tok (max 7201, p99 6949); eval 200 rows/611,596 tok (max 6959)
  - manifest-v3.json sha256 8ce9fed13427e4bc138d35586531dddfec473608b4b2e716e048bbef92c3fd71 (cache key = first 16 hex)
- 20:47 UTC — launching Step 2 train (background, log /tmp/claude-1000/v3-train.log)
- 20:48 UTC — Step 2 train started (235 steps total per tqdm; nohup log /tmp/claude-1000/v3-train.log)
- 20:57 UTC — app ap-czqEocpYrMcuQMd4B5VeDz, step 22/235 at 9 min (~24 s/it, ETA ~95 min), no errors
- 20:58 UTC — wrote merge/upload script at /tmp/claude-1000/-home-george--t3-worktrees-halo-hackathon-feat-sft-v3-data-fix-4bb453e55df6cd63/1de21de3-e3c0-4a8a-a449-03a7472df43b/scratchpad/modal_merge_upload_inkling_v3.py (scratchpad instead of /tmp per session rule)
- 21:07 UTC — step 45/235, eval_loss@25 0.1194, no errors
- 21:26 UTC — step 89/235, no errors
- 21:45 UTC — step 134/235, no errors
- 22:03 UTC — step 179/235, no errors
- 2026-12-09 22:27 UTC — **Step 2 train done**. Cmd: `PHONEREF_DATA_VERSION=v3 PHONEREF_DATA_DIR=data/sft-v3/halo modal run scripts/modal_halo.py::train --recipe phoneref-sft-v3-mix --tag v3`
  - run `phoneref-sft-v3-mix-20261209-204715-v3`, app ap-czqEocpYrMcuQMd4B5VeDz (stopped, 0 tasks), 235 steps, 1 epoch, wall 1:39:00 (train_runtime 5941 s)
  - final ckpt `/runs/ckpt/phoneref-sft-v3-mix-20261209-204715-v3/checkpoint-235` (also 150, 200 kept)
  - train_loss (mean) 0.08339; last step loss 0.0137; final eval_loss 0.04145, eval_mean_token_accuracy 0.9834 (eval 25→0.1194/0.9615 … 235→0.04145/0.9834)
- 22:33 UTC — **Step 3 merge done** (94 s, app ap-NLL1CIVbYnWEvazAojubsR): checkpoint-235 -> /runs/models/inkling-v3-nvfp4, 120 tensors merged (24 layers x 5). v2 paths untouched. Script: /tmp/claude-1000/-home-george--t3-worktrees-halo-hackathon-feat-sft-v3-data-fix-4bb453e55df6cd63/1de21de3-e3c0-4a8a-a449-03a7472df43b/scratchpad/modal_merge_upload_inkling_v3.py (merge --run-name phoneref-sft-v3-mix-20261209-204715-v3)
- 2026-12-09 ~22:40 UTC — **Step 4 upload + verify done** (app ap-US0ATBndj4QwsaQBnJzmbh, Modal CPU, hf-token). Both repos private=True, repo_info(files_metadata=True):
  - `gshost1/phoneref-inkling-2-mini-v3-nvfp4` sha 73dd62a2032dc30f50e6d96a84ae748247b89cc2, 13 files, 20,188,257,314 bytes (model-00001-of-00001.safetensors 19,526,019,168; mtp.safetensors 635,801,416; README.md is the copied base README)
  - `gshost1/phoneref-inkling-2-mini-v3-lora` sha 55acd99ac56ed3db9acfdc8ecbbd8f25eef5dd32, 9 files, 41,792,617 bytes: .gitattributes README.md adapter_config.json adapter_model.safetensors(15,471,984) chat_template.jinja processor_config.json tokenizer.json tokenizer_config.json trainer_state.json; **0** optimizer/scheduler/rng/scaler/training_args files (checkpoint's optimizer.pt, rng_state.pth, scheduler.pt excluded)
  - `modal app list`: no running apps (all mine stopped; ap-ChbBb9... deployed with 0 tasks is not from this job)
  - Cost (`modal billing report --for today --show-resources`): train ap-czqEoc… ≈ $11.31 (H200 8.334 + CPU 1.264 + Mem 1.710); prep ≈ $0.017; upload ≈ $0.044; merge not itemised (≈ cents).
