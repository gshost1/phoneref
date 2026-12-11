# Submission docs update report (branch docs/submission-v2-final)

## Plan (written first)
1. Fetch real whitecircle/halo `competition` template (yaml + md) and diff structure.
2. Read verified results from origin refs (main, feat/sft-v4-1-inkling, feat/qwen35-v3-eval).
3. Rewrite competition/submission.yaml + SUBMISSION.md, then 9 cards, then charts, Lovable writeup, TASKS.md.
4. Validate: yaml schema vs template, rg cioran123, pytest charts. Push at each checkpoint.

## Progress
- [x] Branch created from origin/main; template fetched to scratchpad.
- [x] Template fetched from whitecircle/halo@competition (20 top-level keys). submission.yaml rewritten to schema 1: 0 unknown keys, 0 type errors (validator in scratchpad), 35 points incl. regressions, partner_tracks = modal, nebius, openrouter, lovable, white-circle.
- [x] SUBMISSION.md matches template sections; every number in it also appears in submission.yaml (scripted check).
- Decisions: finetune.checkpoint = Sberm v2 LoRA with `# VERIFY_HF_REPO`; nebius model id written as zai-org/GLM-5.4 (per TASKS.md), not z-ai/glm-5.4; White Circle disclosed as policies + 8-row smoke only (no GRPO trained); live iPhone disclosed as cloud-hosted (Mobilerun) device.
- Not verifiable from repo/reports: the "token skew" and "attention-only looped LoRA cliff" explanations; the writeup states only what the gate-1 reports measured and marks the rest TODO George.
- [x] Cards: 8 existing cards edited (cioran123/ -> Sberm/, stale "not run" rows replaced with live iPhone / iOSWorld numbers, Dec 7-10 section, verified-sibling links with `VERIFY_HF_REPO` comments) + new `phoneref-qwen35-4b-sft-v3-bf16.md`. 0 `cioran123` left in competition/ and SUBMISSION.md.
- [x] Charts: scorecard.json gained column `qw_v3`, 6 live-iPhone metrics, 5 iOSWorld metrics, `ablation` block (8 Inkling variants); script adds `live_iphone.png`, `iosworld.png`, `ablation_pareto.png`, legend/latency-title fixes (Mac no longer "pending"); 8 PNGs regenerated; `pytest tests/test_make_scorecard_charts.py -q` = 15 passed. Generated with `--no-table` so `runs/benchmark-scorecard-2026-12-06.md` (not owned) is untouched.
- [x] `runs/lovable-writeup-content.md` written (story, architecture, method, Inkling v2 + ablation, Qwen v2/v3, live iPhone, iOSWorld, repro, third-party, platforms table). Unbacked claims were softened or marked TODO George (token-skew finding, `clear=False` Clock cause, Modal/Nebius/OpenRouter/Lovable/Mobilerun spend rows, Cloudflare plan).
- [x] TASKS.md: real deadline (Dec 13 11:59 PM PT), Dec 10 status, ticked Dec 7-10 milestones, remaining submission checklist.

## Final checks
- YAML vs whitecircle/halo template: 20/20 top-level keys, 0 unknown keys, 0 type errors, 35 points, partner_tracks valid slugs only.
- `rg -n cioran123 competition/ SUBMISSION.md runs/lovable-writeup-content.md`: 0 matches.
- `pytest tests/test_make_scorecard_charts.py -q`: 15 passed.

## Blocked on me (George)
HF repo path confirmation (`VERIFY_HF_REPO`), public repos/datasets, Lovable URL + clips, X post, trajectories, agents model IDs, spend TODO rows, acknowledgment line, public fork branch name.

## Found
- Reports contain no "token skew" finding and no cause for the Qwen v3 Clock-alarm failures; the writeup says so instead of inventing one.
- The Nebius model id is `zai-org/GLM-5.4` in TASKS.md (not `z-ai/glm-5.4`), used that.
- Live "real iPhone 15 Pro" is a Mobilerun cloud device; disclosed as such everywhere.
- White Circle: policies + 8-row smoke only, no GRPO trained; disclosed as such.

---
# Round 2: HF inventory reconcile (2026-12-10)
Worktree branch `t3/submission-hf-inventory-reconcile` (local), reset to `origin/docs/submission-v2-final` (b756760), pushed to `origin/docs/submission-v2-final` (that branch is checked out in another worktree).
## Plan
1. Reconcile HF links to verified gshost1/Sberm repos; remove VERIFY_HF_REPO, cioran123; fix 22.9 GB GGUF; token-mix + Clock facts.
2. Clean cioran123 defaults in scripts/recipes/tests; untrack .pyc / egg-info.
3. Upload README cards to 7 private gshost1 repos via temp Modal CPU script.
## Progress
- [x] Started; read audit, qwen v3 report, v4.1 prep report.
- [x] Step 1 done: all HF links -> verified `gshost1/` (Sberm kept only for v3-scale03 and v4/v4.1 ablations). `finetune.checkpoint` = gshost1/phoneref-inkling-2-mini-v2-lora. Removed every `Sberm/phoneref-qwen35-4b-sft-{lora,mlx}` link; Qwen v2 documented as BF16 + GGUF, with LoRA and MLX pending upload from the MacBook Air (top notes on the `-mlx` and `-lora` cards). Inkling GGUF card rewritten for IQ4_XS + imatrix (built by `scripts/modal_iosworld_build.py::build_inkling_gguf`, 113 synthetic episodes, 64x512 chunks); stale 22.9 GB removed from yaml/writeup/card.
- [x] Token-mix facts (v4.1: 4,756,252 - 4,354,475 = 401,777 = 8.4% of tokens vs 37.5% of rows; v2: 185k/11.19M = 1.7%) replaced the TODO comments in the 3 Inkling cards and the writeup. Clock trace verified from `/tmp/qwen35-v3-eval-out` (job outputs): `seed_101/fresh-200000-clock-alarm.jsonl` = `type(clear=false)` on pre-filled "07:00" -> "07:0009:00"; 7 of 20 alarm traces end with a concatenated time; real_ios.json: gold `type` 17 steps -> pred `tap` 14; gold `done` 7 steps -> pred `snapshot` 4.
- [x] YAML vs whitecircle/halo@competition template: 20/20 top-level keys, 0 unknown keys, 0 type errors; every SUBMISSION.md number present in submission.yaml.
- [x] Step 2 done: `cioran123/` -> `gshost1/` in scripts/{serve_inkling_vllm.sh,mac_local_qwen.sh,hf_qwen35_export.py,hf_halo_sft.py,hf_vllm_inkling.py}, recipes/phoneref-{grpo-scaffold,offline-grpo-whitecircle}.yaml and their tests. `hf_qwen35_eval.py` + `test_hf_qwen35_eval.py` untouched on purpose (feat/qwen35-v3-eval). Note: `mac_local_qwen.sh` default MLX repo `gshost1/phoneref-qwen35-4b-sft-mlx` does not exist yet (pending upload from the MacBook Air); GGUF default exists. `.gitignore` now lists `**/__pycache__/`, `*.pyc`, `phoneref.egg-info/`; 46 tracked .pyc + egg-info files untracked.
- [x] Fixed stale `test_submission_md_has_platforms_section` (failed since the SUBMISSION.md rewrite to the schema-1 template, which has no "Platforms used" section): now checks the template's sections. Full pytest: 744 passed, 5 skipped, 0 failed.
- [x] Step 3 done (2026-12-10): README.md uploaded to 7 existing private gshost1 repos by a temp Modal CPU function (cpu=1, 1 GiB, secret hf-token, token never printed; script lived in the session scratchpad, not committed; ~$0.001). Each repo asserted `private` before and after: all 7 `private=True`, `README.md` present. Repos not flipped. Two orphaned ephemeral Modal apps from my first (failed) attempts were stopped; `modal app list` now shows only the pre-existing deployed `lie-you-die`.
## Blocked on me
Upload Qwen v2 LoRA (`checkpoint-172`) and MLX 4-bit from the MacBook Air to `gshost1/phoneref-qwen35-4b-sft-{lora,mlx}` (or drop; `scripts/mac_local_qwen.sh` defaults to the MLX repo). READMEs for the other gshost1 repos without cards (ios-sft-v2/v3-halo-mix, v3 lora/nvfp4, v3 Qwen lora) not uploaded (out of scope).
