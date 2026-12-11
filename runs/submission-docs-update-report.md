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
