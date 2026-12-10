# SFT v4.1 prep report (Inkling-2-Mini, $0 local prep only)

Plan: (1) recipe `recipes/phoneref-sft-v4-1-inkling.yaml`; (2) `--v4-1` in `scripts/build_sft_v4.py` (5 safety cats incl. Mail-exempt contamination filter, Spotlight dropped, new quotas); (3) build `data/sft-v4.1`, stats, render parity; (4) `tests/test_sft_v4_1.py`, full pytest, commit, push. No Modal/HF Jobs.

## Log
- [start] report created.
- [recipe] recipes/phoneref-sft-v4-1-inkling.yaml written (lr 5e-5, 1.5 epochs, save_total_limit 6).
- [code] scripts/build_sft_v4.py: --v4-1, V4_1_SAFETY_CATEGORIES / V4_1_DROP_CATEGORIES, iosworld_hits(allow_mail_safety=), v4.1 defaults; stats adds iosworld_dirty_non_mail_phoneref_rows + iosworld_only_dirty_phoneref_rows. .gitignore: data/sft-v4.1/.
- [build] `python3 scripts/build_sft_v4.py --v4-1 --v2-wording ~/.cache/phoneref/v2-wording-train-mix.jsonl --out data/sft-v4.1`: train 1500, train-mix 2400 (37.5% Glaive), train-500 500, eval 117; manifest-v4.json variant v4.1, generator_dirty false.
- [stats] step1_open_app 92.67%, swipe 15.65%, 2+swipes 32.0%, giveups 0, iosworld_dirty_phoneref_rows 66 (all Mail-only), non_mail 0, iosworld_only 0.
- [render] check_sft_render.py --parity-rows 100000 (Inkling-2-Mini tokenizer, max-length 8192): train-mix 2400 rows, 0 failures, tokens_total 4,756,266, max 5,849, 0 over max_length; train 1500 rows 0 failures (4,354,475 tok, max 5,849); eval 117 rows 0 failures (340,886 tok, max 5,755). Est. steps @64.4k tok/step: 1 epoch ~73.9, 1.5 epochs ~110.8.
- [fix] First build had 4 real 6-gram overlaps with an iOSWorld goal ("and send them a message saying"), caught by the full pytest. Added `--iosworld-tasks` (defaults to $IOSWORLD_TASKS_JSON under --v4-1) 6-gram filter in select_phoneref (18 rows dropped), rebuilt. Same quotas, shapes and stats; train-mix now 4,756,252 tokens (max 5,849), 0 render failures on train-mix/train/eval.
- [tests] full suite: IOSWORLD_TASKS_JSON=... pytest -> 857 passed, 8 skipped (0 failed).
- [git] committed 21f8938 and pushed origin/feat/sft-v4-1-inkling. Build used generator_commit 56fab5d, generator_dirty false (phoneref/ unchanged). data/sft-v4.1 stays gitignored. Next: Modal run (not started).
