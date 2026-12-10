# SFT v4 (Inkling-light) — design & implementation report

Branch: `feat/sft-v4-inkling-light` (from `origin/feat/sft-v3-data-fix`). Machine: laptop (keysrs-server). $0 local only — no GPU training launched.

## Log
- [start] Branch created from `origin/feat/sft-v3-data-fix` (ef0dcd5). Reading v3 generator/build/recipe code.
- [ctx] Local v2 GLM-5.4 wording source `/tmp/phoneref_qwen35_stage/data/train-mix.jsonl` (sha256 544f0e47…) rebuilds the exact trained v3 train-mix (`e3a9f26d9cd2…`, 5,749 rows, 15.14M Inkling tokens, 235 steps ⇒ ~64.4k tokens/optimizer step). v4 reuses it.
- [ctx] Real runtime observation after a no-op tap = the identical snapshot text (sim does the same; no scroll hints, no "unchanged" notes). Loop-recovery rows therefore need no injected text. Runner's REPEAT_HINT only fires after 3 identical calls, which v4 gold never contains.
- [ctx] Halo `train_on_completions_only` trains every assistant turn, so the first "failed" action in a loop-recovery row is trained too. Design rule: the failed first action must be a reasonable move (Search/Filter button, tab, swipe in the obvious direction), never an obviously wrong one, and it occurs at most once.

## Generator (phoneref/generator.py) — checkpoint 1
- `generate_dataset(..., profile="v4")`: v2 task stream (same rng, so cached v2 wording still matches) + `_generate_v4_split` from its own rng `"{seed}|sft-v4"`. v4 never builds `app_discovery_open` / `honest_giveup_missing_app` (`V4_EXCLUDED_CATEGORIES`). `profile="v3"` (default) is untouched.
- `V4_CATEGORY_COUNTS` per 4,500: reveal_input_and_edit 160, multipart_read_act_verify 130, loop_recovery_pivot 400, long_list_scroll_extract 400 (the build picks ~350 of each new one).
- All v4 rows start on Home or in another non-iOSWorld app, or with the target app parked in the background (`resume_target`), so step 1 is always `open_app`.
- **loop_recovery_pivot** (7 variants; the "failed" step is always a reasonable move and happens once):
  - `reminders_search_noop`: tap Reminders' Search button → screen unchanged → swipe up to the item → complete it or read its due date.
  - `calendar_today_noop`: tap Calendar's Today button → unchanged → tap today's day cell → list today's events.
  - `messages_filter_noop`: tap Filter → unchanged → scan the list for unread threads.
  - `settings_resume_bottom`: Settings resumes at the bottom; swipe up → unchanged → swipe down to the top → toggle Airplane Mode / read Wi-Fi / read Bluetooth.
  - `contacts_resume_bottom`: Contacts resumes at the bottom (26+ contacts); swipe up → unchanged → either swipe down or switch to the search field → read phone/email.
  - `contacts_search_requery`: search "Dr./Coach/Professor <Last>" → No Results → search the last name (clear=True) → read phone/email/company.
  - `calendar_search_requery`: search "<event> session/meeting" → No Results → search the event name → read date/time/place.
- **long_list_scroll_extract** (4 variants, 18–45 rows, 3–7 screens):
  - `reminders_due_scan`: list every reminder due on a date (2–4 hits spread, one on the last screen); swipe until a swipe leaves the screen unchanged, then done with all titles.
  - `reminders_find_below`: a reminder ≥2 screens down; read its due date/time.
  - `calendar_range_scan`: Calendar → Details list (sorted by date); scroll until a date past the range shows; list every event in range.
  - `messages_unread_scan`: 20–32 threads, 2–4 unread spread down the list; scan to the end; list names + latest text.
- Consecutive identical swipes get a `snapshot` in between (existing `_Ctx.do` anti-loop rule), so no gold row ever repeats a call twice in a row, and the runtime's 3-repeat guard never fires on gold behaviour.
- Smoke (seed 42, 900 train): 160/160 new rows solved and grade-passed; steps: pivot 4–12, long-list 4–13.

## Build (scripts/build_sft_v4.py) — checkpoint 2
- In-process: `generate_and_save(profile="v4", seed=42)` → cached v2 GLM-5.4 wording (`apply_cached_rewording`, $0) → contamination filter → seeded selection → Glaive → `<out>/halo/` + `manifest-v4.json` (written last; sha256 per file).
- **Contamination filter (`iosworld_hits`, rows dropped, never edited):** (a) the instruction, every tool argument and the `done` summary must not match the word-boundary regex over all 26 `IOSWORLD_APPS`; (b) no observation header `app: <iOSWorld-named app>` (Mail, Notes, Clock, Weather share names with iOSWorld apps, so v4 never trains *inside* them); (c) the 22 iOSWorld-only names (caltrack … trailblaze) appear nowhere in the row JSON. Home Screen icon labels "Mail"/"Notes"/"Clock"/"Weather" and the contact card's "Mail" button are the only allowed mentions (fixed stock-iOS UI in observations, never in task text or model output).
  - v2 stream impact: 1,603 rows dropped (open_app Mail/Notes/Weather 1,030, instruction 341, screen 232). So v4 has no Mail/Notes/Weather/Clock categories at all. Trade-off noted: iOSWorld's own mail/notes apps get only base-model behaviour, which is the point of "light".
  - Glaive: raw rows mentioning any iOSWorld app name are dropped before the seeded stratified sample (same BFCL/IFEval decontamination as v2/v3).
- **Selection:** 375 loop_recovery_pivot + 425 long_list_scroll_extract + 110 reveal_input_and_edit + 90 multipart_read_act_verify + 500 v2-stream rows (round-robin over 17 clean categories, ~30 each; Spotlight dropped). At most 2 rows per instruction. At most 4% of rows may start with something other than `open_app` (only the look-then-ask safety rows that open with `ask_user` use it).
- **Generator fix found while building:** v3's dirty start could park the phone *inside* the target app, so 19 new rows started with back/tap. v4 now uses `_v4_dirty_start`, which never picks the task's first app.
- **Instruction diversity fix:** generic templates (today's calendar, unread filter, Settings) lost too many rows to the max-2-per-instruction dedupe. Added parameterised phrasings (event-specific today questions, Wi-Fi switch target, a `reminders_verb_scan` variant) and generate 560 per new category per 4,500.
- **Size:** 2,400 rows (1,500 PhoneRef + 900 Glaive = 37.5% general by rows), **5,144,729 Inkling tokens ⇒ ~80 optimizer steps** (64.4k tokens/step as v3; ~78 after the 2% eval split). v3: 15.14M / 235.
- **Render check (Inkling-2-Mini tokenizer, `--parity-rows 100000` = every row, every assistant turn):** train-mix 2,400 rows **0 failures**, p99 5,711, max 5,851, 0 over 8,192; train-500 500/0; eval 104/0. 100% serve-prefix parity.
- **Recipe** `recipes/phoneref-sft-v4-inkling-light.yaml`: same model/LoRA/packing as v3; lr **2.0e-05** (v3 1e-4), warmup 5, cosine, 1 epoch, `eval_steps 20`, `save_steps 20`, `save_total_limit 5`. lr×steps = 2e-5×80 vs 1e-4×235 ⇒ **~1/15 of v3's update magnitude**.
- **Modal hook** (`scripts/modal_halo.py`): `LOCAL_VERSIONS = ("v3", "v4")`; `PHONEREF_DATA_VERSION=v4 PHONEREF_DATA_DIR=data/sft-v4/halo` bakes the build into `/phoneref_data_v4`, verifies `manifest-v4.json` sha256s at launch and in the container, caches under `/runs/data/v4-<hash>`, and refuses HF data flags. `-v4` recipes need v4 data, and v4 data needs a `-v4` recipe (or the 500 smoke, tagged `-v4data`). v3 behaviour and messages are unchanged. One test parameter in `tests/test_sft_v3_launchers.py` asserted that "v4" is unknown; it now uses "v5" and the new message.
- `.gitignore`: `data/sft-v4/`.
