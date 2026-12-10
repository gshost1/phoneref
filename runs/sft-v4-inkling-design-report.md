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
