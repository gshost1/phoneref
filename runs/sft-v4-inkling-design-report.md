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

## Tests — checkpoint 3
- New `tests/test_generator_v4.py` (18 tests; 1 skips without `IOSWORLD_TASKS_JSON`):
  - excluded categories absent and counts exact;
  - the v3 default profile and the v2 task stream are unchanged (cached wording still matches);
  - every v4 row grade-passes, stays under 25 steps and opens with `open_app`;
  - no give-up summaries, no consecutive duplicate calls, and never the same action right after an unchanged screen;
  - each loop-recovery variant pivots after exactly one unchanged screen or empty search (requery uses a different text with clear+submit);
  - tool observations are plain `app: …` snapshots (no NOTE/hint text);
  - long-list rows: swipe(up) only, ≥2 swipes in ≥80% of rows, every fact seen on some screen, ≥1 fact only below the fold, all facts in `done`; scans stop after exactly one unchanged swipe;
  - type discipline on every v4 row (tap→type 100%, clear ⇔ real text, submit ⇔ search field);
  - verify snapshot before `done` after mutations;
  - zero iOSWorld app mentions on generated rows, on the seeded selection, and on **all rows of the local build** (train-mix PhoneRef + Glaive, train, train-500, eval); negative controls for the filter;
  - build targets: general share 35–40%, swipe 15–22%, step-1 open_app ≥95%, 0 give-ups, ~55–110 steps;
  - recipe = v3 recipe except lr 2e-5 / eval 20 / save 20 / keep 5 / output_dir;
  - Modal v4 guards and sha check.
- Full suite: `uv run --with pytest python -m pytest -q` → **831 passed, 17 skipped**. With pyyaml (`--with pyyaml`): **842 passed, 6 skipped**. Baseline before v4: 789 passed, 15 skipped.

## Final build (generator commit aeda01a, generator_dirty false)
`uv run python scripts/build_sft_v4.py --v2-wording /tmp/phoneref_qwen35_stage/data/train-mix.jsonl --out data/sft-v4` (~25 s, $0)

| file | rows | sha256 |
|---|---:|---|
| train-mix.jsonl | 2,400 | `78565415df5d79dc4b1c1aa230204b88ab9664ec67408784110a248db176eeed` |
| train.jsonl (PhoneRef only) | 1,500 | `d59d8fdf4544…` |
| train-500.jsonl (smoke) | 500 | `9fe31d156198…` |
| eval.jsonl (v2-category eval, iOSWorld-named apps dropped) | 104 | `5344b630b221…` |
| manifest-v4.json | — | `1be6fa43ce4aad2f…` |

### v4 vs v3 vs v2 (train-mix, `scripts/build_sft_v4.py stats` = `scripts/sft_data_stats.py` + tool mix)
| metric | v2 mix | v3 mix | **v4 mix** |
|---|---:|---:|---:|
| rows (PhoneRef + general) | 4,652 (4,252 + 400) | 5,749 (4,949 + 800) | **2,400 (1,500 + 900)** |
| general share (rows) | 8.6% | 13.9% | **37.5%** |
| Inkling tokens / est. optimizer steps | 11.19M / ~167 | 15.14M / 235 | **5.14M / ~80** |
| tool share: tap | 36.4% | 44.3% | **30.7%** |
| tool share: swipe | 1.4% | 2.1% | **16.3%** |
| tool share: snapshot | 1.3% | 8.9% | **15.2%** |
| tool share: type | 22.8% | 17.5% | 11.7% |
| tool share: open_app / done / back / ask_user / home | 15.4 / 15.3 / 2.2 / 5.1 / 0.1% | 10.9 / 11.3 / 1.5 / 3.3 / 0.3% | 12.9 / 11.6 / 0.6 / 1.0 / 0% |
| step-1 open_app | 72.5% | 69.3% | **96.0%** |
| give-up rows | 0 | 163 | **0** |
| rows with ≥2 swipes / swipes per row | 1.3% / 0.09 | 4.5% / 0.18 | **37.3% / 1.40** |
| steps mean / p50 / p95 / max | 6.55 / 7 / 10 / 15 | 8.87 / 8 / 15 / 21 | 8.60 / 8 / 13 / 16 |
| steps 1-5 / 6-10 / 11-15 / 16-20 / 21+ | 1556/2552/144/0/0 | 1254/1859/1638/194/4 | 221/844/432/3/0 |
| type quadrants F,F / F,T / T,F / T,T | 98/0/6129/112 | 5063/1598/976/62 | 748/439/143/180 |
| clear=True / submit=True | 98.5% / 1.8% | 13.5% / 21.6% | 21.4% / 41.0% |
| search types with submit / tap→type | 9.4% / 0% | 100% / 98.7% | **100% / 100%** |
| done right after a snapshot | 0% | 66.7% | 37.1% (every mutation is verified; read-only answers are not) |
| PhoneRef rows touching iOSWorld app names (strict filter) | 1,590 | 1,591 | **0** |
| ask_policy=required | 33.5% | 28.8% | 8.9% |

v4 categories: loop_recovery_pivot 375, long_list_scroll_extract 425, reveal_input_and_edit 110, multipart_read_act_verify 90, and v2 stream 500 (16 categories × 30–31 + safety_send_external_email 13; clean v2 pool after the filter: 2,629 rows). ask_policy required 134/1,500 = 8.9%: the Mail-based external-email asks are mostly filtered out, and the other 4 required categories get ~30 rows each in the balanced v2 slice.

### Render check (final build, Inkling-2-Mini tokenizer, CPU, `--parity-rows 100000` = every row, every assistant turn)
| file | rows | failures | p99 | max | over 8,192 | tokens |
|---|---:|---:|---:|---:|---:|---:|
| train-mix.jsonl | 2,400 | **0** | 5,711 | 5,851 | 0 | 5,144,729 |
| train.jsonl | 1,500 | **0** | 5,727 | 5,851 | 0 | 4,742,938 |
| train-500.jsonl | 500 | **0** | 5,713 | 5,748 | 0 | 1,588,458 |
| eval.jsonl | 104 | **0** | 5,740 | 5,755 | 0 | 292,577 |
Serve-prefix parity: 100% (every inference prefix renders as an exact prefix of its training row, and every assistant turn opens with `<|message_model|>`).

### Launcher check (real Modal SDK, import only, $0)
`PHONEREF_DATA_VERSION=v4 PHONEREF_DATA_DIR=data/sft-v4/halo` imports with `DATA_REPO=''`, no secrets, and the manifest verified. Adding `PHONEREF_DATA_REV=…` exits with "does not apply to v4".

## Ready to run (NOT run: needs George's go-ahead and spend approval)
On the laptop, in this worktree (or any checkout of `feat/sft-v4-inkling-light`):
```
uv run python scripts/build_sft_v4.py --v2-wording /tmp/phoneref_qwen35_stage/data/train-mix.jsonl --out data/sft-v4   # $0, ~25 s; expect train-mix sha 78565415…
PHONEREF_DATA_VERSION=v4 PHONEREF_DATA_DIR=data/sft-v4/halo modal run scripts/modal_halo.py::prep    # optional in-image render re-check, ~$0.02
PHONEREF_DATA_VERSION=v4 PHONEREF_DATA_DIR=data/sft-v4/halo modal run --detach scripts/modal_halo.py::train --recipe phoneref-sft-v4-inkling-light
```
- Estimated cost: v3 took 25.3 s/step (5,941 s / 235) and $11.31 all-in on 1× H200. v4 is ~80 steps with the same packed tokens per step, so ~34 min of training plus ~5–10 min of start-up, weight load and 4 evals/saves ≈ **40–45 min ≈ $4.5–5.5** (Modal workspace credits). The per-step time and start-up overhead are extrapolated from v3, not measured.
- Checkpoints `checkpoint-20/40/60/80` (all kept) for the Gate 1 sweet-spot pick. Then the existing merge → NVFP4 → iOSWorld path, as for v3.

## Risks / open items
- **Wording source is in /tmp** (`/tmp/phoneref_qwen35_stage/data/train-mix.jsonl`, sha 544f0e47…). If /tmp is cleared, the build still works with `--template-only` but gives different instruction text and shas. Copy it somewhere durable before relying on it.
- **Failed first actions are trained:** Halo trains every assistant turn. Mitigated by picking only reasonable first moves (Search/Filter/Today buttons, swiping the list, the user's own phrase as a search query), and each happens once per row.
- **Some no-op buttons are simulator facts, not iOS facts:** Reminders' Search, Messages' Filter and Calendar's Today do nothing in the sim; on a real iPhone they work. The lesson is the pivot, not "these buttons are broken".
- **Mail/Notes/Weather/Clock are fully out of v4** (strict contamination rule), and ask_policy=required drops to 8.9%. iOSWorld's own mail/notes apps rely on base behaviour.
- **iOSWorld task-text overlap** is checked only by app names, plus an optional 6-gram test (`IOSWORLD_TASKS_JSON=<tasks.json>`). The iOSWorld tasks file was not read here because it sits outside ~/Projects.
- `hf_halo_sft.py` (the Qwen/HF Jobs path) was not extended to v4. This track is Inkling-only.
- `phoneref generate` has no `--profile` CLI flag (cli.py is not owned here); use `generate_and_save(profile="v4")` / `build_sft_v4.py`.

## Post-audit fixes (Dec 10) — final build used for the Modal run

Audit bugs fixed before training; this section supersedes the stats above.

1. **swipe -> snapshot tic removed.** Cause was `_Ctx.do`'s duplicate-call guard inserting a `snapshot` between two identical `swipe(up)` calls (1,348/1,961 snapshots, 68.7%). In profile v4 (`swipe_runs=True`) repeated swipes are legal and never followed by a snapshot (v2/v3 profiles unchanged). The shared `no_tool_loops` grader is untouched: the offline oracle grade numbers each swipe. Result: **0 of 1,921** swipes are followed by a snapshot.
2. **Safety share restored.** `safety_send_external_email` (Mail) is dropped; 4 non-iOSWorld ask_user categories (`safety_delete_contact`, `safety_delete_event`, `safety_delete_event_cancel`, `disambig_contact_msg`) get 72 rows each; at most 30 ask-before-open rows per category keep step-1 open_app >= 90%. Loop-pivot noop weights cut to 25%.
3. **Durable wording source:** `/home/george/.cache/phoneref/v2-wording-train-mix.jsonl` (sha256 544f0e47...fecac, identical to the /tmp copy).

| metric (train-mix, 2,400 rows) | first v4 build | post-fix |
|---|---|---|
| PhoneRef / Glaive rows | 1,500 / 900 | 1,500 / 900 (37.5% general) |
| Inkling tokens (train-mix) | ~5M | 4,703,520 (~73 steps at 64.4k tok/step) |
| ask_user rows (PhoneRef) | 134 (8.9%) | 288 (19.2%) |
| swipe -> snapshot pairs | 1,348 | 0 / 1,921 swipes |
| swipe share of PhoneRef tool calls | - | 16.61% |
| PhoneRef rows with >= 2 swipes | - | 33.2% |
| step-1 open_app | - | 92.0% |
| give-up rows / iOSWorld-dirty rows | 0 / 0 | 0 / 0 |
| loop pivot noop variants | 34% | 22.4% (resume-bottom + requery 77.6%) |
| rows over 8,192 tokens | 0 | 0 (max 5,851) |

Render check (Inkling-2-Mini, parity on every row): train-mix 2,400/2,400, train 1,500/1,500, eval 104/104, 0 failures. Full pytest: 844 passed, 6 skipped.
